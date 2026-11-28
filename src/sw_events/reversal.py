"""
sw_events.reversal
==================
Reversal detector for v_perp_x (or any signed 1-D time-series) produced by
Curvature_Runner_v6.  Builds on sw_events.latch.find_latches.

A **reversal** is a zero-crossing event in which the signal transitions from
a positive phase to a negative phase (or vice versa) and the total
peak-to-peak swing exceeds a minimum threshold.
Each reversal spans first-phase arm to second-phase release and also
records ``t_zero``, the earliest zero crossing after the first phase.

Typical use
-----------
    from sw_events.reversal import (find_reversals, print_reversals,
                               find_coincident_reversals,
                               print_coincident_reversals, load_runner_csv)

    t, arrays, df = load_runner_csv(
        '/home/buck/Work/v6.2/CurveGSM_2017-06-15--2017-06-16_v6.2.csv'
    )

    # Single-channel reversal search
    reversals = find_reversals(t, arrays['v_perp_x'], min_swing=100.0)
    print_reversals(reversals)
    reversals[0].t_zero      # earliest zero crossing (Unix s, interpolated)

    # Coincident reversals in v_perp_x and b_z
    pairs = find_coincident_reversals(
        t, arrays['v_perp_x'], arrays['b_z'],
        min_swing1=100.0, min_swing2=10.0,   # units differ — set per channel
        coincidence_window=120.0,
    )
    print_coincident_reversals(pairs, label1='v_perp_x', label2='b_z')

    # Export to DataFrame / CSV
    from sw_events.reversal import reversals_to_dataframe, coincident_reversals_to_dataframe
    reversals_to_dataframe(reversals).to_csv('reversals.csv', index=False)
    coincident_reversals_to_dataframe(pairs).to_csv('coincident.csv', index=False)

Attribution: written with the help of Claude, an AI assistant made by
Anthropic, working in Claude Code (the model used was not recorded).
Design decisions were reviewed and approved by the user.
"""

from __future__ import annotations

from collections import namedtuple
from typing import List

import numpy as np

from .latch import find_latches, unix_to_iso

# ---------------------------------------------------------------------------
# Public named-tuple for a detected reversal
# ---------------------------------------------------------------------------

ReversalEvent = namedtuple(
    "ReversalEvent",
    [
        "t_start",          # Unix timestamp: start of the first phase
        "t_stop",           # Unix timestamp: end   of the second phase
        "duration",         # t_stop - t_start, seconds
        "i_start",          # array index of first-phase start
        "i_stop",           # array index of second-phase stop
        "direction",        # 'pos_to_neg' | 'neg_to_pos'
        "peak_positive",    # max v_perp_x during the positive phase (km/s)
        "t_peak_positive",  # Unix timestamp of that peak
        "peak_negative",    # min v_perp_x during the negative phase (km/s)
        "t_peak_negative",  # Unix timestamp of that peak
        "swing",            # peak_positive - peak_negative (always >= 0, km/s)
        "t_zero",           # Unix timestamp of the first zero crossing (see below)
        "i_zero",           # array index of the first sample at or past zero
    ],
)
ReversalEvent.__doc__ = """\
One zero-crossing reversal found by find_reversals.

t_zero is the earliest zero crossing: where the signal first reaches 0
after the first phase releases.  It is linearly interpolated between the
first phase's last finite sample and the release sample i_zero (the
first sample at or past zero), so it can fall between samples.  The
signal may wobble back across zero before the second phase arms; those
later crossings are not recorded.
"""


def _first_zero_crossing(t, v, i_start, i_stop):
    """
    Earliest zero crossing after a phase spanning samples [i_start, i_stop].

    The phase releases at sample i_stop + 1 (its value is at or past 0).
    Interpolate linearly between the last finite sample of the phase and
    that release sample.  Returns (t_zero, i_zero).
    """
    n = len(v)
    i_rel = i_stop + 1
    if i_rel >= n:                       # phase runs to the end of the data
        return float(t[i_stop]), int(i_stop)
    # a phase held through NaN (nan_policy='hold') can end in NaN samples
    seg = v[i_start:i_stop + 1]
    finite = np.flatnonzero(np.isfinite(seg))
    if finite.size == 0 or not np.isfinite(v[i_rel]):
        return float(t[i_rel]), int(i_rel)
    i_a = i_start + int(finite[-1])
    va, vb = float(v[i_a]), float(v[i_rel])
    ta, tb = float(t[i_a]), float(t[i_rel])
    if vb == 0.0 or va == vb:
        return tb, int(i_rel)
    return ta + (0.0 - va) * (tb - ta) / (vb - va), int(i_rel)


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------

def find_reversals(
    t: np.ndarray,
    v_perp_x: np.ndarray,
    min_swing: float = 100.0,
    hysteresis: float = 0.0,
    max_crossing_gap: float = 60.0,
    min_phase_duration: float = 0.0,
    min_phase_samples: int = 1,
) -> List[ReversalEvent]:
    """
    Find zero-crossing reversal events in a signed 1-D time series.

    Parameters
    ----------
    t : ndarray, shape (N,)
        Unix timestamps in seconds (float64).
    v_perp_x : ndarray, shape (N,)
        Signed scalar signal (e.g. v_perp_x in km/s).
    min_swing : float
        Minimum peak-to-peak amplitude for a reversal to be reported.
        peak_positive - peak_negative >= min_swing.  Default 100 km/s.
    hysteresis : float
        Arm-margin around zero.  The positive-phase latch arms when
        v_perp_x > +hysteresis (not just > 0); the negative-phase latch
        arms when v_perp_x < -hysteresis.  Both release at 0.
        Use a small positive value to suppress noise-chatter near zero.
        Default 0.0 (exact zero-crossing).
    max_crossing_gap : float
        Maximum time gap in seconds between the end of one phase and the
        start of the next for them to be paired as a single reversal.
        Default 60 s.
    min_phase_duration : float
        Discard individual phases (positive or negative) shorter than
        this many seconds before pairing.  Default 0.0 (keep all).
    min_phase_samples : int
        Minimum number of samples per phase.  Default 1.

    Returns
    -------
    list of ReversalEvent
        Sorted by t_start.  Each has ``t_zero``, the earliest zero crossing
        (where the signal first reaches 0 after the first phase releases,
        interpolated between samples), and ``i_zero``, the first sample at
        or past zero.
    """
    t = np.asarray(t, dtype=float)
    v_perp_x = np.asarray(v_perp_x, dtype=float)

    if t.ndim != 1 or v_perp_x.ndim != 1:
        raise ValueError("t and v_perp_x must be 1-D arrays.")
    if t.shape[0] != v_perp_x.shape[0]:
        raise ValueError(
            f"t length {t.shape[0]} does not match v_perp_x length "
            f"{v_perp_x.shape[0]}."
        )

    arm_pos = float(hysteresis)     # arm positive phase when v >  +arm_pos
    arm_neg = float(-hysteresis)    # arm negative phase when v <  -arm_pos

    # --- detect positive and negative phases ---------------------------------
    pos_events = find_latches(
        t, v_perp_x,
        threshold=arm_pos,
        mode="above",
        release_threshold=0.0,
        min_duration=min_phase_duration,
        min_samples=min_phase_samples,
    )
    neg_events = find_latches(
        t, v_perp_x,
        threshold=arm_neg,
        mode="below",
        release_threshold=0.0,
        min_duration=min_phase_duration,
        min_samples=min_phase_samples,
    )

    # --- merge and sort by t_start -------------------------------------------
    # Tag each event: polarity +1 = positive phase, -1 = negative phase
    tagged = (
        [(ev, +1) for ev in pos_events] +
        [(ev, -1) for ev in neg_events]
    )
    tagged.sort(key=lambda x: x[0].t_start)

    # --- pair adjacent opposite-polarity phases (non-overlapping) -----------
    # Greedy left-to-right scan: when a valid pair is found, both events are
    # consumed (k advances by 2) so neither can appear in a second reversal.
    reversals = []
    k = 0
    while k < len(tagged) - 1:
        ev_a, pol_a = tagged[k]
        ev_b, pol_b = tagged[k + 1]

        # Same polarity or gap too large → skip ev_a, try next position
        if pol_a == pol_b:
            k += 1
            continue

        gap = ev_b.t_start - ev_a.t_stop
        if gap > max_crossing_gap:
            k += 1
            continue

        # Assign positive / negative roles
        if pol_a == +1:
            ev_pos, ev_neg = ev_a, ev_b
        else:
            ev_pos, ev_neg = ev_b, ev_a

        peak_pos = ev_pos.peak   # most extreme by |value|; for positive phase > 0
        peak_neg = ev_neg.peak   # most extreme by |value|; for negative phase < 0

        # Ensure sign conventions (protect against edge cases with noisy data)
        if peak_pos < 0:
            peak_pos = -peak_pos
        if peak_neg > 0:
            peak_neg = -peak_neg

        swing = peak_pos - peak_neg   # both contributions positive

        direction = "pos_to_neg" if pol_a == +1 else "neg_to_pos"

        if swing >= min_swing:
            t_zero, i_zero = _first_zero_crossing(t, v_perp_x, ev_a.i_start, ev_a.i_stop)
            reversals.append(ReversalEvent(
                t_start=ev_a.t_start,
                t_stop=ev_b.t_stop,
                duration=float(ev_b.t_stop - ev_a.t_start),
                i_start=ev_a.i_start,
                i_stop=ev_b.i_stop,
                direction=direction,
                peak_positive=float(peak_pos),
                t_peak_positive=float(ev_pos.t_peak),
                peak_negative=float(peak_neg),
                t_peak_negative=float(ev_neg.t_peak),
                swing=float(swing),
                t_zero=float(t_zero),
                i_zero=int(i_zero),
            ))

        # Consume both events regardless of swing (non-overlapping pairing)
        k += 2

    return reversals


# ---------------------------------------------------------------------------
# Utility: pretty-print
# ---------------------------------------------------------------------------

def print_reversals(
    reversals: List[ReversalEvent],
    label: str = "v_perp_x Reversals",
) -> None:
    """Pretty-print a summary table of detected reversals."""
    n = len(reversals)
    print(f"\n{'='*118}")
    print(f"  {label}  —  {n} reversal(s) detected")
    print(f"{'='*118}")
    if n == 0:
        print("  (none)")
    else:
        hdr = (
            f"  {'#':>4}  {'Direction':>11}  {'Start (UTC)':26}  {'Stop (UTC)':26}  "
            f"{'Zero (UTC)':26}  {'Swing(km/s)':>11}  {'Peak+(km/s)':>11}  {'Peak-(km/s)':>11}"
        )
        print(hdr)
        sep = (
            f"  {'-'*4}  {'-'*11}  {'-'*26}  {'-'*26}  {'-'*26}  "
            f"{'-'*11}  {'-'*11}  {'-'*11}"
        )
        print(sep)
        for k, rv in enumerate(reversals, 1):
            print(
                f"  {k:>4}  {rv.direction:>11}  "
                f"{unix_to_iso(rv.t_start):26}  {unix_to_iso(rv.t_stop):26}  "
                f"{unix_to_iso(rv.t_zero):26}  {rv.swing:>11.2f}  {rv.peak_positive:>11.2f}  {rv.peak_negative:>11.2f}"
            )
    print(f"{'='*118}\n")


# ---------------------------------------------------------------------------
# Utility: export to pandas DataFrame
# ---------------------------------------------------------------------------

def reversals_to_dataframe(reversals: List[ReversalEvent]):
    """
    Convert a list of ReversalEvent objects to a pandas DataFrame.

    Adds ISO-8601 columns alongside Unix timestamps.
    Requires pandas.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for reversals_to_dataframe().")

    rows = []
    for rv in reversals:
        rows.append({
            "t_start_unix":      rv.t_start,
            "t_stop_unix":       rv.t_stop,
            "t_start_iso":       unix_to_iso(rv.t_start),
            "t_stop_iso":        unix_to_iso(rv.t_stop),
            "duration_s":        rv.duration,
            "i_start":           rv.i_start,
            "i_stop":            rv.i_stop,
            "direction":         rv.direction,
            "peak_positive_kms": rv.peak_positive,
            "t_peak_positive_unix": rv.t_peak_positive,
            "t_peak_positive_iso":  unix_to_iso(rv.t_peak_positive),
            "peak_negative_kms": rv.peak_negative,
            "t_peak_negative_unix": rv.t_peak_negative,
            "t_peak_negative_iso":  unix_to_iso(rv.t_peak_negative),
            "swing_kms":         rv.swing,
            "t_zero_unix":       rv.t_zero,
            "t_zero_iso":        unix_to_iso(rv.t_zero),
            "i_zero":            rv.i_zero,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Coincident (simultaneous) reversal detection across two channels
# ---------------------------------------------------------------------------

CoincidentReversalEvent = namedtuple(
    "CoincidentReversalEvent",
    [
        "t_start",      # min(t_start_1, t_start_2) — span of both reversals
        "t_stop",       # max(t_stop_1,  t_stop_2)
        "duration",     # t_stop - t_start
        "reversal_1",   # ReversalEvent for the first channel (representative pair)
        "reversal_2",   # ReversalEvent for the second channel (representative pair)
        "dt",           # t_start_2 - t_start_1 of representative pair (seconds)
        "n_pairs",      # number of coincident pairs merged into this event (1 = not merged)
        "sub_events",   # tuple of constituent CoincidentReversalEvents (empty if n_pairs==1)
    ],
)
# Default values for the two new fields so old call-sites don't break
CoincidentReversalEvent.__new__.__defaults__ = (1, ())


def _finalize_coincident_group(group):
    """Turn a list of CoincidentReversalEvents into a single (possibly merged) event."""
    t_start = group[0].t_start
    t_stop  = max(p.t_stop for p in group)
    if len(group) == 1:
        p = group[0]
        return CoincidentReversalEvent(
            t_start=p.t_start, t_stop=p.t_stop, duration=p.duration,
            reversal_1=p.reversal_1, reversal_2=p.reversal_2, dt=p.dt,
            n_pairs=1, sub_events=(),
        )
    # Representative pair = the one whose two reversals have the largest combined swing
    rep = max(group, key=lambda p: p.reversal_1.swing + p.reversal_2.swing)
    return CoincidentReversalEvent(
        t_start=t_start,
        t_stop=t_stop,
        duration=float(t_stop - t_start),
        reversal_1=rep.reversal_1,
        reversal_2=rep.reversal_2,
        dt=rep.dt,
        n_pairs=len(group),
        sub_events=tuple(group),
    )


def _merge_overlapping_coincident(pairs):
    """
    Merge CoincidentReversalEvents whose time spans overlap.

    Two events are considered overlapping when the second one starts before
    the first one ends (strict interval overlap, gap <= 0).  Chains of
    overlapping events are merged into a single event whose span runs from
    the earliest start to the latest stop.  The representative reversal_1 /
    reversal_2 fields of the merged event are taken from the constituent pair
    that has the largest combined swing.
    """
    if not pairs:
        return pairs
    pairs = sorted(pairs, key=lambda x: x.t_start)
    merged = []
    group = [pairs[0]]
    group_stop = pairs[0].t_stop
    for p in pairs[1:]:
        if p.t_start <= group_stop:          # overlapping — extend group
            group.append(p)
            group_stop = max(group_stop, p.t_stop)
        else:                                 # gap — finalise current group
            merged.append(_finalize_coincident_group(group))
            group = [p]
            group_stop = p.t_stop
    merged.append(_finalize_coincident_group(group))
    return merged


def find_coincident_reversals(
    t: np.ndarray,
    data1: np.ndarray,
    data2: np.ndarray,
    min_swing1: float = 100.0,
    min_swing2: float = None,
    coincidence_window: float = 60.0,
    hysteresis1: float = 0.0,
    hysteresis2: float = None,
    max_crossing_gap: float = 60.0,
    min_phase_duration: float = 0.0,
    min_phase_samples: int = 1,
) -> List[CoincidentReversalEvent]:
    """
    Find reversals in two channels that occur simultaneously (within a time
    window of each other).

    Runs find_reversals independently on each channel, then pairs any two
    reversals — one from each channel — whose time intervals overlap or are
    separated by less than `coincidence_window` seconds.  All coincident
    pairs are returned; if one channel has multiple reversals that match a
    single reversal in the other channel, each pair is reported separately.

    Parameters
    ----------
    t : ndarray, shape (N,)
        Shared Unix timestamps in seconds (float64).
    data1 : ndarray, shape (N,)
        First channel (e.g. v_perp_x in km/s).
    data2 : ndarray, shape (N,)
        Second channel (e.g. b_z in nT — or any signed scalar).
    min_swing1 : float
        Minimum peak-to-peak swing for channel 1 reversals.  Default 100.0.
    min_swing2 : float, optional
        Minimum peak-to-peak swing for channel 2 reversals.  Defaults to
        `min_swing1` if not provided.
    coincidence_window : float
        Maximum gap in seconds between the two reversal intervals for them
        to be considered simultaneous.  Overlapping intervals always qualify
        (gap ≤ 0).  Default 60 s.
    hysteresis1 : float
        Zero-crossing arm margin for channel 1.  Default 0.0.
    hysteresis2 : float, optional
        Zero-crossing arm margin for channel 2.  Defaults to `hysteresis1`.
    max_crossing_gap : float
        Maximum gap between the two phases of a single reversal (passed to
        find_reversals for both channels).  Default 60 s.
    min_phase_duration : float
        Minimum duration of individual phases (both channels).  Default 0.0.
    min_phase_samples : int
        Minimum samples per phase (both channels).  Default 1.

    Returns
    -------
    list of CoincidentReversalEvent
        Sorted by the start time of channel-1 reversals.
    """
    if min_swing2 is None:
        min_swing2 = min_swing1
    if hysteresis2 is None:
        hysteresis2 = hysteresis1

    revs1 = find_reversals(
        t, data1,
        min_swing=min_swing1,
        hysteresis=hysteresis1,
        max_crossing_gap=max_crossing_gap,
        min_phase_duration=min_phase_duration,
        min_phase_samples=min_phase_samples,
    )
    revs2 = find_reversals(
        t, data2,
        min_swing=min_swing2,
        hysteresis=hysteresis2,
        max_crossing_gap=max_crossing_gap,
        min_phase_duration=min_phase_duration,
        min_phase_samples=min_phase_samples,
    )

    coincident = []
    for r1 in revs1:
        for r2 in revs2:
            # Compute the gap between the two intervals.
            # Negative gap means they overlap.
            gap = max(r1.t_start, r2.t_start) - min(r1.t_stop, r2.t_stop)
            if gap <= coincidence_window:
                t_start = min(r1.t_start, r2.t_start)
                t_stop  = max(r1.t_stop,  r2.t_stop)
                coincident.append(CoincidentReversalEvent(
                    t_start=t_start,
                    t_stop=t_stop,
                    duration=float(t_stop - t_start),
                    reversal_1=r1,
                    reversal_2=r2,
                    dt=float(r2.t_start - r1.t_start),
                ))

    coincident.sort(key=lambda x: x.t_start)
    coincident = _merge_overlapping_coincident(coincident)
    return coincident


def print_coincident_reversals(
    events: List[CoincidentReversalEvent],
    label: str = "Coincident Reversals",
    label1: str = "ch1",
    label2: str = "ch2",
) -> None:
    """
    Pretty-print a summary table of coincident reversal pairs.

    Merged events (n_pairs > 1) are shown with a [MERGED x N] tag followed
    by one indented row per constituent pair so the polarity and swing of
    each sub-reversal is visible.
    """
    n = len(events)
    width = 106
    print(f"\n{'='*width}")
    print(f"  {label}  —  {n} event(s)  [{sum(e.n_pairs for e in events)} total pair(s)]")
    print(f"{'='*width}")
    if n == 0:
        print("  (none)")
    else:
        l1 = label1[:9]
        l2 = label2[:9]
        hdr = (
            f"  {'#':>4}  {'Start (UTC)':26}  {'Stop (UTC)':26}  "
            f"{'dt(s)':>8}  {l1+' polarity':>15}  {l1+' swing':>10}  "
            f"{l2+' polarity':>15}  {l2+' swing':>10}"
        )
        sep = (
            f"  {'-'*4}  {'-'*26}  {'-'*26}  {'-'*8}  "
            f"{'-'*15}  {'-'*10}  {'-'*15}  {'-'*10}"
        )
        print(hdr)
        print(sep)

        def _row(prefix, ev, r1, r2):
            print(
                f"  {prefix:>4}  {unix_to_iso(ev.t_start):26}  "
                f"{unix_to_iso(ev.t_stop):26}  {ev.dt:>8.1f}  "
                f"{r1.direction:>15}  {r1.swing:>10.2f}  "
                f"{r2.direction:>15}  {r2.swing:>10.2f}"
            )

        for k, ev in enumerate(events, 1):
            if ev.n_pairs == 1:
                _row(str(k), ev, ev.reversal_1, ev.reversal_2)
            else:
                # Header row for merged event
                print(
                    f"  {k:>4}  {unix_to_iso(ev.t_start):26}  "
                    f"{unix_to_iso(ev.t_stop):26}  "
                    f"  [MERGED x {ev.n_pairs}]"
                )
                for j, sub in enumerate(ev.sub_events, 1):
                    _row(f"{k}.{j}", sub, sub.reversal_1, sub.reversal_2)

    print(f"{'='*width}\n")


def coincident_reversals_to_dataframe(events: List[CoincidentReversalEvent]):
    """
    Convert a list of CoincidentReversalEvent objects to a pandas DataFrame.

    Each row represents one constituent pair.  For un-merged events that is
    one row; for merged events (n_pairs > 1) the merged span is repeated in
    the ``event_t_start`` / ``event_t_stop`` columns while the per-pair
    reversal details vary per row.  The ``event_index`` column identifies
    which top-level event each row belongs to.  Requires pandas.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for coincident_reversals_to_dataframe().")

    def _pair_row(event_idx, ev_span, n_pairs, pair):
        r1, r2 = pair.reversal_1, pair.reversal_2
        return {
            "event_index":           event_idx,
            "n_pairs":               n_pairs,
            "event_t_start_unix":    ev_span.t_start,
            "event_t_stop_unix":     ev_span.t_stop,
            "event_t_start_iso":     unix_to_iso(ev_span.t_start),
            "event_t_stop_iso":      unix_to_iso(ev_span.t_stop),
            "event_duration_s":      ev_span.duration,
            "pair_dt_s":             pair.dt,
            # channel 1
            "ch1_t_start_unix":      r1.t_start,
            "ch1_t_stop_unix":       r1.t_stop,
            "ch1_t_start_iso":       unix_to_iso(r1.t_start),
            "ch1_t_stop_iso":        unix_to_iso(r1.t_stop),
            "ch1_polarity":          r1.direction,
            "ch1_swing":             r1.swing,
            "ch1_peak_positive":     r1.peak_positive,
            "ch1_peak_negative":     r1.peak_negative,
            "ch1_t_peak_pos_unix":   r1.t_peak_positive,
            "ch1_t_peak_neg_unix":   r1.t_peak_negative,
            "ch1_t_zero_unix":       r1.t_zero,
            # channel 2
            "ch2_t_start_unix":      r2.t_start,
            "ch2_t_stop_unix":       r2.t_stop,
            "ch2_t_start_iso":       unix_to_iso(r2.t_start),
            "ch2_t_stop_iso":        unix_to_iso(r2.t_stop),
            "ch2_polarity":          r2.direction,
            "ch2_swing":             r2.swing,
            "ch2_peak_positive":     r2.peak_positive,
            "ch2_peak_negative":     r2.peak_negative,
            "ch2_t_peak_pos_unix":   r2.t_peak_positive,
            "ch2_t_peak_neg_unix":   r2.t_peak_negative,
            "ch2_t_zero_unix":       r2.t_zero,
        }

    rows = []
    for idx, ev in enumerate(events, 1):
        if ev.n_pairs == 1:
            rows.append(_pair_row(idx, ev, 1, ev))
        else:
            for sub in ev.sub_events:
                rows.append(_pair_row(idx, ev, ev.n_pairs, sub))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Convenience: load a Curvature_Runner_v6 CSV
# ---------------------------------------------------------------------------

def load_runner_csv(path: str):
    """
    Load a Curvature_Runner_v6 CSV and return (t, arrays_dict, df).

    Parameters
    ----------
    path : str
        Path to the CSV file produced by Curvature_Runner_v6.

    Returns
    -------
    t : ndarray, shape (N,)
        Unix timestamps from the 'Time' index column.
    arrays : dict
        Convenience dict of the most-used 1-D columns as numpy arrays:
            'v_perp_x', 'v_perp_y', 'v_perp_z', '|v_perp_i|(km/s)',
            'b_x', 'b_y', 'b_z', '|B|'
        Access any other column via `df[col].to_numpy()`.
    df : pandas.DataFrame
        Full DataFrame (all 33 columns) with Time as the index.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for load_runner_csv().")

    df = pd.read_csv(path, index_col=0)
    t = df.index.to_numpy(dtype=float)

    _cols = ["v_perp_x", "v_perp_y", "v_perp_z", "|v_perp_i|(km/s)",
             "b_x", "b_y", "b_z", "|B|"]
    arrays = {col: df[col].to_numpy(dtype=float)
              for col in _cols if col in df.columns}

    return t, arrays, df


# ---------------------------------------------------------------------------
# Self-test / demo (run as a script)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import textwrap
    print(textwrap.dedent("""
    ┌──────────────────────────────────────────────────────────┐
    │  sw_events.reversal  —  self-test demo                   │
    └──────────────────────────────────────────────────────────┘
    """))

    # Simulate a time series with a few known reversals
    dt = 4.5   # seconds (typical MMS srvy cadence for FPI)
    N = 2000
    t_demo = np.arange(N, dtype=float) * dt + 1_600_000_000.0

    sig = np.zeros(N)
    # Reversal 1: +150 → -80 km/s swing = 230 km/s  (should appear)
    sig[100:200] = 150.0
    sig[200:280] = -80.0
    # Reversal 2: -60 → +50 km/s swing = 110 km/s  (should appear)
    sig[500:560] = -60.0
    sig[560:620] = 50.0
    # Not a reversal: +40 → -40 km/s swing = 80 km/s (below 100 threshold)
    sig[900:930] = 40.0
    sig[930:960] = -40.0
    # Add a little noise
    rng = np.random.default_rng(0)
    sig += rng.normal(0, 1.0, N)

    evs = find_reversals(t_demo, sig, min_swing=100.0, min_phase_samples=5)
    print_reversals(evs)
    assert len(evs) == 2, f"Expected 2 reversals, got {len(evs)}"
    assert evs[0].direction == "pos_to_neg"
    assert evs[1].direction == "neg_to_pos"
    print("Single-channel self-test passed.")

    # --- coincident reversal test ---
    # sig2 mirrors sig but on a different scale (e.g. b_z in nT)
    # Reversal 1 coincides with sig's reversal 1 (offset by 10 samples = 45 s)
    # Reversal 2 is far from any sig reversal (should not appear)
    sig2 = np.zeros(N)
    sig2[110:210] = 30.0    # offset coincident with sig reversal 1
    sig2[210:290] = -15.0
    sig2[1500:1560] = -20.0  # no matching reversal in sig
    sig2[1560:1620] = 18.0
    sig2 += rng.normal(0, 0.2, N)

    pairs = find_coincident_reversals(
        t_demo, sig, sig2,
        min_swing1=100.0, min_swing2=20.0,
        coincidence_window=120.0,
        min_phase_samples=5,
    )
    print_coincident_reversals(pairs, label1="sig", label2="sig2")
    assert len(pairs) == 1, f"Expected 1 coincident event, got {len(pairs)}"
    assert pairs[0].n_pairs == 1
    print("Coincident self-test passed.")

    # --- merge test ---
    # Two sig3 reversals that both overlap with sig's first reversal window,
    # so find_coincident_reversals produces two coincident pairs whose time
    # spans overlap → they should be merged into one event with n_pairs=2.
    sig3 = np.zeros(N)
    sig3[90:150]  =  25.0   # reversal A: positive phase
    sig3[150:200] = -22.0   # reversal A: negative phase
    sig3[210:260] =  25.0   # reversal B: positive phase (gap ≥ 1 sample from A)
    sig3[260:310] = -22.0   # reversal B: negative phase
    sig3 += rng.normal(0, 0.2, N)
    pairs_m = find_coincident_reversals(
        t_demo, sig, sig3,
        min_swing1=100.0, min_swing2=20.0,
        coincidence_window=120.0,
        min_phase_samples=5,
    )
    print_coincident_reversals(pairs_m, label1="sig", label2="sig3")
    assert len(pairs_m) == 1, f"Expected 1 merged event, got {len(pairs_m)}"
    assert pairs_m[0].n_pairs == 2, f"Expected n_pairs=2, got {pairs_m[0].n_pairs}"
    print("Merge self-test passed.")
