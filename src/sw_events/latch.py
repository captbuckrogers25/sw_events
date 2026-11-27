"""
sw_events.latch
===============
Latching trigger detector for MMS time-series data.

Compatible with the data conventions of:
    https://github.com/unh-mms-rogers/mms_curvature

In that project, time is returned as `t_master` — a 1-D numpy array of
Unix timestamps (float64, seconds since 1970-01-01 UTC).  Physical
quantities are returned as numpy arrays whose first axis aligns with
`t_master`.  This module operates on exactly those structures.

Core concept — "latching":
    A latch OPENS  (event starts) when the signal crosses the trigger
    threshold in the armed direction.
    A latch CLOSES (event ends)   when the signal crosses back through
    the release threshold.

    By default the release threshold equals the trigger threshold
    (simple threshold crossing).  Setting them to different values
    creates hysteresis, which suppresses noise-induced chatter near
    the boundary.

Trigger modes
-------------
'above'   latch when value >  threshold, release when value <= release
'below'   latch when value <  threshold, release when value >= release
'between' latch when lower < value < upper, release outside that band
'outside' latch when value < lower OR value > upper, release inside

For vector quantities (e.g. curvature k-vectors with shape [N, 3]) a
scalar *reducer* function is applied first to collapse each sample to a
single number before the threshold comparison.  Built-in reducers are
'magnitude', 'x', 'y', 'z', and any callable that maps (array[N,M]) →
array[N].

Output
------
find_latches() returns a list of LatchEvent named-tuples, each with:
    .t_start   – Unix timestamp of the first sample inside the event
    .t_stop    – Unix timestamp of the last  sample inside the event
    .duration  – t_stop - t_start, in seconds
    .i_start   – integer index into t_master / data arrays
    .i_stop    – integer index into t_master / data arrays
    .peak      – the most extreme scalar value observed during the event
    .t_peak    – Unix timestamp of that peak sample

Utility helpers
---------------
unix_to_iso(t)           converts a unix timestamp to an ISO-8601 string
events_to_dataframe(evs) converts the event list to a pandas DataFrame
                         (optional; requires pandas)

Example — curvature magnitude spikes
--------------------------------------
    import numpy as np
    from sw_events.latch import find_latches, unix_to_iso

    # t_master and curve_Harvey come directly from mms_curvature
    events = find_latches(
        t       = t_master,
        data    = curve_Harvey,          # shape (N, 3)
        threshold = 0.01,                # 1/km
        mode    = 'above',
        reducer = 'magnitude',
        release_threshold = 0.008,       # hysteresis
        min_duration = 10.0,             # seconds; ignore blips < 10 s
    )

    for ev in events:
        print(f"Event: {unix_to_iso(ev.t_start)}  →  {unix_to_iso(ev.t_stop)}"
              f"  ({ev.duration:.1f} s)  peak={ev.peak:.4f} 1/km")

Attribution: written with the help of Claude, an AI assistant made by
Anthropic, working in Claude Code (the model used for the original version
was not recorded).  The NaN handling (nan_policy, NaN-ignoring peaks) was
added in November 2026 with Claude Opus 5.5 (model ID: claude-opus-5-5).
Design decisions were reviewed and approved by the user.
"""

from __future__ import annotations

import datetime
from collections import namedtuple
from typing import Callable, List, Optional, Union

import numpy as np

# ---------------------------------------------------------------------------
# Public named-tuple for a detected event
# ---------------------------------------------------------------------------

LatchEvent = namedtuple(
    "LatchEvent",
    ["t_start", "t_stop", "duration", "i_start", "i_stop", "peak", "t_peak"],
)


# ---------------------------------------------------------------------------
# Built-in scalar reducers for vector data
# ---------------------------------------------------------------------------

def _magnitude(arr: np.ndarray) -> np.ndarray:
    """Row-wise L2 norm — works for any shape (N, M)."""
    return np.linalg.norm(arr, axis=-1)


_REDUCERS: dict[str, Callable] = {
    "magnitude": _magnitude,
    "x":         lambda a: a[:, 0],
    "y":         lambda a: a[:, 1],
    "z":         lambda a: a[:, 2],
    "norm":      _magnitude,   # alias
}


def _get_reducer(reducer) -> Optional[Callable]:
    if reducer is None:
        return None
    if callable(reducer):
        return reducer
    if isinstance(reducer, str):
        key = reducer.lower()
        if key not in _REDUCERS:
            raise ValueError(
                f"Unknown reducer '{reducer}'. "
                f"Choose from {list(_REDUCERS)} or pass a callable."
            )
        return _REDUCERS[key]
    raise TypeError(f"reducer must be a string or callable, got {type(reducer)}")


# ---------------------------------------------------------------------------
# Core latching function
# ---------------------------------------------------------------------------

def find_latches(
    t: np.ndarray,
    data: np.ndarray,
    threshold: float,
    mode: str = "above",
    *,
    release_threshold: Optional[float] = None,
    upper_threshold: Optional[float] = None,
    reducer: Union[str, Callable, None] = None,
    min_duration: float = 0.0,
    max_gap: float = 0.0,
    min_samples: int = 1,
    nan_policy: str = "hold",
) -> List[LatchEvent]:
    """
    Scan a time-series for latching events defined by threshold crossings.

    Parameters
    ----------
    t : ndarray, shape (N,)
        Unix timestamps in seconds (as returned by mms_curvature as
        `t_master`).
    data : ndarray, shape (N,) or (N, M)
        The physical quantity to test.  If 2-D a `reducer` must be given
        (or defaults to 'magnitude' for mode 'above'/'below').
    threshold : float
        Primary trigger level.
        • 'above' / 'below' : the arm threshold.
        • 'between' / 'outside' : the *lower* bound of the band.
    mode : str
        One of 'above', 'below', 'between', 'outside'.
    release_threshold : float, optional
        The level at which the latch releases.  Defaults to `threshold`.
        Useful for adding hysteresis:
            mode='above' : set release_threshold < threshold
            mode='below' : set release_threshold > threshold
    upper_threshold : float, optional
        Required (and only used) for modes 'between' and 'outside'; the
        upper bound of the band.
    reducer : str or callable, optional
        How to collapse vector data to a scalar per sample.
        Built-ins: 'magnitude' (default for vector input), 'x', 'y', 'z'.
        Pass any callable f(arr_NxM) → arr_N for custom behaviour.
    min_duration : float
        Minimum event duration in seconds.  Shorter events are discarded.
    max_gap : float
        If two consecutive events are separated by less than this many
        seconds, merge them into one.  Useful when brief dropouts split a
        single physical interval.
    min_samples : int
        Minimum number of samples inside an event (applied before merging).
    nan_policy : {'hold', 'release'}
        What a NaN sample does to the latch.  NaN never arms the latch.
        'hold' (default here): the latch keeps its previous state through
        NaN samples, so an event can run across a data gap.
        'release': a NaN sample releases the latch, so events end at the
        last valid sample before a gap and the gap is never inside an
        event.  (sw_events.runner.run_combine defaults to 'release'.)

    Returns
    -------
    list of LatchEvent
    """
    t = np.asarray(t, dtype=float)
    data = np.asarray(data, dtype=float)

    if t.ndim != 1:
        raise ValueError("t must be a 1-D array of timestamps.")
    if data.shape[0] != t.shape[0]:
        raise ValueError(
            f"t length {t.shape[0]} does not match data first dimension "
            f"{data.shape[0]}."
        )

    # --- reduce vectors to scalars -----------------------------------------
    if data.ndim > 1:
        if reducer is None:
            # sensible default for vector data
            if mode in ("above", "below"):
                reducer = "magnitude"
            else:
                raise ValueError(
                    "data is multi-dimensional; please specify a reducer "
                    "(e.g. reducer='magnitude')."
                )
        fn = _get_reducer(reducer)
        scalar = fn(data)
    else:
        if reducer is not None:
            fn = _get_reducer(reducer)
            scalar = fn(data.reshape(-1, 1))
        else:
            scalar = data

    # --- build Boolean 'inside event' mask ----------------------------------
    if nan_policy not in ("hold", "release"):
        raise ValueError(
            f"nan_policy must be 'hold' or 'release'; got {nan_policy!r}."
        )
    nan_release = nan_policy == "release"
    lo = threshold
    rt = release_threshold  # may be None → handled per-mode

    mode = mode.lower()

    if mode == "above":
        if rt is None:
            rt = lo
        # armed: scalar > lo; released: scalar <= rt
        mask = _hysteresis_mask(scalar, arm_cond=scalar > lo,
                                release_cond=scalar <= rt,
                                nan_release=nan_release)

    elif mode == "below":
        if rt is None:
            rt = lo
        mask = _hysteresis_mask(scalar, arm_cond=scalar < lo,
                                release_cond=scalar >= rt,
                                nan_release=nan_release)

    elif mode == "between":
        if upper_threshold is None:
            raise ValueError("mode='between' requires upper_threshold.")
        hi = upper_threshold
        if rt is None:
            rt_lo, rt_hi = lo, hi
        else:
            # release_threshold used as a symmetric margin
            rt_lo = lo + rt
            rt_hi = hi - rt
        mask = _hysteresis_mask(
            scalar,
            arm_cond=(scalar > lo) & (scalar < hi),
            release_cond=(scalar <= rt_lo) | (scalar >= rt_hi),
            nan_release=nan_release,
        )

    elif mode == "outside":
        if upper_threshold is None:
            raise ValueError("mode='outside' requires upper_threshold.")
        hi = upper_threshold
        if rt is None:
            rt_lo, rt_hi = lo, hi
        else:
            rt_lo = lo - rt
            rt_hi = hi + rt
        mask = _hysteresis_mask(
            scalar,
            arm_cond=(scalar < lo) | (scalar > hi),
            release_cond=(scalar >= rt_lo) & (scalar <= rt_hi),
            nan_release=nan_release,
        )

    else:
        raise ValueError(
            f"Unknown mode '{mode}'. Choose from 'above', 'below', "
            "'between', 'outside'."
        )

    # --- extract contiguous True runs as events -----------------------------
    events = _mask_to_events(t, scalar, mask)

    # --- apply per-event filters -------------------------------------------
    events = [e for e in events if len(range(e.i_start, e.i_stop + 1)) >= min_samples]

    # --- merge close events ------------------------------------------------
    if max_gap > 0.0:
        events = _merge_events(events, t, scalar, max_gap)

    # --- apply minimum duration filter -------------------------------------
    if min_duration > 0.0:
        events = [e for e in events if e.duration >= min_duration]

    return events


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _hysteresis_mask(
    scalar: np.ndarray,
    arm_cond: np.ndarray,
    release_cond: np.ndarray,
    nan_release: bool = False,
) -> np.ndarray:
    """
    Build a Boolean mask implementing hysteretic state machine logic.

    The latch starts OPEN (False).
    It CLOSES (True)  when arm_cond is True while OPEN.
    It OPENS  (False) when release_cond is True while CLOSED.
    NaN compares False, so a NaN sample never arms the latch; with
    nan_release=True it also releases it (otherwise the state is held).
    """
    if nan_release:
        release_cond = release_cond | np.isnan(scalar)
    N = len(scalar)
    mask = np.zeros(N, dtype=bool)
    latched = False
    for i in range(N):
        if not latched:
            if arm_cond[i]:
                latched = True
        else:
            if release_cond[i]:
                latched = False
        mask[i] = latched
    return mask


def _peak_offset(seg: np.ndarray) -> int:
    """
    Offset of the largest |value| in seg, ignoring NaN (np.nanargmax).

    A held latch, or one merged across a gap with max_gap, can contain NaN
    samples; plain argmax would pick the first NaN and report peak=NaN.
    An all-NaN segment (not reachable from find_latches, since NaN never
    arms a latch) returns 0, i.e. a NaN peak at the event start.
    """
    a = np.abs(seg)
    if np.isnan(a).all():
        return 0
    return int(np.nanargmax(a))


def _mask_to_events(
    t: np.ndarray,
    scalar: np.ndarray,
    mask: np.ndarray,
) -> List[LatchEvent]:
    """Convert a Boolean mask to a list of LatchEvent objects."""
    events = []
    N = len(mask)
    i = 0
    while i < N:
        if mask[i]:
            i_start = i
            while i < N and mask[i]:
                i += 1
            i_stop = i - 1
            seg = scalar[i_start:i_stop + 1]
            # 'peak' is the value with greatest absolute deviation from 0
            peak_i = i_start + _peak_offset(seg)
            events.append(LatchEvent(
                t_start=float(t[i_start]),
                t_stop=float(t[i_stop]),
                duration=float(t[i_stop] - t[i_start]),
                i_start=i_start,
                i_stop=i_stop,
                peak=float(scalar[peak_i]),
                t_peak=float(t[peak_i]),
            ))
        else:
            i += 1
    return events


def _merge_events(
    events: List[LatchEvent],
    t: np.ndarray,
    scalar: np.ndarray,
    max_gap: float,
) -> List[LatchEvent]:
    """Merge consecutive events separated by less than max_gap seconds."""
    if len(events) < 2:
        return events
    merged = [events[0]]
    for ev in events[1:]:
        prev = merged[-1]
        gap = ev.t_start - prev.t_stop
        if gap <= max_gap:
            # merge: extend prev to cover ev
            i_start = prev.i_start
            i_stop = ev.i_stop
            seg = scalar[i_start:i_stop + 1]
            peak_i = i_start + _peak_offset(seg)
            merged[-1] = LatchEvent(
                t_start=prev.t_start,
                t_stop=ev.t_stop,
                duration=float(t[i_stop] - t[i_start]),
                i_start=i_start,
                i_stop=i_stop,
                peak=float(scalar[peak_i]),
                t_peak=float(t[peak_i]),
            )
        else:
            merged.append(ev)
    return merged


# ---------------------------------------------------------------------------
# Utility: timestamp formatting
# ---------------------------------------------------------------------------

def unix_to_iso(unix_time: float, tz: datetime.timezone = datetime.timezone.utc) -> str:
    """Convert a Unix timestamp (seconds) to an ISO-8601 string (UTC by default)."""
    return datetime.datetime.fromtimestamp(unix_time, tz=tz).strftime(
        "%Y-%m-%dT%H:%M:%S.%f"
    )


def iso_to_unix(iso_str: str) -> float:
    """Parse an ISO-8601 string (with or without timezone) to Unix seconds."""
    iso_str = iso_str.strip()
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            dt = datetime.datetime.strptime(iso_str, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    raise ValueError(f"Cannot parse timestamp string: '{iso_str}'")


# ---------------------------------------------------------------------------
# Utility: export to pandas DataFrame (optional dependency)
# ---------------------------------------------------------------------------

def events_to_dataframe(events: List[LatchEvent]):
    """
    Convert a list of LatchEvent objects to a pandas DataFrame.

    Adds human-readable ISO columns alongside the Unix timestamps.
    Requires pandas.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for events_to_dataframe().")

    rows = []
    for ev in events:
        rows.append({
            "t_start_unix":  ev.t_start,
            "t_stop_unix":   ev.t_stop,
            "t_peak_unix":   ev.t_peak,
            "t_start_iso":   unix_to_iso(ev.t_start),
            "t_stop_iso":    unix_to_iso(ev.t_stop),
            "t_peak_iso":    unix_to_iso(ev.t_peak),
            "duration_s":    ev.duration,
            "i_start":       ev.i_start,
            "i_stop":        ev.i_stop,
            "peak_value":    ev.peak,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Utility: summarise to stdout
# ---------------------------------------------------------------------------

def print_events(events: List[LatchEvent], label: str = "Latch Events") -> None:
    """Pretty-print a summary table of detected events."""
    n = len(events)
    print(f"\n{'='*70}")
    print(f"  {label}  —  {n} event(s) detected")
    print(f"{'='*70}")
    if n == 0:
        print("  (none)")
    else:
        header = (
            f"  {'#':>4}  {'Start (UTC)':26}  {'Stop (UTC)':26}  "
            f"{'Dur (s)':>10}  {'Peak':>12}"
        )
        print(header)
        print(f"  {'-'*4}  {'-'*26}  {'-'*26}  {'-'*10}  {'-'*12}")
        for k, ev in enumerate(events, 1):
            print(
                f"  {k:>4}  {unix_to_iso(ev.t_start):26}  "
                f"{unix_to_iso(ev.t_stop):26}  "
                f"{ev.duration:>10.2f}  {ev.peak:>12.6g}"
            )
    print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# Convenience wrapper: multi-channel latching
# ---------------------------------------------------------------------------

def find_latches_multi(
    t: np.ndarray,
    data_dict: dict,
    threshold: float,
    mode: str = "above",
    **kwargs,
) -> dict:
    """
    Apply find_latches independently to each channel in data_dict.

    Parameters
    ----------
    t : ndarray
        Shared time axis (Unix seconds).
    data_dict : dict
        Mapping of {label: array} where each array is shape (N,) or (N,M).
    threshold, mode, **kwargs
        Passed unchanged to find_latches for every channel.

    Returns
    -------
    dict mapping each label to its list of LatchEvent objects.
    """
    return {
        label: find_latches(t, arr, threshold, mode, **kwargs)
        for label, arr in data_dict.items()
    }


# ---------------------------------------------------------------------------
# Self-test / demo (run as a script)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import textwrap

    print(textwrap.dedent("""
    ┌──────────────────────────────────────────────────────────┐
    │  sw_events/latch.py  —  self-test demo                         │
    └──────────────────────────────────────────────────────────┘
    """))

    rng = np.random.default_rng(42)

    # Simulate ~1 hour of 4-Hz MMS-like data
    dt = 0.25  # seconds
    N = 14400  # 1 hour
    t_demo = np.arange(N, dtype=float) * dt + 1_600_000_000.0  # Unix epoch

    # Scalar signal: mostly noise, a few injected spikes
    signal = rng.normal(0.002, 0.001, N)
    # Inject three 'events'
    for centre, width, amp in [(3600, 60, 0.015), (5400, 30, 0.02), (9000, 120, 0.012)]:
        i0 = int(centre / dt)
        iw = int(width / dt)
        signal[i0:i0 + iw] += amp

    # --- Test 1: scalar above threshold ---
    print("Test 1 — scalar data, mode='above', threshold=0.008")
    evs1 = find_latches(t_demo, signal, threshold=0.008, mode="above",
                        release_threshold=0.006, min_duration=5.0)
    print_events(evs1, "Scalar Above-Threshold Events")

    # --- Test 2: vector magnitude above threshold ---
    print("Test 2 — 3-D vector data (like curve_Harvey), reducer='magnitude'")
    vec = rng.normal(0, 0.001, (N, 3))
    for centre, width, amp in [(3600, 60, 0.015), (5400, 30, 0.02), (9000, 120, 0.012)]:
        i0 = int(centre / dt)
        iw = int(width / dt)
        vec[i0:i0 + iw, :] += amp / np.sqrt(3)

    evs2 = find_latches(t_demo, vec, threshold=0.008, mode="above",
                        reducer="magnitude", min_duration=5.0)
    print_events(evs2, "Vector |k| Above-Threshold Events")

    # --- Test 3: DataFrame export ---
    try:
        df = events_to_dataframe(evs1)
        print("DataFrame export (first event):")
        print(df.iloc[:1].to_string(index=False))
        print()
    except ImportError:
        print("(pandas not installed — skipping DataFrame test)\n")

    print("Self-test complete.")
