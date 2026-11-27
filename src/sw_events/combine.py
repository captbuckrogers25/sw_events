"""
sw_events.combine
=================
Boolean AND (with optional NOT) of several event lists.

Takes event lists produced by ``sw_events.latch.find_latches``,
``sw_events.reversal.find_reversals`` and ``sw_events.reversal.find_coincident_reversals``
(or any objects with ``t_start`` / ``t_stop`` attributes in Unix seconds, or
plain ``(t_start, t_stop)`` tuples) and returns the time intervals during
which ALL of the conditions are True at once:

    A AND B AND C AND NOT D ...

Design plan: docs/combine_design.md
Command-line / batch runner for Curvature_Runner CSVs: sw_events.runner (sw-combine)

Attribution: written in November 2026 with the help of Claude, an AI
assistant made by Anthropic, using the model Claude Opus 5.5 (model ID:
claude-opus-5-5), working in Claude Code.  Design decisions were reviewed
and approved by the user.

Example
-------
    from sw_events.latch import find_latches
    from sw_events.reversal import find_reversals
    from sw_events.combine import combine_events, print_combined, combined_to_dataframe

    combined = combine_events(
        {
            'high_curv': find_latches(t, curve_Harvey, 0.01, 'above'),
            'vx_rev':    find_reversals(t, v_perp_x, min_swing=100.0),
            'gap':       [(t_gap0, t_gap1)],        # plain tuples work too
        },
        negate={'gap'},                 # ... AND NOT gap
        domain=t,                       # time range NOT is taken over
        pad_before={'vx_rev': 30.0},    # seconds; asymmetric, per label
        pad_after={'vx_rev': 10.0},
        min_duration=5.0,
    )
    print_combined(combined)

Interval conventions
--------------------
Event intervals are closed: [t_start, t_stop].  The complement of a closed
interval is open at that boundary, so an AND NOT result never includes the
boundary instant of an excluded event.  Zero-length overlaps (two lists
touching at a single instant) are kept unless ``min_duration > 0``.
"""

from __future__ import annotations

from collections import namedtuple
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .latch import unix_to_iso

# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------

CombinedEvent = namedtuple(
    "CombinedEvent",
    [
        "t_start",   # Unix seconds
        "t_stop",    # Unix seconds
        "duration",  # t_stop - t_start, seconds
        "members",   # dict {label: tuple of source events}; () for negated labels
    ],
)

# ---------------------------------------------------------------------------
# Internal interval type
# ---------------------------------------------------------------------------
# start/stop are floats; lo_open/hi_open mark an open boundary (only produced
# by complementing a list).  ``src`` is a dict {label: tuple(source events)}.

_Iv = namedtuple("_Iv", ["start", "stop", "lo_open", "hi_open", "src"])

PadSpec = Union[float, Mapping[str, float]]


def _event_times(ev) -> Tuple[float, float]:
    """Return (t_start, t_stop) from an event object or a 2-tuple."""
    if hasattr(ev, "t_start") and hasattr(ev, "t_stop"):
        a, b = ev.t_start, ev.t_stop
    else:
        try:
            a, b = ev
        except (TypeError, ValueError):
            raise TypeError(
                "Each event must have t_start/t_stop attributes or be a "
                f"(t_start, t_stop) pair; got {ev!r}."
            )
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError(f"Event times must be finite; got ({a}, {b}).")
    if b < a:
        raise ValueError(f"Event has t_stop < t_start: ({a}, {b}).")
    return a, b


def _pad_for(spec: PadSpec, label: str, name: str) -> float:
    if isinstance(spec, Mapping):
        val = float(spec.get(label, 0.0))
    else:
        val = float(spec)
    if not np.isfinite(val) or val < 0:
        raise ValueError(f"{name} must be a finite value >= 0; got {val} for '{label}'.")
    return val


def _resolve_domain(domain) -> Optional[Tuple[float, float]]:
    if domain is None:
        return None
    arr = np.asarray(domain, dtype=float)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError("domain must be a (t0, t1) pair or a 1-D time array.")
    if arr.size == 2:
        d0, d1 = float(arr[0]), float(arr[1])
    else:
        d0, d1 = float(np.nanmin(arr)), float(np.nanmax(arr))
    if d1 < d0:
        raise ValueError(f"domain end {d1} is before start {d0}.")
    return d0, d1


# ---------------------------------------------------------------------------
# Step 1: normalize
# ---------------------------------------------------------------------------

def _normalize(label: str, events: Sequence, pad_before: float, pad_after: float) -> List[_Iv]:
    """Pad, sort and self-merge one event list into disjoint closed intervals."""
    raw = []
    for ev in events:
        a, b = _event_times(ev)
        raw.append((a - pad_before, b + pad_after, ev))
    raw.sort(key=lambda r: (r[0], r[1]))

    out: List[_Iv] = []
    for a, b, ev in raw:
        if out and a <= out[-1].stop:            # closed intervals: touching merges
            prev = out[-1]
            out[-1] = _Iv(prev.start, max(prev.stop, b), False, False,
                          {label: prev.src[label] + (ev,)})
        else:
            out.append(_Iv(a, b, False, False, {label: (ev,)}))
    return out


def _complement(label: str, ivs: List[_Iv], d0: float, d1: float) -> List[_Iv]:
    """Complement of disjoint closed intervals within the closed domain [d0, d1]."""
    out: List[_Iv] = []
    cur, cur_open = d0, False
    for iv in ivs:
        if iv.stop < d0:
            continue
        if iv.start > d1:
            break
        if iv.start > cur:
            out.append(_Iv(cur, iv.start, cur_open, True, {label: ()}))
        cur, cur_open = iv.stop, True
    if cur < d1 or (cur == d1 and not cur_open):
        out.append(_Iv(cur, d1, cur_open, False, {label: ()}))
    return out


# ---------------------------------------------------------------------------
# Step 2: pairwise intersection
# ---------------------------------------------------------------------------

def _intersect(A: List[_Iv], B: List[_Iv]) -> List[_Iv]:
    out: List[_Iv] = []
    i = j = 0
    while i < len(A) and j < len(B):
        a, b = A[i], B[j]

        if a.start > b.start:
            lo, lo_open = a.start, a.lo_open
        elif b.start > a.start:
            lo, lo_open = b.start, b.lo_open
        else:
            lo, lo_open = a.start, a.lo_open or b.lo_open

        if a.stop < b.stop:
            hi, hi_open = a.stop, a.hi_open
        elif b.stop < a.stop:
            hi, hi_open = b.stop, b.hi_open
        else:
            hi, hi_open = a.stop, a.hi_open or b.hi_open

        if lo < hi or (lo == hi and not lo_open and not hi_open):
            src = dict(a.src)
            src.update(b.src)
            out.append(_Iv(lo, hi, lo_open, hi_open, src))

        if a.stop < b.stop:
            i += 1
        elif b.stop < a.stop:
            j += 1
        else:
            i += 1
            j += 1
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def combine_events(
    event_lists: Mapping[str, Sequence],
    *,
    negate: Iterable[str] = (),
    domain=None,
    pad_before: PadSpec = 0.0,
    pad_after: PadSpec = 0.0,
    clip_to_unpadded: bool = False,
    span: str = "intersection",
    min_duration: float = 0.0,
) -> List[CombinedEvent]:
    """
    Return the intervals where every event list is True (and every negated
    list is False).

    Parameters
    ----------
    event_lists : dict {label: list of events}
        Events may be LatchEvent, ReversalEvent, CoincidentReversalEvent, any
        object with ``t_start``/``t_stop`` (Unix seconds), or (t0, t1) tuples.
        Order is preserved in the output ``members`` dict.
    negate : iterable of str
        Labels whose condition is inverted (AND NOT).  Requires ``domain``.
    domain : (t0, t1) or 1-D time array, optional
        Time range of the data.  Required when ``negate`` is used, since
        "not in an event" is only defined within the data range.  When given,
        all results are clipped to it.  Passing ``t_master`` uses its min/max.
    pad_before, pad_after : float or dict {label: float}
        Seconds subtracted from each event's t_start / added to its t_stop
        before combining.  A float applies to every list; a dict sets values
        per label (missing labels get 0).  Must be >= 0.  Default 0 (strict).
        For negated lists the padding widens the excluded region.
    clip_to_unpadded : bool
        When True, each result is clipped to the un-padded span of its member
        events (earliest member t_start to latest member t_stop), so padding
        helps events match but adds no time where no member was True.
    span : 'intersection' | 'union'
        'intersection' (default) reports only the time when all conditions
        hold.  'union' reports the full un-padded span of the contributing
        (non-negated) events, merging results whose spans overlap.  Note that
        a union span can extend into a negated region.
    min_duration : float
        Drop results shorter than this many seconds.  The default 0 keeps
        zero-length results (lists touching at a single instant).

    Returns
    -------
    list of CombinedEvent, sorted by t_start.
    """
    if not event_lists:
        raise ValueError("event_lists is empty; pass at least one list.")
    labels = list(event_lists)
    negate = set(negate)
    unknown = negate - set(labels)
    if unknown:
        raise ValueError(f"negate names unknown label(s): {sorted(unknown)}")
    span = span.lower()
    if span not in ("intersection", "union"):
        raise ValueError("span must be 'intersection' or 'union'.")
    dom = _resolve_domain(domain)
    if negate and dom is None:
        raise ValueError("negate requires domain=(t0, t1) or domain=t_master.")

    # Step 1: normalize every list (complementing negated ones)
    lists: List[List[_Iv]] = []
    for label in labels:
        ivs = _normalize(
            label, event_lists[label],
            _pad_for(pad_before, label, "pad_before"),
            _pad_for(pad_after, label, "pad_after"),
        )
        if label in negate:
            ivs = _complement(label, ivs, *dom)
        lists.append(ivs)

    if dom is not None:
        lists.append([_Iv(dom[0], dom[1], False, False, {})])

    # Step 2: AND them together, shortest list first (intersection is
    # commutative, and an empty list short-circuits immediately).
    lists.sort(key=len)
    result = lists[0]
    for other in lists[1:]:
        if not result:
            break
        result = _intersect(result, other)

    # Step 3: span / clip / filter
    positive = [lb for lb in labels if lb not in negate]
    events: List[CombinedEvent] = []
    for iv in result:
        members = {lb: iv.src.get(lb, ()) for lb in labels}
        lo, hi = iv.start, iv.stop
        member_times = [_event_times(ev) for lb in positive for ev in members[lb]]
        if member_times:
            m0 = min(a for a, _ in member_times)
            m1 = max(b for _, b in member_times)
            if span == "union":
                lo, hi = m0, m1
                if dom is not None:
                    lo, hi = max(lo, dom[0]), min(hi, dom[1])
            elif clip_to_unpadded:
                lo, hi = max(lo, m0), min(hi, m1)
                if hi < lo:
                    continue
        events.append(CombinedEvent(lo, hi, hi - lo, members))

    if span == "union":
        events = _merge_union(events, labels)

    if min_duration > 0.0:
        events = [e for e in events if e.duration >= min_duration]
    return events


def _merge_union(events: List[CombinedEvent], labels: List[str]) -> List[CombinedEvent]:
    """Merge union-span results whose spans overlap or touch."""
    events = sorted(events, key=lambda e: e.t_start)
    merged: List[CombinedEvent] = []
    for ev in events:
        if merged and ev.t_start <= merged[-1].t_stop:
            prev = merged[-1]
            members = {}
            for lb in labels:
                seen = list(prev.members[lb])
                ids = {id(x) for x in seen}
                seen += [x for x in ev.members[lb] if id(x) not in ids]
                members[lb] = tuple(seen)
            hi = max(prev.t_stop, ev.t_stop)
            merged[-1] = CombinedEvent(prev.t_start, hi, hi - prev.t_start, members)
        else:
            merged.append(ev)
    return merged


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def to_index_range(event, t_ref: np.ndarray) -> Optional[Tuple[int, int]]:
    """
    Map an event's [t_start, t_stop] onto indices of ``t_ref`` (sorted Unix
    seconds).  Returns (i_start, i_stop) of the samples inside the interval,
    or None if no sample of ``t_ref`` falls inside it.
    """
    t_ref = np.asarray(t_ref, dtype=float)
    i0 = int(np.searchsorted(t_ref, event.t_start, side="left"))
    i1 = int(np.searchsorted(t_ref, event.t_stop, side="right")) - 1
    return (i0, i1) if i1 >= i0 else None


def _label_summary(events: Tuple) -> Dict[str, float]:
    """Most extreme peak and largest swing among a label's member events."""
    out = {}
    peaks = [ev.peak for ev in events if hasattr(ev, "peak")]
    finite = [p for p in peaks if not np.isnan(p)]
    if finite:
        out["peak"] = max(finite, key=abs)     # NaN-ignoring, like np.nanmax
    elif peaks:
        out["peak"] = float("nan")
    swings = []
    for ev in events:
        if hasattr(ev, "swing"):
            swings.append(ev.swing)
        elif hasattr(ev, "reversal_1"):
            swings.append(max(ev.reversal_1.swing, ev.reversal_2.swing))
    if swings:
        out["swing"] = (float(np.nanmax(swings))
                        if not np.isnan(swings).all() else float("nan"))
    return out


def combined_to_dataframe(events: List[CombinedEvent]):
    """
    Convert CombinedEvents to a pandas DataFrame: one row per event with Unix
    and ISO times, plus per-label columns ``<label>_n`` (member count) and,
    where the member events carry them, ``<label>_peak`` / ``<label>_swing``.
    Requires pandas.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for combined_to_dataframe().")

    rows = []
    for ev in events:
        row = {
            "t_start_unix": ev.t_start,
            "t_stop_unix":  ev.t_stop,
            "t_start_iso":  unix_to_iso(ev.t_start),
            "t_stop_iso":   unix_to_iso(ev.t_stop),
            "duration_s":   ev.duration,
        }
        for lb, mem in ev.members.items():
            row[f"{lb}_n"] = len(mem)
            for key, val in _label_summary(mem).items():
                row[f"{lb}_{key}"] = val
        rows.append(row)
    return pd.DataFrame(rows)


def print_combined(events: List[CombinedEvent], label: str = "Combined Events") -> None:
    """Pretty-print a summary table of combined events."""
    n = len(events)
    labels = list(events[0].members) if events else []
    width = 76
    print(f"\n{'='*width}")
    print(f"  {label}  —  {n} event(s)")
    if labels:
        # negated labels never carry member events
        terms = [lb if events[0].members[lb] else f"NOT {lb}" for lb in labels]
        print(f"  conditions: {' AND '.join(terms)}")
    print(f"{'='*width}")
    if n == 0:
        print("  (none)")
    else:
        print(f"  {'#':>4}  {'Start (UTC)':26}  {'Stop (UTC)':26}  {'Dur (s)':>10}")
        print(f"  {'-'*4}  {'-'*26}  {'-'*26}  {'-'*10}")
        for k, ev in enumerate(events, 1):
            print(
                f"  {k:>4}  {unix_to_iso(ev.t_start):26}  "
                f"{unix_to_iso(ev.t_stop):26}  {ev.duration:>10.2f}"
            )
    print(f"{'='*width}\n")


# ---------------------------------------------------------------------------
# Self-test / demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    T0 = 1_600_000_000.0
    A = [(T0 + 10, T0 + 45), (T0 + 60, T0 + 90)]
    B = [(T0 + 20, T0 + 70)]
    C = [(T0 + 30, T0 + 40), (T0 + 55, T0 + 80)]
    res = combine_events({"A": A, "B": B, "C": C})
    print_combined(res, "A AND B AND C (expect 30–40 s, 60–70 s)")
    assert [(e.t_start - T0, e.t_stop - T0) for e in res] == [(30, 40), (60, 70)]

    res = combine_events({"A": A, "gap": [(T0 + 65, T0 + 75)]},
                         negate={"gap"}, domain=(T0, T0 + 100))
    print_combined(res, "A AND NOT gap (expect 10–45, 60–65, 75–90 s)")
    assert [(e.t_start - T0, e.t_stop - T0) for e in res] == [(10, 45), (60, 65), (75, 90)]
    print("Self-test passed.")
