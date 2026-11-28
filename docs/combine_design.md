# sw_events.combine — Event-list AND combiner (plan)

Status: **approved and implemented 2026-11-12** as `mms_combine.py`, now
`src/sw_events/combine.py` (`sw_events.combine`); tests in `tests/test_combine.py`.
Drafted 2026-11-11. Command-line runner: `sw_events.runner` (`sw-combine`; tests in
`tests/test_runner.py`; its docstring has a worked example).

This is the design plan as approved, kept for the reasoning behind each decision.
Module names below are the current package names.

## Goal

Given several event lists produced by `sw_events.latch` and `sw_events.reversal`, return a new
event list of the times when **all** of the individual event types are True at once:
`A AND B AND C AND ...`.

## What the existing lists have in common

| Source | Event type | Fields used |
|---|---|---|
| `sw_events.latch.find_latches` | `LatchEvent` | `t_start`, `t_stop` (first / last sample inside the event) |
| `sw_events.reversal.find_reversals` | `ReversalEvent` | `t_start`, `t_stop` (start of first phase to end of second) |
| `sw_events.reversal.find_coincident_reversals` | `CoincidentReversalEvent` | `t_start`, `t_stop` |

All three use Unix seconds for `t_start` / `t_stop`, so the combiner can accept any of
them, or any object with those two fields, without conversion.

It does **not** use `i_start` / `i_stop`. Those index into whatever `t` array each list
came from, and lists built from different instrument cadences (4.5 s FPI vs. fast FGM)
have different `t` arrays.

## Algorithm

**Input:** an ordered dict `{label: event_list}`, e.g.
`{'high_curv': latch_evs, 'vx_rev': rev_evs, 'bz_low': latch_evs2}`.

### Step 1 — Normalize each list into clean intervals

1. Convert each event to a closed interval `[t_start - pad_before, t_stop + pad_after]`,
   remembering which source event it came from (its index in the original list).
   Pads default to 0 and may differ per label (see Decision 1).
2. Sort by start time.
3. Merge intervals that overlap *within the same list*, so each list becomes a set of
   non-overlapping "this condition is True" intervals. Most lists are already clean, but
   padding can make neighbours overlap. A merged interval keeps the indices of every
   event it absorbed.

### Step 2 — AND the lists two at a time (two-pointer sweep)

```
intersect(A, B):
    i = j = 0
    while i < len(A) and j < len(B):
        lo = max(A[i].start, B[j].start)
        hi = min(A[i].stop,  B[j].stop)
        if lo <= hi:                      # closed-interval overlap
            emit [lo, hi], sources = A[i].sources ∪ B[j].sources
        if A[i].stop < B[j].stop: i += 1  # advance whichever ends first
        elif B[j].stop < A[i].stop: j += 1
        else: i += 1; j += 1

result = intersect(intersect(intersect(L1, L2), L3), ...)
```

Each pass is linear, so the total cost is O(K × total events) for K lists — fast even on
multi-day lists. If any list is empty, the result is empty immediately.

### Step 3 — Filter and build output

- Apply `min_duration` to the intersected intervals, with an option to drop zero-length
  intervals where two lists only touch at a single instant.
- Return a list of `CombinedEvent(t_start, t_stop, duration, members)`. `members` maps
  each label to the original event(s) that made that interval True, so the curvature
  peak, reversal swing, etc. are available for every combined event. Because each list
  was normalized in Step 1, every output interval comes from exactly one normalized
  interval per list.
- Helpers in the existing style:
  - `print_combined()` — pretty-print table
  - `combined_to_dataframe()` — one row per event, unix + ISO times, per-label summary columns
  - `to_index_range(t_ref)` (optional) — map results back onto a chosen `t` array with `searchsorted`

### Where it lives

New module `sw_events.combine`, importing from `sw_events.latch`. Existing modules are left unchanged.

## Decisions

1. **Strict AND or AND within a tolerance?** — **DECIDED 2026-11-12**
   Optional padding, default 0 (strict AND), with asymmetric pads:
   - `pad_before` (seconds subtracted from `t_start`) and `pad_after` (seconds added
     to `t_stop`), both default `0.0`.
   - Each accepts either one float (applies to every list) or a dict
     `{label: float}` for per-list values; labels missing from the dict get 0.
   - Pads must be >= 0; a negative value raises `ValueError`.
   - `clip_to_unpadded=False`: when True, each output interval is clipped to the span
     of its member events' *un-padded* times (earliest member `t_start` to latest
     member `t_stop`), so padding helps events match but adds no time where no member
     event was actually True.

   ```python
   combined = combine_events(
       {'high_curv': latch_evs, 'vx_rev': rev_evs, 'bz_low': latch_evs2},
       pad_before={'vx_rev': 30.0},
       pad_after={'vx_rev': 10.0},
   )
   ```

2. **What span should a combined event report?** — **DECIDED**
   - (a) **Intersection** only — the time when all conditions are True (literal AND).
   - (b) **Union** of the contributing events — earliest member start to latest member
     stop, matching `find_coincident_reversals`.

   **DECIDED 2026-11-12:** (a) by default, (b) as `span='union'`. Overlapping union
   spans are merged. A union span can extend into a negated region.

3. **Do touching endpoints count?** — **DECIDED**
   E.g. list A ends at 12:00:00.000 and list B starts at that same instant. Closed
   intervals count this as a zero-length overlap.
   **DECIDED 2026-11-12:** kept by default; `min_duration > 0` removes them.

4. **AND only, or also NOT?** — **DECIDED**
   A per-list `NOT` is cheap: invert that list's intervals over the data time range, then
   intersect. This enables "high curvature AND reversal AND NOT data gap".
   **DECIDED 2026-11-12: implemented.** `negate={'gap'}` marks labels as NOT, and
   `domain=(t0, t1)` (or `domain=t_master`) is required, because "not in an event" is
   only defined over the data range. The complement is open at its boundaries, so an
   AND NOT result never includes the boundary instant of an excluded event and leaves
   no zero-length slivers. Pads on a negated list widen the excluded region. Negated
   labels have `()` as their members. When `domain` is given, all results are clipped
   to it.

5. **Should a reversal take part as an interval or as an instant?** — **DECIDED 2026-11-28**
   A reversal's [t_start, t_stop] runs from the first phase arming to the second
   phase releasing, so it can be much longer than the flow change itself, and the
   AND can then keep a latch overlap that misses the actual crossing.
   `find_reversals` now records `t_zero`, the **earliest** zero crossing: where the
   signal first reaches 0 after the first phase releases (either direction),
   linearly interpolated between the first phase's last finite sample and the
   release sample `i_zero`. Later wobbles back across zero are not recorded.

   In `run_combine`, `ReversalSpec(anchor=...)` chooses how a reversal is used:
   - `'span'` (default, unchanged): AND the reversal's [t_start, t_stop].
   - `'zero'`: combine the other conditions (and NOT gap) without the reversal,
     then keep a combined event only if its closed interval contains the `t_zero`
     of at least one reversal. The event's times come from the other conditions
     alone; the matching reversals are listed in `members[label]`, so the
     `<label>_n` / `<label>_swing` columns still work.

   This is done in `runner.py`, not in `combine_events`, because it is a filter
   on combined intervals rather than another interval list. Consequences:
   padding and `span='union'` do not apply to a zero-anchored reversal; a
   `t_zero` inside a NaN gap never matches (the gap is cut out first); and at
   least one other positive condition is required.
   On the command line: `--reversal vx_rev=v_perp_x:min_swing=100:anchor=zero`.
   `docs/reversal_anatomy.pdf` shows both anchors on one synthetic reversal.

## Caveat (input lists, not the combiner)

`find_latches` does not know about data gaps in `t`. If a signal stays latched across a
gap, that event spans the gap, and the AND passes it through unchanged.

## Tests (pytest) once approved

- empty list(s); single list
- events fully containing one another
- touching endpoints; zero-length (single-sample) events
- padding that fuses neighbouring events within a list
- mixed event types (`LatchEvent` + `ReversalEvent` + `CoincidentReversalEvent`)
