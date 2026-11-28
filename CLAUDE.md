# sw_events — notes for Claude Code

Space-weather event tools: threshold latches, zero-crossing reversals,
boolean AND / NOT of event lists, and MMS event plots. See README.md for
the user-facing overview.

## Layout

- `src/sw_events/` — the package (src layout; installed editable with
  `pip install --user -e .`, which on this machine also needs
  `--break-system-packages` because the system Python is externally managed)
  - `latch.py` → `reversal.py` → `combine.py` → `runner.py` → `plot.py`
    (each imports only the ones before it; internal imports are relative)
  - `__init__.py` re-exports the public names; `__main__.py` gives
    `python -m sw_events {combine,plot}`
- `tests/` — pytest; `pyproject.toml` sets `pythonpath = ["src"]`, so the
  tests run without installing: `python3 -m pytest` (use `python3`; there is
  no `python` command on this machine)
- `docs/` — combine design notes, worked MMS workflow
- `examples/` — runnable scripts (synthetic demo needs no data)

## Conventions

- Time is Unix seconds, float64. Naive times are UTC.
- Event objects are namedtuples with `t_start` / `t_stop` (`LatchEvent`,
  `ReversalEvent`, `CoincidentReversalEvent`, `CombinedEvent`); plain
  `(start, stop)` tuples are accepted wherever events are.
- NaN means missing data: a NaN releases a latch by default
  (`latch_nan_policy='release'`; `find_latches` itself defaults to `'hold'`),
  `run_combine` NOTs out NaN gaps, and peaks use `np.nanargmax`.
- Reversals carry `t_zero` (earliest zero crossing). `ReversalSpec.anchor`
  is `'span'` (default: AND the [t_start, t_stop] interval) or `'zero'`
  (filter: keep combined events of the other conditions that contain a
  `t_zero`; implemented in `runner._keep_containing_zero`).
- Data input: a path (.csv or Curvature_Runner_v8 .h5, HDF key `curvature`)
  or a DataFrame with a Unix-second index, a `Time` column, or a
  DatetimeIndex.
- `plot.py` keeps matplotlib imports inside functions so that
  `import sw_events` does not import matplotlib.
- Study-specific selection criteria do NOT belong in this repo; they live
  in the separate study code. Keep examples' thresholds marked as
  placeholders.

## History

Moved on 2026-11-27 from loose modules in ~/op_code (mms_latch.py,
mms_reversal.py, mms_combine.py, combine_runner.py, mms_event_plot.py).
Those originals stay in ~/op_code unchanged until the user switches over.
