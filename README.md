# sw_events

Find, combine and plot events in space-weather time series.

`sw_events` turns threshold crossings and sign reversals in time-series data
into lists of `(t_start, t_stop)` events, combines several lists with boolean
AND / NOT, and plots any time window with the events shaded. It was written
for MMS magnetotail current-sheet studies using
[mms_curvature](https://github.com/unh-mms-rogers/mms_curvature)
`Curvature_Runner` output. The event tools themselves work on any series
held in a pandas DataFrame, a CSV or an HDF5 table indexed by Unix seconds.

| Module | What it does |
|---|---|
| `sw_events.latch` | `find_latches`: a latch that arms when a value crosses a threshold (`above`, `below`, `between`, `outside`) and releases at a separate level (hysteresis), with minimum-duration and gap-merging filters |
| `sw_events.reversal` | `find_reversals`: zero crossings of a signed signal (e.g. v_perp_x) with a minimum peak-to-peak swing, recording the earliest crossing time `t_zero`; `find_coincident_reversals` for two channels |
| `sw_events.combine` | `combine_events`: AND of several event lists, with NOT, padding and minimum-duration options |
| `sw_events.runner` | `run_combine`, `LatchSpec`, `ReversalSpec`: build conditions on named columns of a file or DataFrame, exclude NaN data gaps, and combine them. Command line: `sw-combine` |
| `sw_events.plot` | `plot_interval`, `plot_each_event`: a 5-panel MMS figure (B, beta_i, kappa, n_i, v_perp) with events shaded; `plot_each_event(..., pdf=)` writes one page per event. Command line: `sw-plot` |

## Install

Editable install, so changes to the source take effect on the next import
(or `importlib.reload`):

```bash
pip install --user -e /home/buck/op_code/sw_events            # add [hdf] for .h5 input
```

On a system Python that is "externally managed" (PEP 668, e.g. Ubuntu 24.04),
pip refuses `--user` installs unless you add `--break-system-packages`, or
you install into a virtual environment instead.

Requirements: Python 3.9+, numpy, pandas, matplotlib. PyTables (`tables`)
is needed to read `Curvature_Runner_v8` `.h5` files.

## Quick start

```python
import pandas as pd
from sw_events import run_combine, LatchSpec, ReversalSpec, plot_interval, plot_each_event

df = pd.read_hdf('CurveGSM_2017-07-01--2017-08-01_v8.h5', 'curvature')

res = run_combine(
    df,
    reversals=[ReversalSpec('vx_rev', 'v_perp_x', min_swing=100.0)],
    latches=[LatchSpec('dense', 'n_i', 'above', 0.1),
             LatchSpec('beta', 'beta_i', 'above', 0.8)],
    latch_min_duration=10.0,
)

plot_interval(df, '2017-07-17', '2017-07-18', events=res.combined, out='day.pdf')
plot_each_event(df, res.combined, pad=60, pdf='all_events.pdf', progress=100)
```

`examples/synthetic_demo.py` runs the same steps on made-up data, with no
MMS files needed.

Command line:

```bash
sw-combine CurveGSM_2017-07-01--2017-08-01_v8.h5 \
    --reversal vx_rev=v_perp_x:min_swing=100 \
    --latch beta=beta_i:above:0.8 --latch "weakB=|B|:below:14" \
    --latch-min-duration 10 --out events.csv
sw-plot CurveGSM_2017-07-01--2017-08-01_v8.h5 --each --events events.csv --pdf events.pdf
```

Before the console scripts are installed, `python -m sw_events combine ...`
and `python -m sw_events plot ...` do the same.

## Behaviour worth knowing

- **NaN is missing data.** By default a NaN sample releases a latch, so latch
  events stop at the last valid sample before a gap (`latch_nan_policy='hold'`
  keeps the latch state through NaN instead). Separately, `run_combine` removes
  every stretch where any condition's column is NaN from the combined result.
- **Peaks ignore NaN** (`np.nanargmax`), so a reported `peak` is the most
  extreme valid value.
- **Reversal timing.** A `ReversalEvent` spans first-phase arm to
  second-phase release and also records `t_zero`, the earliest zero crossing
  (interpolated). By default a reversal is ANDed as its whole span;
  `ReversalSpec(..., anchor='zero')` (CLI `:anchor=zero`) instead keeps only
  combined events from the other conditions that contain a `t_zero`.
  `plot_interval` draws a dashed line at each `t_zero` it finds in the events
  (`mark_zero=False` turns that off).
- **Time** is Unix seconds (float64). ISO strings, datetimes and pandas
  timestamps are accepted wherever a time is given; naive times are UTC.

More detail: the module docstrings, `docs/workflow_mms_v8_example.md`
(a worked MMS example from data run to per-event figures) and
`docs/combine_design.md` (design notes for the combiner), and `examples/reversal_anatomy.py`,
which draws an annotated diagram of how `find_reversals` reads a signal
(`docs/reversal_anatomy.pdf`).

## Tests

```bash
cd /home/buck/op_code/sw_events && python3 -m pytest
```

## Status

Version 0.1.0: the modules moved from loose scripts into a package. Planned:

- general plotting for non-MMS data (the plot panels currently expect
  Curvature_Runner column names), for use with GPS injection data
- docstring cleanup (some examples still use local file paths)

## Attribution and license

Written by Anthony Rogers with the help of Claude, an AI assistant made by
Anthropic, working in Claude Code. `latch` and `reversal` were written in
earlier Claude Code sessions (model not recorded); `combine`, `runner`,
`plot`, the NaN handling in `latch` and the package layout (v0.1.0) were
written with Claude Opus 5.5 in November 2026. Each module's docstring has
its own attribution note. Design decisions were reviewed and approved by
the author.

Licensed under the Apache License, Version 2.0 (see `LICENSE`).
