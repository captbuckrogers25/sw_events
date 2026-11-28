# Workflow example: Curvature_Runner_v8 → combine → plots

One day (2017-07-17), start to finish:

1. Run `Curvature_Runner_v8` for the day, writing HDF5.
2. Load the file into a pandas DataFrame in IPython.
3. Find intervals where **n_i > 0.1 cm⁻³**, **(B_x² + B_y²)^½ < 14 nT**, and **β_i > 0.8** all hold.
4. Plot the whole day with those intervals shaded.
5. Plot one figure per interval.

Every step below was run on 2017-07-17 with the code as it stands
(November 2026); the numbers quoted are from that run.

---

## 0. Before you start

- Install sw_events once (`pip install --user -e <repo>`, see the README);
  after that it imports from any directory.
- HDF5 output needs PyTables (`tables`), installed in `~/.local`.
- The plot uses columns from the runner's **default** output groups
  (`core`, `gyro`, `beta`, `density`, `v_perp_i`), so don't drop those.

---

## 1. Run the v8 runner for one day

```bash
cd ~/op_code
python3 -m mms_curvature.utils.Curvature_Runner_v8 -y \
    --start 2017-07-17 --stop 2017-07-18 \
    --no-errors
```

- `-y` skips the interactive prompts.
- `--no-errors` skips the uncertainty calculation. It changes no other value,
  and takes the run from about 11 min to about 3 min for a day. Leave it off
  if you need the `error_*` columns.
- Output: `~/Work/v6.2/CurveGSM_2017-07-17--2017-07-18_v8.h5`, about 70 MB
  for this day (the CSV would be about 600 MB). Add `--format both` to also
  write a CSV.
- Add `--no-update` to use only cached data, with no SDC downloads.
- To include the electric field, electron v_perp or the current density, add
  e.g. `--outputs default,efield,v_perp_e,curl_b`. `--list-outputs` shows all
  the groups.

---

## 2. Load it in IPython

```python
import numpy as np
import pandas as pd

h5 = '/home/buck/Work/v6.2/CurveGSM_2017-07-17--2017-07-18_v8.h5'
df = pd.read_hdf(h5, 'curvature')        # Time index, Unix seconds (float64)
```

The data columns come back as float32 and the time index as float64. Other
ways to load:

```python
# just a time window (reads only those rows; fast even in a month-long file)
import datetime as dt
t0 = dt.datetime(2017, 7, 17, 12, tzinfo=dt.timezone.utc).timestamp()
t1 = dt.datetime(2017, 7, 17, 15, tzinfo=dt.timezone.utc).timestamp()
win = pd.read_hdf(h5, 'curvature', where='index >= t0 & index <= t1')

# just some columns
some = pd.read_hdf(h5, 'curvature', columns=['n_i', 'beta_i', 'b_x', 'b_y', '|B|'])

# how the file was made: groups, trange, units, gap settings
with pd.HDFStore(h5, 'r') as store:
    print(store.get_storer('curvature').attrs.run_info)
```

---

## 3. Add the |B_xy| column

The runner stores the field direction as the tetrahedron-averaged **unit**
vector (`b_x`, `b_y`, `b_z`) plus the average magnitude `|B|`. To put a
threshold on the B_x–B_y magnitude in nT, add a column:

```python
df['B_xy'] = df['|B|'] * np.hypot(df['b_x'], df['b_y'])     # nT, GSM
```

`b_i × |B|` matches the average B vector closely while the four spacecraft
see about the same field direction, which is almost always the case.

Any column you add to the DataFrame can be used in a condition, so build
whatever derived quantity you need the same way.

---

## 4. Find the intervals (combine)

```python
from sw_events.runner import run_combine, LatchSpec
from sw_events.combine import print_combined, combined_to_dataframe

res = run_combine(
    df,                                    # the DataFrame; or pass the .h5 path
    latches=[
        LatchSpec('dense', 'n_i',    'above', 0.1),    # n_i > 0.1 cm^-3
        LatchSpec('weakB', 'B_xy',   'below', 14.0),   # |B_xy| < 14 nT
        LatchSpec('beta',  'beta_i', 'above', 0.8),    # beta_i > 0.8
    ],
    latch_min_duration=1.0,   # drop latch blips shorter than 1 s
    latch_max_gap=1.0,        # merge latch intervals separated by <= 1 s
    min_duration=10.0,        # drop combined events shorter than 10 s
)

print_combined(res.combined, 'n_i > 0.1 AND |B_xy| < 14 nT AND beta_i > 0.8')

events = combined_to_dataframe(res.combined)        # one row per event
events.to_csv('events_2017-07-17.csv', index=False)
```

- **The three conditions are ANDed.** Each `LatchSpec` produces its own list
  of intervals (`res.event_lists['dense']`, etc.), and `run_combine` keeps the
  times where all of them hold.
- **NaN stretches are excluded automatically**, as an extra "NOT gap"
  condition. In v8, FPI-derived columns (`n_i`, `beta_i`, ...) are NaN across
  FPI data gaps, so no event can sit on interpolated plasma data.
- **A NaN releases a latch** (default `latch_nan_policy='release'`), so each
  latch interval stops at the last valid sample before a gap and its length
  never includes gap time. `latch_nan_policy='hold'` (or
  `LatchSpec(..., nan_policy='hold')` for one condition) keeps the latch
  state through NaN instead, as before 2026-11-26.
- Other `LatchSpec` options: modes `'between'` and `'outside'` (with
  `upper=`), hysteresis with `release_threshold=`, per-latch
  `min_duration` / `max_gap`, and `transform='square'` or `'abs'` (e.g. a
  condition on b_x²).
- Reversal conditions (e.g. a v_perp_x sign change with at least a 100 km/s
  swing) go in `reversals=[ReversalSpec('vx_rev', 'v_perp_x', min_swing=100)]`.
  How they are combined is set by `anchor` (next subsection).
- `events` has `t_start_unix`, `t_stop_unix`, `t_start_iso`, `t_stop_iso`,
  `duration_s`, and per-condition member counts and peaks.

### Adding a v_perp_x reversal

A reversal's interval runs from when its first phase arms to when its second
phase releases, which can be minutes longer than the flow change itself. Each
reversal also records `t_zero`, its earliest zero crossing: where v_perp_x
first reaches 0 after the first phase ends, in either direction
(`docs/reversal_anatomy.pdf` shows all of these on one synthetic reversal).
`anchor` chooses which one the AND uses:

```python
from sw_events.runner import ReversalSpec

res_zero = run_combine(
    df,
    reversals=[ReversalSpec('vx_rev', 'v_perp_x', min_swing=100.0,
                            hysteresis=30.0, anchor='zero')],
    latches=[
        LatchSpec('dense', 'n_i',    'above', 0.1),
        LatchSpec('weakB', 'B_xy',   'below', 14.0),
        LatchSpec('beta',  'beta_i', 'above', 0.8),
    ],
    latch_min_duration=1.0, latch_max_gap=1.0, min_duration=10.0,
)
```

- **`anchor='span'`** (the default): the reversal's [t_start, t_stop] is
  ANDed like a latch, so an event is the time when the latches **and** the
  reversal interval all hold.
- **`anchor='zero'`**: the latches (and NOT gap) are combined without the
  reversal, and an event is kept only if it contains a reversal's `t_zero`.
  The event's start and stop come from the latches alone, so it is the same
  interval you would get without the reversal condition, just filtered.
  The matching reversals are in `ev.members['vx_rev']`, and the CSV still gets
  `vx_rev_n` and `vx_rev_swing`.
- `min_duration=10.0` applies to the latch overlap before the `t_zero` check.
  Padding (`pad_before` / `pad_after`) and `span='union'` do not apply to a
  zero-anchored reversal, and a `t_zero` inside a NaN gap never matches.
- The plots (sections 5 and 6) draw a dashed line at each `t_zero` carried by
  the events; `mark_zero=False` turns it off.
- Command line: `--reversal vx_rev=v_perp_x:min_swing=100:hysteresis=30:anchor=zero`.

`hysteresis=30` makes each phase pass ±30 km/s before it counts, which also
sets a minimum peak on each side of zero; adjust it (and `min_swing`) for your
study. These values are placeholders.

**2017-07-17 result:** 90 events, covering 12.6 h (66% of the time FPI has
data). The median event is 105 s long; 34 events are under 60 s, 3 are over
1 h, and the last runs to the end of the day. See section 7 for tuning.

---

## 5. Full-day figure with the events shaded

```python
from sw_events.plot import plot_interval

fig, axs = plot_interval(
    df, '2017-07-17T00:00', '2017-07-18T00:00',
    events=res.combined,
    title='2017-07-17: n_i > 0.1, |B_xy| < 14 nT, beta_i > 0.8',
    out='2017-07-17_day.pdf',
)
```

Panels, top to bottom:

1. B_x, B_y, B_z (nT, GSM): blue / lime / red
2. β_i (log scale)
3. κ_i and κ_e = √(R_c/R_g) (log scale): forest green / dark plum
4. n_i (cm⁻³, log scale)
5. V⊥x, V⊥y, V⊥z (km/s, GSE)

The event intervals are shaded on every panel. The figure is 10.5 × 9 in;
`.pdf` gives vector output, `.png` is saved at 150 dpi. This figure took about
15 s.

- To see the conditions separately as well, pass a dict. Each list gets its
  own colour and a legend entry:

  ```python
  plot_interval(df, '2017-07-17T00:00', '2017-07-18T00:00',
                events={'combined': res.combined,
                        '|B_xy| < 14 nT': res.event_lists['weakB']},
                out='2017-07-17_day_layers.pdf')
  ```

- Leave out `out=` to get `fig, axs` back with the figure still open, so you
  can adjust it (e.g. `axs[3].set_ylim(0.05, 1)`) and then call
  `fig.savefig(...)` yourself.
- Options: `alpha=` (shading opacity), `beta_log=`, `kappa_log=`,
  `n_log=` (log/linear y), `figsize=`.

---

## 6. One figure per event

```python
from sw_events.plot import plot_each_event

paths = plot_each_event(df, res.combined, pad=60,
                        out_dir='events_2017-07-17', fmt='pdf')
```

- Each figure covers the event plus `pad` seconds either side. Files are named
  `event_001_2017-07-17T052319.pdf`, etc., and the title gives the start time
  and duration.
- Every figure shades **all** the events, so neighbouring events show up as
  shading in the padding. Pass `context={...}` to shade a dict of lists while
  stepping through `res.combined`.
- With `df` already in memory, nothing is re-read. The 90 PDFs took about
  2.5 min, almost all of it matplotlib drawing the lines.
- **All events in one PDF:** `pdf=` writes each event as a page of a single
  multi-page PDF instead of separate files (`out_dir`/`fmt` are ignored):

  ```python
  plot_each_event(df, res.combined, pad=60,
                  pdf='~/Work/v6.2/events_2017-07-17.pdf', progress=100)
  ```

  Pages are written as they are made, and each window is found by binary
  search, so a whole-season DataFrame and thousands of events are fine
  (roughly 0.8 s and 150 KB per page).
- To plot only some events: `plot_each_event(df, res.combined[10:20], ...)`,
  or filter first, e.g.
  `[e for e in res.combined if e.duration > 60]`.

---

## 7. Tuning: what these criteria select

On 2017-07-17, while FPI had data:

| Condition         | True for |
|-------------------|----------|
| n_i > 0.1 cm⁻³    | 98% |
| \|B_xy\| < 14 nT  | 67% |
| β_i > 0.8         | 88% |

These thresholds therefore select most of the plasma sheet, not discrete
events, and **n_i > 0.1 has almost no effect on this day**. The events are
also split up: 11 consecutive pairs are separated by less than 10 s, and 44
by less than 60 s.

How the settings change the result on this day:

| Settings | Events | Median length | Total |
|---|---|---|---|
| `latch_max_gap=1`, `min_duration=10` (as above) | 90 | 105 s | 12.6 h |
| `latch_max_gap=10`, `min_duration=10` | 77 | 127 s | 12.7 h |
| `latch_max_gap=30`, `min_duration=60` | 46 | 372 s | 12.7 h |
| \|B_xy\| < 5 nT (gap 10, min 10) | 98 | n/a | 3.6 h |

- `latch_max_gap` bridges short dropouts in each condition *before* the AND.
  It's the main way to stop one interval being split into many.
- `min_duration` removes short combined events after the AND.
- Tightening a threshold (e.g. |B_xy| < 5 nT for the neutral-sheet core)
  reduces the total time selected. On this day it gives more, shorter events,
  because the spacecraft keeps crossing in and out of the band.
- `release_threshold=` adds hysteresis, so a noisy signal near a threshold
  doesn't flicker in and out.

---

## 8. Notes and gotchas

- **Coordinates:** B, b, curvature, curl and J are GSM. v_perp and E are GSE.
- **`b_x/b_y/b_z` are unit-vector components**, not nT (see section 3).
- **NaN means no data, not zero:** FPI- and EDP-derived columns are NaN across
  instrument gaps and wherever any spacecraft lacks data. On 2017-07-17, FPI
  covers 88% of the day (no plasma data before about 05:00).
- **float32:** data columns read from HDF5 are float32, with about 7
  significant digits. Use `df = df.astype('float64')` if a calculation needs
  more.
- **Month files:** the same steps work for a whole month. Loading the full
  file takes longer, but `pd.read_hdf(..., where=...)` reads just a window.
  `run_combine` and `plot_interval` also accept the `.h5` path directly,
  instead of a DataFrame.
- **Old CSV outputs** work everywhere a `.h5` does: pass the path, or load
  with `pd.read_csv(path, index_col=0)`.

---

## Complete script

```python
import numpy as np
import pandas as pd
from sw_events.runner import run_combine, LatchSpec
from sw_events.combine import print_combined, combined_to_dataframe
from sw_events.plot import plot_interval, plot_each_event

h5 = '/home/buck/Work/v6.2/CurveGSM_2017-07-17--2017-07-18_v8.h5'
df = pd.read_hdf(h5, 'curvature')
df['B_xy'] = df['|B|'] * np.hypot(df['b_x'], df['b_y'])     # nT

res = run_combine(
    df,
    latches=[
        LatchSpec('dense', 'n_i',    'above', 0.1),
        LatchSpec('weakB', 'B_xy',   'below', 14.0),
        LatchSpec('beta',  'beta_i', 'above', 0.8),
    ],
    latch_min_duration=1.0, latch_max_gap=1.0, min_duration=10.0,
)
print_combined(res.combined, 'n_i > 0.1 AND |B_xy| < 14 nT AND beta_i > 0.8')
combined_to_dataframe(res.combined).to_csv('events_2017-07-17.csv', index=False)

plot_interval(df, '2017-07-17T00:00', '2017-07-18T00:00', events=res.combined,
              title='2017-07-17: n_i > 0.1, |B_xy| < 14 nT, beta_i > 0.8',
              out='2017-07-17_day.pdf')
plot_each_event(df, res.combined, pad=60, out_dir='events_2017-07-17', fmt='pdf')
```

---

*Written in November 2026 with the help of Claude, an AI assistant made by
Anthropic, using the model Claude Opus 5.5 (model ID: claude-opus-5-5),
working in Claude Code. The workflow and all figures quoted were run and
checked on 2017-07-17 data.*
