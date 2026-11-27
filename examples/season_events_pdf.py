#!/usr/bin/env python3
"""
Scan several monthly Curvature_Runner_v8 .h5 files for combined events and
write one multi-page PDF, one event per page.

The thresholds below are placeholders to show the pattern; put the
selection criteria for a particular study in that study's own scripts.

    python3 examples/season_events_pdf.py "~/Work/v6.2/CurveGSM_2017-0*_v6.6.h5" season.pdf

Memory: the columns read are float32, about 0.13 GB per column per month of
MMS fast-survey data, so read only what the conditions and plot need.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from sw_events import LatchSpec, ReversalSpec, plot_each_event, run_combine
from sw_events.plot import OPTIONAL_COLUMNS, PLOT_COLUMNS

pattern = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 else "CurveGSM_*.h5"
out_pdf = sys.argv[2] if len(sys.argv) > 2 else "season_events.pdf"

files = sorted(glob.glob(pattern))
if not files:
    sys.exit(f"no files match {pattern!r}")

# columns for the plot panels, plus any extra ones the conditions use
columns = sorted(set(PLOT_COLUMNS) | {"v_perp_x"})
frames = []
for f in files:
    with pd.HDFStore(f, "r") as store:
        have = set(store.get_storer("curvature").non_index_axes[0][1])
    use = [c for c in columns if c in have or c not in OPTIONAL_COLUMNS]
    print(f"reading {os.path.basename(f)}")
    frames.append(pd.read_hdf(f, "curvature", columns=use))
df = pd.concat(frames)
del frames
df["B_xy"] = df["|B|"] * np.hypot(df["b_x"], df["b_y"])

res = run_combine(
    df,
    reversals=[ReversalSpec("vx_rev", "v_perp_x", min_swing=100.0)],
    latches=[LatchSpec("dense", "n_i", "above", 0.1),        # placeholder thresholds
             LatchSpec("weakB", "B_xy", "below", 14.0),
             LatchSpec("beta", "beta_i", "above", 0.8)],
    latch_min_duration=10.0,
)
print(f"{len(res.combined)} combined events")

plot_each_event(df, res.combined, pad=60, pdf=out_pdf, progress=100)
print(f"wrote {out_pdf}")
