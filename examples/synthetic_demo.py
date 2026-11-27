#!/usr/bin/env python3
"""
Self-contained sw_events demo on synthetic data (no MMS files needed).

Builds a 10-minute, 1 Hz series with a velocity reversal, a high-beta
interval and a short NaN data gap, finds where all conditions hold at once,
and plots the result.  The column names follow Curvature_Runner output so
the standard plot panels work.

    python3 examples/synthetic_demo.py            # writes synthetic_demo.png
"""
import numpy as np
import pandas as pd

from sw_events import LatchSpec, ReversalSpec, plot_interval, print_combined, run_combine

T0 = pd.Timestamp("2017-07-17T12:00", tz="UTC").timestamp()
n = 600
s = np.arange(n)
t = T0 + s

v = np.zeros(n)                     # v_perp_x: -20 km/s, then +150 km/s
v[100:130], v[130:200] = -20.0, 150.0
beta = np.where((s >= 120) & (s <= 180), 1.2, 0.3)
bx = np.where((s >= 140) & (s <= 300), 0.2, 0.9)
bx[160:165] = np.nan                # a 5 s data gap

df = pd.DataFrame({
    "v_perp_x": v, "v_perp_y": 0.0, "v_perp_z": 0.0,
    "beta_i": beta, "n_i": 0.3,
    "b_x": bx, "b_y": 0.0, "b_z": np.sqrt(np.clip(1 - bx ** 2, 0, 1)),
    "|B|": 10.0,
    "Rc(km)": 2000.0, "R_gi(km)": 500.0, "R_ge(km)": 5.0,
}, index=pd.Index(t, name="Time"))

res = run_combine(
    df,
    reversals=[ReversalSpec("vx_rev", "v_perp_x", min_swing=100.0)],
    latches=[LatchSpec("beta", "beta_i", "above", 0.8),
             LatchSpec("bx2", "b_x", "below", 0.25, transform="square")],
)
print_combined(res.combined)        # two events, split by the gap

plot_interval(df, T0 + 60, T0 + 360,
              events={"combined": res.combined, "beta > 0.8": res.event_lists["beta"]},
              title="sw_events synthetic demo", out="synthetic_demo.png")
print("wrote synthetic_demo.png")
