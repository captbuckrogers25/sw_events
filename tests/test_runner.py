"""
Tests for sw_events.runner: spec parsing, gap detection, and an end-to-end
run (Python API and command line) on a small synthetic Curvature_Runner CSV.

Run with:
    cd sw_events && python3 -m pytest tests/test_runner.py -v
"""


import numpy as np
import pandas as pd
import pytest

from sw_events import runner as cr

T0 = 1_600_000_000.0


# --------------------------------------------------------------------------- spec parsing

def test_parse_reversal_defaults_and_keys():
    r = cr.parse_reversal_spec("vx_rev=v_perp_x")
    assert (r.label, r.column, r.min_swing) == ("vx_rev", "v_perp_x", 100.0)
    r = cr.parse_reversal_spec("vx=v_perp_x:min_swing=50:hysteresis=5:min_phase_samples=3")
    assert (r.min_swing, r.hysteresis, r.min_phase_samples) == (50.0, 5.0, 3)
    assert isinstance(r.min_phase_samples, int)


def test_parse_latch_basic_and_transforms():
    lt = cr.parse_latch_spec("beta_i=beta_i:above:0.8")
    assert (lt.column, lt.mode, lt.threshold, lt.transform) == ("beta_i", "above", 0.8, None)
    lt = cr.parse_latch_spec("bx2=b_x^2:below:0.25")
    assert (lt.column, lt.transform, lt.expression) == ("b_x", "square", "b_x^2")
    lt = cr.parse_latch_spec("abx=abs(b_x):below:0.5")
    assert (lt.column, lt.transform, lt.expression) == ("b_x", "abs", "abs(b_x)")


def test_parse_latch_column_with_pipes_and_parens():
    lt = cr.parse_latch_spec("hiB=|B|:above:20:release=18")
    assert (lt.column, lt.transform, lt.release_threshold) == ("|B|", None, 18.0)
    lt = cr.parse_latch_spec("v=|v_perp_i|(km/s):above:100")
    assert lt.column == "|v_perp_i|(km/s)"


def test_parse_latch_keys():
    lt = cr.parse_latch_spec("bz=b_z:between:-0.3:upper=0.3:min_duration=2:max_gap=0.5:min_samples=4")
    assert (lt.upper_threshold, lt.min_duration, lt.max_gap, lt.min_samples) == (0.3, 2.0, 0.5, 4)


@pytest.mark.parametrize("spec", [
    "no_equals_sign",
    "=b_x:above:1",                 # empty label
    "a=b_x:above",                  # missing threshold
    "a=b_x:above:high",             # threshold not a number
    "a=b_x:sideways:1",             # bad mode
    "a=b_x:between:0",              # between without upper
    "a=b_x:above:1:color=red",      # unknown key
    "a=b_x:above:1:upper",          # key without value
])
def test_parse_latch_errors(spec):
    with pytest.raises(ValueError):
        cr.parse_latch_spec(spec)


def test_parse_reversal_errors():
    with pytest.raises(ValueError):
        cr.parse_reversal_spec("vx=")
    with pytest.raises(ValueError):
        cr.parse_reversal_spec("vx=v_perp_x:min_swing=lots")


def test_parse_pads():
    labels = ["vx_rev", "beta_i", "gap"]
    assert cr.parse_pads(None, "--pad-before", labels) == 0.0
    assert cr.parse_pads(["5"], "--pad-before", labels) == 5.0
    assert cr.parse_pads(["vx_rev=30"], "--pad-before", labels) == {"vx_rev": 30.0, "beta_i": 0.0, "gap": 0.0}
    assert cr.parse_pads(["2", "vx_rev=30"], "--pad-before", labels) == {"vx_rev": 30.0, "beta_i": 2.0, "gap": 2.0}
    with pytest.raises(ValueError):
        cr.parse_pads(["nope=3"], "--pad-before", labels)
    with pytest.raises(ValueError):
        cr.parse_pads(["vx_rev=soon"], "--pad-before", labels)


# --------------------------------------------------------------------------- gaps

def test_find_gaps():
    t = T0 + np.arange(10.0)
    a = np.array([1, np.nan, np.nan, 1, 1, 1, 1, 1, 1, np.nan])
    b = np.array([1, 1, 1, 1, np.nan, 1, 1, 1, 1, 1])
    assert cr.find_gaps(t, [a, b]) == [(T0 + 1, T0 + 2), (T0 + 4, T0 + 4), (T0 + 9, T0 + 9)]
    assert cr.find_gaps(t, [np.ones(10)]) == []


# --------------------------------------------------------------------------- end to end

@pytest.fixture
def runner_csv(tmp_path):
    """
    Synthetic 1 Hz Curvature_Runner-style CSV, 600 s long:
      v_perp_x  reversal 100-200 s: -20 then +150 km/s (one-sided, swing 170)
                weaker reversal 400-460 s: -10 then +40 (swing 50, rejected)
      beta_i    > 0.8 from 120-180 s
      b_x       |b_x| < 0.5 from 140-300 s, with NaN at 160-164 s
    Expected AND NOT gap (default nan_policy 'release'): 140-159 s and
    165-180 s, since the bx2 latch stops at the last valid sample before the
    NaN run and re-arms on the first one after it.  With nan_policy 'hold'
    the NOT-gap cut is what splits the event, and the gap edges are open
    boundaries, so the reported cut is the gap's first / last NaN time:
    140-160 s and 164-180 s.
    """
    t = T0 + np.arange(600.0)
    s = np.arange(600)
    v = np.zeros(600)
    v[100:130] = -20.0
    v[130:200] = 150.0
    v[400:430] = -10.0
    v[430:460] = 40.0
    beta = np.where((s >= 120) & (s <= 180), 1.2, 0.3)
    bx = np.where((s >= 140) & (s <= 300), 0.2, 0.9)
    bx[160:165] = np.nan
    df = pd.DataFrame({"v_perp_x": v, "beta_i": beta, "b_x": bx, "b_z": 0.1}, index=pd.Index(t, name="Time"))
    path = tmp_path / "CurveGSM_synthetic.csv"
    df.to_csv(path)
    return path


def _spans(events):
    return [(e.t_start - T0, e.t_stop - T0) for e in events]


def test_run_combine_end_to_end(runner_csv):
    res = cr.run_combine(
        runner_csv,
        reversals=[cr.ReversalSpec("vx_rev", "v_perp_x", min_swing=100.0)],
        latches=[cr.LatchSpec("beta_i", "beta_i", "above", 0.8),
                 cr.LatchSpec("bx2", "b_x", "below", 0.25, transform="square")],
    )
    assert len(res.event_lists["vx_rev"]) == 1
    assert res.event_lists["gap"] == [(T0 + 160, T0 + 164)]
    assert res.labels == ["vx_rev", "beta_i", "bx2", "gap"]
    assert _spans(res.combined) == [(140, 159), (165, 180)]
    assert res.combined[0].members["vx_rev"][0].swing == pytest.approx(170.0)


_GAP_LATCHES = [cr.LatchSpec("beta_i", "beta_i", "above", 0.8),
                cr.LatchSpec("bx2", "b_x", "below", 0.25, transform="square")]


def test_run_combine_keep_gaps(runner_csv):
    # NaN releases the latch by default, so the gap splits the event even
    # without the NOT-gap condition.
    res = cr.run_combine(runner_csv, latches=_GAP_LATCHES, exclude_gaps=False)
    assert "gap" not in res.event_lists
    assert _spans(res.event_lists["bx2"]) == [(140, 159), (165, 300)]
    assert _spans(res.combined) == [(140, 159), (165, 180)]


def test_run_combine_nan_hold(runner_csv):
    # 'hold' keeps the latch state through the NaN run: the latch event
    # bridges the gap, and only the NOT-gap condition splits the result
    # (at the gap's open boundaries).
    res = cr.run_combine(runner_csv, latches=_GAP_LATCHES, latch_nan_policy="hold")
    assert _spans(res.event_lists["bx2"]) == [(140, 300)]
    assert _spans(res.combined) == [(140, 160), (164, 180)]
    res = cr.run_combine(runner_csv, latches=_GAP_LATCHES,
                         latch_nan_policy="hold", exclude_gaps=False)
    assert _spans(res.combined) == [(140, 180)]


def test_run_combine_nan_per_latch_override(runner_csv):
    held = [_GAP_LATCHES[0],
            cr.LatchSpec("bx2", "b_x", "below", 0.25, transform="square", nan_policy="hold")]
    res = cr.run_combine(runner_csv, latches=held)
    assert _spans(res.event_lists["bx2"]) == [(140, 300)]
    released = [_GAP_LATCHES[0],
                cr.LatchSpec("bx2", "b_x", "below", 0.25, transform="square", nan_policy="release")]
    res = cr.run_combine(runner_csv, latches=released, latch_nan_policy="hold")
    assert _spans(res.event_lists["bx2"]) == [(140, 159), (165, 300)]


def test_nan_policy_validation(runner_csv):
    with pytest.raises(ValueError):
        cr.LatchSpec("a", "b_x", "above", 0, nan_policy="skip")
    with pytest.raises(ValueError):
        cr.run_combine(runner_csv, latches=_GAP_LATCHES, latch_nan_policy="skip")
    assert cr.parse_latch_spec("bx2=b_x^2:below:0.25:nan=hold").nan_policy == "hold"
    assert cr.parse_latch_spec("bx2=b_x^2:below:0.25").nan_policy is None


def test_cli_latch_nan(runner_csv, capsys):
    args = [str(runner_csv), "--latch", "bx2=b_x^2:below:0.25", "--keep-gaps"]
    assert cr.main(args) == 0
    released = capsys.readouterr().out
    assert cr.main(args + ["--latch-nan", "hold"]) == 0
    held = capsys.readouterr().out
    assert "2 event(s)" in released and "1 event(s)" in held


def test_run_combine_min_duration_and_per_latch_override(runner_csv):
    res = cr.run_combine(
        runner_csv,
        latches=[cr.LatchSpec("beta_i", "beta_i", "above", 0.8),
                 cr.LatchSpec("bx2", "b_x", "below", 0.25, transform="square")],
        min_duration=17.0,
    )
    assert _spans(res.combined) == [(140, 159)]
    # a per-latch min_duration overrides the runner default
    res = cr.run_combine(
        runner_csv,
        latches=[cr.LatchSpec("beta_i", "beta_i", "above", 0.8, min_duration=100.0)],
        latch_min_duration=0.0,
    )
    assert res.event_lists["beta_i"] == [] and res.combined == []


def test_run_combine_errors(runner_csv):
    with pytest.raises(ValueError):
        cr.run_combine(runner_csv)                                     # no conditions
    with pytest.raises(ValueError):
        cr.run_combine(runner_csv, latches=[cr.LatchSpec("a", "b_x", "above", 0),
                                            cr.LatchSpec("a", "b_z", "above", 0)])
    with pytest.raises(ValueError):
        cr.run_combine(runner_csv, latches=[cr.LatchSpec("gap", "b_x", "above", 0)])
    with pytest.raises(KeyError):
        cr.run_combine(runner_csv, latches=[cr.LatchSpec("a", "no_such_col", "above", 0)])


_DF_SPECS = dict(
    reversals=[cr.ReversalSpec("vx_rev", "v_perp_x", min_swing=100.0)],
    latches=[cr.LatchSpec("beta_i", "beta_i", "above", 0.8),
             cr.LatchSpec("bx2", "b_x", "below", 0.25, transform="square")],
)


@pytest.mark.parametrize("layout", ["index_col", "time_column", "datetime_index"])
def test_run_combine_dataframe_matches_csv(runner_csv, layout):
    # a pre-loaded DataFrame gives the same result as the CSV path, in each
    # layout a runner CSV is commonly loaded into
    from_csv = cr.run_combine(runner_csv, **_DF_SPECS)
    if layout == "index_col":
        df = pd.read_csv(runner_csv, index_col=0)
    elif layout == "time_column":
        df = pd.read_csv(runner_csv)
    else:
        df = pd.read_csv(runner_csv, index_col=0)
        df.index = pd.to_datetime(df.index, unit="s")
    from_df = cr.run_combine(df, **_DF_SPECS)
    assert _spans(from_df.combined) == _spans(from_csv.combined) == [(140, 159), (165, 180)]
    assert from_df.event_lists["gap"] == from_csv.event_lists["gap"]
    np.testing.assert_allclose(from_df.t, from_csv.t)


@pytest.mark.parametrize("key", ["curvature", "df"])
def test_run_combine_hdf_matches_csv(runner_csv, tmp_path, key):
    # a v8 .h5 file (float32 data, key 'curvature') and a v6-style one
    # (key 'df') give the same events as the CSV
    pytest.importorskip("tables")
    df = pd.read_csv(runner_csv, index_col=0).astype("float32")
    h5 = tmp_path / "CurveGSM_synthetic.h5"
    df.to_hdf(h5, key=key, format="table", complevel=5, complib="blosc:lz4")
    from_csv = cr.run_combine(runner_csv, **_DF_SPECS)
    from_h5 = cr.run_combine(h5, **_DF_SPECS)
    assert _spans(from_h5.combined) == _spans(from_csv.combined) == [(140, 159), (165, 180)]
    np.testing.assert_allclose(from_h5.t, from_csv.t)
    with pytest.raises(KeyError):
        cr.run_combine(h5, latches=[cr.LatchSpec("a", "no_such_col", "above", 0)])


def test_run_combine_dataframe_errors(runner_csv):
    df = pd.read_csv(runner_csv, index_col=0)
    with pytest.raises(KeyError):
        cr.run_combine(df, latches=[cr.LatchSpec("a", "no_such_col", "above", 0)])
    with pytest.raises(ValueError, match="sorted"):
        cr.run_combine(df.iloc[::-1], **_DF_SPECS)
    with pytest.raises(ValueError, match="index_col=0"):
        cr.run_combine(df.reset_index(drop=True), **_DF_SPECS)   # row numbers, no Time


def test_cli_end_to_end(runner_csv, tmp_path, capsys):
    out = tmp_path / "combined.csv"
    rc = cr.main([
        str(runner_csv),
        "--reversal", "vx_rev=v_perp_x:min_swing=100",
        "--latch", "beta_i=beta_i:above:0.8",
        "--latch", "bx2=b_x^2:below:0.25",
        "--min-duration", "1",
        "--out", str(out),
    ])
    assert rc == 0
    text = capsys.readouterr().out
    assert "vx_rev AND beta_i AND bx2 AND NOT gap" in text
    assert "2 event(s)" in text
    df = pd.read_csv(out)
    assert len(df) == 2
    assert {"t_start_iso", "vx_rev_swing", "beta_i_n", "bx2_peak"} <= set(df.columns)


def test_cli_pads_and_bad_spec(runner_csv, capsys):
    # pad the beta_i latch 30 s past its end: overlap with bx2 now runs to 210 s
    rc = cr.main([str(runner_csv), "--latch", "beta_i=beta_i:above:0.8",
                  "--latch", "bx2=b_x^2:below:0.25", "--pad-after", "beta_i=30"])
    assert rc == 0
    assert "2017" not in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cr.main([str(runner_csv), "--latch", "bad=b_x:sideways:1"])
    with pytest.raises(SystemExit):
        cr.main([str(runner_csv)])                                   # no conditions
    assert cr.main([str(runner_csv), "--latch", "a=no_such_col:above:1"]) == 2


# ---------------------------------------------------------------------------
# NaN-ignoring peaks (np.nanargmax / np.nanmax)
# ---------------------------------------------------------------------------

def test_latch_peak_ignores_nan_hold_and_merge():
    from sw_events.latch import find_latches
    t = np.arange(10.0)
    x = np.array([0, 2, np.nan, np.nan, 5, 3, 0, 0, 0, 0], dtype=float)
    # held through the NaN run: one event, peak from the valid samples
    (ev,) = find_latches(t, x, 1.0, "above", nan_policy="hold")
    assert (ev.t_start, ev.t_stop) == (1, 5)
    assert ev.peak == 5 and ev.t_peak == 4
    # released at NaN, then merged back across the gap with max_gap
    (ev,) = find_latches(t, x, 1.0, "above", nan_policy="release", max_gap=5.0)
    assert (ev.t_start, ev.t_stop) == (1, 5)
    assert ev.peak == 5 and ev.t_peak == 4


def test_label_summary_ignores_nan():
    from sw_events.combine import _label_summary
    from sw_events.latch import LatchEvent
    evs = (LatchEvent(0, 1, 1, 0, 1, float("nan"), 0),
           LatchEvent(2, 3, 1, 2, 3, -4.0, 2),
           LatchEvent(4, 5, 1, 4, 5, 3.0, 4))
    assert _label_summary(evs)["peak"] == -4.0
    only_nan = (LatchEvent(0, 1, 1, 0, 1, float("nan"), 0),)
    assert np.isnan(_label_summary(only_nan)["peak"])


def test_run_combine_hold_peaks_finite(runner_csv):
    # the held bx2 latch spans the NaN run; its peak must still be finite
    res = cr.run_combine(runner_csv, latches=_GAP_LATCHES, latch_nan_policy="hold")
    (ev,) = res.event_lists["bx2"]
    assert ev.peak == pytest.approx(0.04)
    for c in res.combined:
        assert np.isfinite(c.members["bx2"][0].peak)


# --- anchor='zero': the reversal's t_zero must lie inside the combined event

def test_reversal_anchor_zero_keeps_latch_times(runner_csv):
    # beta_i alone is 120-180 s; the reversal's t_zero (~129.1 s) is inside,
    # so the event keeps the latch's times rather than the reversal span
    res = cr.run_combine(
        runner_csv,
        reversals=[cr.ReversalSpec("vx_rev", "v_perp_x", min_swing=100.0, anchor="zero")],
        latches=[cr.LatchSpec("beta_i", "beta_i", "above", 0.8)],
    )
    (rv,) = res.event_lists["vx_rev"]
    assert rv.t_zero - T0 == pytest.approx(129 + 20 / 170)
    assert _spans(res.combined) == [(120, 180)]
    ev = res.combined[0]
    assert list(ev.members) == ["vx_rev", "beta_i", "gap"]
    assert ev.members["vx_rev"] == (rv,)
    assert res.labels == ["vx_rev", "beta_i", "gap"]


def test_reversal_anchor_zero_outside_drops_event(runner_csv):
    # with the bx2 latch the overlap starts at 140 s, after t_zero: dropped,
    # whereas anchor='span' keeps (140, 159) and (165, 180)
    res = cr.run_combine(
        runner_csv,
        reversals=[cr.ReversalSpec("vx_rev", "v_perp_x", min_swing=100.0, anchor="zero")],
        latches=_GAP_LATCHES,
    )
    assert res.combined == []


def test_reversal_anchor_zero_on_boundary_is_inside(runner_csv):
    # closed intervals: a latch starting exactly at t_zero still matches
    res = cr.run_combine(runner_csv, reversals=[cr.ReversalSpec("vx_rev", "v_perp_x")],
                         latches=[cr.LatchSpec("beta_i", "beta_i", "above", 0.8)])
    rv = res.event_lists["vx_rev"][0]
    kept = cr._keep_containing_zero(
        [cr.CombinedEvent(rv.t_zero, rv.t_zero + 5, 5.0, {"beta_i": ()}),
         cr.CombinedEvent(rv.t_zero - 5, rv.t_zero, 5.0, {"beta_i": ()}),
         cr.CombinedEvent(rv.t_zero + 1e-6, rv.t_zero + 5, 5.0, {"beta_i": ()})],
        {"vx_rev": [rv], "beta_i": []}, ["vx_rev"])
    assert len(kept) == 2


def test_reversal_anchor_zero_needs_another_condition(runner_csv):
    with pytest.raises(ValueError, match="anchor='zero' needs"):
        cr.run_combine(runner_csv,
                       reversals=[cr.ReversalSpec("vx_rev", "v_perp_x", anchor="zero")])


def test_reversal_anchor_validation_and_parse():
    with pytest.raises(ValueError, match="anchor"):
        cr.ReversalSpec("r", "v_perp_x", anchor="middle")
    spec = cr.parse_reversal_spec("vx=v_perp_x:min_swing=80:anchor=zero")
    assert spec.anchor == "zero" and spec.min_swing == 80.0
    assert "t_zero" in spec.describe()
    assert cr.parse_reversal_spec("vx=v_perp_x").anchor == "span"


def test_cli_reversal_anchor_zero(runner_csv, tmp_path, capsys):
    out = tmp_path / "ev.csv"
    rc = cr.main([str(runner_csv), "--reversal", "vx_rev=v_perp_x:anchor=zero",
                  "--latch", "beta_i=beta_i:above:0.8", "--out", str(out)])
    assert rc == 0
    df = pd.read_csv(out)
    assert len(df) == 1 and df["vx_rev_n"].iloc[0] == 1
    assert df["vx_rev_swing"].iloc[0] == pytest.approx(170.0)
