"""Tests for sw_events.reversal: the t_zero (earliest zero crossing) field."""
import numpy as np
import pytest

from sw_events.reversal import find_reversals, reversals_to_dataframe

T0 = 1_500_000_000.0


def _series(values):
    v = np.asarray(values, dtype=float)
    return T0 + np.arange(v.size, dtype=float), v


def test_t_zero_neg_to_pos_interpolated():
    # -20 for samples 0-9, then +150: crossing 20/170 of a sample after 9
    t, v = _series([-20.0] * 10 + [150.0] * 10)
    (rv,) = find_reversals(t, v, min_swing=100.0)
    assert rv.direction == "neg_to_pos"
    assert rv.t_zero - T0 == pytest.approx(9 + 20 / 170)
    assert rv.i_zero == 10


def test_t_zero_pos_to_neg_interpolated():
    t, v = _series([0.0, 60.0, 90.0, 30.0, -90.0, -120.0, -10.0, 0.0])
    (rv,) = find_reversals(t, v, min_swing=100.0)
    assert rv.direction == "pos_to_neg"
    assert rv.t_zero - T0 == pytest.approx(3 + 30 / 120)
    assert rv.i_zero == 4


def test_t_zero_on_an_exact_zero_sample():
    t, v = _series([-50.0, -80.0, 0.0, 0.0, 70.0, 90.0, 0.0])
    (rv,) = find_reversals(t, v, min_swing=100.0)
    assert rv.t_zero - T0 == pytest.approx(2.0)
    assert rv.i_zero == 2


def test_t_zero_is_earliest_crossing_with_wobble():
    # with hysteresis 30 the wobble (+10, -5) inside the band is not a
    # phase; t_zero is still the first crossing after the negative phase
    t, v = _series([-60.0, -100.0, -40.0, 10.0, -5.0, 5.0, 80.0, 120.0, 0.0])
    (rv,) = find_reversals(t, v, min_swing=100.0, hysteresis=30.0)
    assert rv.t_start - T0 == 0 and rv.t_stop - T0 == 7
    assert rv.t_zero - T0 == pytest.approx(2 + 40 / 50)
    assert rv.i_zero == 3


def test_t_zero_skips_nan_at_end_of_first_phase():
    # find_reversals holds through NaN, so the phase ends on NaN samples;
    # interpolate from the last finite sample to the release sample
    t, v = _series([-100.0, -40.0, np.nan, np.nan, 20.0, 120.0, 0.0])
    (rv,) = find_reversals(t, v, min_swing=100.0)
    assert np.isfinite(rv.t_zero)
    assert rv.t_zero - T0 == pytest.approx(1 + 3 * 40 / 60)
    assert rv.i_zero == 4


def test_t_zero_inside_reversal_span():
    rng = np.random.default_rng(3)
    t = T0 + np.arange(400.0)
    v = 120 * np.sin(2 * np.pi * np.arange(400) / 100.0) + rng.normal(0, 5, 400)
    revs = find_reversals(t, v, min_swing=100.0, hysteresis=20.0)
    assert revs
    for rv in revs:
        assert rv.t_start <= rv.t_zero <= rv.t_stop
        assert rv.t_zero <= t[rv.i_zero]
        # sign change between i_zero - 1 and i_zero
        assert np.sign(v[rv.i_zero - 1]) != np.sign(v[rv.i_zero]) or v[rv.i_zero] == 0


def test_dataframe_has_t_zero():
    t, v = _series([-20.0] * 10 + [150.0] * 10)
    df = reversals_to_dataframe(find_reversals(t, v))
    assert {"t_zero_unix", "t_zero_iso", "i_zero"} <= set(df.columns)
