"""
Tests for sw_events.combine.combine_events.

Run with:
    cd sw_events && python3 -m pytest tests/test_combine.py -v
"""


import numpy as np
import pytest

from sw_events.combine import combine_events, combined_to_dataframe, to_index_range
from sw_events.latch import find_latches                                           
from sw_events.reversal import find_reversals, find_coincident_reversals          

T0 = 1_600_000_000.0


def spans(events):
    """Result spans relative to T0, for readable asserts."""
    return [(e.t_start - T0, e.t_stop - T0) for e in events]


def iv(*pairs):
    return [(T0 + a, T0 + b) for a, b in pairs]


# --------------------------------------------------------------------------- basics

def test_three_way_and():
    res = combine_events({
        "A": iv((10, 45), (60, 90)),
        "B": iv((20, 70)),
        "C": iv((30, 40), (55, 80)),
    })
    assert spans(res) == [(30, 40), (60, 70)]
    assert all(e.duration == pytest.approx(10) for e in res)


def test_single_list_is_normalized_copy():
    res = combine_events({"A": iv((50, 60), (10, 20), (15, 30))})
    assert spans(res) == [(10, 30), (50, 60)]
    assert len(res[0].members["A"]) == 2      # the two merged events


def test_empty_list_gives_empty_result():
    assert combine_events({"A": iv((0, 10)), "B": []}) == []


def test_no_lists_raises():
    with pytest.raises(ValueError):
        combine_events({})


def test_containment():
    res = combine_events({"outer": iv((0, 100)), "inner": iv((40, 50))})
    assert spans(res) == [(40, 50)]


def test_one_event_spanning_several():
    res = combine_events({"long": iv((0, 100)), "short": iv((10, 20), (30, 40), (90, 120))})
    assert spans(res) == [(10, 20), (30, 40), (90, 100)]


def test_no_overlap():
    assert combine_events({"A": iv((0, 10)), "B": iv((20, 30))}) == []


def test_order_of_lists_does_not_matter():
    lists = {"A": iv((10, 45), (60, 90)), "B": iv((20, 70)), "C": iv((30, 40), (55, 80))}
    rev = dict(reversed(list(lists.items())))
    assert spans(combine_events(lists)) == spans(combine_events(rev))


def test_members_provenance():
    a = iv((10, 45), (60, 90))
    b = iv((20, 70))
    res = combine_events({"A": a, "B": b})
    assert res[0].members == {"A": (a[0],), "B": (b[0],)}
    assert res[1].members == {"A": (a[1],), "B": (b[0],)}
    assert list(res[0].members) == ["A", "B"]


def test_bad_event_raises():
    with pytest.raises(ValueError):
        combine_events({"A": [(T0 + 10, T0 + 5)]})
    with pytest.raises(TypeError):
        combine_events({"A": [T0]})


# --------------------------------------------------------------------------- Q3: touching / zero length

def test_touching_endpoints_kept_by_default():
    res = combine_events({"A": iv((0, 10)), "B": iv((10, 20))})
    assert spans(res) == [(10, 10)]
    assert res[0].duration == 0


def test_min_duration_drops_zero_length():
    res = combine_events({"A": iv((0, 10)), "B": iv((10, 20))}, min_duration=0.1)
    assert res == []


def test_zero_length_event():
    res = combine_events({"A": iv((5, 5)), "B": iv((0, 10))})
    assert spans(res) == [(5, 5)]


def test_touching_within_one_list_merges():
    res = combine_events({"A": iv((0, 10), (10, 20))})
    assert spans(res) == [(0, 20)]


# --------------------------------------------------------------------------- Q1: padding

def test_symmetric_pad_bridges_gap():
    lists = {"A": iv((0, 10)), "B": iv((15, 25))}
    assert combine_events(lists) == []
    assert spans(combine_events(lists, pad_before=3.0, pad_after=3.0)) == [(12, 13)]


def test_asymmetric_per_label_pad():
    lists = {"A": iv((0, 10)), "B": iv((15, 25))}
    res = combine_events(lists, pad_after={"A": 8.0})          # A -> [0, 18]
    assert spans(res) == [(15, 18)]
    res = combine_events(lists, pad_before={"B": 8.0})         # B -> [7, 25]
    assert spans(res) == [(7, 10)]
    res = combine_events(lists, pad_before={"A": 8.0})         # wrong side: no match
    assert res == []


def test_pad_fuses_neighbours_within_list():
    res = combine_events({"A": iv((0, 10), (14, 20))}, pad_after=2.0, pad_before=2.0)
    assert spans(res) == [(-2, 22)]
    assert len(res[0].members["A"]) == 2


def test_negative_pad_raises():
    with pytest.raises(ValueError):
        combine_events({"A": iv((0, 10))}, pad_before=-1.0)
    with pytest.raises(ValueError):
        combine_events({"A": iv((0, 10))}, pad_after={"A": -1.0})


def test_clip_to_unpadded():
    # A is padded forward 15 s so it reaches B; without clipping the result is
    # the padded overlap, with clipping it is limited to real member times.
    lists = {"A": iv((0, 10)), "B": iv((20, 30))}
    assert spans(combine_events(lists, pad_after={"A": 15.0})) == [(20, 25)]
    # hull of members = [0, 30], so [20, 25] survives unchanged
    assert spans(combine_events(lists, pad_after={"A": 15.0}, clip_to_unpadded=True)) == [(20, 25)]

    # both padded past their real end: overlap [0, 30] clipped back to [0, 10]
    lists = {"A": iv((0, 10)), "B": iv((0, 10))}
    assert spans(combine_events(lists, pad_after=20.0)) == [(0, 30)]
    assert spans(combine_events(lists, pad_after=20.0, clip_to_unpadded=True)) == [(0, 10)]

    # padding before: overlap [-20, 10] clipped to [0, 10]
    assert spans(combine_events(lists, pad_before=20.0, clip_to_unpadded=True)) == [(0, 10)]


# --------------------------------------------------------------------------- Q2: span

def test_union_span():
    res = combine_events({"A": iv((0, 30)), "B": iv((20, 50))}, span="union")
    assert spans(res) == [(0, 50)]


def test_union_spans_merge_when_overlapping():
    # long B event matches two A events -> two fragments with the same union span
    res = combine_events({"A": iv((0, 10), (20, 30)), "B": iv((5, 25))}, span="union")
    assert spans(res) == [(0, 30)]
    assert len(res[0].members["A"]) == 2
    assert len(res[0].members["B"]) == 1


def test_bad_span_raises():
    with pytest.raises(ValueError):
        combine_events({"A": iv((0, 1))}, span="hull")


# --------------------------------------------------------------------------- Q4: NOT

def test_and_not():
    res = combine_events({"A": iv((10, 45), (60, 90)), "gap": iv((65, 75))},
                         negate={"gap"}, domain=(T0, T0 + 100))
    assert spans(res) == [(10, 45), (60, 65), (75, 90)]
    assert res[1].members["gap"] == ()


def test_not_boundaries_are_open():
    # B exactly equals the excluded interval: no zero-length slivers at 40 or 50
    res = combine_events({"B": iv((40, 50)), "X": iv((40, 50))},
                         negate={"X"}, domain=(T0, T0 + 100))
    assert res == []
    # A touches X only at its boundary instant
    res = combine_events({"A": iv((30, 40)), "X": iv((40, 50))},
                         negate={"X"}, domain=(T0, T0 + 100))
    assert spans(res) == [(30, 40)]
    assert res[0].t_stop == T0 + 40       # value reported; boundary is open in theory


def test_not_alone_is_complement():
    res = combine_events({"X": iv((10, 20), (50, 60))}, negate={"X"}, domain=(T0, T0 + 100))
    assert spans(res) == [(0, 10), (20, 50), (60, 100)]


def test_not_covering_domain_start_and_end():
    res = combine_events({"X": iv((-5, 10), (90, 120))}, negate={"X"}, domain=(T0, T0 + 100))
    assert spans(res) == [(10, 90)]


def test_not_with_empty_list_is_whole_domain():
    res = combine_events({"A": iv((10, 20)), "X": []}, negate={"X"}, domain=(T0, T0 + 100))
    assert spans(res) == [(10, 20)]


def test_not_pad_widens_exclusion():
    res = combine_events({"A": iv((0, 100)), "gap": iv((40, 50))}, negate={"gap"},
                         domain=(T0, T0 + 100), pad_before={"gap": 5}, pad_after={"gap": 10})
    assert spans(res) == [(0, 35), (60, 100)]


def test_not_requires_domain_and_known_label():
    with pytest.raises(ValueError):
        combine_events({"A": iv((0, 1)), "X": iv((0, 1))}, negate={"X"})
    with pytest.raises(ValueError):
        combine_events({"A": iv((0, 1))}, negate={"Y"}, domain=(T0, T0 + 1))


def test_domain_accepts_time_array_and_clips():
    t = T0 + np.arange(0, 51, 1.0)
    res = combine_events({"A": iv((-10, 20), (40, 80))}, domain=t)
    assert spans(res) == [(0, 20), (40, 50)]


# --------------------------------------------------------------------------- real event types

def _signals():
    dt = 4.5
    N = 2000
    t = np.arange(N) * dt + T0
    rng = np.random.default_rng(0)
    v = np.zeros(N)
    v[100:200] = 150.0
    v[200:280] = -80.0
    v[500:560] = -60.0
    v[560:620] = 50.0
    v += rng.normal(0, 1.0, N)
    curv = rng.normal(0.002, 0.0005, N)
    curv[150:260] += 0.02        # overlaps reversal 1 only
    bz = np.zeros(N)
    bz[110:210] = 30.0
    bz[210:290] = -15.0
    bz += rng.normal(0, 0.2, N)
    return t, v, curv, bz


def test_mixed_event_types():
    t, v, curv, bz = _signals()
    latch = find_latches(t, curv, 0.01, "above", min_samples=5)
    revs = find_reversals(t, v, min_swing=100.0, min_phase_samples=5)
    coinc = find_coincident_reversals(t, v, bz, min_swing1=100.0, min_swing2=20.0,
                                      coincidence_window=120.0, min_phase_samples=5)
    assert len(latch) == 1 and len(revs) == 2 and len(coinc) == 1

    res = combine_events({"curv": latch, "rev": revs, "coinc": coinc})
    assert len(res) == 1
    ev = res[0]
    assert ev.t_start == pytest.approx(max(latch[0].t_start, revs[0].t_start, coinc[0].t_start))
    assert ev.t_stop == pytest.approx(min(latch[0].t_stop, revs[0].t_stop, coinc[0].t_stop))
    assert ev.members["rev"] == (revs[0],)

    df = combined_to_dataframe(res)
    assert {"curv_n", "curv_peak", "rev_swing", "coinc_swing", "t_start_iso"} <= set(df.columns)

    i0, i1 = to_index_range(ev, t)
    assert t[i0] >= ev.t_start and t[i1] <= ev.t_stop


def test_to_index_range_none_between_samples():
    t = T0 + np.array([0.0, 10.0, 20.0])
    from sw_events.combine import CombinedEvent
    assert to_index_range(CombinedEvent(T0 + 2, T0 + 8, 6, {}), t) is None
