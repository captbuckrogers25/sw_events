#!/usr/bin/env python3
"""
Annotated diagram of how sw_events.reversal.find_reversals reads a signal,
and how a reversal is then combined with a latch condition.

Every marked time and value comes from running the real code on the
synthetic signal, so the figure stays true to the implementation.

    python3 examples/reversal_anatomy.py [out.pdf]     # default reversal_anatomy.pdf
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sw_events import combine_events, find_latches, find_reversals
from sw_events.runner import _keep_containing_zero

OUT = sys.argv[1] if len(sys.argv) > 1 else "reversal_anatomy.pdf"

# ---------------------------------------------------------------------------
# Synthetic v_perp_x, 1 s cadence
# ---------------------------------------------------------------------------
H = 30.0            # hysteresis: each phase must pass +/-H to arm
MIN_SWING = 100.0
MAX_GAP = 60.0

t = np.arange(0.0, 300.0, 1.0)
rng = np.random.default_rng(7)


def bump(center, width, amp):
    return amp * np.exp(-0.5 * ((t - center) / width) ** 2)


v = (bump(35, 4, 22)            # small positive blip: never passes +H, ignored
     + bump(100, 14, -125)      # negative phase
     + bump(140, 3, 18)         # wobble across zero inside the band
     + bump(190, 18, 240))      # positive phase (larger: asymmetric)
v += rng.normal(0, 3, t.size)

# ---------------------------------------------------------------------------
# What the code finds
# ---------------------------------------------------------------------------
(rev,) = find_reversals(t, v, min_swing=MIN_SWING, hysteresis=H, max_crossing_gap=MAX_GAP)
# the two phases, built exactly as find_reversals builds them
pos = find_latches(t, v, H, "above", release_threshold=0.0)
neg = find_latches(t, v, -H, "below", release_threshold=0.0)
(ph_neg,) = [e for e in neg if rev.t_start <= e.t_start <= rev.t_stop]
(ph_pos,) = [e for e in pos if rev.t_start <= e.t_start <= rev.t_stop]
first, second = sorted((ph_neg, ph_pos), key=lambda e: e.t_start)

# the earliest zero crossing, as stored by find_reversals
t_zc = rev.t_zero

# a latch (e.g. beta_i > 0.8) that turns on after the negative peak
latch = [(115.0, 270.0)]
(comb,) = combine_events({"vx_rev": [rev], "beta": latch})           # anchor='span'
(comb_zero,) = _keep_containing_zero(combine_events({"beta": latch}),  # anchor='zero'
                                     {"vx_rev": [rev], "beta": latch}, ["vx_rev"])

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
C_NEG, C_POS, C_GAP = "#3b6fb6", "#c0392b", "#7f7f7f"
fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [3.2, 1.35], "hspace": 0.08})

# --- top: the signal ---------------------------------------------------------
ax.axhspan(-H, H, color="0.92", zorder=0)
ax.axhline(0, color="k", lw=0.8)
for y in (H, -H):
    ax.axhline(y, color="0.45", lw=0.8, ls="--")
ax.text(3, H + 4, f"+h = +{H:g}", fontsize=8.5, color="0.3")
ax.text(3, -H - 12, f"−h = −{H:g}", fontsize=8.5, color="0.3")
ax.text(3, -H + 4, "hysteresis band", fontsize=8, color="0.45", style="italic")

ax.axvspan(ph_neg.t_start, ph_neg.t_stop, color=C_NEG, alpha=0.13, lw=0)
ax.axvspan(ph_pos.t_start, ph_pos.t_stop, color=C_POS, alpha=0.13, lw=0)
ax.axvspan(first.t_stop, second.t_start, facecolor="none", edgecolor=C_GAP,
           hatch="///", lw=0, alpha=0.6)
ax.plot(t, v, color="k", lw=1.1, zorder=3)

# arm and release points
for ph, c, lab in ((ph_neg, C_NEG, "neg"), (ph_pos, C_POS, "pos")):
    i0, i1 = ph.i_start, ph.i_stop
    ax.plot(t[i0], v[i0], "o", ms=7, mfc="white", mec=c, mew=2, zorder=5)
    ax.plot(t[i1], v[i1], "s", ms=6, mfc="white", mec=c, mew=2, zorder=5)
ax.annotate("arm: first sample\nbeyond −h", (t[ph_neg.i_start], v[ph_neg.i_start]),
            xytext=(42, -95), fontsize=8.5, color=C_NEG,
            arrowprops=dict(arrowstyle="->", color=C_NEG))
ax.annotate("release: last sample\nbefore v returns to 0", (t[ph_neg.i_stop], v[ph_neg.i_stop]),
            xytext=(138, -122), fontsize=8.5, color=C_NEG,
            arrowprops=dict(arrowstyle="->", color=C_NEG))
ax.annotate("arm: first sample\nabove +h", (t[ph_pos.i_start], v[ph_pos.i_start]),
            xytext=(122, 95), fontsize=8.5, color=C_POS,
            arrowprops=dict(arrowstyle="->", color=C_POS))
ax.annotate("release: last sample\nbefore v returns to 0", (t[ph_pos.i_stop], v[ph_pos.i_stop]),
            xytext=(236, 60), fontsize=8.5, color=C_POS,
            arrowprops=dict(arrowstyle="->", color=C_POS))

# peaks and swing
ax.plot(rev.t_peak_negative, rev.peak_negative, "v", ms=9, color=C_NEG, zorder=6)
ax.plot(rev.t_peak_positive, rev.peak_positive, "^", ms=9, color=C_POS, zorder=6)
ax.annotate(f"peak_negative = {rev.peak_negative:.0f}\n(t_peak_negative)",
            (rev.t_peak_negative, rev.peak_negative), xytext=(rev.t_peak_negative - 48, rev.peak_negative - 8),
            fontsize=8.5, color=C_NEG, va="center")
ax.annotate(f"peak_positive = {rev.peak_positive:.0f}\n(t_peak_positive)",
            (rev.t_peak_positive, rev.peak_positive), xytext=(rev.t_peak_positive + 8, rev.peak_positive + 4),
            fontsize=8.5, color=C_POS, va="center")
xs = 275
ax.annotate("", (xs, rev.peak_positive), (xs, rev.peak_negative),
            arrowprops=dict(arrowstyle="<->", color="k", lw=1.2))
ax.hlines([rev.peak_positive, rev.peak_negative], [rev.t_peak_positive, rev.t_peak_negative], xs,
          color="0.5", lw=0.6, ls=":")
ax.text(xs - 4, -112,
        f"swing = peak_positive − peak_negative\n= {rev.swing:.0f} ≥ min_swing ({MIN_SWING:g})",
        fontsize=8.5, va="center", ha="right")

# ignored blip and zero crossing
ax.annotate("never passes +h:\nnot a phase, ignored", (35, v[35]), xytext=(8, 75), fontsize=8.5,
            color="0.35", arrowprops=dict(arrowstyle="->", color="0.45"))
ax.plot(t_zc, 0, "D", ms=6, color="k", zorder=6)
ax.annotate("t_zero: earliest zero\ncrossing (interpolated)", (t_zc, 0), xytext=(92, 48),
            fontsize=8.5, ha="center", arrowprops=dict(arrowstyle="->", color="k"))
ax.text(0.5 * (first.t_stop + second.t_start) + 4, -62,
        f"crossing gap\n{second.t_start - first.t_stop:.0f} s ≤ max_crossing_gap ({MAX_GAP:g} s)",
        ha="center", fontsize=8.5, color="0.25",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7"))

# reversal span bracket
ytop = 292
ax.annotate("", (rev.t_start, ytop), (rev.t_stop, ytop),
            arrowprops=dict(arrowstyle="|-|", color="k", lw=1.2, mutation_scale=4))
ax.text(0.5 * (rev.t_start + rev.t_stop), ytop + 9,
        f"ReversalEvent: t_start = first phase arms  →  t_stop = second phase releases   "
        f"({rev.direction}, {rev.duration:.0f} s)", ha="center", fontsize=9)

ax.set_ylim(-160, 320)
ax.set_ylabel(r"$v_{\perp x}$ (km/s)")
ax.set_title(f"find_reversals(t, v, min_swing={MIN_SWING:g}, hysteresis={H:g}, max_crossing_gap={MAX_GAP:g})",
             fontsize=10.5, family="monospace")

# --- bottom: event lists as bars --------------------------------------------
rows = [
    ("negative phase", [(ph_neg.t_start, ph_neg.t_stop)], C_NEG),
    ("positive phase", [(ph_pos.t_start, ph_pos.t_stop)], C_POS),
    ("vx_rev (reversal)", [(rev.t_start, rev.t_stop)], "k"),
    ("beta (a latch)", latch, "#8e44ad"),
    ("AND, anchor='span'", [(comb.t_start, comb.t_stop)], "#e67e22"),
    ("AND, anchor='zero'", [(comb_zero.t_start, comb_zero.t_stop)], "#16a085"),
]
for k, (lab, ivs, c) in enumerate(rows):
    y = len(rows) - 1 - k
    for a, b in ivs:
        bx.barh(y, b - a, left=a, height=0.55, color=c, alpha=0.85 if k != 2 else 0.55)
    bx.text(-3, y, lab, ha="right", va="center", fontsize=9)
bx.set_yticks([])
bx.set_ylim(-0.7, len(rows) - 0.3)
for tp, c in ((rev.t_peak_negative, C_NEG), (rev.t_peak_positive, C_POS)):
    bx.axvline(tp, color=c, lw=1, ls=":")
    ax.axvline(tp, color=c, lw=0.6, ls=":", zorder=1)
bx.axvline(t_zc, color="k", lw=1, ls="--")
bx.text(3, 1.0,
        f"anchor='span': overlap of all lists,\n{comb.t_start:.0f}–{comb.t_stop:.0f} s",
        va="center", fontsize=8.5)
bx.text(3, 0.0,
        f"anchor='zero': latch overlap that\ncontains t_zero, {comb_zero.t_start:.0f}–{comb_zero.t_stop:.0f} s",
        va="center", fontsize=8.5)
bx.set_xlim(0, 300)
bx.set_xlabel("time (s)")
for s_ in ("top", "right", "left"):
    bx.spines[s_].set_visible(False)

fig.text(0.5, 0.005,
         "Phases are latches: arm beyond ±h, release when v returns to 0. Adjacent opposite phases pair if the gap ≤ "
         "max_crossing_gap and the swing ≥ min_swing.\nWhen combined, the reversal is just its [t_start, t_stop] "
         "interval (anchor='span'), or with anchor='zero' a check that t_zero lies inside the other conditions' overlap.",
         ha="center", va="bottom", fontsize=8.5, color="0.25")
fig.subplots_adjust(left=0.13, right=0.97, top=0.95, bottom=0.11)
fig.savefig(OUT)
print(f"wrote {OUT}")
print(f"reversal {rev.direction}: t_start={rev.t_start:.0f} t_stop={rev.t_stop:.0f} "
      f"peaks {rev.peak_negative:.1f} @ {rev.t_peak_negative:.0f} s, {rev.peak_positive:.1f} @ {rev.t_peak_positive:.0f} s, "
      f"swing {rev.swing:.1f}; phases neg {ph_neg.t_start:.0f}-{ph_neg.t_stop:.0f}, pos {ph_pos.t_start:.0f}-{ph_pos.t_stop:.0f}; "
      f"zero crossing {t_zc:.1f}; combined {comb.t_start:.0f}-{comb.t_stop:.0f}")
