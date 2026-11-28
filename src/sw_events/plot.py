#!/usr/bin/env python3
"""
sw_events.plot
==============
Plot an arbitrary time range from a Curvature_Runner CSV, with event
intervals (e.g. sw-combine / run_combine output) shaded on every panel.

Panels (shared time axis), top to bottom:
    1. B_x, B_y, B_z (nT, GSM)       x = blue, y = lime, z = red
    2. beta_i                        log scale, dashed line at 1
    3. kappa_i, kappa_e              log scale, dashed line at 1
                                     ions = forest green, electrons = dark plum
    4. n_i (cm^-3)                   log scale
    5. v_perp_x, v_perp_y, v_perp_z  (km/s, GSE), same colors as B

kappa_s = sqrt(R_c / R_gs) is the curvature parameter (Buechner & Zelenyi
1989) for species s: kappa >> 1 means adiabatic motion, kappa <~ 1 means
strongly non-adiabatic (chaotic) scattering.  R_gi and R_ge are the
runner's ion and electron gyroradii from T_perp and |B|.  Since
R_g ~ sqrt(m T), kappa_e / kappa_i = (m_p T_i / m_e T_e)^(1/4), about 10
for plasma-sheet T_i/T_e ~ 7, so the two traces sit apart on the log axis.

B components: the runner CSV stores b_x/b_y/b_z as the tetrahedron average
of the unit vector b = B/|B|, and |B| as the average magnitude.  The B panel
plots b_i * |B|.  This equals the average B vector when the four spacecraft
see nearly the same field direction, which is the usual case.

Events can be given as any of:
    * a list of CombinedEvent / LatchEvent / ReversalEvent (anything with
      .t_start and .t_stop), e.g. run_combine(...).combined
    * an sw-combine --out CSV path, or that CSV loaded as a DataFrame
      (uses t_start_unix / t_stop_unix, or t_start_iso / t_stop_iso)
    * a list of (start, stop) pairs: Unix seconds, ISO strings or datetimes
    * a dict {label: any of the above}, to shade several lists in different
      colors with a legend (e.g. the combined result plus one latch list)

Attribution: written in November 2026 with the help of Claude, an AI
assistant made by Anthropic, using the model Claude Opus 5.5 (model ID:
claude-opus-5-5), working in Claude Code, to a panel layout and color
scheme specified by the user.

Python
------
    from sw_events.runner import run_combine, LatchSpec, ReversalSpec
    from sw_events.plot import plot_interval, plot_each_event

    csv = '/home/buck/Work/v6.2/CurveGSM_2017-06-15--2017-06-16_v6.2.csv'
    res = run_combine(csv, reversals=[...], latches=[...], min_duration=1.0)

    # one arbitrary window, combined events shaded
    fig, axs = plot_interval(csv, '2017-06-15T01:30', '2017-06-15T02:30',
                             events=res.combined, out='window.png')

    # combined events plus the beta_i latch list on its own
    plot_interval(csv, '2017-06-15T01:30', '2017-06-15T02:30',
                  events={'combined': res.combined,
                          'beta_i > 0.8': res.event_lists['beta_i']})

    # one figure per combined event with 60 s either side
    plot_each_event(csv, res.combined, pad=60, out_dir='event_plots')

    # interactive work: load the CSV once and pass the DataFrame everywhere
    import pandas as pd
    datadf = pd.read_csv(csv, index_col=0)
    res = run_combine(datadf, reversals=[...], latches=[...])
    plot_interval(datadf, '2017-06-15T01:30', '2017-06-15T02:30', events=res.combined)
    plot_each_event(datadf, res.combined, pad=60, out_dir='event_plots', fmt='pdf')

    # every event as one page of a single multi-page PDF, progress every 100
    plot_each_event(datadf, res.combined, pad=60,
                    pdf='~/Work/v6.2/all_events.pdf', progress=100)

Command line
------------
    sw-plot CSV --start 2017-06-15T01:30 --stop 2017-06-15T02:30 \\
        --events combined_2017-06-15.csv --out window.png

    sw-plot CSV --events combined_2017-06-15.csv \\
        --each --pad 60 --out-dir event_plots
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .runner import frame_unix_time, hdf_columns, hdf_key, is_hdf_path
from .latch import iso_to_unix

COMPONENT_COLORS = {"x": "blue", "y": "lime", "z": "red"}
# kappa panel: gnuplot named colors "forest-green" and "orchid4" (a darker
# plum; gnuplot "plum" #dda0dd is too pale to read as a thin line on white)
SPECIES_COLORS = {"i": "#228b22", "e": "#804080"}
EVENT_COLORS = ["tab:orange", "tab:purple", "tab:cyan", "tab:olive", "tab:pink"]

PLOT_COLUMNS = ["b_x", "b_y", "b_z", "|B|", "beta_i", "Rc(km)", "R_gi(km)", "R_ge(km)", "n_i",
                "v_perp_x", "v_perp_y", "v_perp_z"]
OPTIONAL_COLUMNS = {"n_i"}   # not in runner output before v6.3; its panel is left blank

TimeLike = Union[float, int, str, _dt.datetime, np.datetime64, pd.Timestamp]
Interval = Tuple[float, float]


# ---------------------------------------------------------------------------
# Time and interval handling
# ---------------------------------------------------------------------------

def to_unix(t: TimeLike) -> float:
    """Unix seconds from a number, ISO string, datetime or numpy/pandas time (naive = UTC)."""
    if isinstance(t, (int, float, np.integer, np.floating)):
        return float(t)
    if isinstance(t, str):
        try:
            return iso_to_unix(t)
        except ValueError:
            pass  # fall through to pandas for shorter forms like '2017-06-15T01:30'
    ts = pd.Timestamp(t)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.timestamp()


def normalize_intervals(events) -> List[Interval]:
    """Turn any supported event form (see module docstring) into [(start, stop), ...] Unix s."""
    if events is None:
        return []
    if isinstance(events, (str, Path)):
        events = pd.read_csv(events)
    if isinstance(events, pd.DataFrame):
        if {"t_start_unix", "t_stop_unix"} <= set(events.columns):
            return list(zip(events["t_start_unix"].astype(float),
                            events["t_stop_unix"].astype(float)))
        if {"t_start_iso", "t_stop_iso"} <= set(events.columns):
            return [(to_unix(a), to_unix(b))
                    for a, b in zip(events["t_start_iso"], events["t_stop_iso"])]
        # fall back to the first two columns
        return [(to_unix(a), to_unix(b))
                for a, b in events.iloc[:, :2].itertuples(index=False)]
    out = []
    for ev in events:
        if hasattr(ev, "t_start") and hasattr(ev, "t_stop"):
            out.append((float(ev.t_start), float(ev.t_stop)))
        else:
            a, b = ev[0], ev[1]
            out.append((to_unix(a), to_unix(b)))
    return out


def zero_crossing_times(events) -> List[float]:
    """
    Reversal zero-crossing times (``t_zero``) found in an event collection:
    ReversalEvents themselves, or the reversal members of CombinedEvents.
    A dict of collections is searched in full.  Other forms give [].
    """
    if events is None or isinstance(events, (str, Path, pd.DataFrame)):
        return []
    if isinstance(events, dict):
        return sorted({tz for v in events.values() for tz in zero_crossing_times(v)})
    out = set()
    for ev in events:
        if hasattr(ev, "t_zero"):
            out.add(float(ev.t_zero))
        for mem in getattr(ev, "members", {}).values():
            out.update(float(m.t_zero) for m in mem if hasattr(m, "t_zero"))
    return sorted(out)


def _event_groups(events) -> Dict[str, List[Interval]]:
    """{label: intervals}.  A non-dict input becomes one unlabeled group."""
    if isinstance(events, dict):
        return {str(k): normalize_intervals(v) for k, v in events.items()}
    return {"": normalize_intervals(events)}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_window(path: Union[str, Path], t0: float, t1: float,
                columns: Sequence[str] = PLOT_COLUMNS,
                chunksize: int = 200_000) -> pd.DataFrame:
    """
    Read only the rows with t0 <= Time <= t1 (Unix s) and only the needed
    columns from a Curvature_Runner output file.

    * HDF5 (.h5, from Curvature_Runner_v8): a PyTables query reads just the
      window, so this is fast anywhere in a month-long file.
    * CSV: read in chunks, stopping once the window has passed (assumes Time
      is sorted), so a window late in a large file still reads everything
      before it.
    """
    path = Path(path).expanduser()
    if is_hdf_path(path):
        key = hdf_key(path)
        header = hdf_columns(path, key)
    else:
        header = list(pd.read_csv(path, nrows=0).columns)
        time_col = header[0]
        header = header[1:]
    missing = [c for c in columns if c not in header and c not in OPTIONAL_COLUMNS]
    if missing:
        raise KeyError(f"{path}: missing column(s) {missing}")
    columns = [c for c in columns if c in header]

    if is_hdf_path(path):
        df = pd.read_hdf(path, key, where="index >= t0 & index <= t1", columns=columns)
        df.index.name = "Time"
        return df

    parts = []
    for chunk in pd.read_csv(path, usecols=[time_col, *columns], chunksize=chunksize):
        t = chunk[time_col].to_numpy()
        if t[-1] < t0:
            continue
        parts.append(chunk[(t >= t0) & (t <= t1)])
        if t[-1] > t1:
            break
    if not parts:
        return pd.DataFrame(columns=columns)
    df = pd.concat(parts).set_index(time_col)
    df.index.name = "Time"
    return df


def frame_window(df: pd.DataFrame, t0: float, t1: float) -> pd.DataFrame:
    """
    Rows of an in-memory runner DataFrame with t0 <= time <= t1, re-indexed
    by Unix seconds.  Accepts the layouts handled by
    sw_events.runner.frame_unix_time (Unix index, 'Time' column, DatetimeIndex).
    """
    missing = [c for c in PLOT_COLUMNS if c not in df.columns and c not in OPTIONAL_COLUMNS]
    if missing:
        raise KeyError(f"DataFrame: missing column(s) {missing}")
    t = frame_unix_time(df)
    mask = (t >= t0) & (t <= t1)
    out = df.loc[mask].set_axis(pd.Index(t[mask], name="Time"))
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _to_datetime(t) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(t, dtype=float), unit="s")


def _shade(axs, groups: Dict[str, List[Interval]], t0: float, t1: float, alpha: float):
    """Draw event intervals as translucent spans on every axis.  Returns legend handles."""
    import matplotlib.patches as mpatches
    handles = []
    for k, (label, intervals) in enumerate(groups.items()):
        color = EVENT_COLORS[k % len(EVENT_COLORS)]
        shown = [(max(a, t0), min(b, t1)) for a, b in intervals if b >= t0 and a <= t1]
        for a, b in shown:
            if b == a:            # zero-length event: draw a thin line instead
                for ax in axs:
                    ax.axvline(_to_datetime([a])[0], color=color, alpha=min(1, 2 * alpha), lw=1)
                continue
            da, db = _to_datetime([a, b])
            for ax in axs:
                ax.axvspan(da, db, color=color, alpha=alpha, lw=0, zorder=0)
        if label:
            handles.append(mpatches.Patch(color=color, alpha=alpha,
                                          label=f"{label} ({len(shown)})"))
    return handles


def plot_interval(data: Union[str, Path, pd.DataFrame],
                  start: TimeLike, stop: TimeLike,
                  events=None, *,
                  title: Optional[str] = None,
                  alpha: float = 0.25,
                  beta_log: bool = True, kappa_log: bool = True, n_log: bool = True,
                  figsize=(10.5, 9.0),
                  mark_zero: bool = True,
                  out: Optional[Union[str, Path]] = None,
                  show: bool = False):
    """
    Plot B, beta_i, kappa_i and kappa_e, n_i and v_perp for [start, stop] with
    events shaded.  beta_log / kappa_log / n_log choose log or linear y for
    the three scalar panels.

    data    Curvature_Runner CSV or v8 .h5 path, or the file already loaded as a
            DataFrame (pd.read_csv(path, index_col=0), or from load_window).
            A DataFrame is only sliced, so repeated plots are fast.
    start, stop
            Unix s, ISO string, datetime, ...
    events  See the module docstring.  Events overlapping the window are
            clipped to it.
    mark_zero
            Draw a dashed line at each reversal zero crossing (``t_zero``)
            carried by the events, i.e. ReversalEvents or CombinedEvents
            with reversal members.  Default True.
    out     Save the figure here (format from the extension).  Returns
            (fig, axs); the figure is closed after saving unless show=True.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    t0, t1 = to_unix(start), to_unix(stop)
    if t1 <= t0:
        raise ValueError("stop must be after start")
    if isinstance(data, pd.DataFrame):
        df = frame_window(data, t0, t1)
    else:
        df = load_window(data, t0, t1)
    if df.empty:
        raise ValueError(f"No samples between {_to_datetime([t0])[0]} and {_to_datetime([t1])[0]}")

    x = _to_datetime(df.index)
    fig, axs = plt.subplots(5, 1, sharex=True, figsize=figsize,
                            gridspec_kw={"hspace": 0.08})

    # 1. B components in nT
    ax = axs[0]
    for c, color in COMPONENT_COLORS.items():
        ax.plot(x, df[f"b_{c}"] * df["|B|"], color=color, lw=0.8, label=f"$B_{c}$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("B GSM (nT)")
    ax.legend(loc="upper right", ncol=3, fontsize="small")

    # 2. beta_i
    ax = axs[1]
    ax.plot(x, df["beta_i"], color="k", lw=0.8)
    if beta_log:
        ax.set_yscale("log")
    ax.axhline(1, color="gray", lw=0.5, ls="--")
    ax.set_ylabel(r"$\beta_i$")

    # 3. curvature parameter kappa_s = sqrt(R_c / R_gs), ions and electrons
    ax = axs[2]
    for sp in ("i", "e"):
        ax.plot(x, np.sqrt(df["Rc(km)"] / df[f"R_g{sp}(km)"]), color=SPECIES_COLORS[sp],
                lw=0.8, label=rf"$\kappa_{sp}$")
    if kappa_log:
        ax.set_yscale("log")
    ax.axhline(1, color="gray", lw=0.5, ls="--")
    ax.set_ylabel(r"$\kappa = \sqrt{R_c / R_g}$")
    ax.legend(loc="upper right", ncol=2, fontsize="small")

    # 4. ion density
    ax = axs[3]
    if "n_i" in df:
        ax.plot(x, df["n_i"], color="k", lw=0.8)
        if n_log:
            ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "n_i not in this file (runner output before v6.3)",
                transform=ax.transAxes, ha="center", va="center", color="gray")
    ax.set_ylabel(r"$n_i$ (cm$^{-3}$)")

    # 5. v_perp components
    ax = axs[4]
    for c, color in COMPONENT_COLORS.items():
        ax.plot(x, df[f"v_perp_{c}"], color=color, lw=0.8, label=rf"$V_{{\perp {c}}}$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel(r"$V_{\perp i}$ GSE (km/s)")
    ax.legend(loc="upper right", ncol=3, fontsize="small")

    handles = _shade(axs, _event_groups(events), t0, t1, alpha)
    if mark_zero:
        import matplotlib.lines as mlines
        zeros = [tz for tz in zero_crossing_times(events) if t0 <= tz <= t1]
        for dz in _to_datetime(zeros):
            for ax in axs:
                ax.axvline(dz, color="k", lw=0.9, ls="--", alpha=0.7, zorder=1)
        if zeros:
            handles.append(mlines.Line2D([], [], color="k", lw=0.9, ls="--", alpha=0.7,
                                         label=f"reversal t_zero ({len(zeros)})"))
    if handles:
        # keep the B-component legend when adding a second one for the events
        axs[0].add_artist(axs[0].get_legend())
        axs[0].legend(handles=handles, loc="upper left", fontsize="small", framealpha=0.8)

    axs[-1].set_xlim(_to_datetime([t0, t1]))
    loc = mdates.AutoDateLocator()
    axs[-1].xaxis.set_major_locator(loc)
    axs[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axs[-1].set_xlabel("UTC")
    if title is None:
        title = f"{_to_datetime([t0])[0]:%Y-%m-%d %H:%M:%S} – {_to_datetime([t1])[0]:%Y-%m-%d %H:%M:%S} UTC"
    axs[0].set_title(title)
    fig.align_ylabels(axs)

    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    elif out:
        plt.close(fig)
    return fig, axs


def plot_each_event(data: Union[str, Path, pd.DataFrame], events, *, pad: float = 60.0,
                    out_dir: Union[str, Path] = ".", fmt: str = "png",
                    pdf: Optional[Union[str, Path]] = None,
                    context=None, progress: int = 0, **kwargs) -> List[Path]:
    """
    One figure per event, covering [t_start - pad, t_stop + pad].

    ``data`` is a CSV / .h5 path or an already-loaded DataFrame (see
    plot_interval).  A file is read once, for the span of all events, then
    each figure is cut from that.  A DataFrame is not copied: each event's
    window is found by binary search on its (sorted) time axis, so a whole
    season in memory is fine.  ``context`` (default: the same events) is
    what gets shaded, so you can shade a dict of lists while stepping
    through one.

    pdf       If given, write every figure as one page of this multi-page
              PDF instead of separate files (out_dir and fmt are then
              ignored) and return [pdf].  Pages are written as they are
              made, so memory stays flat for thousands of events.
    progress  Print a progress line every this many events (0 = quiet).

    Returns the list of files written.
    """
    import matplotlib.pyplot as plt

    intervals = normalize_intervals(events)
    if not intervals:
        return []
    shade = events if context is None else context
    lo = min(a for a, _ in intervals) - pad
    hi = max(b for _, b in intervals) + pad
    if isinstance(data, pd.DataFrame):
        df = data
        t = frame_unix_time(df)
        if not pd.Index(t).is_monotonic_increasing:   # unsorted: one masked copy
            df = frame_window(df, lo, hi)
            t = df.index.to_numpy(dtype=float)
    else:
        df = load_window(data, lo, hi)
        t = df.index.to_numpy(dtype=float)

    kwargs.pop("out", None)
    show = kwargs.pop("show", False)
    n = len(intervals)
    paths: List[Path] = []
    pages = None
    if pdf is not None:
        from matplotlib.backends.backend_pdf import PdfPages
        pdf = Path(pdf).expanduser()
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pages = PdfPages(pdf)
    else:
        out_dir = Path(out_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
    width = max(3, len(str(n)))
    try:
        for k, (a, b) in enumerate(intervals, 1):
            i0 = int(np.searchsorted(t, a - pad, side="left"))
            i1 = int(np.searchsorted(t, b + pad, side="right"))
            win = df.iloc[i0:i1]
            start = _to_datetime([a])[0]
            title = (f"Event {k}/{n}: {start:%Y-%m-%d %H:%M:%S.%f}"[:-3]
                     + f" UTC, {b - a:.2f} s")
            if pages is not None:
                fig, _ = plot_interval(win, a - pad, b + pad, shade, title=title,
                                       show=False, **kwargs)
                pages.savefig(fig, bbox_inches="tight")
                plt.close(fig)
            else:
                path = out_dir / f"event_{k:0{width}d}_{start:%Y-%m-%dT%H%M%S}.{fmt}"
                plot_interval(win, a - pad, b + pad, shade, title=title,
                              out=path, show=show, **kwargs)
                paths.append(path)
            if progress and (k % progress == 0 or k == n):
                print(f"  {k}/{n} events plotted", flush=True)
    finally:
        if pages is not None:
            d = pages.infodict()
            d["Title"] = f"{n} events, {_to_datetime([lo + pad])[0]:%Y-%m-%d} to {_to_datetime([hi - pad])[0]:%Y-%m-%d}"
            d["Creator"] = "sw_events.plot.plot_each_event"
            pages.close()
    if pages is not None:
        paths = [pdf]
    return paths


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="sw-plot",
        description="Plot B, beta_i, kappa_i/kappa_e, n_i and v_perp from a Curvature_Runner CSV "
                    "with event intervals shaded.  See the module docstring.")
    p.add_argument("csv", help="Curvature_Runner CSV")
    p.add_argument("--start", help="window start (ISO or Unix s)")
    p.add_argument("--stop", help="window stop (ISO or Unix s)")
    p.add_argument("--events", action="append", default=[], metavar="[LABEL=]FILE.csv",
                   help="sw-combine --out CSV to shade; repeat for several lists")
    p.add_argument("--each", action="store_true",
                   help="one figure per event in the first --events file")
    p.add_argument("--pad", type=float, default=60.0, help="seconds either side with --each")
    p.add_argument("--out", help="output file for a single window (default: show)")
    p.add_argument("--out-dir", default=".", help="output directory with --each")
    p.add_argument("--pdf", help="with --each: write all events as pages of this one PDF")
    p.add_argument("--alpha", type=float, default=0.25, help="shading opacity")
    p.add_argument("--linear", action="store_true", help="linear y for beta_i, kappa and n_i")
    args = p.parse_args(argv)

    groups = {}
    for spec in args.events:
        label, _, path = spec.rpartition("=") if "=" in spec else (Path(spec).stem, "", spec)
        groups[label] = path
    events = groups if len(groups) > 1 else (next(iter(groups.values())) if groups else None)
    opts = dict(alpha=args.alpha, beta_log=not args.linear, kappa_log=not args.linear,
                n_log=not args.linear)

    if args.each:
        if not groups:
            p.error("--each needs --events")
        first = next(iter(groups.values()))
        paths = plot_each_event(args.csv, first, pad=args.pad, out_dir=args.out_dir,
                                pdf=args.pdf, context=events, progress=100, **opts)
        if args.pdf:
            print(f"Wrote {len(normalize_intervals(first))} page(s) to {args.pdf}")
        else:
            print(f"Wrote {len(paths)} figure(s) to {args.out_dir}")
        return 0

    if not (args.start and args.stop):
        p.error("give --start and --stop (or --each)")
    plot_interval(args.csv, args.start, args.stop, events,
                  out=args.out, show=not args.out, **opts)
    if args.out:
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
