#!/usr/bin/env python3
"""
sw_events.runner
================
Find the times in a Curvature_Runner CSV when several conditions are all True
at once, using the boolean-AND event combiner in ``sw_events.combine``.

Each condition becomes its own event list:

* **Reversals** (``sw_events.reversal.find_reversals``): a signed channel that
  crosses zero with at least a minimum peak-to-peak swing, e.g. v_perp_x.
* **Latches** (``sw_events.latch.find_latches``): a channel above / below / between
  / outside a threshold, e.g. beta_i > 0.8 or b_x^2 < 0.25.

The lists are then intersected with ``sw_events.combine.combine_events``:

    reversal AND latch_1 AND latch_2 AND ... AND NOT data_gap

By default, stretches where any channel used is NaN are treated as data gaps
and excluded with NOT, so no combined event covers missing data.

The runner can be used from the command line or imported from Python.
Both forms take the same settings.

Attribution: written in November 2026 with the help of Claude, an AI
assistant made by Anthropic, using the model Claude Opus 5.5 (model ID:
claude-opus-5-5), working in Claude Code.  Design decisions were reviewed
and approved by the user.

Related files
-------------
sw_events.latch           threshold latch detector (find_latches)
sw_events.reversal        zero-crossing reversal detector (find_reversals)
sw_events.combine         AND / NOT combiner (combine_events)
docs/combine_design.md    design notes and decisions for the combiner
tests/test_runner.py, tests/test_combine.py


Sample call (command line)
--------------------------
This reproduces the 2017-06-15 test run: v_perp_x reversals with a swing of
at least 100 km/s, AND beta_i > 0.8, AND b_x^2 < 0.25 (b_x is the unit-vector
component, so |b_x| < 0.5).  Latch intervals shorter than 1 s are dropped,
latch intervals separated by 1 s or less are merged, and combined events
shorter than 1 s are dropped.

    sw-combine \\
        /home/buck/Work/v6.2/CurveGSM_2017-06-15--2017-06-16_v6.2.csv \\
        --reversal vx_rev=v_perp_x:min_swing=100 \\
        --latch    beta_i=beta_i:above:0.8 \\
        --latch    bx2=b_x^2:below:0.25 \\
        --latch-min-duration 1.0 --latch-max-gap 1.0 \\
        --min-duration 1.0 \\
        --out combined_2017-06-15.csv

Output (takes ~7 s, most of it reading the 616 MB CSV):

    Loaded 972,706 samples: 2017-06-15T00:00:06 to 2017-06-15T23:59:59
    Data gaps (NaN in any used channel): 69, total 1566.3 s

    Event lists
      vx_rev  reversal  v_perp_x  swing >= 100                  5 events
      beta_i  latch     beta_i    above 0.8                    20 events
      bx2     latch     b_x^2     below 0.25                   30 events
      gap     NOT       NaN       in v_perp_x, beta_i, b_x     69 events

    ============================================================================
      vx_rev AND beta_i AND bx2 AND NOT gap  —  12 event(s)
      conditions: vx_rev AND beta_i AND bx2 AND NOT gap
    ============================================================================
         #  Start (UTC)                 Stop (UTC)                     Dur (s)
      ----  --------------------------  --------------------------  ----------
         1  2017-06-15T01:36:38.108160  2017-06-15T01:37:22.108688       44.00
         2  2017-06-15T01:41:19.674040  2017-06-15T01:41:25.049104        5.38
         3  2017-06-15T01:41:53.299444  2017-06-15T01:43:32.050629       98.75
         4  2017-06-15T02:14:37.823029  2017-06-15T02:14:57.135761       19.31
         5  2017-06-15T02:15:14.323467  2017-06-15T02:15:20.636043        6.31
         6  2017-06-15T02:16:58.887222  2017-06-15T02:17:29.200086       30.31
         7  2017-06-15T02:17:46.950299  2017-06-15T02:17:50.825346        3.88
         8  2017-06-15T02:17:53.450377  2017-06-15T02:17:56.637916        3.19
         9  2017-06-15T02:18:02.575487  2017-06-15T02:18:04.825514        2.25
        10  2017-06-15T02:18:25.450762  2017-06-15T02:18:32.888351        7.44
        11  2017-06-15T02:18:37.013400  2017-06-15T02:19:00.701185       23.69
        12  2017-06-15T02:19:07.513767  2017-06-15T02:19:18.138894       10.63
    ============================================================================

    Wrote 12 rows to combined_2017-06-15.csv

Sample call (Python)
--------------------
The same run from Python.  ``run_combine`` returns the combined events and
the individual event lists, so you can inspect members (e.g. the reversal
swing behind each combined event) without rerunning anything.

    from sw_events.runner import run_combine, LatchSpec, ReversalSpec
    from sw_events.combine import print_combined, combined_to_dataframe

    result = run_combine(
        '/home/buck/Work/v6.2/CurveGSM_2017-06-15--2017-06-16_v6.2.csv',
        reversals=[ReversalSpec('vx_rev', 'v_perp_x', min_swing=100.0)],
        latches=[
            LatchSpec('beta_i', 'beta_i', 'above', 0.8),
            LatchSpec('bx2',    'b_x',    'below', 0.25, transform='square'),
        ],
        latch_min_duration=1.0,
        latch_max_gap=1.0,
        min_duration=1.0,
    )
    print_combined(result.combined)
    df = combined_to_dataframe(result.combined)    # one row per combined event
    result.event_lists['vx_rev']                   # the 5 ReversalEvents
    result.combined[0].members['vx_rev'][0].swing  # 114.6 km/s

To try several settings without re-reading a large CSV each time, load it
once and pass the DataFrame instead of the path:

    import pandas as pd
    datadf = pd.read_csv(csv_path, index_col=0)    # Unix-second index
    result = run_combine(datadf, latches=[...], ...)


Specifying conditions on the command line
-----------------------------------------
Every option that takes a spec can be repeated, once per condition.  Each
label must be unique; it names the event list in the output and the CSV
column prefixes (``<label>_n``, ``<label>_peak``, ``<label>_swing``).

--reversal LABEL=COLUMN[:key=value ...]
    Keys (all optional; defaults are those of find_reversals):
      min_swing           minimum peak-to-peak swing (default 100)
      hysteresis          arm margin around zero (default 0)
      max_crossing_gap    max seconds between the two phases (default 60)
      min_phase_duration  drop phases shorter than this, seconds (default 0)
      min_phase_samples   drop phases with fewer samples (default 1)
      anchor              span (default): AND the reversal's [t_start, t_stop];
                          zero: keep only combined events that contain the
                          reversal's earliest zero crossing (t_zero)
    Example:  --reversal vx_rev=v_perp_x:min_swing=100:hysteresis=5
              --reversal vx_rev=v_perp_x:min_swing=100:anchor=zero

--latch LABEL=COLUMN:MODE:THRESHOLD[:key=value ...]
    MODE is above | below | between | outside (see sw_events.latch).
    Keys (all optional):
      upper               upper bound; required for between / outside
      release             release threshold for hysteresis
      min_duration        overrides --latch-min-duration for this latch
      max_gap             overrides --latch-max-gap for this latch
      min_samples         minimum samples per event (default 1)
      nan                 release | hold; overrides --latch-nan
    Examples:  --latch beta_i=beta_i:above:0.8
               --latch bx2=b_x^2:below:0.25
               --latch bz_band=b_z:between:-0.3:upper=0.3
               --latch hiB=|B|:above:20:release=18

    COLUMN transforms.  A column can be transformed before the threshold is
    applied:
      b_x^2        square the column
      abs(b_x)     absolute value of the column
    Column names are matched exactly, so names that contain pipes or
    parentheses, such as '|B|' or 'R_gi(km)', work as-is.  Quote them in the
    shell: --latch "hiB=|B|:above:20".

--pad-before [LABEL=]SECONDS, --pad-after [LABEL=]SECONDS
    Widen events before matching (see sw_events.combine).  Without a label the
    value applies to every list, including the data-gap list (where it widens
    the excluded region); with a label it applies to that list only.
    Repeatable.  Example: --pad-before vx_rev=30 --pad-after vx_rev=10

Run ``sw-combine --help`` for the full option list.


Notes and caveats
-----------------
* Time is the CSV's first (index) column, Unix seconds, as written by
  Curvature_Runner_v6.
* NaN in a latch's column releases the latch by default (--latch-nan
  release; ``latch_nan_policy='release'``), so a latch event stops at the
  last valid sample before a gap, its duration never includes gap time, and
  latch min_duration is judged on valid data only.  NaN never arms a latch.
  --latch-nan hold (or ``nan=hold`` on one latch) restores the old
  behaviour, where the latch keeps its state through NaN and its events
  can run across a gap.
* Independently of that, the default NOT-gap condition removes every NaN
  stretch in any used column from the combined result, so a NaN in one
  column also excludes that time for the other conditions.  Reversals do
  not stop at NaN, so this is what keeps them out of gaps.  Use
  --keep-gaps to turn it off.
* Where the NOT-gap condition is what cuts a combined event (a reversal,
  a held latch, or a NaN in another condition's column), the reported
  t_stop (or t_start) is the time of the gap's first (or last) NaN sample,
  not the last valid sample.  The gap is an open boundary, so the NaN
  sample itself is not included.  This changes the reported time by at
  most one sample period.  A latch released by NaN ends on its last valid
  sample instead.
* ``max_gap`` merging can join released latch pieces back together across
  a short gap; the NOT-gap condition still removes the gap itself.
* Latch ``min_duration`` and ``max_gap`` apply to each latch list before
  combining.  ``--min-duration`` applies to the combined events.  A 1 s
  minimum on each latch does not guarantee 1 s combined events, because two
  latches can overlap for less than that; use --min-duration for that.
* ``--span union`` reports the full span of every member event.  A long
  background condition (e.g. beta_i high for hours) then makes the union
  very long; the default intersection span is usually what you want.
* Only the columns the conditions use are read from the CSV, which keeps
  memory and load time down on the month-long files.


Attribution
-----------
Written in November 2026 with the help of Claude, an AI assistant made by
Anthropic, using the model Claude Opus 5.5 (model ID: claude-opus-5-5),
working in Claude Code.  Claude also wrote sw_events.combine and the tests
listed above.  Design decisions were reviewed and approved by the user.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .combine import (
    CombinedEvent,
    combine_events,
    combined_to_dataframe,
    print_combined,
)
from .latch import find_latches, print_events, unix_to_iso
from .reversal import find_reversals, print_reversals

GAP_LABEL = "gap"
ANCHORS = ("span", "zero")
_TRANSFORMS = ("square", "abs", None)


# ---------------------------------------------------------------------------
# Condition specifications
# ---------------------------------------------------------------------------

@dataclass
class ReversalSpec:
    """
    One reversal condition: ``find_reversals`` run on one CSV column.

    Attributes
    ----------
    label : str
        Name of this event list in the output.
    column : str
        CSV column holding the signed signal (e.g. 'v_perp_x').
    min_swing, hysteresis, max_crossing_gap, min_phase_duration, min_phase_samples
        Passed straight to ``sw_events.reversal.find_reversals``.
    anchor : {'span', 'zero'}
        How the reversal takes part in the AND.
        'span' (default): the reversal is its [t_start, t_stop] interval
        and is intersected like any other list.
        'zero': the reversal is a check, not an interval.  The other
        conditions are combined without it, and a combined event is kept
        only if it contains the ``t_zero`` (earliest zero crossing) of at
        least one reversal.  The event's times come from the other
        conditions alone; matching reversals are listed in its members.
    """
    label: str
    column: str
    min_swing: float = 100.0
    hysteresis: float = 0.0
    max_crossing_gap: float = 60.0
    min_phase_duration: float = 0.0
    min_phase_samples: int = 1
    anchor: str = "span"

    def __post_init__(self):
        if self.anchor not in ANCHORS:
            raise ValueError(
                f"Reversal '{self.label}': anchor must be 'span' or 'zero'; "
                f"got {self.anchor!r}."
            )

    def describe(self) -> str:
        text = f"swing >= {self.min_swing:g}"
        if self.anchor == "zero":
            text += ", t_zero inside"
        return text


@dataclass
class LatchSpec:
    """
    One threshold condition: ``find_latches`` run on one CSV column.

    Attributes
    ----------
    label : str
        Name of this event list in the output.
    column : str
        CSV column to test (e.g. 'beta_i').
    mode : str
        'above' | 'below' | 'between' | 'outside'.
    threshold : float
        Arm threshold, or the lower bound for 'between' / 'outside'.
    transform : None | 'square' | 'abs'
        Applied to the column before thresholding.  'square' turns
        b_x into b_x^2.
    upper_threshold : float, optional
        Upper bound; required for 'between' / 'outside'.
    release_threshold : float, optional
        Release level for hysteresis (see sw_events.latch).
    min_duration, max_gap : float, optional
        Per-latch values.  None means "use the runner-wide default"
        (``latch_min_duration`` / ``latch_max_gap`` in ``run_combine``).
    min_samples : int
        Minimum samples per event.
    nan_policy : {'release', 'hold'}, optional
        What a NaN sample does to this latch.  None means "use the
        runner-wide default" (``latch_nan_policy`` in ``run_combine``,
        which is 'release').  See sw_events.latch.find_latches.
    """
    label: str
    column: str
    mode: str
    threshold: float
    transform: Optional[str] = None
    upper_threshold: Optional[float] = None
    release_threshold: Optional[float] = None
    min_duration: Optional[float] = None
    max_gap: Optional[float] = None
    min_samples: int = 1
    nan_policy: Optional[str] = None

    def __post_init__(self):
        if self.transform not in _TRANSFORMS:
            raise ValueError(
                f"Latch '{self.label}': transform must be one of "
                f"'square', 'abs' or None; got {self.transform!r}."
            )
        if self.mode not in ("above", "below", "between", "outside"):
            raise ValueError(
                f"Latch '{self.label}': unknown mode '{self.mode}'. "
                "Use above, below, between or outside."
            )
        if self.mode in ("between", "outside") and self.upper_threshold is None:
            raise ValueError(
                f"Latch '{self.label}': mode '{self.mode}' needs an upper "
                "threshold (upper=... on the command line)."
            )
        if self.nan_policy not in (None, "release", "hold"):
            raise ValueError(
                f"Latch '{self.label}': nan_policy must be 'release', 'hold' "
                f"or None; got {self.nan_policy!r}."
            )

    @property
    def expression(self) -> str:
        """The tested quantity as written on the command line, e.g. 'b_x^2'."""
        if self.transform == "square":
            return f"{self.column}^2"
        if self.transform == "abs":
            return f"abs({self.column})"
        return self.column

    def describe(self) -> str:
        if self.mode in ("between", "outside"):
            return f"{self.mode} {self.threshold:g}..{self.upper_threshold:g}"
        return f"{self.mode} {self.threshold:g}"

    def values(self, raw: np.ndarray) -> np.ndarray:
        """Apply the transform to the raw column."""
        if self.transform == "square":
            return raw ** 2
        if self.transform == "abs":
            return np.abs(raw)
        return raw


# ---------------------------------------------------------------------------
# Command-line spec parsing
# ---------------------------------------------------------------------------

def _split_label(spec: str, option: str) -> Tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"{option} '{spec}': expected LABEL=..., e.g. "
                         f"{option} vx_rev=v_perp_x")
    label, rest = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"{option} '{spec}': label is empty.")
    return label, rest


def _parse_keys(parts: Sequence[str], allowed: Dict[str, type], option: str, spec: str) -> dict:
    out = {}
    for part in parts:
        if "=" not in part:
            raise ValueError(f"{option} '{spec}': '{part}' should be key=value.")
        key, val = part.split("=", 1)
        key = key.strip()
        if key not in allowed:
            raise ValueError(f"{option} '{spec}': unknown key '{key}'. "
                             f"Allowed: {', '.join(allowed)}.")
        try:
            out[key] = allowed[key](val)
        except ValueError:
            raise ValueError(f"{option} '{spec}': {key}={val} is not a valid number.")
    return out


def _parse_column(expr: str) -> Tuple[str, Optional[str]]:
    """'b_x^2' -> ('b_x', 'square'); 'abs(b_x)' -> ('b_x', 'abs'); else (expr, None)."""
    if expr.endswith("^2"):
        return expr[:-2], "square"
    if expr.startswith("abs(") and expr.endswith(")"):
        return expr[4:-1], "abs"
    return expr, None


_REVERSAL_KEYS = {
    "min_swing": float, "hysteresis": float, "max_crossing_gap": float,
    "min_phase_duration": float, "min_phase_samples": int, "anchor": str,
}
_LATCH_KEYS = {
    "upper": float, "release": float, "min_duration": float,
    "max_gap": float, "min_samples": int, "nan": str,
}


def parse_reversal_spec(spec: str) -> ReversalSpec:
    """Parse 'LABEL=COLUMN[:key=value...]' into a ReversalSpec."""
    label, rest = _split_label(spec, "--reversal")
    parts = rest.split(":")
    column = parts[0]
    if not column:
        raise ValueError(f"--reversal '{spec}': column is empty.")
    keys = _parse_keys(parts[1:], _REVERSAL_KEYS, "--reversal", spec)
    return ReversalSpec(label, column, **keys)


def parse_latch_spec(spec: str) -> LatchSpec:
    """Parse 'LABEL=COLUMN:MODE:THRESHOLD[:key=value...]' into a LatchSpec."""
    label, rest = _split_label(spec, "--latch")
    parts = rest.split(":")
    if len(parts) < 3:
        raise ValueError(f"--latch '{spec}': expected LABEL=COLUMN:MODE:THRESHOLD, "
                         "e.g. --latch beta_i=beta_i:above:0.8")
    column, transform = _parse_column(parts[0])
    try:
        threshold = float(parts[2])
    except ValueError:
        raise ValueError(f"--latch '{spec}': threshold '{parts[2]}' is not a number.")
    keys = _parse_keys(parts[3:], _LATCH_KEYS, "--latch", spec)
    return LatchSpec(
        label=label, column=column, mode=parts[1].lower(), threshold=threshold,
        transform=transform,
        upper_threshold=keys.get("upper"),
        release_threshold=keys.get("release"),
        min_duration=keys.get("min_duration"),
        max_gap=keys.get("max_gap"),
        min_samples=keys.get("min_samples", 1),
        nan_policy=keys.get("nan"),
    )


def parse_pads(values: Optional[Sequence[str]], option: str,
               labels: Sequence[str]) -> Union[float, Dict[str, float]]:
    """
    Turn repeated '--pad-before [LABEL=]SECONDS' values into what
    combine_events expects.

    A bare value sets the pad for every list (including the data-gap list,
    where it widens the excluded region); LABEL=SECONDS overrides it for one
    list.  Returns a float when no labels were given, otherwise a dict with
    an entry for every label.
    """
    if not values:
        return 0.0
    default = 0.0
    per_label: Dict[str, float] = {}
    for v in values:
        if "=" in v:
            label, sec = v.split("=", 1)
            label = label.strip()
            if label not in labels:
                raise ValueError(f"{option} '{v}': unknown label '{label}'. "
                                 f"Labels: {', '.join(labels)}.")
            per_label[label] = _to_seconds(sec, option, v)
        else:
            default = _to_seconds(v, option, v)
    if not per_label:
        return default
    return {lb: per_label.get(lb, default) for lb in labels}


def _to_seconds(text: str, option: str, spec: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{option} '{spec}': '{text}' is not a number of seconds.")


# ---------------------------------------------------------------------------
# Data loading and gap detection
# ---------------------------------------------------------------------------

def frame_unix_time(df) -> np.ndarray:
    """
    Unix seconds (float, UTC) for each row of a Curvature_Runner DataFrame.

    Accepts the layouts a runner CSV is usually loaded into:
      * pd.read_csv(path, index_col=0)          Unix-second index (preferred)
      * pd.read_csv(path)                       'Time' column, RangeIndex
      * a DatetimeIndex (naive is taken as UTC)
    """
    import pandas as pd

    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        return ((idx - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)
    if isinstance(idx, pd.RangeIndex):
        # row numbers, not time: fall back to the runner's 'Time' column
        if "Time" in df.columns:
            return df["Time"].to_numpy(dtype=float)
        raise ValueError("DataFrame has a plain row-number index and no 'Time' column; "
                         "load the CSV with pd.read_csv(path, index_col=0).")
    if pd.api.types.is_numeric_dtype(idx):
        return idx.to_numpy(dtype=float)
    raise ValueError(f"Cannot read Unix time from a DataFrame index of type {type(idx).__name__}.")


HDF_SUFFIXES = (".h5", ".hdf5", ".hdf")


def is_hdf_path(path) -> bool:
    """True for a Curvature_Runner v8 (or v6 save_h5) HDF5 output path."""
    return str(path).lower().endswith(HDF_SUFFIXES)


def hdf_key(path) -> str:
    """The table key in a runner HDF5 file: 'curvature' (v8), else the only key (v6 used 'df')."""
    import pandas as pd

    with pd.HDFStore(str(path), "r") as store:
        keys = [k.lstrip("/") for k in store.keys()]
    if not keys:
        raise ValueError(f"{path}: no tables in HDF5 file")
    return "curvature" if "curvature" in keys else keys[0]


def hdf_columns(path, key: Optional[str] = None) -> List[str]:
    """Column names of a runner HDF5 table, without reading its rows."""
    import pandas as pd

    return list(pd.read_hdf(str(path), key or hdf_key(path), start=0, stop=0).columns)


def load_columns(source, columns: Sequence[str]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Get the time axis and the listed columns from a Curvature_Runner CSV,
    or from that CSV already loaded as a DataFrame.

    Parameters
    ----------
    source : str, Path or pandas.DataFrame
        A path (CSV, or a v8 .h5 file) reads only the time column and the
        listed columns.  A
        DataFrame is used as is, with no copy of the file read again; its
        time comes from frame_unix_time (normally the index, as given by
        pd.read_csv(path, index_col=0)) and must be sorted.
    columns : sequence of str

    Returns
    -------
    t : ndarray (N,)            Unix seconds
    data : dict {column: ndarray (N,)}
    """
    import pandas as pd

    if isinstance(source, pd.DataFrame):
        name = "DataFrame"
        available = list(source.columns)
    elif is_hdf_path(source):
        source = Path(source).expanduser()
        name = source.name
        key = hdf_key(source)
        available = hdf_columns(source, key)
    else:
        source = Path(source).expanduser()
        name = source.name
        header = pd.read_csv(source, nrows=0)
        available = list(header.columns)
        time_col = available[0]
        available = available[1:]
    missing = [c for c in columns if c not in available]
    if missing:
        raise KeyError(f"Column(s) not in {name}: {missing}. Available: {available}")
    wanted = list(dict.fromkeys(columns))

    if isinstance(source, pd.DataFrame):
        t = frame_unix_time(source)
        if t.size > 1 and np.any(np.diff(t) < 0):
            raise ValueError("DataFrame rows are not sorted by time; use df.sort_index() first.")
        data = {c: source[c].to_numpy(dtype=float) for c in wanted}
        return t, data

    if is_hdf_path(source):
        df = pd.read_hdf(source, key, columns=wanted)
    else:
        df = pd.read_csv(source, usecols=[time_col] + [c for c in wanted if c != time_col], index_col=0)
    t = df.index.to_numpy(dtype=float)
    data = {c: df[c].to_numpy(dtype=float) for c in wanted}
    return t, data


def find_gaps(t: np.ndarray, channels: Sequence[np.ndarray]) -> List[Tuple[float, float]]:
    """
    Return (t_start, t_stop) of every run of samples where any channel is NaN.
    These are plain tuples, which combine_events accepts as events.
    """
    bad = np.zeros(len(t), dtype=bool)
    for ch in channels:
        bad |= np.isnan(ch)
    edges = np.diff(np.r_[0, bad.astype(np.int8), 0])
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1
    return [(float(t[a]), float(t[b])) for a, b in zip(starts, stops)]


# ---------------------------------------------------------------------------
# Main entry point (Python API)
# ---------------------------------------------------------------------------

@dataclass
class CombineResult:
    """
    Everything ``run_combine`` produced.

    Attributes
    ----------
    combined : list of CombinedEvent
        The AND result.  ``members[label]`` holds the source events.
    event_lists : dict {label: list}
        Every individual event list, including the 'gap' list when gaps
        are excluded.
    t : ndarray
        The CSV time axis (useful with sw_events.combine.to_index_range).
    labels : list of str
        Condition labels in the order they were combined.
    negated : set of str
        Labels combined with NOT (normally just 'gap').
    """
    combined: List[CombinedEvent]
    event_lists: Dict[str, list]
    t: np.ndarray
    labels: List[str]
    negated: set = field(default_factory=set)


def run_combine(
    csv_path,
    *,
    reversals: Sequence[ReversalSpec] = (),
    latches: Sequence[LatchSpec] = (),
    latch_min_duration: float = 0.0,
    latch_max_gap: float = 0.0,
    latch_nan_policy: str = "release",
    exclude_gaps: bool = True,
    pad_before=0.0,
    pad_after=0.0,
    clip_to_unpadded: bool = False,
    span: str = "intersection",
    min_duration: float = 0.0,
    verbose: bool = False,
) -> CombineResult:
    """
    Load a Curvature_Runner CSV, build one event list per condition, and
    AND them together.

    Parameters
    ----------
    csv_path : str, Path or pandas.DataFrame
        Curvature_Runner CSV (time in the first column, Unix seconds), a
        Curvature_Runner_v8 .h5 file, or
        that CSV already loaded, e.g. pd.read_csv(path, index_col=0).  A
        DataFrame avoids re-reading the file on every call.
    reversals : sequence of ReversalSpec
        Reversal conditions.  A reversal with ``anchor='zero'`` is not
        intersected; instead each combined event must contain one of its
        zero-crossing times (see ReversalSpec).  Padding and ``span``
        do not apply to it.
    latches : sequence of LatchSpec
        Threshold conditions.
    latch_min_duration, latch_max_gap : float
        Defaults for every latch that does not set its own value.
        min_duration drops short latch events; max_gap merges latch events
        separated by this many seconds or less.  Both in seconds.
    latch_nan_policy : {'release', 'hold'}
        Default for every latch that does not set its own nan_policy.
        'release' (default): a NaN sample releases the latch, so latch
        events stop at the last valid sample before a gap.  'hold': the
        latch keeps its state through NaN (the behaviour before
        2026-11-26), so latch events can span gaps.
    exclude_gaps : bool
        When True (default), runs of NaN in any used channel are combined
        with NOT so no combined event covers missing data.
    pad_before, pad_after, clip_to_unpadded, span, min_duration
        Passed to sw_events.combine.combine_events (see its docstring).
        min_duration here applies to the combined events.
    verbose : bool
        Print every individual event list before combining.

    Returns
    -------
    CombineResult
    """
    specs = list(reversals) + list(latches)
    if not specs:
        raise ValueError("Give at least one reversal or latch condition.")
    labels = [s.label for s in specs]
    dupes = sorted({lb for lb in labels if labels.count(lb) > 1})
    if dupes:
        raise ValueError(f"Duplicate condition label(s): {dupes}")
    if latch_nan_policy not in ("release", "hold"):
        raise ValueError("latch_nan_policy must be 'release' or 'hold'; "
                         f"got {latch_nan_policy!r}.")
    if exclude_gaps and GAP_LABEL in labels:
        raise ValueError(f"'{GAP_LABEL}' is reserved for the data-gap list; "
                         "rename that condition or use exclude_gaps=False.")

    columns = list(dict.fromkeys(s.column for s in specs))
    t, data = load_columns(csv_path, columns)

    event_lists: Dict[str, list] = {}
    for r in reversals:
        event_lists[r.label] = find_reversals(
            t, data[r.column],
            min_swing=r.min_swing, hysteresis=r.hysteresis,
            max_crossing_gap=r.max_crossing_gap,
            min_phase_duration=r.min_phase_duration,
            min_phase_samples=r.min_phase_samples,
        )
    for lt in latches:
        event_lists[lt.label] = find_latches(
            t, lt.values(data[lt.column]), lt.threshold, lt.mode,
            upper_threshold=lt.upper_threshold,
            release_threshold=lt.release_threshold,
            min_duration=lt.min_duration if lt.min_duration is not None else latch_min_duration,
            max_gap=lt.max_gap if lt.max_gap is not None else latch_max_gap,
            min_samples=lt.min_samples,
            nan_policy=lt.nan_policy if lt.nan_policy is not None else latch_nan_policy,
        )

    negated = set()
    if exclude_gaps:
        event_lists[GAP_LABEL] = find_gaps(t, [data[c] for c in columns])
        negated.add(GAP_LABEL)

    if verbose:
        for r in reversals:
            print_reversals(event_lists[r.label], f"{r.label}: {r.column} reversals, {r.describe()}")
        for lt in latches:
            print_events(event_lists[lt.label], f"{lt.label}: {lt.expression} {lt.describe()}")

    # reversals with anchor='zero' are a containment check, applied after
    # the other conditions are combined (see ReversalSpec)
    zero_labels = [r.label for r in reversals if r.anchor == "zero"]
    to_combine = {lb: ev for lb, ev in event_lists.items() if lb not in zero_labels}
    if zero_labels and not (set(to_combine) - negated):
        raise ValueError(
            "A reversal with anchor='zero' needs at least one other condition "
            "(a latch, or a reversal with anchor='span') to define the intervals."
        )

    combined = combine_events(
        to_combine,
        negate=negated,
        domain=t,
        pad_before=pad_before,
        pad_after=pad_after,
        clip_to_unpadded=clip_to_unpadded,
        span=span,
        min_duration=min_duration,
    )
    if zero_labels:
        combined = _keep_containing_zero(combined, event_lists, zero_labels)
    return CombineResult(combined, event_lists, t, list(event_lists), negated)


def _keep_containing_zero(combined, event_lists, zero_labels):
    """
    Keep combined events whose closed interval contains a t_zero from every
    zero-anchored reversal list; add the matching reversals to members.
    """
    zeros = {}
    for lb in zero_labels:
        revs = sorted(event_lists[lb], key=lambda r: r.t_zero)
        zeros[lb] = (revs, np.array([r.t_zero for r in revs], dtype=float))
    order = list(event_lists)
    kept = []
    for ev in combined:
        found = {}
        for lb in zero_labels:
            revs, tz = zeros[lb]
            i0 = int(np.searchsorted(tz, ev.t_start, side="left"))
            i1 = int(np.searchsorted(tz, ev.t_stop, side="right"))
            if i1 <= i0:
                break
            found[lb] = tuple(revs[i0:i1])
        else:
            members = {lb: found[lb] if lb in found else ev.members[lb] for lb in order}
            kept.append(CombinedEvent(ev.t_start, ev.t_stop, ev.duration, members))
    return kept


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sw-combine",
        description=(
            "AND together reversal and threshold conditions from a "
            "Curvature_Runner CSV.  See the module docstring "
            "(python3 -c 'import sw_events.runner; help(sw_events.runner)') "
            "for full documentation and a worked example."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "example:\n"
            "  sw-combine CurveGSM_2017-06-15--2017-06-16_v6.2.csv \\\n"
            "      --reversal vx_rev=v_perp_x:min_swing=100 \\\n"
            "      --latch beta_i=beta_i:above:0.8 --latch bx2=b_x^2:below:0.25 \\\n"
            "      --latch-min-duration 1 --latch-max-gap 1 --min-duration 1\n"
        ),
    )
    p.add_argument("csv", help="Curvature_Runner CSV file (time in first column, Unix s)")

    g = p.add_argument_group("conditions (repeat each option once per condition)")
    g.add_argument("--reversal", action="append", default=[], metavar="LABEL=COLUMN[:key=val...]",
                   help="zero-crossing reversal; keys: min_swing, hysteresis, "
                        "max_crossing_gap, min_phase_duration, min_phase_samples, anchor (span|zero)")
    g.add_argument("--latch", action="append", default=[], metavar="LABEL=COLUMN:MODE:THRESH[:key=val...]",
                   help="threshold latch; MODE above|below|between|outside; COLUMN may be "
                        "col^2 or abs(col); keys: upper, release, min_duration, max_gap, min_samples, nan")

    g = p.add_argument_group("latch filtering (defaults for every latch)")
    g.add_argument("--latch-min-duration", type=float, default=0.0, metavar="S",
                   help="drop latch events shorter than S seconds (default 0)")
    g.add_argument("--latch-max-gap", type=float, default=0.0, metavar="S",
                   help="merge latch events separated by <= S seconds (default 0)")
    g.add_argument("--latch-nan", choices=("release", "hold"), default="release",
                   help="a NaN sample releases the latch (default) or holds its state")

    g = p.add_argument_group("combining")
    g.add_argument("--min-duration", type=float, default=0.0, metavar="S",
                   help="drop combined events shorter than S seconds (default 0)")
    g.add_argument("--pad-before", action="append", metavar="[LABEL=]S",
                   help="widen event starts by S seconds; repeatable")
    g.add_argument("--pad-after", action="append", metavar="[LABEL=]S",
                   help="widen event stops by S seconds; repeatable")
    g.add_argument("--clip-to-unpadded", action="store_true",
                   help="clip results to the member events' un-padded times")
    g.add_argument("--span", choices=("intersection", "union"), default="intersection",
                   help="report the overlap only (default) or the full member span")
    g.add_argument("--keep-gaps", action="store_true",
                   help="do not exclude NaN data gaps")

    g = p.add_argument_group("output")
    g.add_argument("--out", metavar="FILE.csv",
                   help="write the combined events to this CSV")
    g.add_argument("-v", "--verbose", action="store_true",
                   help="also print every individual event list")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        reversals = [parse_reversal_spec(s) for s in args.reversal]
        latches = [parse_latch_spec(s) for s in args.latch]
        if not reversals and not latches:
            raise ValueError("Give at least one --reversal or --latch condition.")
        labels = [s.label for s in reversals + latches]
        if not args.keep_gaps:
            labels.append(GAP_LABEL)
        pad_before = parse_pads(args.pad_before, "--pad-before", labels)
        pad_after = parse_pads(args.pad_after, "--pad-after", labels)
    except ValueError as exc:
        parser.error(str(exc))

    t0 = time.time()
    try:
        res = run_combine(
            args.csv,
            reversals=reversals, latches=latches,
            latch_min_duration=args.latch_min_duration,
            latch_max_gap=args.latch_max_gap,
            latch_nan_policy=args.latch_nan,
            exclude_gaps=not args.keep_gaps,
            pad_before=pad_before, pad_after=pad_after,
            clip_to_unpadded=args.clip_to_unpadded,
            span=args.span,
            min_duration=args.min_duration,
            verbose=args.verbose,
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    t = res.t
    print(f"Loaded {len(t):,} samples: {unix_to_iso(t[0])[:19]} to {unix_to_iso(t[-1])[:19]}")
    if GAP_LABEL in res.negated:
        gaps = res.event_lists[GAP_LABEL]
        print(f"Data gaps (NaN in any used channel): {len(gaps)}, "
              f"total {sum(b - a for a, b in gaps):.1f} s")

    print("\nEvent lists")
    rows = [(r.label, "reversal", r.column, r.describe()) for r in reversals]
    rows += [(lt.label, "latch", lt.expression, lt.describe()) for lt in latches]
    if GAP_LABEL in res.negated:
        cols = ", ".join(dict.fromkeys(s.column for s in reversals + latches))
        rows.append((GAP_LABEL, "NOT", "NaN", f"in {cols}"))
    w0, w2, w3 = (max(len(r[i]) for r in rows) for i in (0, 2, 3))
    for label, kind, col, desc in rows:
        n = len(res.event_lists[label])
        print(f"  {label:<{w0}}  {kind:<8}  {col:<{w2}}  {desc:<{w3}}  {n:>5} events")

    terms = [lb if lb not in res.negated else f"NOT {lb}" for lb in res.labels]
    print_combined(res.combined, " AND ".join(terms))

    if args.out:
        combined_to_dataframe(res.combined).to_csv(args.out, index=False)
        print(f"Wrote {len(res.combined)} rows to {args.out}")
    if args.verbose:
        print(f"(finished in {time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
