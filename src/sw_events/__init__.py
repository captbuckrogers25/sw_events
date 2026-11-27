"""
sw_events: threshold latches, zero-crossing reversals and boolean
combination of event lists for space-weather time series, with plotting.

Built for MMS magnetotail current-sheet studies (Curvature_Runner output),
but the event tools work on any time series held in a pandas DataFrame,
a CSV or an HDF5 table with a Unix-second time index.

Modules
-------
latch     find_latches: threshold / hysteresis latch detector
reversal  find_reversals, find_coincident_reversals: signed zero crossings
combine   combine_events: AND / NOT of event lists
runner    run_combine, LatchSpec, ReversalSpec: build conditions from a data
          file or DataFrame and combine them (CLI: sw-combine)
plot      plot_interval, plot_each_event: multi-panel figures with events
          shaded (CLI: sw-plot)

The most used names are importable from the package itself:

    from sw_events import run_combine, LatchSpec, ReversalSpec, plot_interval
"""

__version__ = "0.1.0"

from .latch import (
    LatchEvent, find_latches, find_latches_multi, events_to_dataframe,
    print_events, unix_to_iso, iso_to_unix,
)
from .reversal import (
    ReversalEvent, CoincidentReversalEvent, find_reversals,
    find_coincident_reversals, print_reversals, print_coincident_reversals,
    reversals_to_dataframe, coincident_reversals_to_dataframe,
)
from .combine import (
    CombinedEvent, combine_events, combined_to_dataframe, print_combined,
    to_index_range,
)
from .runner import (
    CombineResult, LatchSpec, ReversalSpec, run_combine, find_gaps, load_columns,
)
from .plot import plot_interval, plot_each_event, load_window, to_unix

__all__ = [
    "__version__",
    "LatchEvent", "find_latches", "find_latches_multi", "events_to_dataframe",
    "print_events", "unix_to_iso", "iso_to_unix",
    "ReversalEvent", "CoincidentReversalEvent", "find_reversals",
    "find_coincident_reversals", "print_reversals", "print_coincident_reversals",
    "reversals_to_dataframe", "coincident_reversals_to_dataframe",
    "CombinedEvent", "combine_events", "combined_to_dataframe", "print_combined",
    "to_index_range",
    "CombineResult", "LatchSpec", "ReversalSpec", "run_combine", "find_gaps",
    "load_columns",
    "plot_interval", "plot_each_event", "load_window", "to_unix",
]
