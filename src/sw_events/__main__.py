"""
``python -m sw_events combine ...`` / ``python -m sw_events plot ...``

Same as the installed sw-combine / sw-plot commands, for use before (or
without) installing the console scripts.
"""
import sys

from . import plot, runner

_COMMANDS = {"combine": runner.main, "plot": plot.main}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in _COMMANDS:
        print("usage: python -m sw_events {combine,plot} [options]\n"
              "       python -m sw_events combine --help", file=sys.stderr)
        return 2
    return _COMMANDS[argv[0]](argv[1:]) or 0


if __name__ == "__main__":
    sys.exit(main())
