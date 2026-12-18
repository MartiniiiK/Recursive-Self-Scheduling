"""Compatibility entry point for the original 96-round Sys2 queue."""
import sys

import run_sys2


def main(argv=None):
    print("This legacy launcher defaults to 96 rounds. Use tools/run_sys2.py for 48 rounds.",
          file=sys.stderr)
    run_sys2.main(argv, default_rounds=96)


if __name__ == "__main__":
    main()
