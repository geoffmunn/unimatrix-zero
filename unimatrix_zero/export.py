"""Export the lines of saved wheels, and nothing else.

    python -m unimatrix_zero.export FILE [FILE ...]

Each results file is read and its lines are written, one to a row as
two-digit numbers (``01 02 03 ...``), to a file beside it with the same name
and ``.export.txt`` in place of ``.txt``: ``results/20,10,07,10=30.txt`` gives
``results/20,10,07,10=30.export.txt``.  The header, the cover reached after each
line, the footer and any coverage report are left out.  The results file
itself is not changed.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

from .cli import read_wheel

EXPORT_SUFFIX = ".export.txt"


def export_path(path: str) -> str:
    """Where the lines of the results file at `path` are exported to."""
    return os.path.splitext(path)[0] + EXPORT_SUFFIX


def export_lines(path: str) -> tuple[str, int]:
    """Write the lines of the results file at `path` beside it; returns the
    file written and how many lines it holds.  Raises ValueError if the file
    holds no wheel."""
    with open(path) as file:
        tickets = read_wheel(file.read())[1]
    if not tickets:
        raise ValueError("it does not hold a wheel")
    target = export_path(path)
    with open(target, "w") as file:
        for ticket in tickets:
            file.write(" ".join(f"{number + 1:02d}" for number in ticket) + "\n")
    return target, len(tickets)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m unimatrix_zero.export",
        description="Write the lines of saved wheels, without header, cover or report, "
        f"to files of the same name ending in {EXPORT_SUFFIX}.",
    )
    parser.add_argument("files", nargs="+", metavar="FILE", help="a saved results file")
    failed = 0
    files = parser.parse_args(arguments).files
    # A wildcard can include both a saved wheel and a previous export.
    inputs = {os.path.normcase(os.path.realpath(path)) for path in files}
    for path in files:
        try:
            if os.path.normcase(os.path.realpath(export_path(path))) in inputs:
                raise ValueError("the export would overwrite an input file")
            target, lines = export_lines(path)
        except (OSError, ValueError) as error:
            print(f"{path}: not exported: {error}", file=sys.stderr)
            failed += 1
        else:
            print(f"{lines} lines written to {target}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
