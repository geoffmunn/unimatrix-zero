"""Command line: build one wheel and save it in the results directory.

    python -m covermaster RANGE LINE_LENGTH PICKED GUARANTEE [--optimise]

The wheel is written to ``results/Wheel RANGE LINE_LENGTH PICKED GUARANTEE.txt``
in the layout the earlier Unimatrix Zero generator used: a header, one
numbered line per wheel line with the cover reached so far, and a footer.
A coverage report (see report.py) is added below it; ``--report`` adds or
refreshes that report on a wheel that was saved earlier.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Optional, Sequence

from . import __version__
from .cover import Ticket
from .engine import CoverageEngine, EngineError, validate_parameters
from .generator import GenerateOptions, drop_unneeded_lines, generate
from .report import attach_report, build_report, format_report, read_result

RESULTS_DIRECTORY = "results"
# Seconds between progress messages while a wheel is being built.
REPORT_INTERVAL = 5.0


def result_file_name(number_range: int, line_length: int, picked: int, guarantee: int) -> str:
    return f"Wheel {number_range} {line_length} {picked} {guarantee}.txt"


def format_duration(seconds: float) -> str:
    """A time in words: "0.25 seconds", "3 minutes, 1 second", "2 hours, 0 minutes, 9 seconds"."""

    def counted(value: float, unit: str) -> str:
        return f"{value:g} {unit}" + ("" if value == 1 else "s")

    if round(seconds, 2) < 60:
        return counted(round(seconds, 2), "second")
    minutes, whole_seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    parts = [counted(minutes, "minute"), counted(whole_seconds, "second")]
    if hours:
        parts.insert(0, counted(hours, "hour"))
    return ", ".join(parts)


def cover_after_each_line(
    parameters: tuple[int, int, int, int], tickets: Sequence[Ticket]
) -> list[float]:
    """Percentage of all picked combinations covered after each line is added."""
    engine = CoverageEngine(*parameters, track_tables=False)
    percentages = []
    for ticket in tickets:
        engine.add_ticket(ticket)
        percentages.append(engine.covered_percent)
    return percentages


def format_result(
    number_range: int,
    line_length: int,
    picked: int,
    guarantee: int,
    tickets: Sequence[Ticket],
    seconds: float,
) -> str:
    """The text of a results file for the given wheel."""
    percentages = cover_after_each_line((number_range, line_length, guarantee, picked), tickets)
    rows = [
        f"{index} ({round(percent, 2)}%): {' '.join(str(number + 1) for number in ticket)}"
        for index, (ticket, percent) in enumerate(zip(tickets, percentages), start=1)
    ]
    header = [
        "Unimatrix Zero",
        f"Version: {__version__}",
        "",
        f"Range: {number_range}",
        f"Line length: {line_length}",
        f"Picked: {picked}",
        f"Cover: {guarantee}",
        "",
        "*****",
    ]
    footer = ["*****", f"Total number of lines: {len(tickets)}", f"Time taken: {format_duration(seconds)}"]
    return "\n".join(header + rows + footer)


class _Reporter:
    """Prints how far the wheel has got, at most every REPORT_INTERVAL seconds."""

    def __init__(self) -> None:
        self.lines = 0
        self.last_report = time.monotonic()

    def emit(self, event: str, *payload: object) -> None:
        if event == "ticket":
            self.lines += 1
        elif event == "status" and time.monotonic() - self.last_report >= REPORT_INTERVAL:
            self.last_report = time.monotonic()
            print(f"{self.lines} lines, {payload[1]:.2f}% covered", flush=True)


def _parse(arguments: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m covermaster",
        description="Build a wheel and save it in the results directory. "
        "Run without arguments to open the window instead.",
    )
    parser.add_argument("range", type=int, help="highest number in the wheel (numbers run from 1)")
    parser.add_argument("line_length", type=int, help="how many numbers are on each line")
    parser.add_argument("picked", type=int, help="how many numbers are picked (drawn)")
    parser.add_argument(
        "guarantee", type=int, help="how many picked numbers at least one line is sure to have"
    )
    parser.add_argument(
        "--optimise", "--optimize", action="store_true", dest="optimise",
        help="optimise the wheel while it is built and drop lines it turns out not to need "
        "(slower, usually fewer lines)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace the results file if it already exists"
    )
    parser.add_argument(
        "--report", action="store_true",
        help="do not build anything: add a coverage report to the wheel already saved for "
        "these numbers, replacing any report it has",
    )
    parser.add_argument(
        "--no-report", action="store_true", help="save a new wheel without a coverage report"
    )
    parser.add_argument(
        "--results", default=RESULTS_DIRECTORY, metavar="DIRECTORY",
        help="directory the wheel is saved in (default: %(default)s)",
    )
    options = parser.parse_args(arguments)
    try:
        validate_parameters(options.range, options.line_length, options.guarantee, options.picked)
    except EngineError as error:
        parser.error(str(error))
    return options


def _report_saved_wheel(path: str, wheel: tuple[int, int, int, int]) -> int:
    """Add a coverage report to the results file at path; returns the exit code."""
    if not os.path.isfile(path):
        print(f"{path} does not exist; build the wheel first.")
        return 1
    with open(path) as file:
        text = file.read()
    _, tickets = read_result(text)
    number_range, line_length = wheel[:2]
    if not tickets or any(
        len(set(ticket)) != line_length or ticket[-1] >= number_range for ticket in tickets
    ):
        print(f"{path} does not hold a wheel of {line_length}-number lines from 1 to {number_range}.")
        return 1
    report = build_report(*wheel, tickets)
    with open(path, "w") as file:
        file.write(attach_report(text, report))
    print(format_report(report))
    print(f"Report added to {path}")
    return 0


def main(arguments: Optional[Sequence[str]] = None) -> int:
    options = _parse(arguments)
    wheel = (options.range, options.line_length, options.picked, options.guarantee)
    path = os.path.join(options.results, result_file_name(*wheel))
    if options.report:
        return _report_saved_wheel(path, wheel)
    if os.path.isfile(path) and not options.overwrite:
        print(f"{path} already exists; use --overwrite to replace it.")
        return 1

    parameters = (options.range, options.line_length, options.guarantee, options.picked)
    tickets: list[Ticket] = []
    started = time.time()
    try:
        generate(
            parameters, tickets, [], GenerateOptions(auto_optimize=options.optimise),
            _Reporter().emit, lambda: False,
        )
        if options.optimise:
            tickets = drop_unneeded_lines(parameters, tickets)
    except EngineError as error:
        print(f"Cannot build this wheel: {error}")
        return 1
    seconds = time.time() - started

    text = format_result(*wheel, tickets, seconds)
    if not options.no_report:
        report = build_report(*wheel, tickets)
        text = attach_report(text, report)
        print(format_report(report))
    os.makedirs(options.results, exist_ok=True)
    with open(path, "w") as file:
        file.write(text)
    print(f"Total lines: {len(tickets)}")
    print(f"Written to file {path}")
    return 0
