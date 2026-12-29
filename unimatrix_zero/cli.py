"""Command line: build one wheel and save it in the results directory.

    python -m unimatrix_zero RANGE LINE_LENGTH GUARANTEE PICKED [--symmetric] [--optimise]

The wheel is written to ``results/RANGE,LINE_LENGTH,GUARANTEE,PICKED=LINES.txt``
(two digits each, as in ``20,10,09,10=3080.txt`` for 20 10 9 10), so a smaller wheel found
later is saved beside the one before it, and the smallest saved is the one
later commands work on.  Saved wheels are read from the results directory and
from the folders in it named for a range (``results/v=10``), which hold the one
wheel kept for each set of numbers: a smaller wheel takes its place there (see
place_to_save).  A ``Wheel RANGE LINE_LENGTH PICKED GUARANTEE.txt`` of
earlier versions is still read.  The file is in the layout the earlier Unimatrix Zero generator used: a header, one
numbered line per wheel line with the cover reached so far, and a footer.
A coverage report (see report.py) is added below it; ``--report`` adds or
refreshes that report on a wheel that was saved earlier.

While a wheel is being built its lines are saved every so often in a
``RANGE,LINE_LENGTH,GUARANTEE,PICKED.partial.txt`` file in the same directory.  If the build is
stopped, running the same command again continues from that file.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import threading
import time
from math import comb
from typing import Optional, Sequence

from . import __version__
from .cover import CoverError, Ticket, parse_cover_text
from .engine import (
    CoverageEngine, EngineError, fits_in_memory, minimum_lines, proven_wheel, validate_parameters,
)
from .anneal import FAILURES_ALLOWED, shrink
from .generator import GenerateOptions, generate
from . import symmetric as symmetric_module
from .swap import swap_search
from .weighted import weighted_search
from .coded import coded_build, fits as coded_fits
from .families import families_build, fits as families_fits, within_reach as families_within_reach
from .layers import within_reach as layers_within_reach
from .lonely import LONELY_POWER, fits as lonely_fits, lonely_build
from .symmetric import (
    SEED, STAGE_SECONDS, has_complement, polish_wheel, rebuild_wheel, symmetric_build, symmetric_core,
)
from .report import (
    COMMANDS_HEADING, REPORT_MARKER, CoverageReport, attach_report, build_report, command_line,
    commands_section, quick_report,
    format_report, range_folders, read_result, saved_commands, shown_percent, wheel_folders,
)

RESULTS_DIRECTORY = "results"
# Seconds between progress messages while a wheel is being built, and
# between saves of the lines found so far.
REPORT_INTERVAL = 5.0
CHECKPOINT_INTERVAL = 60.0
# Default time --optimise spends trying to do without one more line.
OPTIMISE_SECONDS = 30.0
# Heading of the record of optimise runs in a results file, and its rows.
RUNS_HEADING = "Optimisation runs:"
_RUN_ROW = re.compile(r"^  \d+: (.+)$", re.MULTILINE)


# Where reference wheels are looked for, inside the results directory.
REFERENCE_DIRECTORY = "reference"


def _stem(number_range: int, line_length: int, picked: int, guarantee: int) -> str:
    # Range, line length, guarantee, picked: the order the engine takes them in.
    return f"{number_range:02d},{line_length:02d},{guarantee:02d},{picked:02d}"


def result_file_name(
    number_range: int, line_length: int, picked: int, guarantee: int, lines: int
) -> str:
    """The name a wheel of `lines` lines is saved under."""
    return f"{_stem(number_range, line_length, picked, guarantee)}={lines}.txt"


def earlier_file_name(number_range: int, line_length: int, picked: int, guarantee: int) -> str:
    """The name earlier versions saved a wheel under."""
    return f"Wheel {number_range} {line_length} {picked} {guarantee}.txt"


def _named_wheels(folders: Sequence[str], wheel: tuple[int, int, int, int]) -> list[tuple[int, int, str]]:
    """The files in the folders that are named as wheels for these numbers: the
    lines each says it has, the place of its folder among them, and its path."""
    named = re.compile(re.escape(_stem(*wheel)) + r"=(\d+)\.txt$")
    found = []
    for place, folder in enumerate(folders):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        found.extend((int(match.group(1)), place, os.path.join(folder, name))
                     for name in names if (match := named.match(name)))
    return found


def saved_wheel_path(directory: str, wheel: tuple[int, int, int, int]) -> Optional[str]:
    """The file of the smallest wheel saved for these numbers in directory or
    in a folder inside it named for a range (v=10: see report.wheel_folders),
    going by the line counts in the names, and of two as small the one in such
    a folder; failing any, the file an earlier version saved; None if there is
    neither."""
    folders = wheel_folders(directory)
    found = _named_wheels(folders, wheel)
    if found:
        return min(found)[2]
    earlier = (os.path.join(folder, earlier_file_name(*wheel)) for folder in folders)
    return next((path for path in earlier if os.path.isfile(path)), None)


def kept_wheel(directory: str, wheel: tuple[int, int, int, int]) -> Optional[tuple[int, str]]:
    """The wheel kept for these numbers in a folder for a range inside directory
    (v=10: see report.range_folders): the lines its name says it has, and its
    file.  None if no such folder holds one."""
    found = _named_wheels(range_folders(directory), wheel)
    return (min(found)[0], min(found)[2]) if found else None


def place_to_save(
    directory: str, wheel: tuple[int, int, int, int], lines: int, own: bool = True
) -> tuple[str, list[str], str]:
    """Where a wheel of `lines` lines is saved: its file, the files to remove once
    it is written, and a note to print ("" for none).

    A folder for a range holds the one wheel kept for each set of numbers.  A
    smaller wheel takes its place: it is saved in that folder, and the files there
    for the same numbers are removed.  Every other wheel is saved in the directory
    itself and takes the place of nothing: one with no wheel kept for its numbers,
    one no smaller than the wheel kept, and (own False) one that is not this
    program's own work, having come from a reference wheel."""
    name = result_file_name(*wheel, lines)
    kept = kept_wheel(directory, wheel)
    if kept is None:
        return os.path.join(directory, name), [], ""
    kept_lines, kept_path = kept
    if lines >= kept_lines:
        note = f"The wheel kept in {kept_path} has no more lines ({kept_lines}) and stays as it is."
    elif not own:
        note = (f"The wheel kept in {kept_path} ({kept_lines} lines) stays as it is: "
                "this one comes from a reference wheel.")
    else:
        folder = os.path.dirname(kept_path)
        replaced = [path for _, _, path in sorted(_named_wheels([folder], wheel))]
        return os.path.join(folder, name), replaced, (
            "It takes the place of " + " and ".join(replaced) + ", now removed."
        )
    return os.path.join(directory, name), [], note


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
    runs: Sequence[str] = (),
    commands: Sequence[str] = (),
) -> str:
    """The text of a results file for the given wheel.

    `runs` describes each optimise run the wheel has had (see describe_run);
    they are listed below the time taken.  `commands` are the commands that
    made the wheel, as typed (see report.command_line), listed below the runs.
    """
    percentages = cover_after_each_line((number_range, line_length, guarantee, picked), tickets)
    rows = [
        f"{index} ({shown_percent(percent)}%): {' '.join(str(number + 1) for number in ticket)}"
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
    if runs:
        footer.append(RUNS_HEADING)
        footer.extend(f"  {number}: {run}" for number, run in enumerate(runs, start=1))
    footer.extend(commands_section(commands))
    return "\n".join(header + rows + footer)


def describe_run(
    lines_before: int, lines_after: int, seconds: float, seconds_per_attempt: float,
    attempts: int, stopped: bool,
) -> str:
    """One optimise run for the record in the results file: what it started
    from, what it reached, how long it took and the settings it used."""
    return (
        f"{lines_before} to {lines_after} lines in {format_duration(seconds)} "
        f"({seconds_per_attempt:g} seconds per attempt, stop after {attempts} failed "
        f"attempt{'' if attempts == 1 else 's'}{', stopped early' if stopped else ''})"
    )


def parse_duration(text: str) -> float:
    """Seconds in a time written by format_duration (0 if it cannot be read)."""
    units = {"hour": 3600.0, "minute": 60.0, "second": 1.0}
    return sum(
        float(value) * units[unit]
        for value, unit in re.findall(r"([\d.]+) (hour|minute|second)s?", text)
    )


def read_wheel(text: str) -> tuple[str, list[Ticket]]:
    """A results file split into its text without any report, and its lines.
    A file of nothing but lines of numbers is read too."""
    wheel_text, tickets = read_result(text)
    if not tickets:
        try:
            tickets = parse_cover_text(wheel_text)[0]
        except CoverError:
            tickets = []
    return wheel_text, tickets


def load_saved_wheel(
    path: str, number_range: int, line_length: int
) -> tuple[list[Ticket], float, list[str], str]:
    """From a results file: its lines, the time it says they took, the
    optimise runs it records, and its coverage report ("" if it has none).
    Raises CoverError if it does not hold a wheel of this shape."""
    with open(path) as file:
        text = file.read()
    wheel_text, tickets = read_wheel(text)
    if not tickets or any(
        len(set(ticket)) != line_length or ticket[-1] >= number_range for ticket in tickets
    ):
        raise CoverError(f"it does not hold a wheel of {line_length}-number lines from 1 to {number_range}")
    taken = re.search(r"^Time taken: (.*)$", wheel_text, re.MULTILINE)
    runs = _RUN_ROW.findall(wheel_text.partition(RUNS_HEADING)[2].partition(COMMANDS_HEADING)[0])
    report = text[len(wheel_text):] if REPORT_MARKER in text else ""
    return tickets, parse_duration(taken.group(1)) if taken else 0.0, runs, report


def joined_parts(wheel: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], ...]:
    """The two wheels, of one number fewer, that the wheel is joined from, each
    as (range, line length, picked, guarantee) like `wheel`; () if it cannot be
    joined (one of the two would not be a wheel).

    A draw without the highest number is a draw of the first; a draw with it
    is a draw of the second and the highest number.
    """
    number_range, line_length, picked, guarantee = wheel
    parts = (
        (number_range - 1, line_length, picked, guarantee),
        (number_range - 1, line_length - 1, picked - 1, guarantee - 1),
    )
    try:
        for part_range, part_length, part_picked, part_guarantee in parts:
            validate_parameters(part_range, part_length, part_guarantee, part_picked)
    except EngineError:
        return ()
    return parts


def join_wheels(number_range: int, without: Sequence[Ticket], with_it: Sequence[Ticket]) -> list[Ticket]:
    """A wheel on number_range numbers from two on one number fewer: the lines
    of `without` as they are, and the lines of `with_it`, which are one number
    shorter, with the highest number added to each."""
    highest = number_range - 1
    return sorted(
        {tuple(ticket) for ticket in without} | {tuple(ticket) + (highest,) for ticket in with_it}
    )


def load_joined_wheel(directory: str, wheel: tuple[int, int, int, int]) -> list[Ticket]:
    """The wheel joined from the two saved in directory (see joined_parts).
    Raises CoverError, saying what to build first, if it cannot be."""
    parts = joined_parts(wheel)
    if not parts:
        raise CoverError("this wheel cannot be joined from two wheels of one number fewer")
    loaded = []
    missing = []
    for part in parts:
        path = saved_wheel_path(directory, part)
        if path is None:
            missing.append(f"{part[0]} {part[1]} {part[3]} {part[2]}")
            continue
        try:
            tickets = load_saved_wheel(path, part[0], part[1])[0]
        except OSError as error:
            raise CoverError(f"{path} cannot be read: {error}") from None
        except CoverError as error:
            raise CoverError(f"{path} cannot be used: {error}") from None
        print(f"Joining the {len(tickets)} lines saved in {path}")
        loaded.append(tickets)
    if missing:
        raise CoverError(
            f"no wheel is saved in {directory} for " + " or for ".join(missing)
            + "; build " + ("it" if len(missing) == 1 else "them") + " first"
        )
    return join_wheels(wheel[0], *loaded)


def checkpoint_path(directory: str, wheel: tuple[int, int, int, int]) -> str:
    """Where the lines of an unfinished build of a wheel are kept."""
    return os.path.join(directory, _stem(*wheel) + ".partial.txt")


def earlier_checkpoint_path(directory: str, wheel: tuple[int, int, int, int]) -> str:
    """Where an earlier version kept them."""
    return os.path.join(directory, os.path.splitext(earlier_file_name(*wheel))[0] + ".partial.txt")


# Saving an unfinished wheel: one thread at a time, and how often the file is put
# in place again where Windows refuses (see save_checkpoint).
_CHECKPOINT_LOCK = threading.Lock()
CHECKPOINT_TRIES = 20


def save_checkpoint(path: str, tickets: Sequence[Ticket], seconds: float) -> None:
    """Save an unfinished wheel: the time spent so far, then one line per row."""
    rows = [" ".join(str(number + 1) for number in ticket) for ticket in tickets]
    text = "\n".join(["; unfinished wheel - run the same command again to continue",
                      f"; seconds so far: {seconds:.2f}", *rows]) + "\n"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # One save at a time: a search on several threads reports its smaller wheels
    # from each of them.  The file written first is this process's own, so that two
    # builds of one wheel in the same directory do not write the same one.
    temporary = f"{path}.{os.getpid()}.tmp"
    with _CHECKPOINT_LOCK:
        with open(temporary, "w") as file:
            file.write(text)
        for attempt in range(CHECKPOINT_TRIES):
            try:
                os.replace(temporary, path)          # never leaves a half-written file
                return
            except PermissionError as error:
                # Windows refuses while another program has the file open (a virus
                # scanner, another build): that passes in a moment.
                refused = error
                time.sleep(0.05 * (attempt + 1))
        # A checkpoint is only there to continue from: the one before stays, the next
        # save is tried again, and the build goes on.
        _remove(temporary)
        print(f"Could not save the unfinished wheel in {path} this time ({refused}); "
              "carrying on.", file=sys.stderr, flush=True)


def load_checkpoint(path: str, number_range: int, line_length: int) -> tuple[list[Ticket], float]:
    """The lines and seconds of a saved unfinished wheel; raises CoverError if unusable."""
    with open(path) as file:
        text = file.read()
    tickets, _ = parse_cover_text(text)
    if any(len(ticket) != line_length or ticket[-1] >= number_range for ticket in tickets):
        raise CoverError(f"its lines are not {line_length} numbers from 1 to {number_range}")
    spent = re.search(r"^; seconds so far: ([\d.]+)$", text, re.MULTILINE)
    return tickets, float(spent.group(1)) if spent else 0.0


class _Progress:
    """Follows a build: prints how far it has got and saves its lines now and then."""

    def __init__(
        self, tickets: list[Ticket], path: str, seconds_before: float, saves: bool = True
    ) -> None:
        self.tickets = tickets            # the list generate() is filling
        self.path = path
        self.saves = saves                # False: only report, the file is another build's
        self.started = time.monotonic() - seconds_before
        self.last_report = self.last_save = time.monotonic()

    @property
    def seconds(self) -> float:
        return time.monotonic() - self.started

    def save(self) -> None:
        self.last_save = time.monotonic()
        save_checkpoint(self.path, self.tickets, self.seconds)

    def emit(self, event: str, *payload: object) -> None:
        if event != "status":
            return
        now = time.monotonic()
        if now - self.last_report >= REPORT_INTERVAL:
            self.last_report = now
            print(f"{len(self.tickets)} lines, {shown_percent(payload[1]):.2f}% covered", flush=True)
        if self.saves and now - self.last_save >= CHECKPOINT_INTERVAL:
            self.save()


def _parse(arguments: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m unimatrix_zero",
        description="Build a wheel and save it in the results directory. "
        "Run without arguments to open the window instead.",
    )
    parser.add_argument("range", type=int, help="highest number in the wheel (numbers run from 1)")
    parser.add_argument("line_length", type=int, help="how many numbers are on each line")
    parser.add_argument(
        "guarantee", type=int, help="how many picked numbers at least one line is sure to have"
    )
    parser.add_argument("picked", type=int, help="how many numbers are picked (drawn)")
    parser.add_argument(
        "--auto", action="store_true",
        help="choose the steps from what is there, and run them one after another, keeping "
        "the smallest wheel: a wheel already saved is made smaller with --optimise, then "
        "--weighted and then --swap; if a smaller reference wheel is in the reference directory, that is started "
        "from instead (--reference); and with neither, the wheel is built with --symmetric "
        "first. Whichever it starts from, the wheel is put together from smaller wheels as "
        "well (--parts), and where --lonely or --families applies and is not yet on the "
        "wheel's record, built that way too, and where --layers applies, a layer at a time "
        "from the wheel below (once for each wheel below), and the smallest is "
        "kept. The run says which it chose. The other options still set how long each "
        "step may take",
    )
    parser.add_argument(
        "--optimise", "--optimize", action="store_true", dest="optimise",
        help="after building the wheel, try to make it smaller: take lines out, rearrange "
        "the rest until everything is covered again, and repeat (slower, usually fewer "
        "lines). If the wheel is already saved, it is not built again: the saved wheel is "
        "made smaller. Ctrl+C stops and saves the smallest wheel found so far",
    )
    parser.add_argument(
        "--optimise-seconds", "--optimize-seconds", type=float, default=OPTIMISE_SECONDS,
        dest="optimise_seconds", metavar="SECONDS",
        help="with --optimise: how long each attempt to do without more lines may take "
        "(default: %(default)g)",
    )
    parser.add_argument(
        "--optimise-attempts", "--optimize-attempts", type=int, default=FAILURES_ALLOWED,
        dest="optimise_attempts", metavar="COUNT",
        help="with --optimise: stop after this many attempts in a row have failed to do "
        "without one more line (default: %(default)d). More gives smaller wheels and more "
        "even results from run to run; 1 is quickest",
    )
    parser.add_argument(
        "--swap", action="store_true",
        help="after building the wheel (and after --optimise, if both are given), try to "
        "make it smaller by swapping whole lines: a line that covers something still "
        "uncovered comes in and the least needed of a few lines goes, at a steady heat, and "
        "the least needed line is taken out whenever everything is covered. Eight searches "
        "run side by side at heats that suit the wheel and the smallest wheel is kept. It "
        "reaches wheels --optimise does not (20/10/8/11: 83 lines to 68). If the wheel is "
        "already saved, that wheel is made smaller. The same --seed gives the same wheel "
        "every time; Ctrl+C stops and saves the smallest wheel found so far",
    )
    parser.add_argument(
        "--swap-effort", type=float, default=1.0, dest="swap_effort", metavar="AMOUNT",
        help="with --swap: how much work each search does. The work is counted, not timed; 1 "
        "is about 20 minutes on a machine with eight free cores, whatever the wheel "
        "(default: %(default)g)",
    )
    parser.add_argument(
        "--swap-heat", type=float, default=None, dest="swap_heat", metavar="HEAT",
        help="with --swap: run every search at this heat, with different seeds, instead of "
        "at the heats worked out from the wheel (which the run prints)",
    )
    parser.add_argument(
        "--weighted", action="store_true",
        help="after building the wheel (and after --optimise, if both are given, and before "
        "--swap), try to make it smaller with the weighted searches: the line that is needed "
        "least - the search keeps count of the draws only each line covers - goes, and the "
        "line that covers the most among the lines through an uncovered draw comes in; a draw "
        "that stays uncovered weighs more at every step. Several searches run side by side "
        "and the smallest wheel is kept. Quick where it works at all (20/10/8/11: 83 lines to "
        "68 in seconds). If the wheel is already saved, that wheel is made smaller. The same "
        "--seed gives the same wheel every time; Ctrl+C stops and saves the smallest wheel "
        "found so far",
    )
    parser.add_argument(
        "--weighted-effort", type=float, default=1.0, dest="weighted_effort", metavar="AMOUNT",
        help="with --weighted: how much work each search may do. The work is counted, not "
        "timed, and a search that stops finding anything stops early (default: %(default)g)",
    )
    parser.add_argument(
        "--symmetric", action="store_true",
        help="build the wheel twice and keep the smaller: by way of a symmetric wheel, and "
        "with full search as usual. For the symmetric build the numbers are laid out in "
        "grids or rings, the wheel is searched for among those that stay the same when a "
        "grid is shifted or a ring turned, and the symmetry is then relaxed in stages. "
        "Much smaller wheels where a layout suits the numbers. If the wheel is already "
        "saved, and Range is twice Line length and twice Picked, the saved wheel is "
        "polished in complement pairs instead of being built again",
    )
    parser.add_argument(
        "--coded", action="store_true",
        help="build the wheel in blocks of four from coded pairs, for wheels where a line "
        "has to be among the numbers drawn (Guarantee equal to Line length), Range is a "
        "whole number of blocks of four and a line takes two numbers from every block but "
        "one (24/10/10/16). Lines of whole blocks and two more numbers come first, then "
        "lines of one pair from each block, the pairs settled by a code, and the rest is "
        "finished off greedily. Far smaller than full search where it applies. The same "
        "--seed gives the same wheel every time",
    )
    parser.add_argument(
        "--lonely", action="store_true",
        help="build the wheel by full search with the lonely draws weighted up, for wheels "
        "where Line length equals Picked and Guarantee is smaller (22/10/8/10): a draw not "
        "yet covered counts for more the fewer uncovered draws there are around it, so the "
        "draws that would be left scattered at the end are covered on the way. A few lines "
        "in a hundred fewer than full search, and several times as long. Nothing in it is "
        "random",
    )
    parser.add_argument(
        "--families", action="store_true",
        help="build the wheel a family of lines at a time, for wheels where a line has to be "
        "among the numbers drawn (Guarantee equal to Line length) and a Range of 31 at most, "
        "however many draws there are (30/10/10/15). The numbers are laid out as a ring of "
        "the largest prime the Range holds; lines that turn and multiply into one another "
        "round the ring are a family, and whole families are taken, those that cover the "
        "lonely draws first. The wheel is built with several weightings and the smallest "
        "kept. Nothing in it is random",
    )
    parser.add_argument(
        "--lonely-power", type=float, default=LONELY_POWER, dest="lonely_power", metavar="POWER",
        help="with --lonely: how steeply a draw's weight rises as the uncovered draws around "
        "it get fewer (weight = count ** -POWER). 0 is plain full search; 1.5 to 2 has given "
        "the smallest wheels (default: %(default)s)",
    )
    parser.add_argument(
        "--coded-tries", type=int, default=1, dest="coded_tries", metavar="COUNT",
        help="with --coded: build this many wheels, from the seeds --seed, --seed + 1 and so "
        "on, and keep the smallest. The size depends a good deal on the seed (24/10/10/16: "
        "593 to 670 lines); the tries run side by side (default: %(default)d)",
    )
    parser.add_argument(
        "--symmetric-seconds", type=float, default=STAGE_SECONDS, dest="symmetric_seconds",
        metavar="SECONDS",
        help="with --symmetric: how long each stage, and each round of polishing, may "
        "take; every layout is tried for a tenth of this first (default: %(default)g)",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, metavar="NUMBER",
        help="with --symmetric, --coded, --swap and --weighted: the seed of its random choices. The same seed gives the same "
        "wheel every time, on a faster or slower machine too; another seed gives another "
        "wheel, a few lines smaller or larger (default: %(default)d)",
    )
    parser.add_argument(
        "--symmetric-pairs", type=float, default=symmetric_module.RELATION_LIMIT / 1e6,
        dest="symmetric_pairs", metavar="MILLIONS",
        help="with --symmetric: the most pairs (a group of lines, a group of combinations it "
        "covers) a symmetry may leave, in millions; a layout or a stage of relaxing that "
        "leaves more is passed over. Each pair takes 8 bytes. On a machine with plenty of "
        "memory, more lets a large wheel be relaxed further; it can change which wheel a "
        "seed gives (default: %(default)g)",
    )
    parser.add_argument(
        "--join", action="store_true",
        help="build the wheel from two wheels already saved, both of one number fewer: "
        "the wheel with the same line length, guarantee and picked, and the wheel with "
        "one fewer of each, to whose lines the highest number is added. The first covers "
        "every draw without the highest number and the second every draw with it. Follow "
        "with --optimise, which usually finds a good deal to take out of a joined wheel",
    )
    parser.add_argument(
        "--parts", action="store_true",
        help="build the wheel from smaller wheels on separate groups of its numbers: the "
        "split that gives the fewest lines is planned (see python -m unimatrix_zero.compose), "
        "the smaller wheels that carry most of its lines are built first with --symmetric "
        "and --weighted and saved, and the wheel is put together from them. Far smaller "
        "than a direct build where the wheel splits well (30/6/6/14: 919 lines from "
        "14/6/6/7 and 16/6/6/8, against about 1500), and complete by the way it is put "
        "together. --symmetric-seconds, divided by ten, sets how long each stage of a "
        "smaller wheel's build may take. --auto does this as well as its direct build "
        "and keeps the smaller",
    )
    parser.add_argument(
        "--layers", action="store_true",
        help="build the wheel a layer at a time, for wheels whose guarantee is the line "
        "length and where most of the numbers are drawn: from a wheel on fewer numbers (built "
        "the same way, from a single line up, each saved as it is made), with lines that "
        "hold some of the added numbers and cover only the draws the lines so far leave. "
        "Each set of added numbers is a small search of its own (19/10/10/14: 174 lines "
        "from 16/10/10/13, in a quarter of an hour). A smaller wheel saved in the results directory "
        "is taken as it is, so a better one put there is built on. --auto does this as well, "
        "where the wheels below go down to a single line, and keeps the smaller",
    )
    parser.add_argument(
        "--plane", action="store_true",
        help="build the wheel a layer at a time from the wheel on 25 numbers with two fewer "
        "picked (built with --layers if it is not saved), for wheels with lines of ten that "
        "have to be among the numbers drawn and 30 numbers or more: the lines with two of the "
        "added numbers are chosen first from a design on the 25 - eights from the projective "
        "plane of 21 points, on the numbers in a new order for each pair - and a search adds "
        "the lines for the few draws they leave; the lines with more of the added numbers "
        "are searched as with --layers (30/10/10/18 from 25/10/10/16)",
    )
    parser.add_argument(
        "--reference", action="store_true",
        help="start from a reference wheel instead of building one: the smallest wheel for "
        f"these numbers in the {REFERENCE_DIRECTORY} directory inside the results directory, "
        "named like a saved wheel (21,10,09,10=5925.txt) and holding its lines, one to a row. "
        "The wheel is rebuilt by way of its near symmetries (see --no-rebuild); follow with "
        "--optimise to make it smaller. The reference file is never changed; a "
        "smaller wheel is saved in the results directory as usual, and if none is found the "
        "reference wheel itself is saved there as the result, with its coverage report. If a "
        "wheel as small as "
        "the reference is already saved, that wheel is carried on from instead",
    )
    parser.add_argument(
        "--no-rebuild", action="store_true", dest="no_rebuild",
        help="with --reference: leave the reference wheel as it is. Otherwise it is first "
        "rebuilt by way of its near symmetries, if it has any: changes of places of the "
        "numbers that send most of its lines to its lines. The wheel is made wholly "
        "symmetric, annealed among the wheels with those symmetries, and the symmetries "
        "are relaxed one at a time; each stage takes --symmetric-seconds, and --seed and "
        "--symmetric-pairs apply. The rebuilt wheel can be larger than the reference, but "
        "--optimise can often take lines out of it where it could not out of the reference",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="build the wheel again even if one is already saved"
    )
    parser.add_argument(
        "--restart", action="store_true",
        help="start again from nothing even if an unfinished build of this wheel was saved",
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
        help="directory the wheel is saved in (default: %(default)s). Saved wheels are read from it "
        "and from the folders in it named for a range (v=10), which hold the one wheel kept for each "
        "set of numbers: a smaller wheel takes the place of the one kept, and any other wheel is "
        "saved in the directory itself",
    )
    options = parser.parse_args(arguments)
    try:
        validate_parameters(options.range, options.line_length, options.guarantee, options.picked)
    except EngineError as error:
        parser.error(str(error))
    if options.optimise_attempts < 1:
        parser.error("--optimise-attempts must be at least 1.")
    if options.symmetric_seconds <= 0:
        parser.error("--symmetric-seconds must be more than 0.")
    if options.coded_tries < 1:
        parser.error("--coded-tries must be at least 1.")
    if options.lonely_power < 0:
        parser.error("--lonely-power cannot be negative.")
    if (options.join + options.symmetric + options.reference + options.coded + options.lonely
            + options.parts + options.families + options.layers + options.plane > 1):
        parser.error("--join, --symmetric, --reference, --coded, --lonely, --parts, --families, "
                     "--layers and --plane are nine ways to come by a wheel; give one.")
    if options.symmetric_pairs <= 0:
        parser.error("--symmetric-pairs must be more than 0.")
    return options


def _report_saved_wheel(
    path: Optional[str], directory: str, wheel: tuple[int, int, int, int], command: str = "",
) -> int:
    """Add a coverage report to the results file at path; returns the exit
    code.  The command, if one is given, is added to the file's record of
    commands."""
    if path is None:
        print(f"No wheel for these numbers is saved in {directory}; build the wheel first.")
        return 1
    with open(path) as file:
        text = file.read()
    text, tickets = read_wheel(text)
    number_range, line_length = wheel[:2]
    if not tickets or any(
        len(set(ticket)) != line_length or ticket[-1] >= number_range for ticket in tickets
    ):
        print(f"{path} does not hold a wheel of {line_length}-number lines from 1 to {number_range}.")
        return 1
    report = build_report(*wheel, tickets)
    if command and read_result(text)[1]:
        # The record of commands is the end of the text; this one joins it.
        # (A file of bare lines of numbers is left as bare lines.)
        recorded = saved_commands(text)
        text = text.partition("\n" + COMMANDS_HEADING)[0].rstrip("\n")
        if recorded[-1:] != [command]:
            recorded.append(command)
        text = "\n".join([text, *commands_section(recorded)])
    with open(path, "w") as file:
        file.write(attach_report(text, report))
    print(format_report(report))
    print(f"Report added to {path}")
    return 0


def _remove(*paths: str) -> None:
    for path in paths:
        if os.path.isfile(path):
            os.remove(path)


def _counted_lines(count: int) -> str:
    return "One line" if count == 1 else f"{count} lines"


# How a lonely-draws-first build is named on a wheel's record of runs.
LONELY_RUN = "full search with the lonely draws weighted up"
# How a build from families of lines is named on a wheel's record of runs.
FAMILIES_RUN = "whole families of lines round a ring, the lonely draws first"


# --parts: a smaller wheel is built first if at least this share of the lines
# pass through it, and it has no more draws or possible lines than this; so
# many of them at most, in so many rounds (the plan is made again after each).
PARTS_SHARE = 0.15
PARTS_DRAWS = 3_000_000
PARTS_MOST = 4
PARTS_ROUNDS = 2
# A wheel is put together only if it comes to no more lines than this.
PARTS_LINES = 500_000
# --parts scouts first: a small wheel that could make the wheel smaller if it came to
# the fewest lines it could have is built quickly (full search, then the weighted
# searches for this effort) so that its real size is planned with.  One of no more draws
# or possible lines than this, so many in all, in so many rounds of planning; and only
# for a wheel with more draws than that itself, which is not quickly built whole.
SCOUT_DRAWS = 100_000
SCOUT_EFFORT = 0.001
SCOUT_MOST = 250
SCOUT_ROUNDS = 60


def _scout(wheel: tuple[int, int, int, int], options: argparse.Namespace, reference: bool = False) -> int:
    """Build, quickly, the small wheels the wheel might be put together from, so that the
    plan knows their sizes; returns how many were built.

    The plan is made with every small wheel that is not saved taken at the fewest lines
    it could have.  The wheels that plan leans on are built and saved with the scouted
    wheels of the results directory (see compose.SCOUTED_DIRECTORY), and the plan is made
    again, until it leans on nothing that is not built: no split of the numbers that
    could have given a smaller wheel has then been left untried."""
    from . import compose

    if comb(wheel[0], wheel[2]) <= SCOUT_DRAWS:
        return 0
    folder = os.path.join(options.results, compose.SCOUTED_DIRECTORY)
    tried: set[tuple[int, int, int, int]] = set()
    built = 0
    for _ in range(SCOUT_ROUNDS):
        saved = compose.saved_wheels(options.results, reference=reference)
        saved.pop(wheel, None)
        try:
            parts = compose.Plan(
                wheel, saved, guess=True, factor=1, most_draws=SCOUT_DRAWS, most_lines=SCOUT_DRAWS,
                barred=frozenset(saved) | tried,
            ).to_build()
        except compose.ComposeError:
            break
        if not parts:
            break
        for part in parts:
            tried.add(part)
            number_range, line_length, picked, guarantee = part
            if not fits_in_memory(number_range, line_length, guarantee, picked):
                continue
            if not built:
                print("Building the small wheels it might be put together from, quickly, to plan with "
                      f"(saved in {folder})", flush=True)
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    main([
                        str(number_range), str(line_length), str(guarantee), str(picked),
                        "--weighted", "--weighted-effort", f"{SCOUT_EFFORT:g}",
                        "--seed", str(options.seed), "--no-report", "--results", folder,
                    ])
                except SystemExit:
                    # Not a wheel the program builds directly: the plan does without it.
                    pass
            found = _named_wheels([folder], part)
            built += bool(found)
            print(f"  {number_range}/{line_length}/{guarantee}/{picked}: "
                  + (f"{min(found)[0]} lines" if found else "cannot be built directly"), flush=True)
        if len(tried) >= SCOUT_MOST:
            break
    return built


def _parts_plan(wheel: tuple[int, int, int, int], options: argparse.Namespace, reference: bool = False):
    """The plan (see compose.Plan) for the wheel from smaller wheels on separate groups
    of its numbers, once the small wheels it might be put together from have been built
    quickly (see _scout) and the smaller wheels that carry most of its lines have been
    built with the symmetric build and the weighted searches, and saved in the results
    directory.  With `reference` the wheels of the reference directory are drawn on as
    well.  None if there is no way to make the wheel like this."""
    # Imported here: compose draws on this module for the report.
    from . import compose

    def planned() -> Optional[compose.Plan]:
        saved = compose.saved_wheels(options.results, reference=reference)
        # The wheel itself, if it is saved, is not a smaller wheel to make it from.
        saved.pop(wheel, None)
        try:
            return compose.Plan(wheel, saved)
        except compose.ComposeError:
            return None

    seconds = max(1.0, options.symmetric_seconds / 10)
    _scout(wheel, options, reference)
    plan = planned()
    for _ in range(PARTS_ROUNDS):
        if plan is None:
            return None
        worth = [
            part for share, part, _ in plan.worth_building()
            if share >= PARTS_SHARE and comb(part[0], part[2]) <= PARTS_DRAWS
            and comb(part[0], part[1]) <= PARTS_DRAWS
            and fits_in_memory(part[0], part[1], part[3], part[2])
        ][:PARTS_MOST]
        if not worth:
            break
        for number_range, line_length, picked, guarantee in worth:
            print(f"Building the smaller wheel {number_range}/{line_length}/{guarantee}/{picked}",
                  flush=True)
            try:
                main([
                    str(number_range), str(line_length), str(guarantee), str(picked),
                    "--symmetric", "--weighted", "--symmetric-seconds", f"{seconds:g}",
                    "--seed", str(options.seed), "--no-report", "--results", options.results,
                ])
            except SystemExit:
                # Not a wheel the program builds directly: the plan does without it.
                print("It cannot be built directly; left as it was planned.", flush=True)
        plan = planned()
    return plan


def parts_build(
    wheel: tuple[int, int, int, int], options: argparse.Namespace
) -> Optional[tuple[list[Ticket], str]]:
    """The wheel put together from smaller wheels on separate groups of its
    numbers (see compose.py and _parts_plan): its lines, and a note of what it
    is made from.  Only wheels this program built are drawn on.  None if there
    is no way to make the wheel like this, or it would be too large."""
    from . import compose

    plan = _parts_plan(wheel, options)
    if plan is None:
        return None
    try:
        if plan.lines_of() > PARTS_LINES or plan.made_from(wheel)[0] == "saved":
            return None
        lines = plan.lines(wheel)
    except compose.ComposeError:
        return None
    for row in plan.describe():
        print("  " + row, flush=True)
    note = "made from smaller wheels (range/line length/guarantee/picked): " + "; ".join(plan.describe())
    return [tuple(int(number) for number in line) for line in lines], note


# For each search of a wheel made a layer at a time (see layers.more_numbers): the
# seconds a try at fewer lines gets, the failures in a row it ends on, how many
# times the search is run (the fewest lines kept: how far one gets is partly luck),
# and the most searches run at once.
LAYER_SECONDS = 30.0
LAYER_ATTEMPTS = 4
LAYER_TRIES = 3
LAYER_WORKERS = 8


def _own_lines(wheel: tuple[int, int, int, int], options: argparse.Namespace) -> Optional[list[Ticket]]:
    """The lines (numbers from 0) of the smallest wheel saved for these numbers that
    is this program's own work, or None."""
    from . import compose

    found = compose.saved_wheels(options.results, reference=False).get(wheel)
    if found is None:
        return None
    try:
        return [tuple(int(number) for number in line) for line in compose.read_lines(found[1], wheel)]
    except (compose.ComposeError, OSError):
        return None


def _built(wheel: tuple[int, int, int, int], options: argparse.Namespace, way: str) -> Optional[list[Ticket]]:
    """The lines of a smaller wheel another wheel is made from: the one saved, or
    one built now in the way given (--layers, --parts) and saved like any other."""
    lines = _own_lines(wheel, options)
    if lines is None:
        number_range, line_length, picked, guarantee = wheel
        print(f"Building {number_range}/{line_length}/{guarantee}/{picked} first", flush=True)
        try:
            main([str(number_range), str(line_length), str(guarantee), str(picked), way,
                  "--seed", str(options.seed), "--no-report", "--results", options.results])
        except SystemExit:
            pass
        lines = _own_lines(wheel, options)
    return lines


# How a wheel's record names the wheel a build a layer at a time started from.
LAYERS_RUN = "a layer at a time from"


def layers_start(wheel: tuple[int, int, int, int], options: argparse.Namespace) -> Optional[str]:
    """What a build a layer at a time of this wheel would start from now, as the
    wheel's record has it: the wheel below and its lines.  None where the wheel is
    not one for it, or the wheel below is not saved yet."""
    from . import layers

    number_range, line_length, picked, guarantee = wheel
    parameters = (number_range, line_length, guarantee, picked)
    below = layers.level_below(parameters) if layers.layered(parameters) else None
    if below is None:
        return None
    if below[0] == below[3]:
        count = 1
    else:
        lines = _own_lines((below[0], below[1], below[3], below[2]), options)
        if lines is None:
            return None
        count = len(lines)
    return f"{LAYERS_RUN} {below[0]}/{below[1]}/{below[2]}/{below[3]} ({count} lines)"


def layers_tried(wheel: tuple[int, int, int, int], options: argparse.Namespace, runs: list[str]) -> bool:
    """Whether the wheel's record has it made a layer at a time from the wheel
    below as that wheel is saved now: the build would come to the same again."""
    start = layers_start(wheel, options)
    return start is not None and any(start in run for run in runs)


def layers_build(
    wheel: tuple[int, int, int, int], options: argparse.Namespace, designed: bool = False
) -> Optional[tuple[list[Ticket], str]]:
    """The wheel made a layer at a time (see layers.py): its lines, and a note of
    what it is made from.  None where it is not a wheel for that.

    `designed` (--plane) starts from the wheel on 25 numbers instead, and the
    searches for lines of eight on those choose from the eights of the
    projective plane first (see plane.py).

    The wheel on fewer numbers it starts from is the one saved - a wheel kept in a
    folder for its range first - or is built the same way and saved; so are the
    whole wheels the larger searches start from (built with --parts).  Only wheels
    this program built are drawn on."""
    from . import layers, plane

    number_range, line_length, picked, guarantee = wheel
    parameters = (number_range, line_length, guarantee, picked)
    if not layers.layered(parameters):
        return None
    below = plane.plane_below(parameters) if designed else layers.level_below(parameters)
    if below is None:
        return None if designed else ([tuple(range(line_length))], "a single line: every number is drawn")
    if below[0] == below[3]:
        lines: Optional[list[Ticket]] = [tuple(range(line_length))]
    else:
        lines = _built((below[0], below[1], below[3], below[2]), options, "--layers")
    if lines is None:
        return None

    def wheel_for(part: tuple[int, int, int, int]) -> Optional[list[Ticket]]:
        key = (part[0], part[1], part[3], part[2])
        if comb(part[0], part[3]) < layers.START_DRAWS:
            return _own_lines(key, options)
        return _built(key, options, "--parts")

    name = f"{below[0]}/{below[1]}/{below[2]}/{below[3]}"
    said: list[str] = []

    def note(text: str) -> None:
        said.append(text)
        print("  " + text, flush=True)

    print(f"From {name} ({len(lines)} lines), with {number_range - below[0]} numbers added", flush=True)
    try:
        made = layers.more_numbers(
            lines, parameters, below, LAYER_SECONDS, LAYER_ATTEMPTS, options.seed, note,
            workers=max(1, min(LAYER_WORKERS, (os.cpu_count() or 2) // 2)), tries=LAYER_TRIES,
            wheel_for=wheel_for, design_for=plane.design_for if designed else None,
        )
    except EngineError as error:
        print(str(error), flush=True)
        return None
    return made, (f"made {LAYERS_RUN} {name} ({len(lines)} lines) with "
                  f"{number_range - below[0]} numbers added"
                  + (", lines chosen from the plane of 21 points first" if designed else "")
                  + ": " + "; ".join(said))


def large_build(wheel: tuple[int, int, int, int], options: argparse.Namespace, command: str) -> int:
    """A wheel with more draws than can be kept track of: put together from smaller
    wheels (see compose.py) and saved, as `python -m unimatrix_zero.compose` does.

    The smaller wheels worth building, and small enough to build, are built first; the
    saved wheels are drawn on, those of the reference directory too unless --parts was
    asked for.  Nothing is searched and no draw is looked at, so there is no search for
    a smaller wheel afterwards and no coverage report: the wheel is complete by the way
    it is put together."""
    from . import compose

    started = time.perf_counter()
    number_range, line_length, picked, guarantee = wheel
    print(f"{number_range}/{line_length}/{guarantee}/{picked} has {comb(number_range, picked):,} draws, "
          "more than can be kept track of on this machine: it is put together from smaller wheels, "
          "saved ones among them, and nothing is searched.", flush=True)
    plan = _parts_plan(wheel, options, reference=not options.parts)
    try:
        if plan is None:
            raise compose.ComposeError("there is no way to put it together from smaller wheels")
        lines = plan.lines_of()
        print(f"From smaller wheels: {lines} lines (no wheel has fewer than {compose.lowest_lines(wheel)})")
        for row in plan.describe():
            print("  " + row)
        worth = compose.worth_rows(plan)
        for row in worth:
            print(row)
        already = compose.saved_wheels(options.results, reference=False).get(wheel)
        if already is not None and already[0] <= lines and not options.overwrite:
            print(f"{already[1]} is already saved with {already[0]} lines; the smaller wheels saved now "
                  "give no fewer." + (" Build the smaller wheels listed above and run this again." if worth else ""))
            return 0
        os.makedirs(options.results, exist_ok=True)
        # In place of the wheel kept for these numbers, if it is smaller (see place_to_save).
        path, replaced, placed = place_to_save(
            options.results, wheel, lines, own=not compose.draws_on_reference(plan, options.results)
        )
        written = compose.write_wheel(
            plan, path, lambda: time.perf_counter() - started, note=print, command=command
        )
        _remove(*replaced)
    except compose.ComposeError as error:
        print(f"Cannot make this wheel: {error}")
        return 1
    print(f"Total lines: {written}")
    print(f"Written to file {path}")
    if placed:
        print(placed)
    print("No coverage report, and no search for a smaller wheel: there are too many draws to look at. "
          "The wheel is complete by the way it is put together.")
    return 0


def main(arguments: Optional[Sequence[str]] = None) -> int:
    options = _parse(arguments)
    # Every line is written as it is printed, to a log file as to a terminal
    # (nohup ... > output.log), so a long build can be followed.
    line_buffered = getattr(sys.stdout, "reconfigure", None)
    if line_buffered is not None:
        line_buffered(line_buffering=True)
    wheel = (options.range, options.line_length, options.picked, options.guarantee)
    # The smallest wheel saved for these numbers, if any (see saved_wheel_path).
    path = saved_wheel_path(options.results, wheel)
    # The command as typed, for the record in the results file.
    command = command_line("python -m unimatrix_zero", sys.argv[1:] if arguments is None else arguments)
    if options.report:
        return _report_saved_wheel(path, options.results, wheel, command)
    # A wheel with more draws than can be kept track of is put together from smaller
    # wheels, unless another way to come by it was asked for.
    try:
        validate_parameters(options.range, options.line_length, options.guarantee, options.picked)
        too_large = not fits_in_memory(options.range, options.line_length, options.guarantee, options.picked)
    except EngineError:
        too_large = False
    if too_large and not (options.join or options.symmetric or options.reference or options.coded
                          or options.lonely or options.families):
        return large_build(wheel, options, command)
    saved = path is not None and not options.overwrite
    # With --auto, unless a way to come by the wheel was asked for: the wheel is
    # put together from smaller wheels as well, whatever it starts from.
    auto_parts = False
    if options.auto:
        # --auto: the steps follow from what is saved (see the help text).
        options.optimise = options.weighted = options.swap = True
        if (options.join or options.symmetric or options.reference or options.coded
                or options.lonely or options.parts or options.families or options.layers
                or options.plane):
            start = "as asked"
        else:
            auto_parts = True
            if saved_wheel_path(os.path.join(options.results, REFERENCE_DIRECTORY), wheel) is not None:
                options.reference = True
                start = "a reference wheel is there: --reference"
            elif saved:
                start = "a wheel is already saved: it is made smaller"
            elif not options.restart and any(
                os.path.isfile(name)
                for name in (checkpoint_path(options.results, wheel), earlier_checkpoint_path(options.results, wheel))
            ):
                start = "an unfinished build is saved: it is continued"
            elif coded_fits((options.range, options.line_length, options.guarantee, options.picked)):
                options.coded = True
                start = "nothing is saved, and the wheel has the shape for it: a new build with --coded"
            else:
                options.symmetric = True
                start = "nothing is saved: a new build with --symmetric"
            start += ", and the wheel from smaller wheels (--parts)"
            if lonely_fits((options.range, options.line_length, options.guarantee, options.picked)):
                start += " and the one with the lonely draws first (--lonely)"
            if families_within_reach((options.range, options.line_length, options.guarantee, options.picked)):
                start += " and the one from families of lines (--families)"
            if layers_within_reach((options.range, options.line_length, options.guarantee, options.picked)):
                start += " and the one made a layer at a time (--layers)"
            start += ", keeping the smallest"
        print(f"Auto: {start}; then --optimise, then --weighted, then --swap.", flush=True)
    # --reference: a wheel from the reference directory stands in for a build,
    # unless a wheel at least as small is already saved.
    reference: list[Ticket] = []
    if options.reference:
        directory = os.path.join(options.results, REFERENCE_DIRECTORY)
        reference_path = saved_wheel_path(directory, wheel)
        if reference_path is None:
            print(f"No reference wheel for these numbers is in {directory}.")
            return 1
        try:
            reference = load_saved_wheel(reference_path, options.range, options.line_length)[0]
        except (CoverError, OSError) as error:
            print(f"Cannot use {reference_path}: {error}.")
            return 1
        if saved:
            try:
                lines_already = len(load_saved_wheel(path, options.range, options.line_length)[0])
            except (CoverError, OSError):
                lines_already = len(reference) + 1
            if lines_already <= len(reference):
                print(f"{path} is already as small as the reference wheel of {len(reference)} lines.")
                reference = []
            else:
                saved = False
    parameters = (options.range, options.line_length, options.guarantee, options.picked)
    # A saved wheel can be polished only where the complement is a symmetry.
    polishing = saved and options.symmetric and has_complement(parameters)
    if saved and not (options.optimise or options.swap or options.weighted or polishing):
        print(f"{path} already exists; use --optimise, --weighted or --swap to make that wheel smaller, "
              "or --overwrite to build it again.")
        return 1
    tickets: list[Ticket] = []
    seconds_before = 0.0
    partial = checkpoint_path(options.results, wheel)
    earlier_partial = earlier_checkpoint_path(options.results, wheel)
    lines_saved = 0
    runs: list[str] = []
    # The commands that made the saved wheel, then this one.
    commands: list[str] = []
    saved_report = ""
    if saved:
        try:
            tickets, seconds_before, runs, saved_report = load_saved_wheel(
                path, options.range, options.line_length
            )
        except (CoverError, OSError) as error:
            print(f"Cannot make {path} smaller: {error}. Use --overwrite to build it again.")
            return 1
        lines_saved = len(tickets)
        with open(path) as file:
            commands = saved_commands(file.read())
        print(f"Starting from the {lines_saved} lines saved in {path}")
    # An unfinished build, or a smaller wheel from an optimise run that was cut short.
    unfinished = next((name for name in (partial, earlier_partial) if os.path.isfile(name)), None)
    continued = unfinished is not None and not options.restart
    if continued:
        try:
            tickets, seconds_before = load_checkpoint(unfinished, options.range, options.line_length)
        except (CoverError, OSError) as error:
            print(f"Cannot continue from {unfinished}: {error}. Use --restart to start again.")
            return 1
        print(f"Continuing from {len(tickets)} lines saved earlier in {unfinished}")

    if reference and not continued:
        tickets = list(reference)
        runs.append(f"started from the {len(reference)} lines of the reference wheel {reference_path}")
        print(f"Starting from the {len(reference)} lines of the reference wheel {reference_path}")
    progress = _Progress(tickets, partial, seconds_before)

    def smallest() -> bool:
        """Whether the wheel so far has as few lines as any wheel can have."""
        return bool(tickets) and len(tickets) <= minimum_lines(*parameters)

    # A new build is over at once where a complete wheel that no wheel can be
    # smaller than is known: lines with no number in common, or every two numbers
    # within groups of the numbers for lines of two (see engine.proven_wheel).
    proven = None
    # The wheel a coverage report was last worked out for, and the report (see below).
    checked: Optional[tuple[list[Ticket], CoverageReport]] = None
    if not (saved or continued or reference or options.join):
        proven = proven_wheel(*parameters)
    if proven is not None:
        tickets[:] = proven[0]
        options.symmetric = options.coded = options.lonely = options.parts = options.families = False
        options.optimise = options.swap = options.weighted = auto_parts = False
        built = f"{_counted_lines(len(tickets))}{proven[1]}"
        runs.append(f"built as {built}: no wheel can have fewer lines")
        print(f"{built}: a complete wheel, and no wheel can have fewer lines.", flush=True)
    try:
        if polishing:
            # Symmetric polish of a saved wheel (see polish_wheel).
            print(f"Polishing the {len(tickets)} lines in complement pairs", flush=True)
            lines_before, started = len(tickets), progress.seconds

            def polished(wheel: list[Ticket]) -> None:
                # Kept in the same list, so a stopped run continues from here.
                tickets[:] = wheel
                progress.save()

            # The symmetric part of the wheel is frozen, as it is in a build.
            core = symmetric_core(parameters, tickets)
            if core:
                print(f"Freezing the {len(core)} lines that are symmetric", flush=True)
            polish_wheel(
                parameters, list(tickets), options.symmetric_seconds, found=polished,
                note=lambda text: print(text, flush=True), seed=options.seed, frozen=core,
            )
            runs.append(
                f"{lines_before} to {len(tickets)} lines in "
                f"{format_duration(progress.seconds - started)} (polished in complement "
                f"pairs, {options.symmetric_seconds:g} seconds per round, seed {options.seed})"
            )
        elif reference and not continued and not options.no_rebuild:
            # Rebuilt by way of its near symmetries (see rebuild_wheel): another
            # wheel, often one that lines can be taken out of.
            print("Looking for near symmetries of the reference wheel", flush=True)
            symmetric_module.RELATION_LIMIT = int(options.symmetric_pairs * 1e6)
            rebuilt = rebuild_wheel(
                parameters, tickets, options.symmetric_seconds, options.seed,
                note=lambda text: print(text, flush=True),
            )
            if rebuilt is not None:
                runs.append(
                    f"rebuilt by way of its near symmetries: {len(tickets)} to {len(rebuilt)} lines "
                    f"({options.symmetric_seconds:g} seconds per stage, seed {options.seed})"
                )
                tickets[:] = rebuilt
                progress.save()
                print(f"Rebuilt: {len(tickets)} lines", flush=True)
        elif options.join and (saved or continued):
            print("--join only applies to a new build; carrying on from the saved lines.")
        elif options.join:
            # A complete wheel from two saved ones; nothing is searched for here.
            try:
                tickets[:] = load_joined_wheel(options.results, wheel)
            except CoverError as error:
                print(f"Cannot join this wheel: {error}.")
                return 1
            progress.save()
            print(f"Joined: {len(tickets)} lines", flush=True)
        elif options.coded and (saved or continued):
            print("--coded only applies to a new build; carrying on from the saved lines.")
        elif options.coded:
            # Built in blocks of four from coded pairs (see coded.py): complete as it comes.
            try:
                tickets[:] = coded_build(
                    parameters, options.seed, note=lambda text: print(text, flush=True),
                    tries=options.coded_tries,
                )
            except EngineError as error:
                print(f"{error} Building with full search.", flush=True)
            else:
                progress.save()
                tries = "1 try" if options.coded_tries == 1 else f"{options.coded_tries} tries"
                runs.append(f"built in blocks of four from coded pairs, {tries} from seed {options.seed}")
                print(f"Coded build: {len(tickets)} lines", flush=True)
        elif options.lonely and (saved or continued):
            print("--lonely only applies to a new build; carrying on from the saved lines.")
        elif options.lonely:
            # Full search with the lonely draws weighted up (see lonely.py): complete as it comes.
            try:
                tickets[:] = lonely_build(
                    parameters, note=lambda text: print(text, flush=True), power=options.lonely_power,
                )
            except EngineError as error:
                print(f"{error} Building with full search.", flush=True)
            else:
                progress.save()
                runs.append(f"built by {LONELY_RUN} (power {options.lonely_power:g})")
                print(f"Lonely-draws-first build: {len(tickets)} lines", flush=True)
        elif options.families and (saved or continued):
            print("--families only applies to a new build; carrying on from the saved lines.")
        elif options.families:
            # Whole families of lines round a ring (see families.py): complete as it comes.
            try:
                tickets[:], power, ways = families_build(parameters, note=lambda text: print(text, flush=True))
            except EngineError as error:
                print(f"{error} Building with full search.", flush=True)
            else:
                progress.save()
                runs.append(f"built from {FAMILIES_RUN} (power {power:g}, {ways} ways)")
                print(f"Build from families of lines: {len(tickets)} lines", flush=True)
        elif options.parts and (saved or continued):
            print("--parts only applies to a new build; carrying on from the saved lines.")
        elif options.parts:
            # Put together from smaller wheels (see parts_build): complete as it comes.
            made = parts_build(wheel, options)
            if made is None:
                print("No way to make this wheel from smaller wheels; building with full search.",
                      flush=True)
            else:
                tickets[:] = made[0]
                progress.save()
                runs.append(made[1])
                print(f"From smaller wheels: {len(tickets)} lines", flush=True)
        elif (options.layers or options.plane) and (saved or continued):
            print(f"{'--plane' if options.plane else '--layers'} only applies to a new build; "
                  "carrying on from the saved lines.")
        elif options.layers or options.plane:
            # A layer at a time from a wheel on fewer numbers (see layers_build).
            made = layers_build(wheel, options, designed=options.plane)
            if made is None:
                print("This wheel is not one to make a layer at a time"
                      + (" from a wheel on 25 numbers" if options.plane else "")
                      + "; building with full search.", flush=True)
            else:
                tickets[:] = made[0]
                progress.save()
                runs.append(made[1])
                print(f"A layer at a time: {len(tickets)} lines", flush=True)
        elif options.symmetric and (saved or continued):
            print("--symmetric only applies to a new build; carrying on from the saved lines.")
        elif options.symmetric:

            def found(wheel: list[Ticket]) -> None:
                # Kept in the same list, so a stopped build has a complete wheel saved.
                tickets[:] = wheel
                progress.save()

            # --symmetric-pairs: how large a relation the orbit searches may tabulate.
            symmetric_module.RELATION_LIMIT = int(options.symmetric_pairs * 1e6)
            try:
                symmetric_build(
                    parameters, options.symmetric_seconds, options.seed, found=found,
                    note=lambda text: print(text, flush=True),
                )
            except EngineError as error:
                print(f"{error} Building with full search only.", flush=True)
            else:
                # Neither build is reliably the smaller, so full search runs as well -
                # unless no wheel can be smaller than the symmetric one.
                # Until it has finished, the symmetric wheel is the one saved.
                full: list[Ticket] = []
                if not smallest():
                    print(f"Symmetric build: {len(tickets)} lines; now building with full search",
                          flush=True)
                    generate(
                        parameters, full, [], GenerateOptions(),
                        _Progress(full, partial, progress.seconds, saves=False).emit, lambda: False,
                    )
                    smaller = "full search" if len(full) < len(tickets) else "symmetric"
                    print(f"Symmetric build: {len(tickets)} lines; full search: {len(full)} lines; "
                          f"keeping the {smaller} wheel", flush=True)
                if full and len(full) < len(tickets):
                    tickets[:] = full
                progress.save()
        if proven is None and (continued or not saved):
            complete = False
            if tickets:
                # Nothing more is printed until this is done: minutes, for a large wheel.
                print(f"Working out what the {len(tickets)} lines cover", flush=True)
                if quick_report(*wheel[:3], tickets):
                    # The report says whether anything is left to cover, far sooner than
                    # the search can be set up; it is kept for the results file.
                    checked = (list(tickets), build_report(*wheel, tickets))
                    complete = checked[1].guarantee_met
            if complete:
                print(f"{len(tickets)} lines, 100.00% covered", flush=True)
            else:
                generate(
                    parameters, tickets, [False] * len(tickets), GenerateOptions(),
                    progress.emit, lambda: False,
                )
        if auto_parts and proven is None and not smallest():
            # --auto: the wheel from smaller wheels is kept if it is the smaller,
            # whether the other was built just now, saved, continued or a reference.
            direct = "direct build" if not (saved or continued or reference) else "wheel so far"
            print(f"{direct.capitalize()}: {len(tickets)} lines; now building from smaller wheels", flush=True)
            made = parts_build(wheel, options)
            if made is None:
                print("No way to make this wheel from smaller wheels.", flush=True)
            else:
                smaller = "wheel from smaller wheels" if len(made[0]) < len(tickets) else direct
                print(f"{direct.capitalize()}: {len(tickets)} lines; from smaller wheels: {len(made[0])} "
                      f"lines; keeping the {smaller}", flush=True)
                if len(made[0]) < len(tickets):
                    tickets[:] = made[0]
                    runs.append(made[1])
                    progress.save()
        if (auto_parts and proven is None and not smallest() and lonely_fits(parameters)
                and not any(LONELY_RUN in run for run in runs)):
            # --auto: the lonely-draws-first build as well, for the wheels it is for.
            # It gives the same wheel every time, so a wheel whose record has it is not built again.
            print(f"{len(tickets)} lines so far; now building with the lonely draws first", flush=True)
            try:
                lonely = lonely_build(
                    parameters, note=lambda text: print(text, flush=True), power=options.lonely_power,
                )
            except EngineError as error:
                print(f"{error} No lonely-draws-first build.", flush=True)
            else:
                kept = len(lonely) < len(tickets)
                print(f"{len(tickets)} lines so far; lonely-draws-first build: {len(lonely)} lines; "
                      f"keeping the {'lonely-draws-first build' if kept else 'wheel so far'}", flush=True)
                runs.append(f"{LONELY_RUN} (power {options.lonely_power:g}) gave {len(lonely)} lines"
                            + ("" if kept else f", not fewer than the {len(tickets)} there were"))
                if kept:
                    tickets[:] = lonely
                    progress.save()
        if (auto_parts and proven is None and not smallest() and families_within_reach(parameters)
                and not any(FAMILIES_RUN in run for run in runs)):
            # --auto: the build from families of lines as well, for the wheels it is for.
            # It gives the same wheel every time, so a wheel whose record has it is not built again.
            print(f"{len(tickets)} lines so far; now building from families of lines", flush=True)
            try:
                families, power, ways = families_build(parameters, note=lambda text: print(text, flush=True))
            except EngineError as error:
                print(f"{error} No build from families of lines.", flush=True)
            else:
                kept = len(families) < len(tickets)
                print(f"{len(tickets)} lines so far; build from families of lines: {len(families)} lines; "
                      f"keeping the {'build from families of lines' if kept else 'wheel so far'}", flush=True)
                runs.append(f"{FAMILIES_RUN} (power {power:g}, {ways} ways) gave {len(families)} lines"
                            + ("" if kept else f", not fewer than the {len(tickets)} there were"))
                if kept:
                    tickets[:] = families
                    progress.save()
        if (auto_parts and proven is None and not smallest() and layers_within_reach(parameters)
                and not layers_tried(wheel, options, runs)):
            # --auto: the wheel made a layer at a time as well, for the wheels it is for.
            # What it comes to follows from the wheel below, so it is not made again
            # from a wheel below that the record has it made from already.
            print(f"{len(tickets)} lines so far; now building a layer at a time", flush=True)
            made = layers_build(wheel, options)
            if made is None:
                print("No build a layer at a time.", flush=True)
            else:
                kept = len(made[0]) < len(tickets)
                print(f"{len(tickets)} lines so far; a layer at a time: {len(made[0])} lines; "
                      f"keeping the {'wheel made a layer at a time' if kept else 'wheel so far'}", flush=True)
                runs.append(made[1] if kept else
                            f"{layers_start(wheel, options)} gave {len(made[0])} lines, "
                            f"not fewer than the {len(tickets)} there were")
                if kept:
                    tickets[:] = made[0]
                    progress.save()
        if proven is None and smallest() and (options.optimise or options.weighted or options.swap):
            # Nothing to look for: the searches are left out.
            print(f"{_counted_lines(len(tickets))}, and no wheel can have fewer: "
                  "no smaller wheel is looked for.", flush=True)
            options.optimise = options.weighted = options.swap = False
        if options.optimise:
            print(f"Complete with {len(tickets)} lines; looking for a smaller wheel", flush=True)
            lines_before, started, stopped = len(tickets), progress.seconds, False

            def reduced(wheel: list[Ticket]) -> None:
                # Kept in the same list, so a stopped run continues from here.
                tickets[:] = wheel
                progress.save()
                print(f"Reduced to {len(wheel)} lines", flush=True)

            try:
                tickets[:] = shrink(
                    parameters, tickets, options.optimise_seconds, reduced=reduced,
                    failures_allowed=options.optimise_attempts,
                )
            except KeyboardInterrupt:
                # `tickets` holds the smallest complete wheel found so far.
                stopped = True
                print(f"Stopped; keeping the wheel of {len(tickets)} lines", flush=True)
            runs.append(describe_run(
                lines_before, len(tickets), progress.seconds - started,
                options.optimise_seconds, options.optimise_attempts, stopped,
            ))
        # --weighted, then --swap: searches on a complete wheel, run the same way.
        searches = []
        if options.weighted:
            searches.append((
                "with the weighted searches",
                lambda **calls: weighted_search(
                    parameters, list(tickets), options.weighted_effort, options.seed, **calls),
                f"weighted searches, effort {options.weighted_effort:g}, seed {options.seed}",
            ))
        if options.swap:
            searches.append((
                "by swapping lines",
                lambda **calls: swap_search(
                    parameters, list(tickets), options.swap_effort, options.seed, options.swap_heat, **calls),
                f"swap search, effort {options.swap_effort:g}, seed {options.seed}"
                + (f", heat {options.swap_heat:g}" if options.swap_heat is not None else ""),
            ))
        for how, search_for, record in searches:
            print(f"Complete with {len(tickets)} lines; looking for a smaller wheel {how}", flush=True)
            lines_before, started = len(tickets), progress.seconds
            stop = threading.Event()

            def smaller(wheel: list[Ticket]) -> None:
                # Kept in the same list, so a stopped run continues from here.
                tickets[:] = wheel
                progress.save()
                print(f"Reduced to {len(wheel)} lines", flush=True)

            outcome: dict[str, object] = {}

            def look(search_for=search_for, outcome=outcome, stop=stop) -> None:
                try:
                    outcome["wheel"] = search_for(
                        cancel=stop.is_set, reduced=smaller, note=lambda text: print(text, flush=True),
                    )
                except Exception as error:
                    # Raised again where the search was started, whatever it is.
                    outcome["error"] = error

            search = threading.Thread(target=look)
            search.start()
            try:
                # Waited for in short steps, so that Ctrl+C is heard.
                while search.is_alive():
                    search.join(0.2)
            except KeyboardInterrupt:
                stop.set()
                search.join()
                print(f"Stopped; keeping the wheel of {len(tickets)} lines", flush=True)
            if "error" in outcome:
                raise outcome["error"]
            if not stop.is_set():
                # Of several wheels as small, the one the search settles on: the same every time.
                tickets[:] = outcome["wheel"]
                progress.save()
            runs.append(
                f"{lines_before} to {len(tickets)} lines in "
                f"{format_duration(progress.seconds - started)} ({record}"
                + (", stopped early)" if stop.is_set() else ")")
            )
            if stop.is_set():
                break
    except EngineError as error:
        print(f"Cannot build this wheel: {error}")
        return 1
    except KeyboardInterrupt:
        progress.save()
        print(f"Stopped with {len(tickets)} lines, saved in {partial}.")
        print("Run the same command again to continue.")
        return 130
    seconds = progress.seconds
    if saved and len(tickets) >= lines_saved:
        # The saved wheel stays, with this run added to its record.
        tickets = load_saved_wheel(path, options.range, options.line_length)[0]
        with open(path, "w") as file:
            file.write(format_result(*wheel, tickets, seconds, runs, [*commands, command]) + saved_report)
        _remove(partial, earlier_partial)
        print(f"No smaller wheel found; the run is noted in {path}.")
        return 0

    if reference and len(tickets) >= len(reference):
        # Nothing gained: the reference wheel itself is the result, saved in the
        # usual form with what was tried on its record.
        print(f"No wheel smaller than the reference wheel of {len(reference)} lines was found; "
              "the reference wheel is saved as the result.")
        runs.append(
            f"no smaller wheel found (the smallest was {len(tickets)} lines); these are the "
            f"{len(reference)} lines of the reference wheel, unchanged"
        )
        tickets = list(reference)

    text = format_result(*wheel, tickets, seconds, runs, [*commands, command])
    if not options.no_report:
        report = checked[1] if checked is not None and checked[0] == tickets else build_report(*wheel, tickets)
        text = attach_report(text, report)
        print(format_report(report))
    # Saved under its line count, so a wheel saved before in the results directory stays
    # beside it; the wheel kept in a folder for its range gives way to a smaller one that
    # is this program's own work (see place_to_save).
    os.makedirs(options.results, exist_ok=True)
    path, replaced, placed = place_to_save(options.results, wheel, len(tickets), own=not reference)
    with open(path, "w") as file:
        file.write(text)
    _remove(partial, earlier_partial, *replaced)
    print(f"Total lines: {len(tickets)}")
    print(f"Written to file {path}")
    if placed:
        print(placed)
    return 0
