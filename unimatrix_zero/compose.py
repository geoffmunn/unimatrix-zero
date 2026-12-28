"""Build a wheel out of smaller wheels, for wheels too large to search.

    python -m unimatrix_zero.compose RANGE LINE_LENGTH GUARANTEE PICKED [--plan]

Every other way of building a wheel here keeps track of every draw, which
stops being possible somewhere past two thousand million draws; 80/10/9/20 has
3.5 million million million.  This one never looks at a draw.  The numbers are
split into two groups.  A draw puts some of its numbers in the first group and
the rest in the second, and for each way that can fall a wheel on the first
group is paired with a wheel on the second: every line of the one is joined to
every line of the other.  If the first wheel is sure of j1 numbers whenever at
least d1 of the draw are in its group, and the second of j2 whenever at least
d2 are in its group, the joined lines are sure of j1 + j2 for every draw with
at least d1 in the first group and at least d2 in the second.  A handful of
such pairs, one for each stretch of how the draw can fall, makes the wheel,
and it is complete by that argument alone.

The smaller wheels are made the same way, down to wheels of one line, wheels
of lines with no number in common, and the wheels saved in the results
directory (and the folders in it named for a range: results/v=10).  Those are the part worth working on: the better the saved wheels,
the smaller the wheel made from them.  --plan lists the wheels that would
help most if they were built and saved first.

The wheel is saved in the results directory under the usual name, with the
pairs it was made from in place of the cover after each line (which cannot be
counted for a wheel this size).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from math import ceil, comb
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from . import __version__
from .engine import EngineError, minimum_lines, validate_parameters
from .report import command_line, commands_section, saved_commands, wheel_folders

RESULTS_DIRECTORY = "results"
REFERENCE_DIRECTORY = "reference"
# Inside the results directory: wheels built quickly to plan with (see cli._scout).
SCOUTED_DIRECTORY = "scouted"
# A wheel is (range, line length, picked, guarantee) throughout this module.
Wheel = tuple[int, int, int, int]
NONE = float("inf")
# The engine's own limit on draws: wheels above it cannot be built directly.
DRAW_LIMIT = 2**31
# --plan also asks what the wheel would come to if the wheels that can be
# built directly were built: it takes each at this many times the fewest lines
# any wheel could have (a guess: full search lands between 1.5 and 5 times),
# for wheels of no more than these many draws and possible lines.
GUESS_FACTOR = 4
GUESS_DRAWS = 200_000_000
GUESS_LINES = 50_000_000
# Rows of joined lines written at a time.
CHUNK_ROWS = 1_000_000
_NAME = re.compile(r"(\d+),(\d+),(\d+),(\d+)=(\d+)\.txt$")
_ROW = re.compile(r"(?:\d+(?: \([\d.]+%\))?: )?((?:\d+ )*\d+)$")


class ComposeError(Exception):
    """The wheel cannot be made from smaller wheels."""


def saved_wheels(directory: str, reference: bool = True) -> dict[Wheel, tuple[int, str]]:
    """The smallest wheel saved for each set of numbers in the directory, its
    directory of wheels built quickly to plan with (scouted) and (unless
    reference is False) its reference directory, by the names of the files:
    lines and path.  The directory and its reference directory are each read
    with the folders inside that are named for a range (v=10: see
    report.wheel_folders); of two wheels as small the one met first is taken:
    a folder for a range, the directory itself, then the scouted wheels."""
    found: dict[Wheel, tuple[int, str]] = {}
    folders = [*wheel_folders(directory), os.path.join(directory, SCOUTED_DIRECTORY)]
    if reference:
        folders += wheel_folders(os.path.join(directory, REFERENCE_DIRECTORY))
    for folder in folders:
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for name in names:
            named = _NAME.match(name)
            if named:
                number_range, line_length, guarantee, picked, lines = map(int, named.groups())
                wheel = (number_range, line_length, picked, guarantee)
                if lines < found.get(wheel, (NONE, ""))[0]:
                    found[wheel] = (lines, os.path.join(folder, name))
    return found


def draws_on_reference(plan: "Plan", directory: str) -> bool:
    """Whether a saved wheel the plan draws on is in the reference directory of
    the results directory: the wheel is then not this program's work alone."""
    reference = os.path.join(os.path.abspath(directory), REFERENCE_DIRECTORY, "")
    return any(os.path.abspath(path).startswith(reference) for path in plan.saved_used())


def read_lines(path: str, wheel: Wheel) -> np.ndarray:
    """The lines of a saved wheel, one to a row, numbers from 0 in order."""
    number_range, line_length = wheel[:2]
    rows = []
    with open(path) as file:
        for row in file:
            found = _ROW.match(row.strip())
            if found:
                numbers = found.group(1).split()
                if len(numbers) == line_length:
                    rows.append(sorted(int(number) - 1 for number in numbers))
    lines = np.array(rows, dtype=np.uint8).reshape(len(rows), line_length)
    if not rows or lines.max() >= number_range or (np.diff(lines.astype(np.int16), axis=1) <= 0).any():
        raise ComposeError(
            f"{path} does not hold a wheel of {line_length}-number lines from 1 to {number_range}"
        )
    return lines


def lowest_lines(wheel: Wheel) -> int:
    """No wheel has fewer lines than this: draws over draws one line covers, or
    for lines of two numbers, both wanted, the fewest there can be (see
    engine.paired_lines; the plan comes to it with nothing saved)."""
    number_range, line_length, picked, guarantee = wheel
    if line_length == guarantee == 2:
        return minimum_lines(number_range, line_length, guarantee, picked)
    covered = sum(
        comb(line_length, hits) * comb(number_range - line_length, picked - hits)
        for hits in range(guarantee, min(line_length, picked) + 1)
    )
    return -(-comb(number_range, picked) // covered)


class Plan:
    """The smallest way found to make each wheel up to the one asked for.

    sizes[s][a, d, j] is the number of lines of a wheel of a-number lines from
    s numbers that is sure of j whenever at least d of the draw are among
    those s numbers (NONE where there is no such wheel).  Each is the smallest
    of: one line, lines that hold enough of the numbers between them, lines
    with no number in common, a saved wheel, an easier wheel's lines (more
    picked, a lower guarantee, or a shorter line with a number added), and
    pairs of wheels on two groups of the numbers.
    """

    def __init__(
        self, wheel: Wheel, saved: Optional[dict[Wheel, tuple[int, str]]] = None,
        note: Optional[Callable[[str], None]] = None, guess: bool = False,
        factor: float = GUESS_FACTOR, most_draws: int = GUESS_DRAWS, most_lines: int = GUESS_LINES,
        barred: frozenset = frozenset(),
    ) -> None:
        self.wheel = wheel
        # With guess: wheels taken as built directly, and their lines - each at `factor`
        # times the fewest lines it could have, for wheels of no more than `most_draws`
        # draws and `most_lines` possible lines that are not `barred`.
        self.guess = guess
        self.factor, self.most_draws, self.most_lines, self.barred = factor, most_draws, most_lines, barred
        self.guessed: dict[Wheel, int] = {}
        self.range, self.line, self.picked, self.guarantee = wheel
        if not (1 <= self.guarantee <= min(self.line, self.picked) and self.line <= self.range
                and self.picked <= self.range and self.range <= 255):
            raise ComposeError("These numbers do not make a wheel.")
        self.saved = saved or {}
        self.sizes: dict[int, np.ndarray] = {}
        for numbers in range(1, self.range + 1):
            self.sizes[numbers] = self._table(numbers)
            if note is not None and numbers % 10 == 0:
                note(f"Planned wheels of up to {numbers} numbers")

    # --- the simplest wheels -------------------------------------------------

    @staticmethod
    def _simple(s: int, a: int, d: int, j: int) -> tuple[float, str]:
        """Lines and kind of the simplest wheel there is for these numbers."""
        if j == 0 or d >= s - a + j:
            return 1, "one line"
        if j == 1:
            # The draw misses s - d numbers at most: hold one more than that.
            return -(-(s - d + 1) // a), "lines holding enough numbers"
        for lines in range(2, s // a + 1):
            # See engine.separate_lines: the draw cannot spread thinly enough.
            if d - (s - lines * a) > lines * (j - 1):
                return lines, "lines with no number in common"
        return NONE, ""

    # --- the table for one count of numbers -------------------------------------

    def _shape(self) -> tuple[int, int, int]:
        return self.line + 1, self.picked + 1, self.guarantee + 1

    def _strike(self, table: np.ndarray, s: int) -> None:
        """No wheel where the numbers do not fit."""
        for a, d, j in np.ndindex(*self._shape()):
            if a > s or d > s or j > min(a, d):
                table[a, d, j] = NONE

    def _ease(self, table: np.ndarray, s: int) -> None:
        """An easier wheel's lines do for a harder one's place in the table."""
        lines, picked, guarantee = self._shape()
        for a in range(lines):
            for d in range(picked):
                for j in range(guarantee - 1, -1, -1):
                    best = table[a, d, j]
                    if j + 1 < guarantee:
                        best = min(best, table[a, d, j + 1])
                    if d > 0:
                        best = min(best, table[a, d - 1, j])
                    if 0 < a <= s:
                        best = min(best, table[a - 1, d, j])
                    table[a, d, j] = best

    def _pairs(self, first: int, second: int, a: int, j: int) -> np.ndarray:
        """Lines of each pair of wheels on groups of `first` and `second`
        numbers: [numbers of the line in the first group, picked in the first
        group, picked in the second group, guarantee in the first group]."""
        left = self.sizes[first][:a + 1, :, :j + 1]
        right = self.sizes[second][a::-1, :, j::-1]
        return left[:, :, None, :] * right[:, None, :, :]

    @staticmethod
    def _stretches(cost: np.ndarray, first: int, second: int, d: int) -> tuple[float, list[tuple[int, int]]]:
        """The cheapest pairs for every way d picked numbers can fall on the
        two groups: the lines, and each stretch (fewest, most) in the first
        group that one pair looks after.  cost[low, d - high] is the pair for
        the stretch low..high."""
        fewest, most = max(0, d - second), min(first, d)
        total = {fewest - 1: 0.0}
        start = {}
        for high in range(fewest, most + 1):
            total[high], start[high] = min(
                (total[low - 1] + cost[low, d - high], low) for low in range(fewest, high + 1)
            )
        stretches = []
        high = most
        while high >= fewest:
            stretches.append((start[high], high))
            high = start[high] - 1
        return total[most], stretches

    def _table(self, s: int) -> np.ndarray:
        table = np.full(self._shape(), NONE)
        for a, d, j in np.ndindex(*self._shape()):
            if a <= s and d <= s and j <= min(a, d):
                table[a, d, j] = self._simple(s, a, d, j)[0]
                part = (s, a, d, j)
                if (self.guess and table[a, d, j] > 1 and part != self.wheel and part not in self.barred
                        and comb(s, d) <= self.most_draws and comb(s, a) <= self.most_lines
                        and _buildable(part)):
                    lines = max(2, ceil(self.factor * lowest_lines(part)))
                    if lines < min(table[a, d, j], self.saved.get(part, (NONE, ""))[0]):
                        table[a, d, j] = self.guessed[part] = lines
        for (number_range, a, d, j), (lines, _) in self.saved.items():
            if number_range == s and a <= self.line and d <= self.picked and j <= self.guarantee:
                table[a, d, j] = min(table[a, d, j], lines)
        self._strike(table, s)
        self._ease(table, s)
        self._strike(table, s)
        for first in range(1, s // 2 + 1):
            second = s - first
            for a in range(1, min(self.line, s) + 1):
                for j in range(2, min(a, self.guarantee) + 1):
                    cost = self._pairs(first, second, a, j).min(axis=(0, 3))
                    for d in range(j, min(self.picked, s) + 1):
                        if table[a, d, j] > 1:
                            table[a, d, j] = min(table[a, d, j], self._stretches(cost, first, second, d)[0])
            self._ease(table, s)
            self._strike(table, s)
        return table

    # --- reading the plan ---------------------------------------------------------

    def lines_of(self, wheel: Optional[Wheel] = None) -> int:
        """How many lines the plan makes the wheel with."""
        s, a, d, j = wheel or self.wheel
        size = self.sizes[s][a, d, j]
        if size == NONE:
            raise ComposeError("No way was found to make this wheel from smaller wheels.")
        return int(size)

    def made_from(self, wheel: Wheel) -> tuple[str, object]:
        """How the plan makes a wheel: ("one line" and so on, lines),
        ("saved", path), ("easier", wheel) or ("pairs", (numbers in the first
        group, [(fewest, most, first wheel, second wheel), ...]))."""
        s, a, d, j = wheel
        want = self.sizes[s][a, d, j]
        lines, kind = self._simple(s, a, d, j)
        if lines == want:
            return kind, int(lines)
        hit = self.saved.get(wheel)
        if hit is not None and hit[0] == want:
            return "saved", hit[1]
        if self.guessed.get(wheel) == want:
            return "to build", int(want)
        for easier in ((s, a, d, j + 1), (s, a, d - 1, j), (s, a - 1, d, j)):
            if (easier[3] <= min(easier[1], easier[2], self.guarantee) and easier[1] >= 0
                    and self.sizes[s][easier[1], easier[2], easier[3]] == want):
                return "easier", easier
        for first in range(1, s // 2 + 1):
            second = s - first
            pairs = self._pairs(first, second, a, j)
            got, stretches = self._stretches(pairs.min(axis=(0, 3)), first, second, d)
            if got != want:
                continue
            parts = []
            for low, high in stretches:
                a1, j1 = (int(x) for x in np.unravel_index(
                    np.argmin(pairs[:, low, d - high, :]), (a + 1, j + 1)))
                parts.append((low, high, (first, a1, low, j1), (second, a - a1, d - high, j - j1)))
            return "pairs", (first, parts)
        raise ComposeError("The plan does not hold together.")   # cannot happen

    def lines(self, wheel: Wheel) -> np.ndarray:
        """The lines of a wheel in the plan, one to a row, numbers from 0 in order."""
        return np.concatenate(list(self.batches(wheel)))

    def batches(self, wheel: Wheel) -> Iterator[np.ndarray]:
        """The lines of a wheel in the plan, in batches of rows: a wheel of
        many millions of lines need never be held whole."""
        s, a, d, j = wheel
        kind, how = self.made_from(wheel)
        if kind == "saved":
            yield read_lines(how, wheel)
        elif kind == "easier":
            easier = how
            for batch in self.batches(easier):
                yield batch if easier[1] == a else _with_one_more(batch)
        elif kind == "pairs":
            first, parts = how
            for _, _, left_wheel, right_wheel in parts:
                left = self.lines(left_wheel) if left_wheel[1] else np.zeros((1, 0), np.uint8)
                right = (self.lines(right_wheel) + first).astype(np.uint8) if right_wheel[1] \
                    else np.zeros((1, 0), np.uint8)
                step = max(1, CHUNK_ROWS // len(right))
                for start in range(0, len(left), step):
                    some = left[start:start + step]
                    yield np.hstack([np.repeat(some, len(right), axis=0), np.tile(right, (len(some), 1))])
        elif kind == "to build":
            raise ComposeError(f"{_name(wheel)} has not been built.")
        elif kind == "one line":
            yield np.arange(a, dtype=np.uint8)[None, :]
        elif kind == "lines with no number in common":
            yield np.arange(how * a, dtype=np.uint8).reshape(how, a)
        else:
            # Lines one after another round the numbers until enough are held.
            rows = (np.arange(how)[:, None] * a + np.arange(a)[None, :]) % s
            yield np.sort(rows, axis=1).astype(np.uint8)

    def passes_through(self) -> dict[Wheel, tuple[str, float]]:
        """The wheels the plan makes the wheel asked for out of that are saved,
        taken as built ("to build") or made from pairs: how each is made, and
        how many of the final lines pass through it."""
        found: dict[Wheel, list] = {}

        def follow(wheel: Wheel, lines_through: float) -> None:
            kind, how = self.made_from(wheel)
            if kind == "easier":
                follow(how, lines_through)
                return
            if kind in ("saved", "to build", "pairs"):
                found.setdefault(wheel, [kind, 0.0])[1] += lines_through
            if kind == "pairs":
                for _, _, left, right in how[1]:
                    both = lines_through / self.lines_of(wheel) * self.lines_of(left) * self.lines_of(right)
                    if left[1]:
                        follow(left, both)
                    if right[1]:
                        follow(right, both)

        follow(self.wheel, float(self.lines_of()))
        return {wheel: (kind, through) for wheel, (kind, through) in found.items()}

    def scouted(self, wheel: Wheel) -> bool:
        """Whether the wheel saved for these numbers is one built quickly to plan with."""
        hit = self.saved.get(wheel)
        return hit is not None and os.path.basename(os.path.dirname(hit[1])) == SCOUTED_DIRECTORY

    def to_build(self) -> list[Wheel]:
        """With guess: the wheels the plan takes as built, most used first."""
        through = self.passes_through()
        return sorted((wheel for wheel, (kind, _) in through.items() if kind == "to build"),
                      key=lambda wheel: (-through[wheel][1], wheel))

    def worth_building(self, limit: int = 12) -> list[tuple[float, Wheel, int]]:
        """Wheels in the plan that are made from pairs but could be built
        directly, and those that were only built quickly to plan with (with
        guess: the wheels taken as built), with the share of the final lines
        that pass through each and their lines in the plan: most used first."""
        share = {
            wheel: through for wheel, (kind, through) in self.passes_through().items()
            if kind == "to build" or (not self.guess and wheel != self.wheel and (
                (kind == "pairs" and _buildable(wheel)) or (kind == "saved" and self.scouted(wheel))))
        }
        # A wheel inside another that is listed adds nothing to the list.
        ranked = sorted(((used / self.lines_of(), wheel, self.lines_of(wheel))
                         for wheel, used in share.items()), key=lambda row: (-row[0], row[1]))
        return [row for row in ranked if row[2] > lowest_lines(row[1])][:limit]

    def saved_used(self, wheel: Optional[Wheel] = None) -> list[str]:
        """The files of the saved wheels the plan draws on, in the order met."""
        paths: list[str] = []

        def follow(part: Wheel) -> None:
            kind, how = self.made_from(part)
            if kind == "saved":
                if how not in paths:
                    paths.append(how)
            elif kind == "easier":
                follow(how)
            elif kind == "pairs":
                for _, _, left, right in how[1]:
                    for side in (left, right):
                        if side[1]:
                            follow(side)

        follow(wheel or self.wheel)
        return paths

    def describe(self, wheel: Optional[Wheel] = None) -> list[str]:
        """The pairs the wheel is made from, in words, one to a row."""
        wheel = wheel or self.wheel
        kind, how = self.made_from(wheel)
        while kind == "easier":
            wheel = how
            kind, how = self.made_from(wheel)
        if kind != "pairs":
            return [f"{_name(wheel)}: {kind}" + (f" ({how})" if kind == "saved" else "")]
        first, parts = how
        rows = [f"Numbers 1 to {first} are the first group, {first + 1} to {wheel[0]} the second."]
        for low, high, left, right in parts:
            fall = f"{low}" if low == high else f"{low} to {high}"
            sides = [f"{_name(side)} ({self.lines_of(side)})" for side in (left, right) if side[1]]
            rows.append(
                f"Draws with {fall} in the first group: {' joined to '.join(sides)}"
                f" = {self.lines_of(left) * self.lines_of(right)} lines"
            )
        return rows


def _with_one_more(lines: np.ndarray) -> np.ndarray:
    """Each line with the lowest number it does not hold added."""
    count, length = lines.shape
    differs = lines != np.arange(length, dtype=np.uint8)[None, :]
    extra = np.where(differs.any(axis=1), differs.argmax(axis=1), length).astype(np.uint8)
    return np.sort(np.hstack([lines, extra[:, None]]), axis=1)


def _buildable(wheel: Wheel) -> bool:
    """Whether the wheel is one the program builds directly."""
    number_range, line_length, picked, guarantee = wheel
    try:
        validate_parameters(number_range, line_length, guarantee, picked)
    except EngineError:
        return False
    return comb(number_range, picked) < DRAW_LIMIT


def _name(wheel: Wheel) -> str:
    number_range, line_length, picked, guarantee = wheel
    return f"{number_range}/{line_length}/{guarantee}/{picked}"


def commands_behind(plan: Plan, command: str) -> list[str]:
    """The commands that make the planned wheel from nothing: those recorded
    in the saved wheels it draws on, each once, then the command itself.  A
    saved wheel with no record gets a row that says so."""
    commands: list[str] = []
    for path in plan.saved_used():
        try:
            with open(path) as file:
                recorded = saved_commands(file.read())
        except OSError:
            recorded = []
        if not recorded:
            recorded = [f"[?] no command is recorded in {os.path.basename(path)}"]
        commands.extend(row for row in recorded if row not in commands)
    return [*commands, command] if command else commands


def worth_rows(plan: Plan) -> list[str]:
    """What to print about the smaller wheels worth building and saving first (for a
    plan that guesses: the wheels it takes as built): a heading and a row for each, with
    the command that builds it ([] if there are none).  A listed wheel that is saved
    already is marked with the lines of the saved one, and a closing row says why it is
    listed all the same."""
    worth = plan.worth_building(limit=25 if plan.guess else 12)
    if not worth:
        return []
    if plan.guess:
        rows = ["The wheels that would take it there, most used first (share, lines guessed):"]
        why = "more lines than the guess for it"
    else:
        rows = ["Smaller wheels worth building and saving first (share of the lines that pass "
                "through each, its lines in this plan, the fewest any wheel could have):"]
        why = "more lines than the plan makes that wheel with, and is not used"
    for share, part, part_lines in worth:
        number_range, line_length, picked, guarantee = part
        lines = (f"about {part_lines:>8} lines" if plan.guess
                 else f"{part_lines:>9} lines, at least {lowest_lines(part):>7}")
        saved = plan.saved.get(part)
        mark = ""
        if saved:
            mark = (f"  (a quick build of {saved[0]} lines is saved)" if plan.scouted(part)
                    else f"  (already saved with {saved[0]} lines)")
        rows.append(f"  {share:6.1%}  {lines}:  python -m unimatrix_zero {number_range} {line_length} "
                    f"{guarantee} {picked}" + mark)
    if any(part in plan.saved and not plan.scouted(part) for _, part, _ in worth):
        rows.append(f"A wheel marked as already saved has {why}: only one with fewer lines "
                    "than are listed here would make this wheel smaller.")
    return rows


def write_wheel(plan: Plan, path: str, seconds: Callable[[], float],
                note: Optional[Callable[[str], None]] = None, command: str = "") -> int:
    """Write the planned wheel as a results file; returns its lines.  With a
    command (see report.command_line) the file records the commands behind
    the wheel (see commands_behind)."""
    number_range, line_length, picked, guarantee = plan.wheel
    written = 0
    with open(path, "w") as file:
        file.write("\n".join([
            "Unimatrix Zero", f"Version: {__version__}", "",
            f"Range: {number_range}", f"Line length: {line_length}",
            f"Picked: {picked}", f"Cover: {guarantee}", "", "*****", "",
        ]))
        for batch in plan.batches(plan.wheel):
            rows = (batch.astype(np.int32) + 1).astype(str)
            for row in rows:
                written += 1
                file.write(f"{written}: {' '.join(row)}\n")
            if note is not None and written >= CHUNK_ROWS:
                note(f"{written} lines written")
        file.write("\n".join([
            "*****", f"Total number of lines: {written}",
            f"Time taken: {seconds():.2f} seconds",
            "Made from smaller wheels (range/line length/guarantee/picked):",
            *("  " + row for row in plan.describe()),
            *(commands_section(commands_behind(plan, command)) if command else []), "",
        ]))
    return written


def main(arguments: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m unimatrix_zero.compose",
        description="Make a wheel out of smaller wheels: the saved wheels in the results "
        "directory and wheels simple enough to write down. Nothing is searched and no draw "
        "is looked at, so the size of the wheel is no obstacle; it is complete by the way "
        "it is put together.",
    )
    parser.add_argument("range", type=int, help="highest number in the wheel (numbers run from 1)")
    parser.add_argument("line_length", type=int, help="how many numbers are on each line")
    parser.add_argument("guarantee", type=int,
                        help="how many picked numbers at least one line is sure to have")
    parser.add_argument("picked", type=int, help="how many numbers are picked (drawn)")
    parser.add_argument("--plan", action="store_true",
                        help="do not write the wheel: say how many lines it would have, what it "
                        "would be made from, and which smaller wheels are worth building first")
    parser.add_argument("--no-reference", action="store_true", dest="no_reference",
                        help=f"leave out the wheels in the {REFERENCE_DIRECTORY} directory inside "
                        "the results directory: only wheels this program built are drawn on")
    parser.add_argument("--results", default=RESULTS_DIRECTORY, metavar="DIRECTORY",
                        help="directory the smaller wheels are read from, with the folders in it "
                        "named for a range (v=10), and the wheel is saved in (default: %(default)s); "
                        "a wheel smaller than the one kept in such a folder takes its place there")
    parser.add_argument("--report", action="store_true",
                        help="add a coverage report to the saved wheel, as a built wheel has: "
                        "every draw is then looked at, which takes minutes for a wheel with "
                        "tens of millions of draws and cannot be done for one far larger")
    options = parser.parse_args(arguments)
    line_buffered = getattr(sys.stdout, "reconfigure", None)
    if line_buffered is not None:
        line_buffered(line_buffering=True)
    wheel = (options.range, options.line_length, options.picked, options.guarantee)
    # The command as typed, for the record in the results file.
    command = command_line(
        "python -m unimatrix_zero.compose", sys.argv[1:] if arguments is None else arguments
    )
    started = time.perf_counter()
    try:
        saved = saved_wheels(options.results, reference=not options.no_reference)
        # The wheel itself, if it is saved, is not a smaller wheel to make it from.
        saved.pop(wheel, None)
        print(f"{len(saved)} saved wheels to draw on in {options.results}")
        plan = Plan(wheel, saved, note=print)
        lines = plan.lines_of()
    except ComposeError as error:
        print(f"Cannot make this wheel: {error}")
        return 1
    print(f"{_name(wheel)} from smaller wheels: {lines} lines "
          f"(no wheel has fewer than {lowest_lines(wheel)})")
    for row in plan.describe():
        print("  " + row)
    for row in worth_rows(plan):
        print(row)
    if options.plan:
        hoped = Plan(wheel, saved, guess=True)
        print(f"If the wheels that can be built directly came to {GUESS_FACTOR} times the fewest "
              f"lines they could have (a guess), the wheel would be about {hoped.lines_of()} lines.")
        for row in hoped.describe():
            print("  " + row)
        for row in worth_rows(hoped):
            print(row)
        return 0
    # Imported here: the command line draws on this module for wheels made from smaller ones.
    from .cli import _remove, _report_saved_wheel, place_to_save
    os.makedirs(options.results, exist_ok=True)
    # In place of the wheel kept for these numbers, if it is smaller (see cli.place_to_save).
    path, replaced, placed = place_to_save(
        options.results, wheel, lines, own=not draws_on_reference(plan, options.results)
    )
    try:
        written = write_wheel(plan, path, lambda: time.perf_counter() - started, note=print,
                              command=command)
    except ComposeError as error:
        print(f"Cannot make this wheel: {error}")
        return 1
    _remove(*replaced)
    print(f"{written} lines saved to {path}")
    if placed:
        print(placed)
    if options.report:
        return _report_saved_wheel(path, options.results, wheel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
