"""Coverage report for a finished wheel, attached to its results file.

The report checks the wheel from scratch, without the generator's own
bookkeeping: for every way of picking B numbers from the range (B from 2 up
to the wheel's picked count) it counts the lines that have at least A of
them (A from 2 up to the guarantee).  Each "A if B" row then says how many
of those combinations have such a line, and how many lines the best, worst
and average combination has.

With numba, and room in memory, the counts are built a size at a time, each
from the size before (see _by_size and _step_up): the work goes with the
number of combinations, not with combinations times lines, and the report
of 30/10/10/15 (155 million draws, 55,000 lines) takes two minutes where
it took hours.  Otherwise every line is counted against every combination.
"""

from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass, field
from math import comb
from typing import Sequence

import numpy as np

from . import __version__, kernel
from .cover import Ticket
from .engine import PHYSICAL_MEMORY, SCORE_THREADS, _score_pool, lex_batches, minimum_lines

REPORT_MARKER = "*****\nCoverage report"
# Line-by-combination cells compared at a time (one byte each, per thread).
REPORT_CELLS = 16_000_000

# Numbers a line can be held in as bits, for the compiled count.
COMPILED_RANGE = 64
# The share of the machine's memory the counts by size may take (see _by_size).
STEPPED_SHARE = 0.4
# The parts the combinations of one size are counted in, side by side.
STEPPED_PARTS = 512

if kernel.available:
    from numba import njit, prange

    @njit(cache=True, nogil=True)
    def _measure_compiled(batch, line_bits, lowest, top):
        """For the combinations in the batch (rows of numbers) and each needed
        count from lowest to top: combinations with a line that has that many
        right, the most and fewest such lines for one combination, and such
        lines in all; and the combinations by their best line.  The lines are
        given as bits, one for each number."""
        size = batch.shape[1]
        covered = np.zeros(top + 1, dtype=np.int64)
        most = np.zeros(top + 1, dtype=np.int64)
        fewest = np.full(top + 1, line_bits.size, dtype=np.int64)
        total = np.zeros(top + 1, dtype=np.int64)
        best = np.zeros(size + 1, dtype=np.int64)
        by_right = np.zeros(size + 1, dtype=np.int64)
        for row in range(batch.shape[0]):
            drawn = np.uint64(0)
            for column in range(size):
                drawn |= np.uint64(1) << np.uint64(batch[row, column])
            by_right[:] = 0
            for line in range(line_bits.size):
                both = line_bits[line] & drawn
                both = both - ((both >> np.uint64(1)) & np.uint64(0x5555555555555555))
                both = (both & np.uint64(0x3333333333333333)) + (
                    (both >> np.uint64(2)) & np.uint64(0x3333333333333333))
                both = (both + (both >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
                by_right[(both * np.uint64(0x0101010101010101)) >> np.uint64(56)] += 1
            lines = 0
            highest = -1
            for right in range(size, lowest - 1, -1):
                lines += by_right[right]
                if highest < 0 and lines:
                    highest = right
                if right <= top:
                    if lines:
                        covered[right] += 1
                    most[right] = max(most[right], lines)
                    fewest[right] = min(fewest[right], lines)
                    total[right] += lines
            if highest < 0:
                highest = lowest - 1
                while highest > 0 and by_right[highest] == 0:
                    highest -= 1
            best[highest] += 1
        return covered, most, fewest, total, best


    @njit(cache=True, nogil=True)
    def _whole_lines(lines, places, choose, out):
        """For every set of as many numbers as a row of `places` has: the lines it is all on."""
        for line in range(lines.shape[0]):
            for row in range(places.shape[0]):
                rank = 0
                for at in range(places.shape[1]):
                    rank += choose[lines[line, places[row, at]], at + 1]
                out[rank] += 1

    @njit(cache=True, nogil=True, parallel=True)
    def _step_up(before, whole, after, keep, pool, size, top, line_count, choose, parts):
        """The counts for every combination of `size` numbers, from those of one number fewer.

        before[rank, r - 1] is the lines with exactly r numbers of the combination of
        size - 1 numbers at that rank; after is the same for size, filled in if `keep`.
        Leaving each number of a combination out in turn, a line with r of its numbers
        is met size - r times with r and r times with r - 1, so

            sum over the smaller combinations of their count for r
                = (size - r) * count for r + (r + 1) * count for r + 1

        which gives the counts from the top r down.  The top one, where a line can hold
        the whole combination, is `whole`.  Returns, for each r, the combinations with a
        line that has at least r right, and the most, fewest and total of such lines."""
        sets = choose[pool, size]
        covered = np.zeros((parts, top + 2), dtype=np.int64)
        most = np.zeros((parts, top + 2), dtype=np.int64)
        fewest = np.full((parts, top + 2), line_count, dtype=np.int64)
        total = np.zeros((parts, top + 2), dtype=np.int64)
        known = before.shape[1]
        for part in prange(parts):
            low, high = part * sets // parts, (part + 1) * sets // parts
            if low == high:
                continue
            numbers = np.empty(size, dtype=np.int64)
            left = low
            for at in range(size - 1, -1, -1):
                number = at
                while choose[number + 1, at + 1] <= left:
                    number += 1
                numbers[at] = number
                left -= choose[number, at + 1]
            below = np.empty(size + 1, dtype=np.int64)
            sums = np.empty(top + 2, dtype=np.int64)
            exact = np.empty(top + 2, dtype=np.int64)
            for rank in range(low, high):
                # The rank of the combination without its number at each place.
                below[0] = 0
                for at in range(size):
                    below[at + 1] = below[at] + choose[numbers[at], at + 1]
                sums[:] = 0
                above = 0
                for at in range(size - 1, -1, -1):
                    smaller = below[at] + above
                    for r in range(known):
                        sums[r + 1] += before[smaller, r]
                    above += choose[numbers[at], at]
                exact[top + 1] = 0
                for r in range(top, 0, -1):
                    if r == size:
                        exact[r] = whole[rank]
                    else:
                        exact[r] = (sums[r] - (r + 1) * exact[r + 1]) // (size - r)
                    if keep:
                        after[rank, r - 1] = exact[r]
                lines = 0
                for r in range(top, 0, -1):
                    lines += exact[r]
                    if lines:
                        covered[part, r] += 1
                    if lines > most[part, r]:
                        most[part, r] = lines
                    if lines < fewest[part, r]:
                        fewest[part, r] = lines
                    total[part, r] += lines
                # The next combination in order.
                at = 0
                while at < size - 1 and numbers[at] + 1 == numbers[at + 1]:
                    numbers[at] = at
                    at += 1
                numbers[at] += 1
        return covered.sum(axis=0), _columns_most(most), _columns_fewest(fewest), total.sum(axis=0)

    @njit(cache=True, nogil=True)
    def _columns_most(values):
        out = np.zeros(values.shape[1], dtype=np.int64)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                if values[row, column] > out[column]:
                    out[column] = values[row, column]
        return out

    @njit(cache=True, nogil=True)
    def _columns_fewest(values):
        out = values[0].copy()
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                if values[row, column] < out[column]:
                    out[column] = values[row, column]
        return out


# Heading of the record of commands in a results file, and its rows.
COMMANDS_HEADING = "Commands (the version each ran under in brackets):"
_COMMAND_ROW = re.compile(r"  \d+: (.+)$")


def command_line(program: str, arguments: Sequence[str]) -> str:
    """The command as it would be typed, for the record in a results file,
    with the version it ran under in front.  The results directory is left
    out: it says where on one machine, not how."""
    kept = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
        elif argument == "--results":
            skip = True
        elif not argument.startswith("--results="):
            kept.append(f'"{argument}"' if " " in argument else argument)
    return f"[{__version__}] " + " ".join([program, *kept])


def saved_commands(text: str) -> list[str]:
    """The commands a results file records, in order ([] if it records none)."""
    commands = []
    for row in text.partition("\n" + COMMANDS_HEADING + "\n")[2].splitlines():
        found = _COMMAND_ROW.match(row)
        if not found:
            break
        commands.append(found.group(1))
    return commands


def commands_section(commands: Sequence[str]) -> list[str]:
    """The rows of the record of commands ([] for no commands)."""
    if not commands:
        return []
    return [COMMANDS_HEADING, *(f"  {number}: {command}" for number, command in enumerate(commands, start=1))]


# A folder inside a results directory that holds the wheels kept for one range: v=10.
_RANGE_FOLDER = re.compile(r"v=(\d+)", re.IGNORECASE)


def range_folders(directory: str) -> list[str]:
    """The folders inside a results directory that are named for a range (v=9,
    v=10, ...), the lowest range first.  Each holds the one wheel kept for every
    set of numbers of its range; the directory itself holds everything else:
    wheels not kept yet, trials, and wheels saved for comparison."""
    try:
        named = sorted(
            (int(found.group(1)), name) for name in os.listdir(directory)
            if (found := _RANGE_FOLDER.fullmatch(name)) and os.path.isdir(os.path.join(directory, name))
        )
    except OSError:
        named = []
    return [os.path.join(directory, name) for _, name in named]


def wheel_folders(directory: str) -> list[str]:
    """Where the wheels saved in a results directory are looked for: its
    folders for a range (see range_folders), then the directory itself.  A
    wheel is known by the name of its file, whichever of them it is in; no
    other folder is looked in."""
    return [*range_folders(directory), directory]


def shown_percent(percent: float) -> float:
    """The percentage to two decimals, never rounded onto 100 or 0: anything
    short of complete shows as at most 99.99, anything above nothing as at
    least 0.01."""
    if 0.0 < percent < 100.0:
        return min(99.99, max(0.01, round(percent, 2)))
    return round(percent, 2)


# The cover after the line is left out of wheels made from smaller wheels (see compose).
_ROW = re.compile(r"\d+(?: \([\d.]+%\))?: ([\d ]+)$")


@dataclass
class HitRow:
    """Lines with at least `needed` numbers right, over every `picked`-combination."""

    needed: int
    picked: int
    tested: int = 0          # combinations of `picked` numbers from the range
    covered: int = 0         # ... that have at least one such line
    most: int = 0            # such lines for the best combination
    fewest: int = -1         # such lines for the worst combination
    total: int = 0           # such lines summed over all combinations

    @property
    def percent(self) -> float:
        return self.covered / self.tested * 100.0

    @property
    def average(self) -> float:
        return self.total / self.tested


@dataclass
class CoverageReport:
    number_range: int
    line_length: int
    picked: int
    guarantee: int
    line_count: int
    rows: list[HitRow] = field(default_factory=list)
    # best_match[n] = combinations of `picked` numbers whose best line has n right.
    best_match: list[int] = field(default_factory=list)
    # number_use[n] = lines that number n + 1 is on.
    number_use: list[int] = field(default_factory=list)
    duplicate_lines: int = 0
    # No wheel with these numbers can have fewer lines than this.
    fewest_possible: int = 0

    @property
    def guarantee_row(self) -> HitRow:
        return next(
            row for row in self.rows
            if (row.needed, row.picked) == (self.guarantee, self.picked)
        )

    @property
    def guarantee_met(self) -> bool:
        return self.guarantee_row.covered == self.guarantee_row.tested


def _stepped_bytes(number_range: int, line_length: int, picked: int, line_count: int) -> int:
    """The most memory the counts by size take: those of two sizes next to each other."""
    width = 2 if line_count < 1 << 16 else 4
    held = [comb(number_range, size) * min(line_length, size) * width for size in range(picked)]
    return max(held[size] + held[size - 1] for size in range(1, picked)) if picked > 1 else 0


def _by_size(report: CoverageReport, tickets: Sequence[Ticket]) -> None:
    """Fill in the rows of the report a size at a time, each from the size before (see
    _step_up): every combination is looked at once for each of its numbers, not once
    for each line of the wheel."""
    pool, pick, picked, guarantee = report.number_range, report.line_length, report.picked, report.guarantee
    count = len(tickets)
    kind = np.uint16 if count < 1 << 16 else np.uint32
    lines = np.array([sorted(ticket) for ticket in tickets], dtype=np.int64)
    choose = np.array(
        [[comb(n, r) for r in range(max(picked, pick) + 2)] for n in range(pool + 2)], dtype=np.int64
    )
    before = np.array(report.number_use, dtype=kind).reshape(pool, 1)
    nothing = np.zeros(0, dtype=kind)
    for size in range(2, picked + 1):
        top = min(pick, size)
        whole = nothing
        if size <= pick:
            whole = np.zeros(comb(pool, size), dtype=kind)
            places = np.array(list(itertools.combinations(range(pick), size)), dtype=np.int64)
            _whole_lines(lines, places, choose, whole)
        keep = size < picked
        after = np.zeros((comb(pool, size), top) if keep else (1, top), dtype=kind)
        covered, most, fewest, total = _step_up(
            before, whole, after, keep, pool, size, top, count, choose, STEPPED_PARTS
        )
        tested = comb(pool, size)
        for needed in range(2, min(size, guarantee) + 1):
            report.rows.append(HitRow(
                needed, size, tested=tested, covered=int(covered[needed]), most=int(most[needed]),
                fewest=int(fewest[needed]), total=int(total[needed]),
            ))
        if size == picked:
            # A combination's best line has r right where some line has r and none has more.
            report.best_match = [tested - int(covered[1])] + [
                int(covered[r] - covered[r + 1]) for r in range(1, top + 1)
            ] + [0] * (size - top)
        before = after


def quick_report(number_range: int, line_length: int, picked: int, tickets: Sequence[Ticket]) -> bool:
    """Whether the report of this wheel is built a size at a time (see _by_size): in
    minutes at most, where counting every line against every combination can take hours."""
    return bool(
        kernel.available and tickets and all(len(set(ticket)) == line_length for ticket in tickets)
        and _stepped_bytes(number_range, line_length, picked, len(tickets)) <= PHYSICAL_MEMORY * STEPPED_SHARE
    )


def build_report(
    number_range: int, line_length: int, picked: int, guarantee: int, tickets: Sequence[Ticket]
) -> CoverageReport:
    """Check the wheel (zero-based tickets) against every combination."""
    report = CoverageReport(number_range, line_length, picked, guarantee, len(tickets))
    report.fewest_possible = minimum_lines(number_range, line_length, guarantee, picked)
    report.duplicate_lines = len(tickets) - len(set(tickets))
    # on_line[number, line] = 1 when the number is on the line.
    on_line = np.zeros((number_range, max(1, len(tickets))), dtype=np.uint8)
    for index, ticket in enumerate(tickets):
        on_line[list(ticket), index] = 1
    report.number_use = [int(count) for count in on_line.sum(axis=1)] if tickets else [0] * number_range
    if quick_report(number_range, line_length, picked, tickets):
        # With numba, and room for the counts, the report is built a size at a time.
        _by_size(report, tickets)
        return report
    batch_rows = max(1, REPORT_CELLS // on_line.shape[1])
    # With numba the lines are counted in a compiled loop, many times as fast.
    compiled = kernel.available and number_range <= COMPILED_RANGE and bool(tickets)
    if compiled:
        line_bits = np.array([sum(1 << number for number in ticket) for ticket in tickets], dtype=np.uint64)

    for size in range(2, picked + 1):
        needs = range(2, min(size, guarantee) + 1)
        rows = {needed: HitRow(needed, size, tested=comb(number_range, size)) for needed in needs}
        best_match = np.zeros(size + 1, dtype=np.int64)

        def measure(batch: np.ndarray) -> tuple[dict[int, tuple[int, int, int, int]], np.ndarray]:
            """For the batch: its best lines, and per needed count the combinations
            covered and the most, fewest and total lines with that many right."""
            if compiled:
                covered, most, fewest, total, best = _measure_compiled(batch, line_bits, 2, needs[-1])
                return {
                    needed: (int(covered[needed]), int(most[needed]), int(fewest[needed]), int(total[needed]))
                    for needed in needs
                }, best
            right = np.zeros((batch.shape[0], on_line.shape[1]), dtype=np.uint8)
            for column in range(size):
                right += on_line[batch[:, column]]
            found = {}
            for needed in needs:
                counts = np.count_nonzero(right >= needed, axis=1)
                found[needed] = (
                    int(np.count_nonzero(counts)), int(counts.max()), int(counts.min()), int(counts.sum())
                )
            return found, np.bincount(right.max(axis=1), minlength=size + 1)

        batches = lex_batches(number_range, size, batch_rows)
        while True:
            wave = list(itertools.islice(batches, SCORE_THREADS))
            if not wave:
                break
            for found, best in _score_pool().map(measure, wave):
                best_match += best
                for needed, row in rows.items():
                    covered, most, fewest, total = found[needed]
                    row.covered += covered
                    row.most = max(row.most, most)
                    row.fewest = fewest if row.fewest < 0 else min(row.fewest, fewest)
                    row.total += total
        report.rows.extend(rows.values())
        if size == picked:
            report.best_match = [int(count) for count in best_match]
    return report


def _table(headings: Sequence[str], body: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(heading), *(len(row[i]) for row in body)) for i, heading in enumerate(headings)]

    def line(cells: Sequence[str]) -> str:
        return " | ".join(cell.ljust(width) for cell, width in zip(cells, widths)) + " |"

    bar = "-" * len(line(headings))
    return [line(headings), bar, *(line(row) for row in body), bar]


def format_report(report: CoverageReport) -> str:
    """The report as text, starting with the line of stars that separates it."""
    row = report.guarantee_row
    promise = (
        f"at least {report.guarantee} right on one line when "
        f"{report.picked} numbers are picked from 1 to {report.number_range}"
    )
    if report.guarantee_met:
        verdict = f"Guarantee MET: {promise}, for all {row.tested} combinations."
    else:
        verdict = (
            f"Guarantee NOT MET: {promise}. {row.tested - row.covered} of {row.tested} "
            f"combinations have no such line."
        )
    table = _table(
        ["Hits", "Tested", "Covered", "Percent", "Most hits", "Fewest hits", "Average hits"],
        [
            [
                f"{item.needed} if {item.picked}", str(item.tested), str(item.covered),
                f"{shown_percent(item.percent):.2f}", str(item.most), str(item.fewest), f"{item.average:.2f}",
            ]
            for item in report.rows
        ],
    )
    best = [
        f"  {right} right: {count} ({shown_percent(count / row.tested * 100):.2f}%)"
        for right, count in enumerate(report.best_match)
        if count
    ]
    if not report.guarantee_met:
        size = f"A wheel for these numbers needs at least {report.fewest_possible} lines."
    elif report.line_count == report.fewest_possible:
        size = f"No wheel for these numbers can have fewer than {report.fewest_possible} lines: this one is as small as possible."
    else:
        size = (
            f"No wheel for these numbers can have fewer than {report.fewest_possible} lines "
            f"(a floor from counting, not necessarily reachable)."
        )
    use = report.number_use
    numbers = [
        f"  {' '.join(f'{number}:{count}' for number, count in group)}"
        for group in _groups(list(enumerate(use, start=1)), 10)
    ]
    text = [
        "*****",
        f"Coverage report (version: {__version__})",
        "",
        verdict,
        "",
        *table,
        "",
        '"A if B": lines with at least A numbers right when B numbers are picked.',
        "Tested: every combination of B numbers from the range.",
        "Covered: combinations that have at least one such line.",
        "Most / Fewest / Average hits: such lines for the best, worst and average combination.",
        "",
        f"Best line for each combination of {report.picked} picked numbers:",
        *best,
        "",
        f"Lines: {report.line_count} ({report.duplicate_lines} repeated)",
        size,
        f"Lines each number is on (fewest {min(use)}, most {max(use)}):",
        *numbers,
    ]
    return "\n".join(text)


def _groups(items: list, size: int) -> list[list]:
    return [items[start:start + size] for start in range(0, len(items), size)]


def read_result(text: str) -> tuple[str, list[Ticket]]:
    """Split a results file into its text without any report, and its lines."""
    wheel = text.split("\n" + REPORT_MARKER)[0].rstrip("\n")
    tickets = []
    for row in wheel.splitlines():
        found = _ROW.match(row.strip())
        if found:
            tickets.append(tuple(sorted(int(number) - 1 for number in found.group(1).split())))
    return wheel, tickets


def attach_report(text: str, report: CoverageReport) -> str:
    """The results text with the report added, replacing one already there."""
    wheel, _ = read_result(text)
    return wheel + "\n" + format_report(report)
