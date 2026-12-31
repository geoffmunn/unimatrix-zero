"""Lines of eight on 25 numbers from the projective plane of 21 points, to
start a layer of a wheel from.

The best known 30/10/10/18 wheel is 25 numbers and five more, and its lines
with two of the five are eights of the 25 taken from one small family.  21 of
the 25 are the points of the projective plane over the field of four
elements: 21 lines of five points, any two points on one line, any two lines
meeting in one point.  The family is

* the points on one or the other of two lines but not both: eight points, one
  set for each of the 210 pairs of lines;
* a hyperoval - six points, no three of them on a line (there are 168) - with
  two of the four numbers that are not points: 1008 sets.

These 1218 eights are spread far more evenly over the draws of fifteen from 25
than lines a search finds one at a time, and a few hundred of them cover
nearly all of a million draws; a search finds the lines for the few thousand
draws left (layers.rest_of_wheel).  Nothing is taken from the best known
wheel: the plane is made here from the arithmetic of the field, and the lines
are chosen for the draws a wheel leaves (`fitted`), on the numbers in a new
order each time.

`fitted` is the choice: lines of a family that cover as many as they can of
the draws left, each one taken only if it covers enough that a searched line
would not do as well.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from typing import Optional, Sequence

import numpy as np

from . import kernel
from .cover import Ticket
from .engine import lex_batches, rank_rows

# The numbers a plane design is on (21 points and four more) and the length of its lines.
PLANE_NUMBERS = 25
PLANE_LINE = 8
# A line of a design is taken where it covers this many draws no other line of
# the choice covers: about what a line found by the search covers of the draws
# left at the end, so a line worth less is better left to the search.
DESIGN_WORTH = 40
# Changes tried to a choice of lines (with numba; without it the choice is the
# first one made), and the temperatures they run from and to, in draws.
DESIGN_MOVES = 5_000_000
DESIGN_HOT = 30.0
DESIGN_COOL = 0.5

# Multiplication in the field of four elements 0, 1, 2, 3 (addition is xor).
_TIMES = ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2))


def plane_lines() -> list[frozenset[int]]:
    """The 21 lines of the projective plane over the field of four elements,
    each the five of the points 0 to 20 on it."""
    points = ([(1, first, second) for first in range(4) for second in range(4)]
              + [(0, 1, second) for second in range(4)] + [(0, 0, 1)])
    # A line is a point's worth of coordinates too: the points whose product with it is 0.
    return [
        frozenset(number for number, point in enumerate(points)
                  if _TIMES[line[0]][point[0]] ^ _TIMES[line[1]][point[1]] ^ _TIMES[line[2]][point[2]] == 0)
        for line in points
    ]


def hyperovals(lines: Sequence[frozenset[int]]) -> list[frozenset[int]]:
    """The sets of six points with no three on a line."""
    found: list[frozenset[int]] = []

    def grow(points: tuple[int, ...]) -> None:
        if len(points) == 6:
            found.append(frozenset(points))
            return
        for point in range(points[-1] + 1 if points else 0, 21):
            longer = frozenset(points) | {point}
            if all(len(longer & line) <= 2 for line in lines):
                grow((*points, point))

    grow(())
    return found


@lru_cache(maxsize=1)
def family() -> tuple[Ticket, ...]:
    """The eights of the numbers 0 to 24 (0 to 20 the points of the plane) a
    layer's lines are chosen from: two lines without the point they share, and
    a hyperoval with two of the numbers 21 to 24."""
    lines = plane_lines()
    eights = {tuple(sorted(first ^ second)) for first, second in combinations(lines, 2)}
    for oval in hyperovals(lines):
        for pair in combinations(range(21, PLANE_NUMBERS), 2):
            eights.add(tuple(sorted(oval | set(pair))))
    return tuple(sorted(eights))


def design_for(parameters: tuple[int, int, int, int]) -> Optional[tuple[Ticket, ...]]:
    """The lines to choose from for a search for the rest of the wheel (range,
    line length, guarantee, picked), or None where the plane has none: it has
    them for lines of eight on 25 numbers that have to be among the numbers drawn."""
    number_range, line_length, guarantee, picked = parameters
    if (number_range, line_length, guarantee) != (PLANE_NUMBERS, PLANE_LINE, PLANE_LINE) or picked <= line_length:
        return None
    return family()


def plane_below(parameters: tuple[int, int, int, int]) -> Optional[tuple[int, int, int, int]]:
    """The wheel on 25 numbers a wheel is made from with lines of the plane
    (see layers.more_numbers), or None where it is not a wheel for that.

    The lines with two of the new numbers are the eights, so a line has ten
    numbers; they are for the draws with three of the new numbers, so the
    wheel on 25 has two fewer picked; and there are five new numbers or more,
    since with fewer the lines for those draws are better given all three."""
    number_range, line_length, guarantee, picked = parameters
    if (line_length != PLANE_LINE + 2 or guarantee != line_length or number_range < PLANE_NUMBERS + 5
            or not line_length + 1 <= picked - 2 <= PLANE_NUMBERS):
        return None
    return (PLANE_NUMBERS, line_length, guarantee, picked - 2)


def _take_out(starts, draws, count, line):
    """One line fewer covers each of the line's draws: how many are left with none."""
    lost = 0
    for place in range(starts[line], starts[line + 1]):
        draw = draws[place]
        count[draw] -= 1
        if count[draw] == 0:
            lost += 1
    return lost


def _put_in(starts, draws, count, line):
    """One line more covers each of the line's draws: how many had none."""
    gained = 0
    for place in range(starts[line], starts[line + 1]):
        draw = draws[place]
        if count[draw] == 0:
            gained += 1
        count[draw] += 1
    return gained


def _settle(starts, draws, taken, count, worth, moves, hot, cool, seed):
    """Try `moves` changes to the choice of lines `taken` (true or false for
    each line): one line in or out, or one out and another in.  What is made
    small is the draws no line covers plus `worth` for each line taken; a
    change for the worse is kept now and then, less often as the temperature
    falls from `hot` to `cool`.  count[draw] is the lines taken that cover the
    draw and is kept up to date.  The best choice met is left in `taken`."""
    np.random.seed(seed)
    lines = taken.size
    cost = 0
    best = 0
    best_taken = taken.copy()
    for move in range(moves):
        temperature = hot * (cool / hot) ** (move / moves)
        first = np.random.randint(lines)
        second = -1
        if np.random.random() < 0.5:
            second = np.random.randint(lines)
            if taken[second] == taken[first]:
                continue
        # The line going out, and the line coming in.
        if taken[first]:
            out, into = first, second
        else:
            out, into = second, first
        change = 0
        if out >= 0:
            change += _take_out(starts, draws, count, out) - worth
        if into >= 0:
            change += worth - _put_in(starts, draws, count, into)
        if change <= 0 or np.random.random() < np.exp(-change / temperature):
            if out >= 0:
                taken[out] = False
            if into >= 0:
                taken[into] = True
            cost += change
            if cost < best:
                best = cost
                best_taken[:] = taken
        else:
            if into >= 0:
                _take_out(starts, draws, count, into)
            if out >= 0:
                _put_in(starts, draws, count, out)
    taken[:] = best_taken


if kernel.available:
    from numba import njit

    _take_out = njit(cache=True, nogil=True)(_take_out)
    _put_in = njit(cache=True, nogil=True)(_put_in)
    _settle = njit(cache=True, nogil=True)(_settle)


def fitted(
    lines: Sequence[Ticket],
    number_range: int,
    picked: int,
    covered: np.ndarray,
    rng: np.random.Generator,
    worth: int = DESIGN_WORTH,
    moves: int = DESIGN_MOVES,
) -> tuple[list[Ticket], np.ndarray]:
    """The lines among `lines` to start a search for the rest of a wheel from,
    and the draws covered with them.

    `covered` says which draws of `picked` numbers from `number_range` have a
    line already (see layers.covered_by); a line here covers a draw that holds
    all its numbers.  Lines are taken, the one that covers the most of the
    draws left first, for as long as one covers `worth` of them; then the
    choice is changed a line at a time for as long as it can be bettered
    (_settle), counting each line taken as `worth` draws left uncovered."""
    if number_range > 63 or not lines:
        return [], covered
    left_ranks, left_draws = [], []
    for batch in lex_batches(number_range, picked):
        ranks = rank_rows(batch)
        left = ~covered[ranks]
        left_ranks.append(ranks[left])
        left_draws.append(np.bitwise_or.reduce(np.uint64(1) << batch[left].astype(np.uint64), axis=1))
    ranks = np.concatenate(left_ranks)
    # Each draw left as a set of bits, and for each line the draws that hold it.
    as_bits = np.concatenate(left_draws)
    held = []
    for line in lines:
        bits = np.uint64(sum(1 << number for number in line))
        held.append(np.flatnonzero((as_bits & bits) == bits).astype(np.int32))
    starts = np.zeros(len(lines) + 1, dtype=np.int64)
    starts[1:] = np.cumsum([draws.size for draws in held])
    draws = np.concatenate(held) if held else np.zeros(0, dtype=np.int32)
    count = np.zeros(ranks.size, dtype=np.int32)
    taken = np.zeros(len(lines), dtype=bool)
    # The most a line can still add only falls, so it is counted again only when it leads.
    gains = np.diff(starts)
    while True:
        line = int(np.argmax(gains))
        gain = int(np.count_nonzero(count[held[line]] == 0))
        if gain < gains[line]:
            gains[line] = gain
            continue
        if gain < max(worth, 1):
            break
        taken[line] = True
        count[held[line]] += 1
        gains[line] = 0
    if kernel.available and moves > 0 and taken.any() and not taken.all():
        _settle(starts, draws, taken, count, worth, moves, DESIGN_HOT, DESIGN_COOL, int(rng.integers(1 << 31)))
        count[:] = 0
        for line in np.flatnonzero(taken):
            count[held[line]] += 1
    with_them = covered.copy()
    with_them[ranks[count > 0]] = True
    return [tuple(lines[line]) for line in np.flatnonzero(taken)], with_them
