"""Wheels made a layer at a time: lines that only cover what other lines leave uncovered.

A wheel on one number fewer is most of a wheel already.  Take 21/10/10/15 and
a 20/10/10/15 wheel on the numbers 1 to 20: every draw without the number 21
has one of its lines.  A draw with 21 has fourteen numbers among 1 to 20, and
many of those fourteens hold one of the lines too.  Only the fourteens that
hold none are left, and for them the new lines are searched: lines of nine
numbers from 1 to 20, each with 21 added, so that every fourteen left holds
one.  That is a wheel in its own right (20/9/9/14), except that most of its
draws are covered before it starts, so it comes out far smaller than a whole
20/9/9/14 wheel - and it is a small enough search for the full search and the
search for a smaller wheel (anneal.shrink) to do well, where the same searches
on the whole 21-number wheel do not.

`rest_of_wheel` is that search: full search, then lines taken out for as long
as the rest can be rearranged to cover everything again, both started with the
draws given as covered (engine.given_cover).  `one_more_number` makes the
wheel on one number more from it.

`more_numbers` adds several numbers at once to a wheel whose lines are as long
as its guarantee, and this is how a whole wheel is made from a single line
(`level_below` gives the wheel each one is made from).  A 19/10/10/14 wheel on
the numbers 1 to 19 covers every draw of fifteen from 23 with none or one of
the numbers 20 to 23: fourteen of its numbers are among 1 to 19.  A draw with
two of the four has thirteen among 1 to 19, and for each pair there are lines
with the pair and eight numbers from 1 to 19: the rest of a 19/8/8/13 wheel,
after the thirteens that hold a line of the 19/10/10/14 wheel.  Then each
three of the four with lines of seven, after what the lines so far cover, and
last all four with lines of six.  Every one of those is a small search of its
own, and each finds a different set of lines, so that the lines for the pairs
leave little for the threes and less for the four.

Where there are many new numbers, lines for draws with five of them need not
have all five: with seven new numbers there are seven fours with one in every
five, and seven sets of lines do the work of twenty-one (`_tops`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from math import comb
from typing import Callable, Optional, Sequence

import numpy as np

from .anneal import shrink
from .cover import Ticket
from .engine import (
    CoverageEngine, EngineError, fits_in_memory, given_cover, lex_batches, rank_rows,
    validate_parameters,
)
from .generator import GenerateOptions, generate
from .plane import fitted

# The most draws a search for the rest of a wheel is given where there is a
# choice (level_below): full search takes minutes on a million draws.
LAYER_DRAWS = 1_000_000
# From this many draws on, the search for fewer lines does little in the time
# it has, and a whole wheel for the same numbers is a better start where there
# is one (more_numbers).
START_DRAWS = 200_000
# The most new numbers for which sets of fewer than all of those in a draw are
# looked for (_tops).
TOPS_NUMBERS = 10
# A search with fewer draws than this gets less time for each try at fewer
# lines, in proportion, down to QUICK_SECONDS: it is done long before.
QUICK_DRAWS = 1_500
QUICK_SECONDS = 0.25
# The most sets of new numbers, each a search of its own, a wheel may need to
# be one that is made a layer at a time without being asked for (within_reach).
REACH_SETS = 60

# A family of lines on the numbers of a layer: the lines, and how many of a
# line's numbers have to be among those drawn for it to count.
Family = tuple[Sequence[Ticket], int]


def covered_by(numbers: int, picked: int, families: Sequence[Family]) -> np.ndarray:
    """Which draws of `picked` numbers from `numbers` are covered by the lines
    given: true or false for every draw, by its rank (see engine.rank_rows).

    Each family is its lines (numbers from 0, all of one length) and how many
    of a line's numbers have to be in a draw for the line to cover it."""
    covered = np.zeros(comb(numbers, picked), dtype=bool)
    for lines, wanted in families:
        lines = [tuple(sorted(line)) for line in lines]
        if not lines or wanted > picked:
            continue
        length = len(lines[0])
        if wanted <= 0 or length >= numbers:
            covered[:] = True
        elif wanted == length == picked:
            # A line is a draw: the engine has no wheel for that.
            covered[rank_rows(np.array(lines, dtype=np.int64))] = True
        else:
            counted = CoverageEngine(numbers, length, wanted, picked, track_tables=False)
            for line in lines:
                counted.add_ticket(line)
            covered |= counted._count > 0
    return covered


def rest_fits(parameters: tuple[int, int, int, int]) -> bool:
    """Whether rest_of_wheel can search for this wheel."""
    try:
        validate_parameters(*parameters)
    except EngineError:
        return False
    return fits_in_memory(*parameters)


def rest_of_wheel(
    parameters: tuple[int, int, int, int],
    covered: np.ndarray,
    seconds: float = 30.0,
    attempts: int = 4,
    seed: int = 0,
    note: Optional[Callable[[str], None]] = None,
    start: Optional[Sequence[Ticket]] = None,
    design: Optional[Sequence[Ticket]] = None,
) -> list[Ticket]:
    """Lines for the wheel (range, line length, guarantee, picked) that cover
    every draw not covered already (`covered`: see covered_by).

    Full search adds lines until nothing is left; then lines are taken out for
    as long as the others can be rearranged to cover everything again, with
    `seconds` for each try and `attempts` failures in a row to end on (see
    anneal.shrink).  `start` is a whole wheel for the same numbers: the lines
    of it that are not needed are taken out in the same way, and the smaller
    of the two is the result.  With every draw covered already there are no
    lines; with lines as long as a draw, the lines are the draws left.

    `design` is lines to choose from before the search (see plane.py), for a
    wheel whose guarantee is its line length: put on the numbers in an order of
    its own, the ones that cover the most of the draws left are taken first
    (plane.fitted), and the search is for what they leave."""
    number_range, line_length, guarantee, picked = parameters
    lines: list[Ticket] = []
    if covered.all():
        return lines
    if line_length == picked:
        for batch in lex_batches(number_range, picked):
            lines += [tuple(int(number) for number in row) for row in batch[~covered[rank_rows(batch)]]]
        return lines
    rng = np.random.default_rng(seed)
    left = covered.size - int(np.count_nonzero(covered))
    chosen: list[Ticket] = []
    text = ""
    if design and guarantee == line_length:
        placed = rng.permutation(number_range)
        chosen, covered = fitted(
            [tuple(sorted(int(placed[number]) for number in line)) for line in design],
            number_range, picked, covered, rng,
        )
        text = (f"{len(chosen)} lines of {line_length} chosen from a design of {len(design)}, "
                f"{covered.size - int(np.count_nonzero(covered))} draws left after them; ")
        if covered.all():
            if note:
                note(f"{left} of {covered.size} draws of {picked} from {number_range} left to cover: "
                     f"{text}no search needed")
            return chosen
    # The search is run on the numbers in an order of its own (by the seed): the
    # full search takes the first of the lines that cover the most, so that on
    # the numbers as they are every search with the same draws left finds the
    # same lines, and two sets of lines that differ leave less for a later layer.
    order = rng.permutation(number_range)
    moved = np.zeros_like(covered)
    for batch in lex_batches(number_range, picked):
        moved[rank_rows(np.sort(order[batch], axis=1))] = covered[rank_rows(batch)]
    if start:
        start = [tuple(sorted(int(order[number]) for number in line)) for line in start]
    with given_cover(number_range, line_length, guarantee, picked, moved):
        generate(parameters, lines, [], GenerateOptions(), lambda *event: None, lambda: False)
        searched = len(lines)
        if seconds > 0 and len(lines) > 1:
            lines = shrink(parameters, lines, seconds, rng=rng, failures_allowed=attempts)
        text += f"{searched} lines of {line_length} by full search, {len(lines)} after the search for fewer"
        if start:
            started = shrink(parameters, start, seconds, rng=rng, failures_allowed=attempts)
            text += f"; {len(started)} left of a whole wheel of {len(start)}"
            if len(started) < len(lines):
                lines = started
    if note:
        note(f"{left} of {covered.size} draws of {picked} from {number_range} left to cover: {text}")
    back = np.argsort(order)
    return chosen + [tuple(sorted(int(back[number]) for number in line)) for line in lines]


def grows(parameters: tuple[int, int, int, int]) -> bool:
    """Whether a wheel for these numbers can be made from one on a number
    fewer: the lines through the new number are a wheel of their own, of lines
    one shorter and a guarantee one lower, which has to be one the engine takes."""
    number_range, line_length, guarantee, picked = parameters
    return (number_range - 1 >= max(line_length, picked)
            and rest_fits((number_range - 1, line_length - 1, guarantee - 1, picked - 1)))


def one_more_number(
    lines: Sequence[Ticket],
    parameters: tuple[int, int, int, int],
    seconds: float = 30.0,
    attempts: int = 4,
    seed: int = 0,
    note: Optional[Callable[[str], None]] = None,
) -> list[Ticket]:
    """The wheel (range, line length, guarantee, picked) from `lines`, a
    complete wheel for the same line length, guarantee and picked on the
    numbers below the highest (numbers from 0).

    A draw without the highest number has a line already.  A draw with it has
    picked - 1 numbers below it; where a line has `guarantee` of those the draw
    is covered, and for the rest new lines are searched: line length - 1
    numbers from below, sure of guarantee - 1 of them, with the highest number
    added to each."""
    number_range, line_length, guarantee, picked = parameters
    below = number_range - 1
    covered = covered_by(below, picked - 1, [(lines, guarantee)])
    more = rest_of_wheel(
        (below, line_length - 1, guarantee - 1, picked - 1), covered, seconds, attempts, seed, note,
    )
    return [tuple(sorted(line)) for line in lines] + [(*line, below) for line in more]


# How many numbers are left out of a draw (range - picked) in the wheels a wheel
# is made from, one after the other: 0, 1, 3, 5, 8, 11, 15...
def _left_out_below(left_out: int) -> list[int]:
    """The numbers left out below `left_out`, the largest first."""
    levels, level, step = [], 0, 1
    while level < left_out:
        levels.append(level)
        level += (step + 2) // 2
        step += 1
    return levels[::-1]


def layered(parameters: tuple[int, int, int, int]) -> bool:
    """Whether the wheel is one made a layer at a time: its guarantee is its
    line length, and more numbers are picked than a line has."""
    number_range, line_length, guarantee, picked = parameters
    return guarantee == line_length and line_length < picked <= number_range


@lru_cache(maxsize=None)
def level_below(parameters: tuple[int, int, int, int]) -> Optional[tuple[int, int, int, int]]:
    """The wheel on fewer numbers that more_numbers makes this wheel from, or
    None where the wheel is a single line (every number is drawn) or is not
    one for more_numbers (the guarantee is not the line length).

    The wheel below leaves fewer numbers out of a draw: 30/10/10/19 leaves
    eleven out and is made from one that leaves eight out, as 23/10/10/15
    does.  It is the one with the most numbers picked for which the first
    search for the rest of a wheel has no more than LAYER_DRAWS draws - or,
    where none has, the one with as many picked as a line has numbers.

    Such a wheel is no use where it cannot itself be made from a single line
    up: 30/10/10/18 leaves twelve out, and the wheel that leaves eleven out
    with few enough draws is 22/10/10/11, which ends on every line there is.
    Then the wheel leaving the next fewer out is taken, if that one can be
    (23/10/10/15, leaving eight)."""
    number_range, line_length, guarantee, picked = parameters
    left_out = number_range - picked
    if guarantee != line_length or left_out <= 0 or picked <= line_length:
        return None
    wheels = []
    for below in _left_out_below(left_out):
        for picked_below in range(picked - 1, line_length - 1, -1):
            if comb(picked_below + below, picked_below - 1) <= LAYER_DRAWS or picked_below == line_length:
                wheels.append((picked_below + below, line_length, guarantee, picked_below))
                break
    for wheel in wheels:
        if wheel[0] == wheel[3] or within_reach(wheel):
            return wheel
    return wheels[0] if wheels else None


@lru_cache(maxsize=None)
def within_reach(parameters: tuple[int, int, int, int]) -> bool:
    """Whether the wheel is one to make a layer at a time without being asked
    (--auto): it is one for more_numbers, and so is each wheel below it down
    to a single line; no search has more than LAYER_DRAWS draws to start with;
    and no wheel on the way needs more than REACH_SETS searches (one for each
    set of new numbers, where all the sets are taken)."""
    if not layered(parameters):
        return False
    below = level_below(parameters)
    if below is None:
        return False
    extras = parameters[0] - below[0]
    # Draws with picked - picked below + 1 of the new numbers, up to all of them.
    sets = sum(comb(extras, held) for held in range(parameters[3] - below[3] + 1, extras + 1))
    if sets > REACH_SETS or comb(below[0], below[3] - 1) > LAYER_DRAWS:
        return False
    return below[0] == below[3] or within_reach(below)


def _tops(
    extras: int,
    held: int,
    below: int,
    line_length: int,
    picked: int,
    wheel_for: Optional[Callable[[tuple[int, int, int, int]], Optional[list[Ticket]]]],
) -> list[Ticket]:
    """The sets of new numbers (counted from 0) the lines for draws with `held`
    of the `extras` new numbers are given: every `held` of the new numbers
    hold one of the sets.

    All the sets of `held` do, each with lines of its own.  Fewer, smaller
    sets can do the same with longer lines from below, each line then covering
    fewer draws: the choice is the one with the fewest sets for the draws one
    of its lines covers."""
    rest = picked - held

    def cost(sets: int, together: int) -> float:
        short = line_length - together
        return sets / comb(below - short, rest - short)

    best = list(combinations(range(extras), held))
    best_cost = cost(len(best), held)
    if extras > TOPS_NUMBERS:
        return best
    for together in range(held - 1, 1, -1):
        short = line_length - together
        wheel = (extras, together, together, held)
        if rest < short or not (rest == short or rest_fits((below, short, short, rest))) or not rest_fits(wheel):
            continue
        sets = wheel_for(wheel) if wheel_for else None
        if sets is None:
            sets = rest_of_wheel(wheel, np.zeros(comb(extras, held), dtype=bool), seconds=1.0, attempts=2)
        if cost(len(sets), together) < best_cost:
            best, best_cost = [tuple(sorted(top)) for top in sets], cost(len(sets), together)
    return best


def _rest_task(task: tuple) -> tuple[list[Ticket], str]:
    """One search for the rest of a wheel, with what it has to say (for a pool)."""
    said: list[str] = []
    return rest_of_wheel(*task[:5], note=said.append, start=task[5], design=task[6]), " ".join(said)


def more_numbers(
    lines: Sequence[Ticket],
    parameters: tuple[int, int, int, int],
    below: tuple[int, int, int, int],
    seconds: float = 30.0,
    attempts: int = 4,
    seed: int = 0,
    note: Optional[Callable[[str], None]] = None,
    workers: int = 1,
    tries: int = 1,
    wheel_for: Optional[Callable[[tuple[int, int, int, int]], Optional[list[Ticket]]]] = None,
    design_for: Optional[Callable[[tuple[int, int, int, int]], Optional[Sequence[Ticket]]]] = None,
) -> list[Ticket]:
    """The wheel (range, line length, guarantee, picked) from `lines`, a
    complete wheel `below` of the same line length and guarantee on the first
    numbers of the range (numbers from 0).  The guarantee is the line length.

    A draw with few enough of the new numbers has as many of the numbers below
    as `below` has picked, and so a line already.  For the draws with one new
    number more, and then one more again, new lines are searched: some of the
    new numbers (see _tops) with numbers from below, to cover what the lines
    so far leave (rest_of_wheel).  Each search is run `tries` times, the
    fewest lines kept, on `workers` processes at once.  wheel_for(parameters)
    gives the lines of a whole wheel where one is to be had, or None: for the
    sets of new numbers, and to start a large search from.  design_for(parameters)
    gives lines for a search to choose from before it starts (see
    rest_of_wheel), or None."""
    number_range, line_length, guarantee, picked = parameters
    base, picked_below = below[0], below[3]
    extras = number_range - base
    if guarantee != line_length or below[1:3] != (line_length, guarantee):
        raise EngineError("A wheel is made a layer at a time only where the guarantee is the line length.")
    if not 0 <= picked - picked_below <= extras:
        raise EngineError(f"A wheel for {picked} picked is not made from one for {picked_below} "
                          f"by adding {extras} numbers.")
    families: dict[Ticket, list[Ticket]] = {(): [tuple(sorted(line)) for line in lines]}
    for held in range(picked - picked_below + 1, min(extras, picked) + 1):
        rest = picked - held
        if rest > base:
            continue
        if rest < line_length - held or line_length - held < 1:
            raise EngineError(f"Lines of {line_length} cannot be searched for draws with {held} of "
                              f"{extras} new numbers.")
        tops = _tops(extras, held, base, line_length, picked, wheel_for)
        together = len(tops[0])
        short = line_length - together
        wheel = (base, short, short, rest)
        if rest != short and not rest_fits(wheel):
            raise EngineError(f"The lines for draws with {held} of the new numbers are a search too "
                              f"large to run ({base}/{short}/{short}/{rest}).")
        # What each set of lines so far covers of the draws of `rest` from below.
        masks = {part: covered_by(base, rest, [(found, line_length - len(part))])
                 for part, found in families.items() if found}
        rng = np.random.default_rng(seed + held)
        tasks, owners = [], []
        taken: set[Ticket] = set()
        left: list[tuple[Ticket, np.ndarray]] = []
        for top in tops:
            covered = None
            for subset in combinations(range(extras), held):
                # Each set of `held` new numbers is seen to by the first set it holds.
                if subset in taken or not set(top) <= set(subset):
                    continue
                taken.add(subset)
                mask = np.zeros(comb(base, rest), dtype=bool)
                for part, part_mask in masks.items():
                    if set(part) <= set(subset):
                        mask |= part_mask
                covered = mask if covered is None else covered & mask
            if covered is not None and not covered.all():
                left.append((top, covered))
        # A whole wheel to start from is only asked for where something is left.
        whole = (wheel_for(wheel)
                 if left and wheel_for and rest != short and comb(base, rest) >= START_DRAWS else None)
        design = design_for(wheel) if left and design_for and rest != short else None
        # A small search is over long before the time a large one needs.
        time = min(seconds, max(QUICK_SECONDS, seconds * comb(base, rest) / QUICK_DRAWS))
        for top, covered in left:
            for attempt in range(max(1, tries)):
                start = None
                if whole:
                    # The same wheel on the numbers in another order for each set, so
                    # that the sets of lines differ and leave less for the next layer.
                    order = rng.permutation(base)
                    start = [tuple(sorted(int(order[number]) for number in line)) for line in whole]
                tasks.append((wheel, covered, time, attempts, int(rng.integers(1 << 31)), start, design))
                owners.append(top)
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                results = list(pool.map(_rest_task, tasks))
        else:
            results = [_rest_task(task) for task in tasks]
        fewest: dict[Ticket, tuple[list[Ticket], str]] = {}
        for top, result in zip(owners, results):
            if top not in fewest or len(result[0]) < len(fewest[top][0]):
                fewest[top] = result
        for top, (found, said) in fewest.items():
            families.setdefault(top, []).extend(found)
        if note:
            counts = ", ".join(str(len(found)) for found, _ in fewest.values()) or "none"
            note(f"Draws with {held} of the {extras} new numbers: {len(fewest)} sets of {together} of "
                 f"them with lines of {short} more ({base}/{short}/{short}/{rest} after what is "
                 f"covered): {counts} lines")
            # Each search kept: what was left, and what the search and a whole wheel came to.
            for top, (found, said) in fewest.items():
                if said:
                    note(f"With {', '.join(str(base + extra + 1) for extra in top)}: {said}")
    return sorted(
        tuple(sorted((*line, *(base + extra for extra in top))))
        for top, found in families.items() for line in found
    )
