"""Building a wheel that a symmetry of its numbers leaves unchanged.

Full search adds one line at a time and never finds the regular structure
the smallest known wheels have.  Here the numbers are laid out in a pattern
- rings, square grids, or blocks of four - and the wheel is required to stay
the same when a ring is turned, a grid is shifted along its rows or columns,
or the numbers of a block are swapped in pairs.  Lines then
come in whole *orbits* (a line together with everything the symmetry turns
it into), and so do the combinations to be covered, which makes the problem
hundreds of times smaller: 20/10/9/10 has 184756 combinations but, with its
numbers in two 3 x 3 grids, only 1354 orbits of them.

A problem that small is searched by annealing over whole orbits, with

    cost = lines + PENALTY * combinations left uncovered

so that taking an orbit of lines in or out is weighed against what it
covers.  The symmetry is then relaxed in stages - half of the turns and
shifts are given up each time - and the search carries on from the wheel it
has, which lets go of the lines the symmetry was forcing on it.

When range = 2 x line length = 2 x picked, swapping every line for the
numbers not on it is a symmetry too, and is always included.  Such a wheel
is relaxed more carefully (see _relaxed_in_pairs): by several searches at
once, in rounds that each start from the smallest wheel so far; with the
part of the wheel that relaxing never changes frozen, so that the searches
work on the rest alone; and ending with a polish in complement pairs - a
pair is taken out and the rest rearranged, a number at a time, until
everything is covered again.

Several layouts are tried briefly and the best one is kept.  Everything is
seeded and its work is counted, not timed, so the same seed gives the same
wheel every time.
"""

from __future__ import annotations

import copy
import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from math import comb
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from . import kernel
from .cover import Ticket
from .engine import (
    CancelCheck, CoverageEngine, EngineError, count_uncovered, lex_batches, minimum_lines,
    rank_rows,
)

# What one uncovered combination costs, in lines.  Above 1 a wheel is never
# better off leaving a combination uncovered than adding a line for it.
PENALTY = 1.02
# Temperatures a sweep cools between, as shares of the largest orbit of
# lines: for a build from nothing, and for carrying on after the symmetry
# has been relaxed (cooler, so that the wheel is reworked and not wrecked).
BUILD_HEAT = (0.5, 0.03)
RELAX_HEAT = (0.22, 0.045)
# Share of the seconds per stage that each layout gets when they are tried,
# and how many sweeps a trial and a stage are divided into.
TRIAL_SHARE = 0.1
SWEEPS_PER_TRIAL = 3
# The layout that is kept is then built again from nothing, this many times
# by every worker, each time for as long as a trial.  The workers anneal at
# temperatures from BUILD_HEAT down to this share of it, because how hot is
# best depends on the wheel: 20/10/9/10 is built at BUILD_HEAT, and
# 20/10/8/10 in blocks of four comes out anywhere from 232 to 350 lines there
# but at 232 time after time at a fifth of it.
BUILD_RESTARTS = 3
BUILD_COOLEST = 0.1
# It is also built from only its smaller orbits of lines: once from those
# below the largest size, once from those below the next, and so on, this
# many times.  The lines of a small orbit have a symmetry of their own, and
# some wheels are made of nothing else: 20/10/8/10 with the blocks turned and
# stepped is 212 lines, all in orbits of 40 or fewer, which is found every
# time when the orbits of 80 and 160 are left out and hardly ever otherwise.
SMALLER_BUILDS = 2
# Building in blocks (see block_build): the lines that are not fixed are
# found by holding their number and swapping one for another until
# everything is covered.  The temperature, in uncovered combinations, cools
# between these over SWAP_STRETCHES stretches of the changes that
# SWAP_WORK_PER_SECOND makes of the seconds per stage.  Each worker starts
# from lines picked at random, as many as a share of what covering greedily
# takes, the shares spread between SWAP_START.  20/10/8/10 takes 175 lines
# greedily; started from 118 to 126 it is covered, about a fifth of the way
# through cooling to 0.3, by a set that has all it needs in 116 of its lines;
# so the cooling stops at 0.95, which is a third of the way.
SWAP_HEAT = (1.8, 0.95)
SWAP_STRETCHES = 36
SWAP_WORK_PER_SECOND = 22_000_000.0
SWAP_LEAST_WORK = 200.0
SWAP_START = (0.67, 0.73)
# Most (combination, line to choose from) pairs it will tabulate.
SWAP_LIMIT = 200_000_000
# Building from halves (see half_build): a wheel that leaves no more than
# this share of the combinations uncovered is mended, by swapping one number
# of a line for another while the temperature, in uncovered combinations,
# cools between these.  A change costs a look at every combination, and
# MEND_WORK_PER_SECOND of those are made for each of the seconds per stage.
# 20/10/7/10 starts 1.3% uncovered and is mended in about a tenth of that.
MEND_SHARE = 0.03
MEND_HEAT = (20.0, 2.0)
MEND_WORK_PER_SECOND = 310_000_000.0
SWEEPS_PER_STAGE = 5
# Polishing: the temperatures the workers are spread over, as shares of the
# largest orbit of combinations; the most workers (one to a processor core);
# how many rounds in a row may find nothing before it stops; and the least
# seconds between wheels passed on while it runs.
POLISH_HEAT = (0.25, 0.30)
# The same with part of the wheel frozen.  Hotter is too much for a whole
# wheel - it shakes loose the lines that should stay - but with those
# frozen it is what gets the rest rearranged: on 20/10/9/10 a wheel of 3088
# lines that gave nothing more at POLISH_HEAT went to 3074 in three rounds.
FROZEN_POLISH_HEAT = (0.45, 0.62)
POLISH_WORKERS = 10
POLISH_FAILED_ROUNDS = 3
# Polishing is done this many times over at once, each with its own workers
# and seed and each from the same wheel, and the smallest wheel is kept.  Where
# one ends is partly luck: on 20/10/9/10, from the same wheel of 3090 lines,
# six of them ended at 3076, 3078, 3078, 3080, 3080 and 3082.
POLISH_CHAINS = 2
# Relaxing the symmetry of a wheel built in complement pairs: how many rounds
# in a row may find nothing before a stage ends.
RELAX_FAILED_ROUNDS = 1
# Once part of the symmetric wheel has been frozen, the rest is relaxed from
# the symmetric wheel again for this many rounds.  What every later stage
# reaches depends on how this goes: on 20/10/9/10 about one search in
# twenty-five finds a wheel of about 3114 lines here and the others one of
# 3130 to 3155, and a build that has it ends near 3080 lines where one that
# has not ends near 3098.  More rounds make it likelier to be found and take
# five minutes each; many short attempts in place of a few long ones do not.
RELAX_RESTARTS = 1
# The least seconds between wheels passed on while a search runs.
REPORT_SECONDS = 5.0
# A search is given its time in seconds, but what it does is counted in
# changes tried, not read off the clock, so that the same seed always gives
# the same wheel.  These are how much a second is taken to be: entries of
# the lists of what each orbit covers that are gone through, when annealing
# and when polishing (on the machine this was measured on, with every worker
# busy).  A faster or slower machine takes less or more time and finds the
# same wheel.
ANNEAL_WORK_PER_SECOND = 60_000_000.0
POLISH_WORK_PER_SECOND = 60_000_000.0
# Seconds' worth of compiled changes between looks at whether to stop.
SLICE_SECONDS = 0.25
# The seed when none is given.  With it the build of 20/10/9/10 is one that
# finds the smaller wheel when relaxing (see RELAX_RESTARTS); seed 1 is not.
SEED = 2
# Most lines or combinations a wheel may have for its orbits to be worked
# out, and most (orbit of lines, orbit of combinations it covers) pairs.
# 40 million lets 30/10/9/10 in (30 million of each): its orbits take a
# minute or two a layout to work out and a few gigabytes while they are.
# A layout whose symmetry leaves too many pairs is passed over by itself.
SUBSET_LIMIT = 40_000_000
RELATION_LIMIT = 60_000_000
# How many coverings may be counted to tabulate a relation: every orbit of
# lines counts all the combinations one line covers.  Past this a layout takes
# hours (30/10/2/20: a line covers 30 million combinations), so it is left out.
RELATION_WORK_LIMIT = 10_000_000_000
# Most combinations for the wheels that are constructed (see block_build and
# half_build), which look at every one of them many times over.
CONSTRUCTED_LIMIT = 3_000_000
# Default seconds per stage from the command line.
STAGE_SECONDS = 300.0

TOO_LARGE = "This wheel is too large to build with symmetry."

Permutation = tuple[int, ...]


def _never_cancel() -> bool:
    return False


def has_complement(parameters: tuple[int, int, int, int]) -> bool:
    """Whether swapping every line for the numbers not on it is a symmetry
    of this wheel: range = 2 x line length = 2 x picked."""
    pool, pick, _, hits = parameters
    return pool == 2 * pick == 2 * hits


def _compiled(function: Callable) -> Callable:
    """The function compiled, when numba is installed (see kernel.py)."""
    return kernel.njit(cache=True, nogil=True)(function) if kernel.available else function


# ------------------------------------------------------------------ layouts


@dataclass(frozen=True)
class Layout:
    """A way of arranging the numbers, and the turns and shifts it allows.

    The generators are ordered so that the first half of them is the
    symmetry to keep when the layout is relaxed.
    """

    name: str
    generators: tuple[Permutation, ...]
    # Tried in a thread of its own, with random numbers of its own.  For the
    # layouts added since wheels were first built with a seed, so that what
    # the other layouts give for a seed has not changed.
    apart: bool = False


def _moved(pool: int, block: Sequence[int], step: Callable[[int], int]) -> Permutation:
    """The numbers with those of the block rearranged: place i goes to place step(i)."""
    permutation = list(range(pool))
    for place, number in enumerate(block):
        permutation[number] = block[step(place)]
    return tuple(permutation)


def _moved_together(
    pool: int, blocks: Sequence[Sequence[int]], step: Callable[[int], int]
) -> Permutation:
    """Like _moved, with the same rearrangement made in every block."""
    permutation = list(range(pool))
    for block in blocks:
        for place, number in enumerate(block):
            permutation[number] = block[step(place)]
    return tuple(permutation)


def _counted(count: int, one: str, several: str) -> str:
    return one if count == 1 else f"{count} {several}"


def layouts(pool: int) -> Iterator[Layout]:
    """Layouts worth trying for the numbers 0..pool-1.

    Square grids, as many as fit, shifted along their rows and columns;
    blocks of four with their numbers swapped in pairs; and rings, turned.
    Numbers left over stay where they are.
    """

    def name(blocks: str, used: int) -> str:
        left = pool - used
        return blocks + (f", {_counted(left, 'one number', 'numbers')} left over" if left else "")

    for side in (3, 2, 4, 5):
        cells = side * side
        count = pool // cells
        if not count:
            continue
        blocks = [list(range(at * cells, (at + 1) * cells)) for at in range(count)]
        along_rows = tuple(
            _moved(pool, block, lambda i: i - i % side + (i + 1) % side) for block in blocks
        )
        along_columns = tuple(_moved(pool, block, lambda i: (i + side) % cells) for block in blocks)
        yield Layout(
            name(_counted(count, "one grid", "grids") + f" of {side} x {side}", count * cells),
            along_rows + along_columns,
        )
    # Blocks of four whose numbers are swapped in pairs: (a b)(c d), (a c)(b d)
    # and with them (a d)(b c).  The swaps are made in every block at once, or
    # in one block separately from the rest, or in each block separately.
    count = pool // 4
    if count >= 2:
        blocks = [list(range(at * 4, at * 4 + 4)) for at in range(count)]
        fours = name(f"{count} blocks of 4", count * 4)

        def swaps(some: Sequence[Sequence[int]]) -> tuple[Permutation, ...]:
            return tuple(_moved_together(pool, some, lambda i, bit=bit: i ^ bit) for bit in (1, 2))

        yield Layout(f"{fours}: pairs swapped in all at once", swaps(blocks))
        if count >= 3:
            yield Layout(
                f"{fours}: pairs swapped in one, and in the others at once",
                swaps(blocks[1:]) + swaps(blocks[:1]),
            )
        yield Layout(
            f"{fours}: pairs swapped in each",
            tuple(swap for block in blocks for swap in swaps([block])),
        )
    seen = set()
    for count, length in [(1, pool), (1, pool - 1), (2, pool // 2), (3, pool // 3), (4, pool // 4)]:
        if length < 3 or (count, length) in seen:
            continue
        seen.add((count, length))
        blocks = [list(range(at * length, (at + 1) * length)) for at in range(count)]
        yield Layout(
            name(_counted(count, "one ring", "rings") + f" of {length}", count * length),
            tuple(_moved(pool, block, lambda i: (i + 1) % length) for block in blocks),
        )
    # Blocks of four that may also change places with each other, in any
    # order: every block moves on one, and the first two change places.  A
    # wheel in which only so many numbers have to be right is built from
    # blocks like this, most of its lines taking two numbers of every block.
    count = pool // 4
    if count >= 3:
        blocks = [list(range(at * 4, at * 4 + 4)) for at in range(count)]
        fours = name(f"{count} blocks of 4 in any order", count * 4)
        turn = tuple(
            (number + 4) % (count * 4) if number < count * 4 else number for number in range(pool)
        )
        first_two = tuple(
            number + 4 if number < 4 else number - 4 if number < 8 else number
            for number in range(pool)
        )
        pairs = tuple(_moved_together(pool, blocks, lambda i, bit=bit: i ^ bit) for bit in (1, 2))
        yield Layout(fours, (turn, first_two), apart=True)
        yield Layout(
            f"{fours}: pairs swapped in all at once",
            (turn, pairs[0], first_two, pairs[1]), apart=True,
        )
    # Five blocks or more, changing places in fewer ways: every block moves
    # on one, or the block at each place goes to twice that place (or three
    # times it, when twice does not put them in a new order).
    by = next((by for by in (2, 3) if count % by), 0) if count >= 5 else 0
    if by:
        stepped = tuple(
            (number // 4 * by % count) * 4 + number % 4 if number < count * 4 else number
            for number in range(pool)
        )
        yield Layout(
            name(f"{count} blocks of 4 turned and stepped", count * 4)
            + ": pairs swapped in all at once",
            (turn, pairs[0], stepped, pairs[1]), apart=True,
        )
    # One number outside a ring of the rest, where the ring is a prime number
    # long: the ring is turned, every place goes to so many times itself, and
    # the whole is turned inside out (place x goes to -1/x, with the number
    # outside standing for what has no place; this is the group PSL(2, p)).
    # Twenty numbers can then change places in 3420 ways, which leaves very
    # few groups of lines.  The smallest wheel known for 20/10/10/11 is one.
    ring = pool - 1
    if ring >= 5 and all(ring % divisor for divisor in range(2, int(ring ** 0.5) + 1)):
        root = next(
            root for root in range(2, ring)
            if len({pow(root, power, ring) for power in range(1, ring)}) == ring - 1
        )
        yield Layout(
            f"one ring of {ring} and a number outside: turned, multiplied and turned inside out",
            (
                tuple((x + 1) % ring for x in range(ring)) + (ring,),
                tuple(root * root * x % ring for x in range(ring)) + (ring,),
                (ring,) + tuple(-pow(x, ring - 2, ring) % ring for x in range(1, ring)) + (0,),
            ),
            apart=True,
        )
    # A ring whose opposite numbers also change places, along a quarter of the
    # ring at a time.  Turning the ring carries the quarter round, so opposite
    # numbers end up swapped in many patterns: sixteen numbers change places
    # in 256 ways.  The smallest wheel known for 16/6/6/8 (448 lines) is one.
    half = pool // 2
    if pool >= 8 and pool % 4 == 0:
        yield Layout(
            f"one ring of {pool}: opposite numbers swapped along a quarter of it",
            (
                tuple((x + 1) % pool for x in range(pool)),
                tuple(
                    x + half if x < pool // 4 else x - half if half <= x < half + pool // 4 else x
                    for x in range(pool)
                ),
            ),
            apart=True,
        )
    # Two sixes that move together.  Six numbers can be split into three
    # pairs in fifteen ways, and those splits fall into six sets of five that
    # between them use every pair once.  Rearranging the six numbers
    # rearranges the six sets, in a different way: the second six stand for
    # the sets.  The even rearrangements are kept (360 of them).  The
    # smallest wheel known for 14/6/6/7 (471 lines) is one.
    if pool >= 12:
        yield Layout(
            name("2 sixes moved together, the second as the first's sets of splits into pairs", 12),
            tuple(move + tuple(range(12, pool)) for move in _two_sixes()),
            apart=True,
        )


def _two_sixes() -> tuple[Permutation, Permutation]:
    """Two rearrangements of the numbers 0..11 that between them give every
    even rearrangement of 0..5, each with what it does to the six sets of
    splits into pairs (numbers 6..11; see layouts)."""
    pairs = list(itertools.combinations(range(6), 2))
    splits = [
        frozenset(split) for split in itertools.combinations(pairs, 3)
        if len({number for pair in split for number in pair}) == 6
    ]
    sets = [
        frozenset(five) for five in itertools.combinations(splits, 5)
        if len({pair for split in five for pair in split}) == 15
    ]

    def together(move: Sequence[int]) -> Permutation:
        def moved(five: frozenset) -> frozenset:
            return frozenset(
                frozenset(tuple(sorted((move[a], move[b]))) for a, b in split) for split in five
            )

        return tuple(move) + tuple(6 + sets.index(moved(five)) for five in sets)

    return together((1, 2, 0, 3, 4, 5)), together((0, 2, 3, 4, 5, 1))


# ------------------------------------------------------------------- orbits


@dataclass
class Orbits:
    """The orbits of the r-subsets of the numbers under a symmetry.

    rows[rank] is the subset with that colex rank, index[rank] the orbit it
    is in, size[orbit] how many subsets the orbit has and first[orbit] the
    lowest rank in it.
    """

    rows: np.ndarray
    index: np.ndarray
    size: np.ndarray
    first: np.ndarray


def subset_orbits(
    pool: int, r: int, generators: Sequence[Permutation], complement: bool = False
) -> Orbits:
    """Orbits of the r-subsets of range(pool) under the given permutations,
    and under taking the complement as well when asked (r must be pool / 2)."""
    if comb(pool, r) > SUBSET_LIMIT:
        raise EngineError(TOO_LARGE)
    lexicographic = np.concatenate(list(lex_batches(pool, r)))
    total = lexicographic.shape[0]
    rows = np.empty_like(lexicographic)
    rows[rank_rows(lexicographic)] = lexicographic
    # Where each generator sends every subset, as ranks.
    maps = [
        rank_rows(np.sort(np.asarray(generator, dtype=np.uint8)[rows], axis=1))
        for generator in generators
    ]
    if complement:
        outside = np.ones((total, pool), dtype=bool)
        outside[np.arange(total)[:, None], rows] = False
        maps.append(rank_rows(np.nonzero(outside)[1].reshape(total, pool - r)))
    # Every subset takes the lowest rank it can reach; that names its orbit.
    label = np.arange(total)
    while True:
        before = label
        for image in maps:
            label = np.minimum(label, label[image])
        label = label[label]
        if np.array_equal(label, before):
            break
    first, index = np.unique(label, return_inverse=True)
    return Orbits(rows, index, np.bincount(index), first)


def _covered_by_a_line(parameters: tuple[int, int, int, int]) -> int:
    """How many combinations one line covers."""
    pool, pick, match, hits = parameters
    return sum(
        comb(pick, shared) * comb(pool - pick, hits - shared)
        for shared in range(match, min(pick, hits) + 1)
    )


def _fewer_than(generators: Sequence[Permutation], limit: int) -> bool:
    """Whether the permutations make fewer than `limit` between them (the
    order of the group they generate); no more than `limit` are worked out."""
    if not generators:
        return 1 < limit
    start = tuple(range(len(generators[0])))
    seen, fresh = {start}, [start]
    while fresh and len(seen) < limit:
        reached = []
        for permutation in fresh:
            for generator in generators:
                image = tuple(generator[number] for number in permutation)
                if image not in seen:
                    seen.add(image)
                    reached.append(image)
        fresh = reached
    return len(seen) < limit


def _relation(
    parameters: tuple[int, int, int, int], lines: Orbits, draws: Orbits
) -> tuple[np.ndarray, np.ndarray]:
    """For every orbit of lines, the orbits of combinations it covers, as
    one array with the place each orbit's list starts at."""
    engine = CoverageEngine(*parameters, track_tables=False)
    starts = np.zeros(lines.first.size + 1, dtype=np.int64)
    parts = []
    for orbit, rank in enumerate(lines.first):
        covered = np.unique(draws.index[engine.hit_ranks(lines.rows[rank])])
        parts.append(covered.astype(np.int32))
        starts[orbit + 1] = starts[orbit] + covered.size
        if starts[orbit + 1] > RELATION_LIMIT:
            raise EngineError(TOO_LARGE)
    return starts, np.concatenate(parts)


def _beside(pool: int, lines: Orbits) -> np.ndarray:
    """For every orbit of lines, the orbits reached by changing one number
    of its first line: one row each, a column for every such change."""
    rows = lines.rows[lines.first].astype(np.int64)
    count, pick = rows.shape
    if count * pick * (pool - pick) > RELATION_LIMIT:
        raise EngineError(TOO_LARGE)
    outside = np.ones((count, pool), dtype=bool)
    outside[np.arange(count)[:, None], rows] = False
    others = np.nonzero(outside)[1].reshape(count, pool - pick)
    beside = np.empty((count, pick * (pool - pick)), dtype=np.int32)
    for column in range(pick):
        for other in range(pool - pick):
            changed = rows.copy()
            changed[:, column] = others[:, other]
            changed.sort(axis=1)
            beside[:, column * (pool - pick) + other] = lines.index[rank_rows(changed)]
    return beside


def _reversed(starts: np.ndarray, flat: np.ndarray, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """The same relation listed the other way round."""
    owner = np.repeat(np.arange(starts.size - 1, dtype=np.int32), np.diff(starts))
    order = np.argsort(flat, kind="stable")
    other_starts = np.concatenate([[0], np.cumsum(np.bincount(flat, minlength=columns))])
    return other_starts.astype(np.int64), owner[order]


# ---------------------------------------------------------------- annealing
# The state of a search: taken[orbit] for the orbits of lines in the wheel,
# covering[orbit] = how many of them cover each orbit of combinations,
# chosen[:state[0]] the orbits taken (and where[] their places in it), and
# state = [orbits taken, lines, combinations uncovered, orbits of combinations
# uncovered].  open_list[:state[3]] lists those uncovered orbits, and
# open_where[] is the place of each in it (-1 when covered).


@_compiled
def _change(orbit, taken, covering, line_size, draw_size, starts, flat, penalty):
    """Change in cost if the orbit were put in (when out) or taken out (when in)."""
    affected = 0
    wanted = 1 if taken[orbit] else 0
    for place in range(starts[orbit], starts[orbit + 1]):
        if covering[flat[place]] == wanted:
            affected += draw_size[flat[place]]
    if taken[orbit]:
        return penalty * affected - line_size[orbit]
    return line_size[orbit] - penalty * affected


@_compiled
def _flip(orbit, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where):
    """Put the orbit in if it is out, take it out if it is in."""
    if taken[orbit]:
        taken[orbit] = False
        last = chosen[state[0] - 1]
        chosen[where[orbit]] = last
        where[last] = where[orbit]
        state[0] -= 1
        state[1] -= line_size[orbit]
        for place in range(starts[orbit], starts[orbit + 1]):
            draw = flat[place]
            covering[draw] -= 1
            if covering[draw] == 0:
                state[2] += draw_size[draw]
                open_where[draw] = state[3]
                open_list[state[3]] = draw
                state[3] += 1
    else:
        taken[orbit] = True
        where[orbit] = state[0]
        chosen[state[0]] = orbit
        state[0] += 1
        state[1] += line_size[orbit]
        for place in range(starts[orbit], starts[orbit + 1]):
            draw = flat[place]
            if covering[draw] == 0:
                state[2] -= draw_size[draw]
                state[3] -= 1
                last = open_list[state[3]]
                open_list[open_where[draw]] = last
                open_where[last] = open_where[draw]
                open_where[draw] = -1
            covering[draw] += 1


@_compiled
def _moves(
    taken, covering, line_size, draw_size, starts, flat, back_starts, back_flat, chosen, where,
    state, open_list, open_where, free, frozen, hot, cold, moves, penalty, best_taken, best,
):
    """Try `moves` changes while cooling from hot to cold.

    Four in ten move an orbit that is in to one that covers something the
    same; three in ten try an orbit that is in, to take it out; the rest
    try any of the `free` orbits.  Frozen orbits are left alone.  Whenever
    the wheel is complete with fewer lines than best[0], it is copied to
    best_taken.
    """
    ratio = (cold / hot) ** (1.0 / moves)
    temperature = hot
    for _ in range(moves):
        temperature *= ratio
        kind = np.random.random()
        if kind < 0.4 and state[0] > 0:
            orbit = chosen[np.random.randint(state[0])]
            draw = flat[np.random.randint(starts[orbit], starts[orbit + 1])]
            other = back_flat[np.random.randint(back_starts[draw], back_starts[draw + 1])]
            if taken[other] or frozen[other]:
                continue
            delta = _change(orbit, taken, covering, line_size, draw_size, starts, flat, penalty)
            _flip(orbit, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)
            delta += _change(other, taken, covering, line_size, draw_size, starts, flat, penalty)
            if delta > 0 and np.random.random() >= np.exp(-delta / temperature):
                _flip(orbit, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)
            else:
                _flip(other, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)
        else:
            if kind < 0.7 and state[0] > 0:
                orbit = chosen[np.random.randint(state[0])]
            else:
                orbit = free[np.random.randint(free.size)]
            delta = _change(orbit, taken, covering, line_size, draw_size, starts, flat, penalty)
            if delta <= 0 or np.random.random() < np.exp(-delta / temperature):
                _flip(orbit, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)
        if state[2] == 0 and state[1] < best[0]:
            best[0] = state[1]
            best_taken[:] = taken


@_compiled
def _polish_moves(
    taken, covering, line_size, draw_size, starts, flat, back_starts, back_flat, beside, chosen,
    where, state, open_list, open_where, frozen, temperature, moves,
):
    """Try `moves` exchanges of an orbit in the wheel for one beside it (a
    single number different) that is not in the wheel and has no more
    lines, until nothing is left uncovered.

    Half are aimed: an orbit that would cover something still uncovered
    comes in, in place of an orbit beside it, if the wheel has one.  The
    rest move a random orbit to one beside it.  An exchange that leaves more
    uncovered is accepted now and then, more rarely the more it leaves.
    Frozen orbits (see OrbitSearch.freeze) are neither put in nor taken out.
    """
    width = beside.shape[1]
    for _ in range(moves):
        if state[2] == 0 or state[0] == 0:
            return
        old = -1
        new = 0
        if np.random.random() < 0.5:
            draw = open_list[np.random.randint(state[3])]
            new = back_flat[np.random.randint(back_starts[draw], back_starts[draw + 1])]
            at = np.random.randint(width)
            for step in range(width):
                candidate = beside[new, (at + step) % width]
                if taken[candidate]:
                    old = candidate
                    break
        if old < 0:
            old = chosen[np.random.randint(state[0])]
            new = beside[old, np.random.randint(width)]
        if taken[new] or frozen[new] or line_size[new] > line_size[old]:
            continue
        before = state[2]
        _flip(old, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)
        _flip(new, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)
        delta = state[2] - before
        if delta > 0 and np.random.random() >= np.exp(-delta / temperature):
            _flip(new, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)
            _flip(old, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)


@_compiled
def _least_needed(taken, covering, line_size, draw_size, starts, flat, chosen, state):
    """The orbit in the wheel that leaves the least uncovered, for each of
    its lines, when it is taken out."""
    best, best_cost = -1, np.inf
    for index in range(state[0]):
        orbit = chosen[index]
        alone = 0
        for place in range(starts[orbit], starts[orbit + 1]):
            if covering[flat[place]] == 1:
                alone += draw_size[flat[place]]
        if alone / line_size[orbit] < best_cost:
            best, best_cost = orbit, alone / line_size[orbit]
    return best


@_compiled
def _seed(value):
    np.random.seed(value)


NO_WHEEL = np.iinfo(np.int64).max


@_compiled
def _random_numbers(count):
    """The next `count` random numbers of this thread (for the tests)."""
    values = np.empty(count)
    for at in range(count):
        values[at] = np.random.random()
    return values


class OrbitSearch:
    """Annealing over the orbits of lines under one symmetry."""

    def __init__(
        self,
        parameters: tuple[int, int, int, int],
        generators: Sequence[Permutation],
        complement: bool,
    ) -> None:
        pool, pick, _, hits = parameters
        # No wheel has fewer lines than this: a search that gets there is over.
        self.floor = minimum_lines(*parameters)
        # Too much to tabulate (see RELATION_WORK_LIMIT)?  A symmetry of g
        # arrangements leaves at least a g-th of the lines as orbits, so this
        # is known before any orbit is worked out, and again once they are.
        if comb(pool, hits) > SUBSET_LIMIT:
            raise EngineError(TOO_LARGE)         # before the lines are tabulated for nothing
        orbits_allowed = RELATION_WORK_LIMIT // _covered_by_a_line(parameters)
        if orbits_allowed < comb(pool, pick) <= SUBSET_LIMIT:
            arrangements = -(-comb(pool, pick) // (orbits_allowed + 1))
            if _fewer_than(generators, -(-arrangements // (2 if complement else 1))):
                raise EngineError(TOO_LARGE)
        # The largest wheels let in (see SUBSET_LIMIT) need a few gigabytes
        # here; where the machine has not got them the wheel is too large.
        try:
            self.lines = subset_orbits(pool, pick, generators, complement)
            if self.lines.first.size > orbits_allowed:
                raise EngineError(TOO_LARGE)
            self.draws = (
                self.lines if hits == pick
                else subset_orbits(pool, hits, generators, complement)
            )
            self.starts, self.flat = _relation(parameters, self.lines, self.draws)
            self.back_starts, self.back_flat = _reversed(
                self.starts, self.flat, self.draws.size.size
            )
        except MemoryError:
            raise EngineError(TOO_LARGE) from None
        self.line_size = self.lines.size.astype(np.int64)
        self.draw_size = self.draws.size.astype(np.int64)
        self._pool = pool
        self._beside: Optional[np.ndarray] = None    # worked out when polishing starts
        self._frozen = np.zeros(self.line_size.size, dtype=np.bool_)
        self._frozen_lines = 0
        self._free = np.arange(self.line_size.size, dtype=np.int64)    # orbits worth trying
        self._empty()

    def _empty(self) -> None:
        """Start with no lines and no wheel found."""
        orbits = self.line_size.size
        self.taken = np.zeros(orbits, dtype=np.bool_)
        self.covering = np.zeros(self.draw_size.size, dtype=np.int32)
        self.chosen = np.empty(orbits, dtype=np.int64)
        self.where = np.zeros(orbits, dtype=np.int64)
        draw_orbits = self.draw_size.size
        self.state = np.array([0, 0, int(self.draw_size.sum()), draw_orbits], dtype=np.int64)
        self.open_list = np.arange(draw_orbits, dtype=np.int64)
        self.open_where = np.arange(draw_orbits, dtype=np.int64)
        self.best = np.array([NO_WHEEL], dtype=np.int64)
        self.best_taken = np.zeros(orbits, dtype=np.bool_)
        self._last_complete = NO_WHEEL
        if self._frozen_lines:
            # What the frozen orbits cover counts as covered for good.
            covered = np.zeros(draw_orbits, dtype=np.bool_)
            for orbit in np.flatnonzero(self._frozen):
                covered[self.flat[self.starts[orbit]:self.starts[orbit + 1]]] = True
            self.covering[covered] = 1
            still_open = np.flatnonzero(~covered)
            self.state[2] = self.draw_size[still_open].sum()
            self.state[3] = still_open.size
            self.open_where[:] = -1
            self.open_list[:still_open.size] = still_open
            self.open_where[still_open] = np.arange(still_open.size)
            # Only orbits that cover something the frozen ones do not are worth trying.
            useful = np.add.reduceat(~covered[self.flat], self.starts[:-1]) > 0
            self._free = np.flatnonzero(useful & ~self._frozen).astype(np.int64)
        else:
            self._free = np.arange(orbits, dtype=np.int64)
        self._left = self._frozen                    # orbits the moves leave as they are
        self._largest = float(self.line_size.max())

    def keep_to(self, size: int) -> None:
        """Until it next starts from nothing, build only from orbits of at
        most this many lines."""
        self._left = self._frozen | (self.line_size > size)
        self._free = self._free[self.line_size[self._free] <= size]
        self._largest = float(size)

    def freeze(self, tickets: Sequence[Ticket]) -> None:
        """Hold the orbits of these lines in the wheel for good and start
        again with no others: the search then only works on the rest, which
        is quicker when most of a wheel is known to stay as it is.  Freezing
        no lines lets go of them all."""
        self._frozen = np.zeros(self.line_size.size, dtype=np.bool_)
        if len(tickets):
            ranks = rank_rows(np.array([sorted(ticket) for ticket in tickets], dtype=np.int64))
            self._frozen[self.lines.index[ranks]] = True
        self._frozen_lines = int(self.line_size[self._frozen].sum())
        self._empty()

    def twin(self) -> "OrbitSearch":
        """Another search under the same symmetry, starting with no lines.
        The orbits are shared, not worked out again, so twins are cheap and
        can each run in a thread of their own."""
        other = copy.copy(self)
        other._empty()
        return other

    def ready_to_polish(self) -> None:
        """Work out what polishing needs, so that twins made after this
        share it.  Raises EngineError if the wheel is too large for it."""
        if self._beside is None:
            self._beside = _beside(self._pool, self.lines)

    def _with_frozen(self, lines: int) -> int:
        return lines if lines == NO_WHEEL else lines + self._frozen_lines

    def _moves_in(self, seconds: float, work_per_second: float) -> int:
        """How many changes `seconds` is taken to be for this search."""
        entries = max(1.0, self.flat.size / self.line_size.size)
        return max(1, int(seconds * work_per_second / entries))

    @property
    def lines_now(self) -> int:
        """Lines in the last complete wheel the search was on."""
        return self._with_frozen(int(self.state[1] if self.state[2] == 0 else self._last_complete))

    def back_to_best(self) -> None:
        """Go back to the smallest complete wheel found."""
        if self.best_lines < NO_WHEEL:
            self._become(self.best_taken)

    @property
    def best_lines(self) -> int:
        """Lines in the smallest complete wheel found (NO_WHEEL if none)."""
        return self._with_frozen(int(self.best[0]))

    def _flip(self, orbit: int) -> None:
        _flip(
            orbit, self.taken, self.covering, self.line_size, self.draw_size, self.starts,
            self.flat, self.chosen, self.where, self.state, self.open_list, self.open_where,
        )

    def _try(self, hot: float, cold: float, moves: int) -> None:
        _moves(
            self.taken, self.covering, self.line_size, self.draw_size, self.starts, self.flat,
            self.back_starts, self.back_flat, self.chosen, self.where, self.state,
            self.open_list, self.open_where, self._free, self._left, hot, cold, moves, PENALTY,
            self.best_taken, self.best,
        )

    def _become(self, taken: np.ndarray) -> None:
        for orbit in np.flatnonzero(self.taken != taken):
            self._flip(int(orbit))

    def start_from(self, tickets: Sequence[Ticket]) -> None:
        """Make the wheel the orbits of the given lines.  (For a wheel this
        symmetry leaves unchanged, that is the same wheel.)"""
        ranks = rank_rows(np.array([sorted(ticket) for ticket in tickets], dtype=np.int64))
        wanted = np.zeros_like(self.taken)
        wanted[self.lines.index[ranks]] = True
        wanted[self._frozen] = False
        self._become(wanted)
        self._note_if_complete()

    def _note_if_complete(self) -> None:
        if self.state[2] == 0:
            self._last_complete = int(self.state[1])
        if self.state[2] == 0 and self.state[1] < self.best[0]:
            self.best[0] = self.state[1]
            self.best_taken[:] = self.taken

    def complete(self) -> None:
        """Cover whatever is still uncovered, one orbit of lines for each
        orbit of combinations; used when a search is cut short."""
        for draw in np.flatnonzero(self.covering == 0):
            if self.covering[draw] == 0:
                self._flip(int(self.back_flat[self.back_starts[draw]]))
        self._note_if_complete()

    def run(
        self,
        seconds: float,
        heat: tuple[float, float],
        sweeps: int,
        cancel: CancelCheck = _never_cancel,
        improved: Optional[Callable[[], None]] = None,
    ) -> None:
        """Anneal for `seconds` (as counted changes, see ANNEAL_WORK_PER_SECOND),
        in `sweeps` sweeps that each cool from hot to cold.  Every second
        sweep starts again from the best wheel so far.  improved() is called
        after a sweep that found a smaller wheel."""
        hot, cold = heat[0] * self._largest, heat[1] * self._largest
        slices = max(1, round(seconds / sweeps / SLICE_SECONDS))
        moves = max(1, self._moves_in(seconds, ANNEAL_WORK_PER_SECOND) // (sweeps * slices))
        reported = self.best_lines
        for done in range(1, sweeps + 1):
            if cancel() or self.best_lines <= self.floor:
                break
            for part in range(slices):
                self._try(
                    hot * (cold / hot) ** (part / slices),
                    hot * (cold / hot) ** ((part + 1) / slices),
                    moves,
                )
                if cancel() or self.best_lines <= self.floor:
                    break
            if self.best_lines < reported:
                reported = self.best_lines
                if improved:
                    improved()
            if done % 2 == 0 and self.best_lines < NO_WHEEL:
                self._become(self.best_taken)
        if self.best_lines == NO_WHEEL:
            self.complete()

    def polish(
        self,
        seconds: float,
        cancel: CancelCheck = _never_cancel,
        improved: Optional[Callable[[], None]] = None,
        heat: float = sum(POLISH_HEAT) / 2,
    ) -> None:
        """Take orbits out of a complete wheel one at a time for `seconds`
        (as counted changes, see POLISH_WORK_PER_SECOND), rearranging the
        rest each time until everything is covered again.  Carries on from
        the wheel the search is on.  improved() is called now and then when
        a smaller wheel was found.  Raises EngineError if the wheel is too
        large for this."""
        self.ready_to_polish()
        temperature = heat * float(self.draw_size.max())
        moves = self._moves_in(SLICE_SECONDS, POLISH_WORK_PER_SECOND)
        reported, last_report = self.best_lines, time.monotonic()
        for _ in range(max(1, round(seconds / SLICE_SECONDS))):
            if cancel():
                break
            if self.state[2] == 0:
                self._note_if_complete()
                if self.state[0] <= 1:
                    break
                self._flip(int(_least_needed(
                    self.taken, self.covering, self.line_size, self.draw_size, self.starts,
                    self.flat, self.chosen, self.state,
                )))
            _polish_moves(
                self.taken, self.covering, self.line_size, self.draw_size, self.starts, self.flat,
                self.back_starts, self.back_flat, self._beside, self.chosen, self.where,
                self.state, self.open_list, self.open_where, self._frozen, temperature, moves,
            )
            now = time.monotonic()
            if improved and self.best_lines < reported and now - last_report >= REPORT_SECONDS:
                reported, last_report = self.best_lines, now
                improved()
        self._note_if_complete()

    def wheel(self) -> list[Ticket]:
        """The smallest complete wheel found, as lines in numerical order."""
        ranks = np.flatnonzero((self.best_taken | self._frozen)[self.lines.index])
        return sorted(tuple(int(number) for number in row) for row in self.lines.rows[ranks])


# ---------------------------------------------------------- building in blocks

# How many numbers each sixteen-bit pattern has.
_ONES = np.array([bin(pattern).count("1") for pattern in range(1 << 16)], dtype=np.uint8)


def _mask(numbers) -> int:
    return sum(1 << number for number in numbers)


def _shared(masks: np.ndarray, mask: int) -> np.ndarray:
    """How many numbers each of the masks has in common with the mask."""
    both = masks & np.int64(mask)
    return _ONES[both & 0xFFFF] + _ONES[(both >> 16) & 0xFFFF] + _ONES[(both >> 32) & 0xFFFF]


def block_lines(count: int) -> tuple[list[Ticket], list[Ticket]]:
    """The lines of a wheel built in `count` blocks of four (an odd number
    of them), each block two pairs: block b is the numbers 4b to 4b + 3 and
    its pairs are the first two and the last two.  A line is half of the
    numbers.  Returns the lines that are always there, and the lines the
    rest are chosen from.

    Always there: every line made of whole blocks and one pair of another
    block; and every line made of one pair from each block in which an even
    number of them are second pairs.  To choose from: the lines with one
    number of each pair of every block."""
    blocks = range(count)
    fixed: list[Ticket] = []
    for half in blocks:
        others = [block for block in blocks if block != half]
        for whole in itertools.combinations(others, count // 2):
            for pair in (0, 2):
                fixed.append(tuple(sorted(
                    [4 * block + place for block in whole for place in range(4)]
                    + [4 * half + pair, 4 * half + pair + 1]
                )))
    for second in itertools.product((0, 1), repeat=count):
        if sum(second) % 2 == 0:
            fixed.append(tuple(
                4 * block + 2 * second[block] + place for block in blocks for place in (0, 1)
            ))
    choose = [
        tuple(number for block in blocks
              for number in (4 * block + picks[block] // 2, 4 * block + 2 + picks[block] % 2))
        for picks in itertools.product(range(4), repeat=count)
    ]
    return fixed, choose


@_compiled
def _swap_moves(starts, flat, taken, chosen, covering, state, temperature, moves):
    """Swap a line that is in for one that is not, `moves` times or until
    nothing is uncovered.  state: [lines in, combinations uncovered]."""
    lines = taken.size
    for _ in range(moves):
        if state[1] == 0:
            return
        at = np.random.randint(state[0])
        out = chosen[at]
        into = np.random.randint(lines)
        if taken[into]:
            continue
        delta = 0
        for place in range(starts[out], starts[out + 1]):
            covering[flat[place]] -= 1
            if covering[flat[place]] == 0:
                delta += 1
        for place in range(starts[into], starts[into + 1]):
            if covering[flat[place]] == 0:
                delta -= 1
        if delta <= 0 or np.random.random() < np.exp(-delta / temperature):
            for place in range(starts[into], starts[into + 1]):
                covering[flat[place]] += 1
            taken[out] = False
            taken[into] = True
            chosen[at] = into
            state[1] += delta
        else:
            for place in range(starts[out], starts[out + 1]):
                covering[flat[place]] += 1


def _fewest_by_swapping(
    covers: np.ndarray, seconds: float, seed: int, cancel: CancelCheck
) -> Optional[np.ndarray]:
    """The fewest of the lines (columns of `covers`) found to cover every
    combination (row), as a mask over the lines; at worst, the lines that
    covering greedily takes.  None if cancelled.  Each worker holds a number of lines and swaps them while the
    temperature falls; when everything is covered it takes out the lines
    that are not needed and one more, and goes on.  Seeded, with the work
    counted, so the same seed gives the same lines."""
    rows, lines = covers.shape
    hits = [np.flatnonzero(covers[:, line]) for line in range(lines)]
    starts = np.concatenate([[0], np.cumsum([hit.size for hit in hits])]).astype(np.int64)
    flat = np.concatenate(hits).astype(np.int64)
    # What covering greedily takes: always the line that covers most of what is left.
    left = np.ones(rows, dtype=np.bool_)
    greedy = np.zeros(lines, dtype=np.bool_)
    while left.any():
        most = int(covers[left].sum(axis=0).argmax())
        left &= ~covers[:, most]
        greedy[most] = True
    # A change costs what a line covers, and never next to nothing.
    moves = max(1, int(seconds * SWAP_WORK_PER_SECOND / max(SWAP_LEAST_WORK, flat.size / lines)))
    count = polish_workers()

    def job(at: int) -> Optional[np.ndarray]:
        share = SWAP_START[0] + (SWAP_START[1] - SWAP_START[0]) * at / max(1, count - 1)
        size = min(lines, max(1, round(int(greedy.sum()) * share)))
        taken = np.zeros(lines, dtype=np.bool_)
        taken[np.random.default_rng([seed, at]).choice(lines, size, replace=False)] = True
        covering = np.zeros(rows, dtype=np.int32)
        for line in np.flatnonzero(taken):
            covering[hits[line]] += 1
        _seed((seed * 1_000_003 + 31_337 * (at + 1)) % 2**31)
        best: Optional[np.ndarray] = None

        def take_out(line: int) -> None:
            taken[line] = False
            covering[hits[line]] -= 1

        def settle() -> None:
            """Everything is covered: drop the lines not needed, note the
            wheel, and take out the line that leaves least uncovered."""
            nonlocal best
            while True:
                inside = np.flatnonzero(taken)
                alone = np.array([(covering[hits[line]] == 1).sum() for line in inside])
                if alone.min() > 0:
                    break
                take_out(int(inside[alone.argmin()]))
            if best is None or inside.size < best.sum():
                best = taken.copy()
            if inside.size > 1:
                take_out(int(inside[alone.argmin()]))

        for stretch in range(SWAP_STRETCHES):
            if cancel():
                break
            if not (covering == 0).any():
                settle()
            state = np.array([taken.sum(), (covering == 0).sum()], dtype=np.int64)
            heat = SWAP_HEAT[0] * (SWAP_HEAT[1] / SWAP_HEAT[0]) ** (stretch / max(1, SWAP_STRETCHES - 1))
            _swap_moves(starts, flat, taken, np.flatnonzero(taken), covering, state, heat, moves)
        if not (covering == 0).any():
            settle()
        return best

    with ThreadPoolExecutor(count) as threads:
        jobs = [threads.submit(job, at) for at in range(count)]
        while wait(jobs, timeout=0.5).not_done:
            pass                         # in short waits, so that Ctrl+C is noticed
        found = [taken for taken in (done.result() for done in jobs) if taken is not None]
    if cancel():
        return None
    return min(found + [greedy], key=lambda taken: int(taken.sum()))


def block_build(
    parameters: tuple[int, int, int, int],
    seconds: float = STAGE_SECONDS,
    seed: int = SEED,
    cancel: CancelCheck = _never_cancel,
    note: Optional[Callable[[str], None]] = None,
    below: Optional[int] = None,
) -> Optional[list[Ticket]]:
    """A wheel built in blocks of four, or None if this wheel cannot be:
    for an odd number of blocks with nothing left over, a line and what is
    picked both being half of the numbers.

    Part of such a wheel is always the same (see block_lines) and the rest
    is chosen from far fewer lines than there are, which is a search small
    enough to be made without any symmetry.  It is how the smallest known
    wheel for 20/10/8/10, of 192 lines, is made up, and this builds one of
    192 as well.  None too if the lines to choose from cannot cover what
    is left, as when nearly every number has to be right; if it was
    cancelled before anything was covered; or if the lines that are always
    there are already `below` or more, when it is only wanted if smaller."""
    pool, pick, guarantee, picked = parameters
    count = pool // 4
    if pool % 4 or count % 2 == 0 or count < 3 or pick * 2 != pool or picked != pick:
        return None
    if comb(pool, picked) > CONSTRUCTED_LIMIT:
        return None
    say = note or (lambda text: None)
    fixed, choose = block_lines(count)
    if below is not None and len(fixed) >= below:
        return None
    draws = np.fromiter(
        (_mask(draw) for draw in itertools.combinations(range(pool), picked)),
        dtype=np.int64, count=comb(pool, picked),
    )
    covered = np.zeros(draws.size, dtype=np.bool_)
    for line in fixed:
        covered |= _shared(draws, _mask(line)) >= guarantee
    left = draws[~covered]
    if left.size == 0:
        return sorted(fixed)
    if left.size * len(choose) > SWAP_LIMIT:
        return None
    covers = np.empty((left.size, len(choose)), dtype=np.bool_)
    for at, line in enumerate(choose):
        covers[:, at] = _shared(left, _mask(line)) >= guarantee
    if not covers.any(axis=1).all():
        return None
    # Combinations covered by the same lines count once.
    packed = np.unique(np.packbits(covers, axis=1), axis=0)
    covers = np.unpackbits(packed, axis=1, count=len(choose)).astype(np.bool_)
    say(
        f"{count} blocks of 4 as two pairs each: {len(fixed)} lines are fixed, "
        f"the rest are chosen from {len(choose)}"
    )
    taken = _fewest_by_swapping(covers, seconds, seed, cancel)
    if taken is None:
        return None
    wheel = sorted(fixed + [choose[line] for line in np.flatnonzero(taken)])
    say(f"{count} blocks of 4 as two pairs each: {len(wheel)} lines")
    return wheel


# ------------------------------------------------------ building from halves


def half_lines(dimensions: int, split: int) -> list[Ticket]:
    """The lines of a wheel made from the halves of a grid of yes/no
    answers.

    The grid has 2 ** dimensions points, one for every way of answering
    `dimensions` yes/no questions.  A half is the points that give an even
    number of yeses (or an odd number) to some of the questions; there are
    2 * (2 ** dimensions - 1) of them, any two points are together in just
    under half of them, and with every half comes the other half.

    A line is a half, with the first `split` points each made into three
    numbers: where the point is in the half the line has the first two of
    them, and where it is not, the third.  So there are 2 ** dimensions +
    2 * split numbers and a line is half of them."""
    points = 1 << dimensions

    def numbers(point: int, inside: bool) -> tuple[int, ...]:
        if point >= split:
            return (split * 3 + point - split,) if inside else ()
        return (point * 3, point * 3 + 1) if inside else (point * 3 + 2,)

    return [
        tuple(sorted(
            number for point in range(points)
            for number in numbers(point, bin(point & questions).count("1") % 2 == odd)
        ))
        for questions in range(1, points) for odd in (0, 1)
    ]


@_compiled
def _ones(mask):
    count = 0
    while mask:
        mask &= mask - 1
        count += 1
    return count


@_compiled
def _mend_moves(draws, lines, covering, state, low, high, hot, cold, moves, numbers):
    """Swap one number of a line for one it has not, `moves` times or until
    nothing is uncovered.  A line stands for itself and its complement, and
    covers a draw that has at most `low` or at least `high` of its numbers.
    state: [draws uncovered]."""
    ratio = (cold / hot) ** (1.0 / moves)
    temperature = hot
    for _ in range(moves):
        if state[0] == 0:
            return
        temperature *= ratio
        at = np.random.randint(lines.size)
        old = lines[at]
        out = np.random.randint(numbers)
        while not (old >> out) & 1:
            out = np.random.randint(numbers)
        into = np.random.randint(numbers)
        while (old >> into) & 1:
            into = np.random.randint(numbers)
        new = old ^ (1 << out) ^ (1 << into)
        delta = 0
        for draw in range(draws.size):
            before = _ones(draws[draw] & old)
            after = _ones(draws[draw] & new)
            was = before >= high or before <= low
            now = after >= high or after <= low
            if was and not now and covering[draw] == 1:
                delta += 1
            elif now and not was and covering[draw] == 0:
                delta -= 1
        if delta <= 0 or np.random.random() < np.exp(-delta / temperature):
            for draw in range(draws.size):
                before = _ones(draws[draw] & old)
                after = _ones(draws[draw] & new)
                was = before >= high or before <= low
                now = after >= high or after <= low
                if was and not now:
                    covering[draw] -= 1
                elif now and not was:
                    covering[draw] += 1
            lines[at] = new
            state[0] += delta


def _mended(
    parameters: tuple[int, int, int, int], wheel: Sequence[Ticket], seconds: float, seed: int,
    cancel: CancelCheck,
) -> Optional[list[Ticket]]:
    """The wheel, which is lines together with their complements, with
    numbers swapped until it covers everything; None if no worker got it
    there.  Every worker starts from the wheel, seeded, and the first of
    them that mends it gives the answer, so the same seed gives the same
    wheel."""
    pool, pick, guarantee, picked = parameters
    everything = (1 << pool) - 1
    # A draw and its complement are covered by the same lines, and so are a line's.
    draws = np.fromiter(
        (_mask(draw) for draw in itertools.combinations(range(pool), picked) if draw[0] == 0),
        dtype=np.int64, count=comb(pool, picked) // 2,
    )
    start = np.array(sorted(_mask(line) for line in wheel if line[0] == 0), dtype=np.int64)
    low, high = picked - guarantee, guarantee
    covering = np.zeros(draws.size, dtype=np.int32)
    for line in start:
        shared = _shared(draws, int(line))
        covering += (shared >= high) | (shared <= low)
    moves = max(1, int(seconds * MEND_WORK_PER_SECOND / draws.size))
    count = polish_workers()

    def job(at: int) -> Optional[np.ndarray]:
        if cancel():
            return None
        lines, mine = start.copy(), covering.copy()
        state = np.array([(mine == 0).sum()], dtype=np.int64)
        _seed((seed * 1_000_003 + 65_537 * (at + 1)) % 2**31)
        _mend_moves(draws, lines, mine, state, low, high, MEND_HEAT[0], MEND_HEAT[1], moves, pool)
        return lines if state[0] == 0 else None

    with ThreadPoolExecutor(count) as threads:
        jobs = [threads.submit(job, at) for at in range(count)]
        while wait(jobs, timeout=0.5).not_done:
            pass                         # in short waits, so that Ctrl+C is noticed
        mended = [lines for lines in (done.result() for done in jobs) if lines is not None]
    if not mended or cancel():
        return None
    masks = {int(mask) for line in mended[0] for mask in (int(line), everything ^ int(line))}
    return sorted(tuple(n for n in range(pool) if mask >> n & 1) for mask in masks)


def half_build(
    parameters: tuple[int, int, int, int],
    seconds: float = STAGE_SECONDS,
    seed: int = SEED,
    cancel: CancelCheck = _never_cancel,
    note: Optional[Callable[[str], None]] = None,
) -> Optional[list[Ticket]]:
    """The smallest complete wheel made from the halves of a grid (see
    half_lines), or None if there is none.  A line and what is picked both
    have to be half of the numbers.

    Where the halves leave a few combinations uncovered (MEND_SHARE of them
    at most) the wheel is mended: one number of a line is swapped for
    another, its complement following, until everything is covered.  That
    is how 20/10/7/10 comes to 30 lines, the size of the smallest wheel
    known for it: the 30 halves of a grid of 16 points, two of the points
    made into three numbers each, leave 1.3% uncovered."""
    pool, pick, guarantee, picked = parameters
    if not has_complement(parameters) or comb(pool, picked) > CONSTRUCTED_LIMIT:
        return None
    say = note or (lambda text: None)
    name = "Halves of a grid of yes/no answers"
    dimensions = 2
    while (1 << dimensions) <= pool:
        points = 1 << dimensions
        split = (pool - points) // 2
        dimensions += 1
        if split > points or cancel():
            continue
        wheel = sorted(half_lines(dimensions - 1, split))
        uncovered = count_uncovered(*parameters, wheel)
        if uncovered is None:
            return None
        if uncovered and uncovered <= MEND_SHARE * comb(pool, picked):
            say(f"{name}: {len(wheel)} lines leave {uncovered} combinations uncovered; mending")
            mended = _mended(parameters, wheel, seconds, seed, cancel)
            uncovered = 0 if mended is not None and len(set(mended)) == len(wheel) else uncovered
            wheel = mended or wheel
        if uncovered == 0:
            say(f"{name}: {len(wheel)} lines")
            return wheel
    return None


# -------------------------------------------------------- building in pairs
# 20/9/7/9: the numbers are ten pairs, n and n + 10, the five pairs of odd
# numbers on one side and the five of even numbers on the other.  160 lines
# are given by a rule (see pair_lines), the rest are found by swapping, and
# then lines are taken out one at a time (see pair_build).

PAIR_WHEEL = (20, 9, 7, 9)
# Which of four families of words goes with each two pairs of a side.
_PAIR_FAMILY = {
    (0, 4): 0, (1, 2): 0, (1, 3): 0, (0, 2): 1, (3, 4): 1,
    (0, 3): 2, (2, 4): 2, (1, 4): 3, (2, 3): 3, (0, 1): 3,
}
# The numbers with the two sides changed over.
_PAIR_TURN = (19, 8, 7, 4, 3, 6, 5, 2, 1, 10, 9, 18, 17, 14, 13, 16, 15, 12, 11, 0)
# Finding the rest: how many lines each of the searches holds, the
# temperature (in combinations uncovered) they cool between, in so many
# stretches, and the changes each tries for a second of the stage.
PAIR_REST = (64, 64, 63, 63, 63, 63, 62, 62, 62, 62)
PAIR_REST_HEAT = (6.0, 0.4)
PAIR_REST_STRETCHES = 10
PAIR_REST_MOVES_PER_SECOND = 1_350_000.0
# Taking a line out: the temperatures of the searches, turn about, and the
# changes each tries for a second of the stage.
PAIR_TRIM_HEAT = (0.6, 0.8, 1.0)
PAIR_TRIM_MOVES_PER_SECOND = 33_000.0


def _word_family(word: Sequence[int]) -> int:
    """Which of the four families a choice of one number from each of five
    pairs is in.  The fourth pair is apart from the others: the family goes
    by how many of the other four have their second number, and by whether
    the fourth has.  Each family is 8 of the 32 words, and every word is
    one change at most from a word of any family."""
    others = word[0] + word[1] + word[2] + word[4]
    if others % 2:
        return 0 if word[3] == (others == 3) else 1
    return 2 if word[3] == (others in (0, 4)) else 3


def pair_lines() -> list[Ticket]:
    """The 160 lines of 20/9/7/9 that go by rule: two whole pairs of odd
    numbers with one number from each pair of even numbers, the words of
    the family that goes with those two pairs (80 lines); and the same
    lines with the two sides changed over."""
    lines = []
    for pairs in itertools.combinations(range(5), 2):
        for word in itertools.product((0, 1), repeat=5):
            if _word_family(word) == _PAIR_FAMILY[pairs]:
                whole = [number for pair in pairs for number in (2 * pair, 2 * pair + 10)]
                ones = [2 * pair + 1 + 10 * second for pair, second in enumerate(word)]
                lines.append(tuple(sorted(whole + ones)))
    turned = [tuple(sorted(_PAIR_TURN[number] for number in line)) for line in lines]
    return sorted(set(lines) | set(turned))


@_compiled
def _two_away(mask, numbers, at, out):
    """The places (in `at`) of the line itself and of every line that has
    all but one or all but two of its numbers; returns how many."""
    inside = np.empty(numbers, dtype=np.int64)
    outside = np.empty(numbers, dtype=np.int64)
    ins = outs = 0
    for number in range(numbers):
        if mask >> number & 1:
            inside[ins] = 1 << number
            ins += 1
        else:
            outside[outs] = 1 << number
            outs += 1
    count = 0
    out[count] = at[mask]
    count += 1
    for i in range(ins):
        for j in range(outs):
            one = mask ^ inside[i] ^ outside[j]
            out[count] = at[one]
            count += 1
            for i2 in range(i + 1, ins):
                for j2 in range(j + 1, outs):
                    out[count] = at[one ^ inside[i2] ^ outside[j2]]
                    count += 1
    return count


@_compiled
def _left_table(masks, at, numbers, reach, row_of):
    """For every line, the rows (combinations still uncovered, numbered by
    row_of, -1 for the others) it covers: one array, and where each line's
    part of it starts."""
    near = np.empty(reach, dtype=np.int32)
    starts = np.zeros(masks.size + 1, dtype=np.int64)
    for line in range(masks.size):
        count = _two_away(masks[line], numbers, at, near)
        rows = 0
        for j in range(count):
            if row_of[near[j]] >= 0:
                rows += 1
        starts[line + 1] = starts[line] + rows
    flat = np.empty(starts[masks.size], dtype=np.int32)
    for line in range(masks.size):
        count = _two_away(masks[line], numbers, at, near)
        place = starts[line]
        for j in range(count):
            if row_of[near[j]] >= 0:
                flat[place] = row_of[near[j]]
                place += 1
    return starts, flat


@_compiled
def _greedy_rows(starts, flat, rows, most):
    """Lines taken one at a time, always the one that covers most of the
    rows still uncovered, until `most` are taken or nothing is uncovered."""
    left = np.ones(rows, dtype=np.bool_)
    uncovered = rows
    taken = np.empty(most, dtype=np.int32)
    count = 0
    lines = starts.size - 1
    while count < most and uncovered > 0:
        best, gain = -1, 0
        for line in range(lines):
            if starts[line + 1] - starts[line] <= gain:
                continue
            mine = 0
            for j in range(starts[line], starts[line + 1]):
                if left[flat[j]]:
                    mine += 1
            if mine > gain:
                best, gain = line, mine
        for j in range(starts[best], starts[best + 1]):
            if left[flat[j]]:
                left[flat[j]] = False
                uncovered -= 1
        taken[count] = best
        count += 1
    return taken[:count]


@_compiled
def _rest_moves(starts, flat, back_starts, back, chosen, taken, covering, unc, unc_at, state, hot, cold, moves):
    """Swap one of the lines held for one that covers a row still uncovered,
    `moves` times or until nothing is uncovered, the temperature falling
    from hot to cold.  state: [rows uncovered]."""
    held = chosen.size
    uncovered = state[0]
    ratio = (cold / hot) ** (1.0 / moves)
    temperature = hot
    for _ in range(moves):
        if uncovered == 0:
            break
        temperature *= ratio
        row = unc[np.random.randint(uncovered)]
        new = back[back_starts[row] + np.random.randint(back_starts[row + 1] - back_starts[row])]
        if taken[new]:
            continue
        spot = np.random.randint(held)
        old = chosen[spot]
        gain = 0
        for j in range(starts[new], starts[new + 1]):
            if covering[flat[j]] == 0:
                gain += 1
            covering[flat[j]] += 1
        loss = 0
        for j in range(starts[old], starts[old + 1]):
            if covering[flat[j]] == 1:
                loss += 1
        delta = loss - gain
        if delta > 0 and np.random.random() >= np.exp(-delta / temperature):
            for j in range(starts[new], starts[new + 1]):
                covering[flat[j]] -= 1
            continue
        for j in range(starts[new], starts[new + 1]):
            row = flat[j]
            if covering[row] == 1:
                place = unc_at[row]
                uncovered -= 1
                last = unc[uncovered]
                unc[place] = last
                unc_at[last] = place
                unc_at[row] = -1
        for j in range(starts[old], starts[old + 1]):
            row = flat[j]
            covering[row] -= 1
            if covering[row] == 0:
                unc[uncovered] = row
                unc_at[row] = uncovered
                uncovered += 1
        taken[old] = False
        taken[new] = True
        chosen[spot] = new
    state[0] = uncovered


@_compiled
def _put_in(line, masks, at, numbers, covering, unc, unc_at, uncovered, near):
    count = _two_away(masks[line], numbers, at, near)
    for j in range(count):
        draw = near[j]
        if covering[draw] == 0:
            place = unc_at[draw]
            uncovered -= 1
            last = unc[uncovered]
            unc[place] = last
            unc_at[last] = place
            unc_at[draw] = -1
        covering[draw] += 1
    return uncovered


@_compiled
def _take_out(line, masks, at, numbers, covering, unc, unc_at, uncovered, near):
    count = _two_away(masks[line], numbers, at, near)
    for j in range(count):
        draw = near[j]
        covering[draw] -= 1
        if covering[draw] == 0:
            unc[uncovered] = draw
            unc_at[draw] = uncovered
            uncovered += 1
    return uncovered


@_compiled
def _trade_moves(masks, at, numbers, reach, chosen, covering, unc, unc_at, state, temperature, moves):
    """Swap one of the lines held for a line that covers a combination
    still uncovered, `moves` times or until nothing is uncovered.  Any line
    may come in.  state: [combinations uncovered]."""
    held = chosen.size
    uncovered = state[0]
    near = np.empty(reach, dtype=np.int32)
    other = np.empty(reach, dtype=np.int32)
    for _ in range(moves):
        if uncovered == 0:
            break
        draw = unc[np.random.randint(uncovered)]
        count = _two_away(masks[draw], numbers, at, near)
        new = near[np.random.randint(count)]
        spot = np.random.randint(held)
        old = chosen[spot]
        if new == old:
            continue
        before = uncovered
        uncovered = _take_out(old, masks, at, numbers, covering, unc, unc_at, uncovered, other)
        uncovered = _put_in(new, masks, at, numbers, covering, unc, unc_at, uncovered, other)
        delta = uncovered - before
        if delta > 0 and np.random.random() >= np.exp(-delta / temperature):
            uncovered = _take_out(new, masks, at, numbers, covering, unc, unc_at, uncovered, other)
            uncovered = _put_in(old, masks, at, numbers, covering, unc, unc_at, uncovered, other)
            continue
        chosen[spot] = new
    state[0] = uncovered


class _TwoAway:
    """Every line of a wheel where a line is as long as what is picked and
    two numbers may be missed: what a line covers is the line itself and
    the lines one or two numbers away."""

    def __init__(self, pool: int, pick: int) -> None:
        self.pool = pool
        self.masks = np.fromiter(
            (_mask(line) for line in itertools.combinations(range(pool), pick)),
            dtype=np.int64, count=comb(pool, pick),
        )
        self.at = np.full(1 << pool, -1, dtype=np.int32)
        self.at[self.masks] = np.arange(self.masks.size, dtype=np.int32)
        self.reach = 1 + pick * (pool - pick) + comb(pick, 2) * comb(pool - pick, 2)

    def places(self, lines: Sequence[Ticket]) -> np.ndarray:
        return self.at[[_mask(line) for line in lines]]

    def tickets(self, places: Sequence[int]) -> list[Ticket]:
        return sorted(
            tuple(n for n in range(self.pool) if int(self.masks[place]) >> n & 1)
            for place in places
        )

    def covering(self, places: Sequence[int]) -> np.ndarray:
        """How many of the lines cover each combination."""
        covering = np.zeros(self.masks.size, dtype=np.int32)
        near = np.empty(self.reach, dtype=np.int32)
        for place in places:
            count = _two_away(self.masks[place], self.pool, self.at, near)
            covering[near[:count]] += 1
        return covering

    def needed(self, places: Sequence[int]) -> list[int]:
        """The lines without those that cover nothing alone, taken out one
        at a time, the first such line first."""
        places = list(places)
        covering = self.covering(places)
        near = np.empty(self.reach, dtype=np.int32)
        at = 0
        while at < len(places):
            count = _two_away(self.masks[places[at]], self.pool, self.at, near)
            if (covering[near[:count]] > 1).all():
                covering[near[:count]] -= 1
                del places[at]
            else:
                at += 1
        return places


def _open_list(covering: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """The rows nothing covers, the place of each row in that list (-1 when
    covered), and how many there are."""
    missing = np.flatnonzero(covering == 0).astype(np.int32)
    unc = np.zeros(covering.size, dtype=np.int32)
    unc[:missing.size] = missing
    unc_at = np.full(covering.size, -1, dtype=np.int32)
    unc_at[missing] = np.arange(missing.size, dtype=np.int32)
    return unc, unc_at, int(missing.size)


def _at_once(jobs: int, job: Callable[[int], Optional[np.ndarray]]) -> list[Optional[np.ndarray]]:
    """What each of the jobs gives, run at once."""
    with ThreadPoolExecutor(jobs) as threads:
        running = [threads.submit(job, at) for at in range(jobs)]
        while wait(running, timeout=0.5).not_done:
            pass                         # in short waits, so that Ctrl+C is noticed
        return [done.result() for done in running]


def _rest_of(
    lines: _TwoAway, fixed: Sequence[int], seconds: float, seed: int, cancel: CancelCheck
) -> Optional[list[int]]:
    """The fewest lines found to cover what the fixed lines leave; at worst
    the lines that covering greedily takes.  None if cancelled.  Each search
    holds a number of lines (see PAIR_REST), starting from those that
    covering greedily takes first, and swaps them while the temperature
    falls.  Seeded and counted, so the same seed gives the same lines."""
    covered = lines.covering(fixed) > 0
    row_of = np.full(covered.size, -1, dtype=np.int32)
    rows = int((~covered).sum())
    if rows == 0:
        return []
    row_of[~covered] = np.arange(rows, dtype=np.int32)
    starts, flat = _left_table(lines.masks, lines.at, lines.pool, lines.reach, row_of)
    back_starts, back = _reversed(starts, flat, rows)
    greedy = _greedy_rows(starts, flat, rows, lines.masks.size)
    moves = max(1, int(seconds * PAIR_REST_MOVES_PER_SECOND / PAIR_REST_STRETCHES))
    count = polish_workers()

    def job(at: int) -> Optional[np.ndarray]:
        held = min(PAIR_REST[at % len(PAIR_REST)], greedy.size)
        chosen = greedy[:held].copy()
        taken = np.zeros(lines.masks.size, dtype=np.bool_)
        taken[chosen] = True
        covering = np.zeros(rows, dtype=np.int32)
        for line in chosen:
            covering[flat[starts[line]:starts[line + 1]]] += 1
        unc, unc_at, uncovered = _open_list(covering)
        state = np.array([uncovered], dtype=np.int64)
        _seed((seed * 1_000_003 + 86_243 * (at + 1)) % 2**31)
        hot, cold = PAIR_REST_HEAT
        for stretch in range(PAIR_REST_STRETCHES):
            if cancel() or state[0] == 0:
                break
            _rest_moves(
                starts, flat, back_starts, back, chosen, taken, covering, unc, unc_at, state,
                hot * (cold / hot) ** (stretch / PAIR_REST_STRETCHES),
                hot * (cold / hot) ** ((stretch + 1) / PAIR_REST_STRETCHES), moves,
            )
        return chosen if state[0] == 0 else None

    found = [chosen for chosen in _at_once(count, job) if chosen is not None]
    if cancel():
        return None
    return [int(line) for line in min(found + [greedy], key=len)]


def _one_fewer(
    lines: _TwoAway, wheel: Sequence[int], seconds: float, seed: int, cancel: CancelCheck
) -> Optional[list[int]]:
    """A complete wheel of one line fewer, or None if no search finds one.
    Each search takes a line of its own choosing out and swaps the others,
    one at a time, for lines that cover what is uncovered; the first of
    them (in order, not in time) to cover everything gives the wheel."""
    wheel = np.asarray(wheel, dtype=np.int32)
    moves = max(1, int(seconds * PAIR_TRIM_MOVES_PER_SECOND))
    count = polish_workers()

    def job(at: int) -> Optional[np.ndarray]:
        if cancel():
            return None
        order = np.random.default_rng([seed, wheel.size, at]).permutation(wheel.size)
        chosen = wheel[order[:wheel.size - 1]].copy()
        covering = lines.covering(chosen)
        unc, unc_at, uncovered = _open_list(covering)
        state = np.array([uncovered], dtype=np.int64)
        _seed((seed * 1_000_003 + 122_949_829 * (at + 1) + wheel.size) % 2**31)
        _trade_moves(
            lines.masks, lines.at, lines.pool, lines.reach, chosen, covering, unc, unc_at, state,
            PAIR_TRIM_HEAT[at % len(PAIR_TRIM_HEAT)], moves,
        )
        return chosen if state[0] == 0 else None

    found = [chosen for chosen in _at_once(count, job) if chosen is not None]
    if not found or cancel():
        return None
    return [int(line) for line in found[0]]


def pair_build(
    parameters: tuple[int, int, int, int],
    seconds: float = STAGE_SECONDS,
    seed: int = SEED,
    cancel: CancelCheck = _never_cancel,
    found: Optional[Callable[[list[Ticket]], None]] = None,
    note: Optional[Callable[[str], None]] = None,
) -> Optional[list[Ticket]]:
    """A complete wheel for 20/9/7/9 built in pairs, or None for any other
    wheel (or where it would not run compiled, or if cancelled before there
    is a wheel).

    The numbers are ten pairs, n and n + 10: five pairs of odd numbers and
    five of even.  160 lines go by rule (see pair_lines) and leave about one
    combination in fifteen uncovered; the lines for those are found by
    swapping (see _rest_of), which gives a wheel of 223 or so.  Lines are
    then taken out one at a time (see _one_fewer) until no search can do
    without another.  That is how the smallest wheel known, of 217 lines,
    is made up: 150 of its lines are among the 160."""
    if tuple(parameters) != PAIR_WHEEL or not kernel.available:
        return None
    say = note or (lambda text: None)
    pool, pick, guarantee, picked = parameters
    lines = _TwoAway(pool, pick)
    fixed = [int(place) for place in lines.places(pair_lines())]
    say(f"Pairs n and n + {pool // 2}: {len(fixed)} lines go by rule; finding the rest")
    rest = _rest_of(lines, fixed, seconds, seed, cancel)
    if rest is None:
        return None
    wheel = lines.needed(fixed + rest)
    if not (lines.covering(wheel) > 0).all():
        return None
    say(f"Pairs n and n + {pool // 2}: {len(wheel)} lines; taking lines out one at a time")
    if found:
        found(lines.tickets(wheel))
    while not cancel():
        fewer = _one_fewer(lines, wheel, seconds, seed, cancel)
        if fewer is None:
            break
        wheel = lines.needed(fewer)
        say(f"Pairs n and n + {pool // 2}: {len(wheel)} lines")
        if found:
            found(lines.tickets(wheel))
    return lines.tickets(wheel)


# ------------------------------------------------- rebuilding a reference wheel

# A wheel found elsewhere is often nearly symmetric: some change of places of
# the numbers sends most of its lines to lines of the wheel.  It is then
# rebuilt: made wholly symmetric (which adds lines), annealed among the wheels
# with that symmetry, and the symmetry relaxed again.

# A change of places counts as a near symmetry if it sends all but this share
# of the lines to lines of the wheel.
REBUILD_MISSED = 0.15
# The symmetries kept together may change places in at most this many ways,
# and may make the wheel at most this many times as large.
REBUILD_ORDER = 16
REBUILD_GROWTH = 1.3
# At most this many symmetries are kept, and this many of the best found are
# looked at, and combined with each other, on the way.
REBUILD_GENERATORS = 3
REBUILD_BEST = 40
REBUILD_ROUNDS = 3
# The rebuilt wheel starts close to a good one, so it is annealed cool.
REBUILD_HEAT = (0.1, 0.03)
# Every stage is annealed this many times at once, seeded apart; the smallest
# wheel is kept (the first of them, so that a seed gives the same wheel).
REBUILD_WORKERS = 4


def _line_masks(wheel: Sequence[Ticket]) -> np.ndarray:
    return np.array(sorted({_mask(ticket) for ticket in wheel}), dtype=np.int64)


def _moved_masks(pool: int, permutation: Sequence[int], masks: np.ndarray) -> np.ndarray:
    """The lines, as masks, with every number moved to its new place."""
    moved = np.zeros_like(masks)
    for number in range(pool):
        moved |= ((masks >> number) & 1) << int(permutation[number])
    return moved


def _ways(generators: Sequence[Permutation], most: int) -> Optional[set[Permutation]]:
    """Every change of places the generators make between them; None if
    there are more than `most`."""
    start = tuple(range(len(generators[0])))
    ways = {start}
    waiting = [start]
    while waiting:
        way = waiting.pop()
        for generator in generators:
            further = tuple(generator[number] for number in way)
            if further not in ways:
                if len(ways) == most:
                    return None
                ways.add(further)
                waiting.append(further)
    return ways


def near_symmetries(pool: int, wheel: Sequence[Ticket]) -> list[tuple[int, Permutation]]:
    """Changes of places of the numbers that send most lines of the wheel to
    lines of the wheel: (lines not sent to a line, the change), fewest lines
    missed first.  Leaving every number where it is is not among them.

    They are looked for where the pairs of numbers point: a symmetry sends
    two numbers that share many lines to two that share as many.  From every
    swap of two numbers the places are changed while that agreement gets
    better, then while more lines are kept, and what is found is combined.
    """
    masks = _line_masks(wheel)
    still = tuple(range(pool))

    def missed(permutation: Sequence[int]) -> int:
        return int(masks.size - np.isin(_moved_masks(pool, permutation, masks), masks).sum())

    on = ((masks[:, None] >> np.arange(pool)) & 1).astype(np.int64)
    together = (on.T @ on).astype(np.float64)
    np.fill_diagonal(together, 0.0)
    together -= together.sum() / max(1, pool * (pool - 1))
    np.fill_diagonal(together, 0.0)

    def agreement(permutation: np.ndarray) -> float:
        return float((together * together[np.ix_(permutation, permutation)]).sum())

    seen: dict[Permutation, int] = {}
    # Two starts for every two numbers: their swap, and the numbers in an
    # order of chance (always the same) with the first sent to the second.
    chance = np.random.default_rng(pool)
    for first, second, swap in itertools.product(range(pool), range(pool), (True, False)):
        if first == second or (swap and first > second):
            continue
        if True:
            if swap:
                permutation = np.arange(pool)
                permutation[first], permutation[second] = second, first
            else:
                permutation = chance.permutation(pool)
                held = int(np.flatnonzero(permutation == second)[0])
                permutation[held], permutation[first] = permutation[first], second
            value = agreement(permutation)
            better = True
            while better:
                better = False
                for one in range(pool):
                    for other in range(one + 1, pool):
                        if first in (one, other):
                            continue             # first stays moved: not back to nothing
                        permutation[one], permutation[other] = permutation[other], permutation[one]
                        changed = agreement(permutation)
                        if changed > value + 1e-9:
                            value, better = changed, True
                        else:
                            permutation[one], permutation[other] = (
                                permutation[other], permutation[one])
            key = tuple(int(number) for number in permutation)
            if key != still and key not in seen:
                seen[key] = missed(key)

    def best() -> list[Permutation]:
        return [key for key, _ in sorted(seen.items(), key=lambda item: (item[1], item[0]))][:REBUILD_BEST]

    for key in best():
        permutation = np.array(key)
        value = seen[key]
        better = True
        while better:
            better = False
            for one in range(pool):
                for other in range(one + 1, pool):
                    permutation[one], permutation[other] = permutation[other], permutation[one]
                    changed = missed(permutation) if tuple(permutation) != still else value
                    if changed < value:
                        value, better = changed, True
                    else:
                        permutation[one], permutation[other] = permutation[other], permutation[one]
        seen.setdefault(tuple(int(number) for number in permutation), value)
    for _ in range(REBUILD_ROUNDS):
        top = best()
        for one in top:
            for other in top:
                both = tuple(one[number] for number in other)
                if both != still and both not in seen:
                    seen[both] = missed(both)
    return sorted(((value, key) for key, value in seen.items()))


def rebuild_symmetry(pool: int, wheel: Sequence[Ticket]) -> tuple[list[Permutation], list[Ticket]]:
    """The near symmetries of the wheel worth rebuilding it with, and the
    wheel made wholly symmetric under them: ([], the wheel) if it has none.
    The symmetries that miss fewest lines are taken first, as long as they
    stay within REBUILD_ORDER and REBUILD_GROWTH together."""
    masks = _line_masks(wheel)
    generators: list[Permutation] = []
    ways: set[Permutation] = {tuple(range(pool))}
    grown = masks
    for lines_missed, permutation in near_symmetries(pool, wheel):
        if lines_missed > REBUILD_MISSED * masks.size or len(generators) == REBUILD_GENERATORS:
            break
        if permutation in ways:
            continue
        more = _ways(generators + [permutation], REBUILD_ORDER)
        if more is None:
            continue
        larger = np.unique(np.concatenate([_moved_masks(pool, way, masks) for way in sorted(more)]))
        if larger.size > REBUILD_GROWTH * masks.size:
            continue
        generators.append(permutation)
        ways, grown = more, larger
    lines = sorted(
        tuple(number for number in range(pool) if mask >> number & 1) for mask in grown.tolist()
    )
    return generators, lines


def rebuild_wheel(
    parameters: tuple[int, int, int, int],
    wheel: Sequence[Ticket],
    seconds: float = STAGE_SECONDS,
    seed: int = SEED,
    cancel: CancelCheck = _never_cancel,
    note: Optional[Callable[[str], None]] = None,
) -> Optional[list[Ticket]]:
    """Rebuild a complete wheel by way of its near symmetries; None if it
    has none, or is too large for this.

    The wheel is made wholly symmetric and annealed among the wheels with
    all of its near symmetries, then with all but one of them, and so on down
    to one, every stage starting from the smallest wheel of the stage before
    and taking `seconds`, several times at once (REBUILD_WORKERS).  The
    smallest wheel met is returned.  It can be
    larger than the wheel given: it is another wheel, and one that the lines
    can often be taken out of where they could not be taken out of the first.
    The same seed gives the same wheel every time.
    """
    say = note or (lambda text: None)
    pool = parameters[0]
    generators, start = rebuild_symmetry(pool, wheel)
    if not generators:
        say("The wheel has no near symmetry to rebuild it with")
        return None
    say(f"Rebuilding with {_counted(len(generators), 'one near symmetry', 'near symmetries')}: "
        f"{len(start)} lines when made symmetric")
    best: list[list[Ticket]] = [list(start)]
    stage = list(start)
    turn = 0
    for kept in range(len(generators), 0, -1):
        reached: list[list[Ticket]] = []
        for some in itertools.combinations(generators, kept):
            if cancel():
                break
            turn += 1
            try:
                search = OrbitSearch(parameters, tuple(some), False)
            except EngineError:
                say("A stage is passed over: it is too large (see --symmetric-pairs)")
                continue
            searches = [search] + [search.twin() for _ in range(REBUILD_WORKERS - 1)]

            def job(at: int, turn: int = turn) -> Optional[list[Ticket]]:
                mine = searches[at]
                _seed((seed * 1_000_003 + 7_919 * turn + at) % 2**31)
                mine.start_from(stage)
                mine.run(seconds, REBUILD_HEAT, SWEEPS_PER_STAGE, cancel)
                return mine.wheel() if mine.best_lines < NO_WHEEL else None

            with ThreadPoolExecutor(REBUILD_WORKERS) as threads:
                jobs = [threads.submit(job, at) for at in range(REBUILD_WORKERS)]
                while wait(jobs, timeout=0.5).not_done:
                    pass                         # in short waits, so that Ctrl+C is noticed
                reached.extend(wheel for wheel in (done.result() for done in jobs) if wheel)
        if not reached:
            break
        stage = min(reached, key=len)
        say(f"With {_counted(kept, 'one near symmetry', 'near symmetries')}: {len(stage)} lines")
        if len(stage) < len(best[0]):
            best[0] = stage
    if count_uncovered(*parameters, best[0]):
        return None
    return best[0]


def symmetric_build(
    parameters: tuple[int, int, int, int],
    seconds: float = STAGE_SECONDS,
    seed: int = SEED,
    cancel: CancelCheck = _never_cancel,
    found: Optional[Callable[[list[Ticket]], None]] = None,
    note: Optional[Callable[[str], None]] = None,
) -> list[Ticket]:
    """Build a complete wheel by way of a symmetric one, and where it can
    be, from the halves of a grid (see half_build), in blocks (see
    block_build) and in pairs (see pair_build) as well; the smallest wheel
    is returned, the symmetric one if it is as small as any.

    The same seed gives the same wheel every time, however long the machine
    takes over it (unless it is cancelled part of the way).  found(wheel) is
    called with every smaller complete wheel and note(text) with what is
    being done.  Raises EngineError if the wheel is too large for this.
    """
    say = note or (lambda text: None)
    built = half_build(parameters, seconds, seed, cancel, note)
    if built is not None and found:
        found(list(built))
    blocks = block_build(
        parameters, seconds, seed, cancel, note, None if built is None else len(built)
    )
    if blocks is not None and (built is None or len(blocks) < len(built)):
        built = blocks
        if found:
            found(list(built))
    pairs = pair_build(parameters, seconds, seed, cancel, found if built is None else None, note)
    if pairs is not None and (built is None or len(pairs) < len(built)):
        built = pairs

    def smaller(wheel: list[Ticket]) -> None:
        if found and (built is None or len(wheel) < len(built)):
            found(wheel)

    try:
        wheel = _layout_build(parameters, seconds, seed, cancel, smaller, note)
    except EngineError:
        if built is None:
            raise
        return built
    if built is not None and len(built) < len(wheel):
        say(f"Keeping the wheel that was not built by symmetry: {len(built)} lines, against {len(wheel)}")
        return built
    return wheel


def _layout_build(
    parameters: tuple[int, int, int, int],
    seconds: float,
    seed: int,
    cancel: CancelCheck,
    found: Optional[Callable[[list[Ticket]], None]],
    note: Optional[Callable[[str], None]],
) -> list[Ticket]:
    """Build a complete wheel by way of a symmetric one.

    Every layout is tried for a short while; the one that gives the
    smallest wheel gets `seconds` more, and then the symmetry is relaxed
    stage by stage, `seconds` each - or, where the complement is a symmetry,
    the wheel is polished in complement pairs (see polish_wheel).

    The same seed gives the same wheel every time, however long the machine
    takes over it (unless it is cancelled part of the way).  found(wheel) is
    called with every smaller complete wheel and note(text) with what is
    being done.  Raises EngineError if the wheel is too large for this.
    """
    pool = parameters[0]
    complement = has_complement(parameters)
    _seed(seed % 2**31)
    say = note or (lambda text: None)
    wheel: list[Ticket] = []

    def keep(search: Optional[OrbitSearch]) -> list[Ticket]:
        """Take the search's best wheel if it is the smallest yet; returns the smallest."""
        nonlocal wheel
        if search is not None and search.best_lines < (len(wheel) or NO_WHEEL):
            wheel = search.wheel()
            if found:
                found(list(wheel))
        return wheel

    best: Optional[tuple[OrbitSearch, Layout]] = None
    trial = seconds * TRIAL_SHARE
    for place, layout in enumerate(layouts(pool)):
        if best is not None and cancel():
            break
        try:
            search = OrbitSearch(parameters, layout.generators, complement)
        except EngineError:
            continue
        if layout.apart:
            _apart(
                lambda: _tried(search, trial, cancel), seed * 1_000_003 + 104_729 * (place + 1)
            )
        else:
            search.run(trial, BUILD_HEAT, SWEEPS_PER_TRIAL, cancel)
        say(f"{layout.name}: {search.best_lines} lines")
        if best is None or search.best_lines < best[0].best_lines:
            best = (search, layout)
        if best[0].best_lines <= best[0].floor:
            break
    if best is None:
        raise EngineError(TOO_LARGE)
    search, layout = best
    keep(search)
    say(f"Keeping {layout.name}")
    if len(wheel) <= search.floor:
        # Nothing left to look for: the other stages are left out.
        say(f"{len(wheel)} lines, and no wheel can have fewer")
        return wheel
    if layout.apart:
        _apart(
            lambda: search.run(seconds, BUILD_HEAT, SWEEPS_PER_STAGE, cancel, lambda: keep(search)),
            seed * 1_000_003 + 15_485_863,
        )
    else:
        search.run(seconds, BUILD_HEAT, SWEEPS_PER_STAGE, cancel, lambda: keep(search))
    keep(search)
    # Built again from nothing, hotter and cooler (see BUILD_RESTARTS).
    again = _built_again(search, trial, seed, cancel)
    if again is not None and len(again) < len(wheel):
        wheel = again
        if found:
            found(list(wheel))
        say(f"{len(wheel)} lines when built again at other temperatures")
    if len(wheel) <= search.floor:
        return wheel

    if complement:
        try:
            return _relaxed_in_pairs(parameters, layout, wheel, seconds, seed, cancel, found, say)
        except EngineError:
            say("Too large to relax in complement pairs; the wheel stays as it is")
            return wheel

    generators = layout.generators
    while len(generators) > 1 and len(wheel) > search.floor and not cancel():
        generators = generators[:len(generators) // 2]
        say(f"{len(wheel)} lines; relaxing the symmetry")
        try:
            search = OrbitSearch(parameters, generators, complement)
        except EngineError:
            break
        search.start_from(wheel)
        search.run(seconds, RELAX_HEAT, SWEEPS_PER_STAGE, cancel, lambda: keep(search))
        keep(search)
    return wheel


def _apart(work: Callable[[], None], seed: int) -> None:
    """Do the work in a thread of its own, seeded: the random numbers of a
    thread are its own, so those of this one are left as they were."""
    def seeded() -> None:
        _seed(seed % 2**31)
        work()
    with ThreadPoolExecutor(1) as threads:
        job = threads.submit(seeded)
        while wait([job], timeout=0.5).not_done:
            pass                         # in short waits, so that Ctrl+C is noticed
        job.result()


def _smaller_sizes(search: OrbitSearch) -> list[int]:
    """The sizes to keep to when building from the smaller orbits only (see
    SMALLER_BUILDS): the largest sizes of orbit below the largest of all."""
    return sorted({int(size) for size in search.line_size}, reverse=True)[1:SMALLER_BUILDS + 1]


def _tried(search: OrbitSearch, seconds: float, cancel: CancelCheck) -> None:
    """Try a layout: build from nothing, then from the smaller orbits only,
    and leave the search on the smallest wheel of them."""
    search.run(seconds, BUILD_HEAT, SWEEPS_PER_TRIAL, cancel)
    best = search.best_taken.copy(), search.best.copy()
    lowest = search.best_lines
    for size in _smaller_sizes(search):
        if cancel() or lowest <= search.floor:
            break
        search._empty()
        search.keep_to(size)
        search.run(seconds, BUILD_HEAT, SWEEPS_PER_TRIAL, cancel)
        if search.best[0] < best[1][0]:
            best = search.best_taken.copy(), search.best.copy()
            lowest = search.best_lines
    search._empty()
    search.best_taken, search.best = best
    search.back_to_best()


def _built_again(
    search: OrbitSearch, seconds: float, seed: int, cancel: CancelCheck
) -> Optional[list[Ticket]]:
    """The smallest wheel from building under the search's symmetry again,
    BUILD_RESTARTS times by each of several workers, from nothing and for
    `seconds` each time, and then from its smaller orbits only (see
    SMALLER_BUILDS); None if none was built.  The workers anneal at
    temperatures spread from BUILD_HEAT down to BUILD_COOLEST of it.  Seeded,
    and the first of the smallest is taken, so the same seed gives the same
    wheel."""
    count = polish_workers()
    searches = [search.twin() for _ in range(count)]
    sizes = [0] * BUILD_RESTARTS + _smaller_sizes(search)          # 0: every orbit

    def job(at: int) -> Optional[list[Ticket]]:
        mine = searches[at]
        share = BUILD_COOLEST ** (at / max(1, count - 1))
        heat = (BUILD_HEAT[0] * share, BUILD_HEAT[1] * share)
        smallest: Optional[list[Ticket]] = None
        for again, size in enumerate(sizes):
            if cancel():
                break
            _seed((seed * 1_000_003 + 7_919 * (again + 1) + at) % 2**31)
            mine._empty()
            if size:
                mine.keep_to(size)
            mine.run(seconds, heat, SWEEPS_PER_TRIAL, cancel)
            if mine.best_lines < (NO_WHEEL if smallest is None else len(smallest)):
                smallest = mine.wheel()
        return smallest

    with ThreadPoolExecutor(count) as threads:
        jobs = [threads.submit(job, at) for at in range(count)]
        while wait(jobs, timeout=0.5).not_done:
            pass                         # in short waits, so that Ctrl+C is noticed
        wheels = [wheel for wheel in (done.result() for done in jobs) if wheel]
    return min(wheels, key=len) if wheels else None


def polish_workers() -> int:
    """How many searches to run at once when relaxing or polishing in
    complement pairs.  Always the same number, whatever the machine, so that
    a seed gives the same wheel everywhere - except where they would not run
    compiled: there it is one, as several would only take turns."""
    return POLISH_WORKERS if kernel.available else 1


def _whole_orbits(pool: int, layout: Sequence[Permutation], wheels: Sequence[Sequence[Ticket]]) -> list[Ticket]:
    """The lines that are in every one of the wheels together with everything
    the layout's turns and shifts, and the complement, make of them."""
    pick = len(wheels[0][0])
    orbits = subset_orbits(pool, pick, layout, True)
    whole = np.ones(orbits.size.size, dtype=np.bool_)
    for wheel in wheels:
        ranks = rank_rows(np.array(wheel, dtype=np.int64))
        whole &= np.bincount(orbits.index[ranks], minlength=whole.size) == orbits.size
    ranks = rank_rows(np.array(wheels[0], dtype=np.int64))
    return [ticket for ticket, rank in zip(wheels[0], ranks) if whole[orbits.index[rank]]]


class _Rounds:
    """Several searches working at once, each in a thread of its own, in
    rounds: after a round that found a smaller wheel every search moves on
    to it, otherwise each carries on from where it was.

    Each search is seeded afresh for every round and its work is counted,
    not timed, and the wheel to go on from is chosen once all have finished
    (the smallest; of equals, the first search's).  So the same seed gives
    the same wheels, whichever thread happens to finish first.
    """

    def __init__(
        self,
        wheel: Sequence[Ticket],
        seed: int,
        cancel: CancelCheck,
        found: Optional[Callable[[list[Ticket]], None]],
    ) -> None:
        self.best = sorted(tuple(sorted(ticket)) for ticket in wheel)
        self.seed = seed
        self.cancel = cancel
        self.found = found
        self.turn = 0                        # rounds so far, over every stage
        self._shown = len(self.best)         # lines in the last wheel passed to found()
        self._sent: Optional[list[Ticket]] = None    # that wheel, if a search passed it on
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def stopped(self) -> bool:
        return self._stop.is_set() or self.cancel()

    def show(self, search: OrbitSearch) -> None:
        """Pass a search's wheel on while a round is still going, if it is
        the smallest yet.  Which search gets here first is a matter of
        timing, so this is only for whoever is watching."""
        with self._lock:
            if self.found and search.best_lines < self._shown:
                self._shown = search.best_lines
                self._sent = search.wheel()
                self.found(list(self._sent))

    def round(
        self,
        searches: Sequence[OrbitSearch],
        work: Callable[[int, OrbitSearch], None],
        start: Optional[list[Ticket]] = None,
    ) -> bool:
        """One round: work(place, search) for every search, each starting
        from the best wheel unless it is already level with it - or all
        from `start`, if that is given.  Returns whether a smaller wheel was
        found."""
        self.turn += 1
        everyone = start is not None
        start = self.best if start is None else start

        def job(at: int) -> None:
            search = searches[at]
            _seed((self.seed * 1_000_003 + self.turn * 1_009 + at) % 2**31)
            if everyone or len(start) < search.best_lines:
                search.start_from(start)
            work(at, search)

        with ThreadPoolExecutor(len(searches)) as threads:
            try:
                jobs = [threads.submit(job, at) for at in range(len(searches))]
                while wait(jobs, timeout=0.5).not_done:
                    pass                     # in short waits, so that Ctrl+C is noticed
                for done in jobs:
                    done.result()
            finally:
                self._stop.set()             # only matters if this is being abandoned
        self._stop.clear()
        ahead = min(searches, key=lambda search: search.best_lines)
        if ahead.best_lines >= len(self.best):
            return False
        self.best = ahead.wheel()
        # The wheel last passed on is always the one that is gone on from.
        if self.found and self.best != self._sent:
            self.found(list(self.best))
        self._shown, self._sent = len(self.best), None
        return True


def _relaxed_in_pairs(
    parameters: tuple[int, int, int, int],
    layout: Layout,
    wheel: list[Ticket],
    seconds: float,
    seed: int,
    cancel: CancelCheck,
    found: Optional[Callable[[list[Ticket]], None]],
    say: Callable[[str], None],
) -> list[Ticket]:
    """A symmetric wheel, of a kind where the complement is a symmetry, made
    smaller by giving the layout's symmetry up a step at a time and then
    polishing in complement pairs.  Everything is done by several searches
    at once (see _Rounds), each stage for as long as its rounds of `seconds`
    keep finding something.

    1. Half of the turns and shifts are given up, as in any relaxing.  Most
       of the wheel comes through this unchanged: on 20/10/9/10, 2376 of the
       3276 lines, the same ones in every search.  The lines that no search
       has changed, nor anything the full layout makes of them, are then
       frozen (see OrbitSearch.freeze) and the symmetric wheel is relaxed
       again with only the rest to work on, which is a far smaller problem
       and gets further: 3112 lines where the first round gives about 3140.
       How far a build gets in the end depends on this stage: see
       RELAX_RESTARTS.
    2. With two turns or shifts left, each is tried on its own by half of
       the searches, and the one that gives the smaller wheel is kept.
       Which one is kept matters: on 20/10/9/10 one gave 3096 to 3102 lines
       and the other 3108 to 3112.
    3. The wheel is polished in complement pairs (see polish_wheel), the
       frozen lines still frozen until the last few rounds.
    """
    pool = parameters[0]
    count = polish_workers()
    rounds = _Rounds(wheel, seed, cancel, found)
    frozen: list[Ticket] = []

    def anneal(at: int, search: OrbitSearch) -> None:
        search.run(seconds, RELAX_HEAT, SWEEPS_PER_STAGE, rounds.stopped, lambda: rounds.show(search))

    def stage(options: Sequence[tuple[Permutation, ...]], freeze_after_first: bool) -> tuple[Permutation, ...]:
        """Rounds of annealing under one of the given symmetries - the one
        whose searches do best in the first round.  Returns it."""
        nonlocal frozen
        before = rounds.best
        firsts = []
        for generators in options:
            search = OrbitSearch(parameters, generators, True)
            search.freeze(frozen)
            firsts.append(search)
        searches = [firsts[at % len(firsts)] if at < len(firsts) else firsts[at % len(firsts)].twin()
                    for at in range(count)]
        failed = 0
        first_round = True
        restarts = 0                         # rounds still to start from the symmetric wheel
        while failed < RELAX_FAILED_ROUNDS and not cancel():
            smaller = rounds.round(searches, anneal, before if restarts else None)
            failed = 0 if smaller or restarts else failed + 1
            restarts = max(0, restarts - 1)
            say(f"{len(rounds.best)} lines" + ("" if smaller else " (nothing smaller)"))
            if first_round:
                first_round = False
                ahead = min(range(count), key=lambda at: searches[at].best_lines) % len(firsts)
                if freeze_after_first and smaller:
                    untouched = _whole_orbits(pool, layout.generators, [s.wheel() for s in searches])
                    if 0 < len(untouched) < len(rounds.best):
                        frozen = untouched
                        # The first round has shown which lines stay.  The rest is
                        # searched from the symmetric wheel again: that gets further
                        # than carrying on from a wheel relaxed with nothing frozen.
                        say(f"Freezing the {len(frozen)} lines that no search has changed "
                            "and relaxing again")
                        restarts = RELAX_RESTARTS
                        for search in searches:
                            search.freeze(frozen)
                if len(options) > 1:
                    # All go on under the symmetry that did best.
                    searches = [search for at, search in enumerate(searches) if at % len(firsts) == ahead]
                    searches += [searches[0].twin() for _ in range(count - len(searches))]
                    firsts = [firsts[ahead]]
                    options = [options[ahead]]
        return tuple(options[0])

    generators = layout.generators
    first_stage = True
    while len(generators) > 1 and not cancel():
        if len(generators) > 2:
            options = [generators[:len(generators) // 2]]
        else:
            options = [generators[:1], generators[1:]]
        say(f"{len(rounds.best)} lines; relaxing the symmetry")
        try:
            generators = stage(options, first_stage)
        except EngineError:
            say("Too large to relax any further")
            break
        first_stage = False
    if cancel():
        return rounds.best
    try:
        return polish_wheel(
            parameters, rounds.best, seconds, cancel, found, say,
            seed=seed + rounds.turn, frozen=frozen,
        )
    except EngineError:
        # What relaxing found is kept.
        say("Too large to polish in complement pairs; the wheel stays as it is")
        return rounds.best


def symmetric_core(parameters: tuple[int, int, int, int], wheel: Sequence[Ticket]) -> list[Ticket]:
    """The lines of a wheel to freeze when it is polished: under the layout
    that gives the most of them, the lines that are in the wheel together
    with everything the layout's turns and shifts, and the complement, make
    of them.  Empty when no layout leaves anything out to work on, or none
    gives any."""
    pool = parameters[0]
    best: list[Ticket] = []
    for layout in layouts(pool):
        whole = _whole_orbits(pool, layout.generators, [wheel])
        if len(best) < len(whole) < len(wheel):
            best = whole
    return best


def polish_wheel(
    parameters: tuple[int, int, int, int],
    wheel: Sequence[Ticket],
    seconds: float = STAGE_SECONDS,
    cancel: CancelCheck = _never_cancel,
    found: Optional[Callable[[list[Ticket]], None]] = None,
    note: Optional[Callable[[str], None]] = None,
    workers: Optional[int] = None,
    seed: int = SEED,
    frozen: Sequence[Ticket] = (),
    chains: Optional[int] = None,
) -> list[Ticket]:
    """A complete wheel polished in complement pairs (see OrbitSearch.polish);
    range must be 2 x line length = 2 x picked.  Returns the smallest wheel
    found, which is the one given if nothing smaller was.

    How far one polishing search gets is largely luck - on 20/10/9/10, runs
    from the same wheel of 3276 lines ended anywhere from 3112 to 3146 after
    five minutes.  So it is done by several workers at once, at slightly
    different temperatures, in rounds of `seconds` (see _Rounds) - and that
    whole polish is done `chains` times over at once (POLISH_CHAINS if not
    given), each with its own workers and its own seed, seed + 0, 1, ..., and
    the smallest wheel of them all is returned (the first, if they are level).

    `frozen` is lines of the wheel to leave where they are (they must come
    in complement pairs): the workers then only rearrange the rest, which is
    about three times as fast when the frozen lines are ones that polishing
    would never move anyway.  When POLISH_FAILED_ROUNDS rounds in a row have
    found nothing the frozen lines are let go of, in case one of them was in
    the way, and it ends at the next round that finds nothing.  With nothing
    frozen it simply ends after POLISH_FAILED_ROUNDS rounds without a find.

    The same seed gives the same wheel.  A line whose complement is not in
    the wheel has it added first, so a wheel that was not built in
    complement pairs starts out larger.  found(wheel) is called with every
    smaller wheel and note(text) with what is being done.  Raises
    EngineError if the wheel is too large for this.
    """
    say = note or (lambda text: None)
    count = workers or polish_workers()
    several = chains or (POLISH_CHAINS if kernel.available else 1)
    first = OrbitSearch(parameters, (), True)
    first.ready_to_polish()
    first.start_from(wheel)
    if first.state[2]:
        raise EngineError("Only a complete wheel can be polished.")
    if first.lines_now > len(wheel):
        say(f"With the complement of every line added the wheel has {first.lines_now} lines")
    searches = [first] + [first.twin() for _ in range(count * several - 1)]
    for search in searches:
        search.freeze(frozen)
    # What has been passed on: the chains run at once, and only a wheel
    # smaller than any of them has shown yet is.
    lock = threading.Lock()
    sent: list[list[Ticket]] = [list(wheel)]

    def offer(smaller: list[Ticket]) -> None:
        with lock:
            if len(smaller) < len(sent[0]):
                sent[0] = smaller
                if found:
                    found(list(smaller))

    def chain(which: int) -> list[Ticket]:
        mine = searches[which * count:(which + 1) * count]
        rounds = _Rounds(wheel, seed + which, cancel, offer)
        name = f"search {which + 1} of {several}, " if several > 1 else ""
        failed = 0
        thawed = not len(frozen)

        def polish(at: int, search: OrbitSearch) -> None:
            low, high = POLISH_HEAT if thawed else FROZEN_POLISH_HEAT
            heat = low + (high - low) * (at + 0.5) / count
            search.polish(seconds, rounds.stopped, lambda: rounds.show(search), heat)
        while not cancel():
            smaller = rounds.round(mine, polish)
            failed = 0 if smaller else failed + 1
            say(f"Polishing in complement pairs, {name}round {rounds.turn} with "
                f"{_counted(count, 'one worker', 'workers')}: {len(rounds.best)} lines"
                + ("" if smaller else " (nothing smaller)"))
            if thawed and failed >= (POLISH_FAILED_ROUNDS if not len(frozen) else 1):
                break
            if not thawed and failed >= POLISH_FAILED_ROUNDS:
                thawed = True
                failed = 0
                say(f"Letting go of the frozen lines{', ' + name[:-2] if name else ''}")
                for search in mine:
                    search.freeze(())
        return rounds.best

    if several == 1:
        ends = [chain(0)]
    else:
        with ThreadPoolExecutor(several) as threads:
            jobs = [threads.submit(chain, which) for which in range(several)]
            while wait(jobs, timeout=0.5).not_done:
                pass                     # in short waits, so that Ctrl+C is noticed
            ends = [job.result() for job in jobs]
    best = min(ends, key=len)
    # The last wheel passed on is the one returned, whichever chain it is from.
    if found and len(best) < len(wheel) and best != sent[0]:
        found(list(best))
    return best
