"""Building a wheel that a symmetry of its numbers leaves unchanged.

Full search adds one line at a time and never finds the regular structure
the smallest known wheels have.  Here the numbers are laid out in a pattern
- rings, square grids, or blocks of four - and the wheel is required to stay
the same when a ring is turned, a grid is shifted along its rows or columns,
or the numbers of a block are swapped in pairs.  Lines then
come in whole *orbits* (a line together with everything the symmetry turns
it into), and so do the combinations to be covered, which makes the problem
hundreds of times smaller: 20/10/10/9 has 184756 combinations but, with its
numbers in two 3 x 3 grids, only 1354 orbits of them.

A problem that small is searched by annealing over whole orbits, with

    cost = lines + PENALTY * combinations left uncovered

so that taking an orbit of lines in or out is weighed against what it
covers.  The symmetry is then relaxed in stages - half of the turns and
shifts are given up each time - and the search carries on from the wheel it
has, which lets go of the lines the symmetry was forcing on it.

When range = 2 x line length = 2 x picked, swapping every line for the
numbers not on it is a symmetry too, and is always included.  For such a
wheel the staged relaxing is replaced by something that works better
there: every other symmetry is given up at once and the wheel is polished
in complement pairs - a pair is taken out and the rest rearranged, a
number at a time, until everything is covered again.

Several layouts are tried briefly and the best one is kept.  On
20/10/10/9 this gives about 3120 lines where full search and --optimise
reach about 4240; --optimise can then be used on the result as usual.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import comb
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from . import kernel
from .cover import Ticket
from .engine import CancelCheck, CoverageEngine, EngineError, lex_batches, rank_rows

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
SWEEPS_PER_STAGE = 5
# Polishing: the temperature, as a share of the largest orbit of
# combinations, and the least seconds between wheels passed on while it runs.
POLISH_HEAT = 0.27
POLISH_ATTEMPTS = 4
REPORT_SECONDS = 5.0
# Seconds of compiled changes between looks at the clock.
SLICE_SECONDS = 0.25
# Most lines or combinations a wheel may have for its orbits to be worked
# out, and most (orbit of lines, orbit of combinations it covers) pairs.
SUBSET_LIMIT = 3_000_000
RELATION_LIMIT = 60_000_000
# Default seconds per stage from the command line.
STAGE_SECONDS = 300.0

TOO_LARGE = "This wheel is too large to build with symmetry."

Permutation = tuple[int, ...]


def _never_cancel() -> bool:
    return False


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
    state, open_list, open_where, hot, cold, moves, penalty, best_taken, best,
):
    """Try `moves` changes while cooling from hot to cold.

    Four in ten move an orbit that is in to one that covers something the
    same; three in ten try an orbit that is in, to take it out; the rest
    try any orbit.  Whenever the wheel is complete with fewer lines than
    best[0], it is copied to best_taken.
    """
    orbits = taken.size
    ratio = (cold / hot) ** (1.0 / moves)
    temperature = hot
    for _ in range(moves):
        temperature *= ratio
        kind = np.random.random()
        if kind < 0.4 and state[0] > 0:
            orbit = chosen[np.random.randint(state[0])]
            draw = flat[np.random.randint(starts[orbit], starts[orbit + 1])]
            other = back_flat[np.random.randint(back_starts[draw], back_starts[draw + 1])]
            if taken[other]:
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
                orbit = np.random.randint(orbits)
            delta = _change(orbit, taken, covering, line_size, draw_size, starts, flat, penalty)
            if delta <= 0 or np.random.random() < np.exp(-delta / temperature):
                _flip(orbit, taken, covering, line_size, draw_size, starts, flat, chosen, where, state, open_list, open_where)
        if state[2] == 0 and state[1] < best[0]:
            best[0] = state[1]
            best_taken[:] = taken


@_compiled
def _polish_moves(
    taken, covering, line_size, draw_size, starts, flat, back_starts, back_flat, beside, chosen,
    where, state, open_list, open_where, temperature, moves,
):
    """Try `moves` exchanges of an orbit in the wheel for one beside it (a
    single number different) that is not in the wheel and has no more
    lines, until nothing is left uncovered.

    Half are aimed: an orbit that would cover something still uncovered
    comes in, in place of an orbit beside it, if the wheel has one.  The
    rest move a random orbit to one beside it.  An exchange that leaves more
    uncovered is accepted now and then, more rarely the more it leaves.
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
        if taken[new] or line_size[new] > line_size[old]:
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


class OrbitSearch:
    """Annealing over the orbits of lines under one symmetry."""

    def __init__(
        self,
        parameters: tuple[int, int, int, int],
        generators: Sequence[Permutation],
        complement: bool,
    ) -> None:
        pool, pick, _, hits = parameters
        self.lines = subset_orbits(pool, pick, generators, complement)
        self.draws = (
            self.lines if hits == pick else subset_orbits(pool, hits, generators, complement)
        )
        self.starts, self.flat = _relation(parameters, self.lines, self.draws)
        self.back_starts, self.back_flat = _reversed(self.starts, self.flat, self.draws.size.size)
        self.line_size = self.lines.size.astype(np.int64)
        self.draw_size = self.draws.size.astype(np.int64)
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
        self._rate = 0.0                    # changes tried per second
        self._pool = pool
        self._last_complete = NO_WHEEL
        self._beside: Optional[np.ndarray] = None    # worked out when polishing starts

    @property
    def lines_now(self) -> int:
        """Lines in the last complete wheel the search was on."""
        return int(self.state[1] if self.state[2] == 0 else self._last_complete)

    def back_to_best(self) -> None:
        """Go back to the smallest complete wheel found."""
        if self.best_lines < NO_WHEEL:
            self._become(self.best_taken)

    @property
    def best_lines(self) -> int:
        """Lines in the smallest complete wheel found (NO_WHEEL if none)."""
        return int(self.best[0])

    def _flip(self, orbit: int) -> None:
        _flip(
            orbit, self.taken, self.covering, self.line_size, self.draw_size, self.starts,
            self.flat, self.chosen, self.where, self.state, self.open_list, self.open_where,
        )

    def _try(self, hot: float, cold: float, moves: int) -> None:
        _moves(
            self.taken, self.covering, self.line_size, self.draw_size, self.starts, self.flat,
            self.back_starts, self.back_flat, self.chosen, self.where, self.state,
            self.open_list, self.open_where, hot, cold, moves, PENALTY, self.best_taken, self.best,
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
        """Anneal for about `seconds`, in sweeps that each cool from hot to
        cold.  Every second sweep starts again from the best wheel so far.
        improved() is called after a sweep that found a smaller wheel."""
        largest = float(self.line_size.max())
        hot, cold = heat[0] * largest, heat[1] * largest
        deadline = time.monotonic() + seconds
        slices = max(1, round(seconds / sweeps / SLICE_SECONDS))
        if not self._rate:
            started = time.monotonic()
            self._try(hot, hot, 2_000)
            self._rate = 2_000 / max(time.monotonic() - started, 1e-4)
        done = 0
        reported = self.best_lines
        while time.monotonic() < deadline and not cancel():
            for part in range(slices):
                moves = max(1, int(self._rate * SLICE_SECONDS))
                started = time.monotonic()
                self._try(
                    hot * (cold / hot) ** (part / slices),
                    hot * (cold / hot) ** ((part + 1) / slices),
                    moves,
                )
                self._rate = moves / max(time.monotonic() - started, 1e-4)
                if cancel():
                    break
            done += 1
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
    ) -> None:
        """Take orbits out of a complete wheel one at a time for about
        `seconds`, rearranging the rest each time until everything is
        covered again.  Carries on from the wheel the search is on.
        improved() is called now and then when a smaller wheel was found.
        Raises EngineError if the wheel is too large for this."""
        if self._beside is None:
            self._beside = _beside(self._pool, self.lines)
        temperature = POLISH_HEAT * float(self.draw_size.max())
        deadline = time.monotonic() + seconds
        rate = 20_000.0
        reported, last_report = self.best_lines, time.monotonic()
        while time.monotonic() < deadline and not cancel():
            if self.state[2] == 0:
                self._note_if_complete()
                if self.state[0] <= 1:
                    break
                self._flip(int(_least_needed(
                    self.taken, self.covering, self.line_size, self.draw_size, self.starts,
                    self.flat, self.chosen, self.state,
                )))
            moves = max(1, int(rate * SLICE_SECONDS))
            started = time.monotonic()
            _polish_moves(
                self.taken, self.covering, self.line_size, self.draw_size, self.starts, self.flat,
                self.back_starts, self.back_flat, self._beside, self.chosen, self.where,
                self.state, self.open_list, self.open_where, temperature, moves,
            )
            # A slice that ended early, with everything covered, says nothing about the rate.
            if self.state[2]:
                rate = moves / max(time.monotonic() - started, 1e-4)
            if improved and self.best_lines < reported and started - last_report >= REPORT_SECONDS:
                reported, last_report = self.best_lines, started
                improved()
        self._note_if_complete()

    def wheel(self) -> list[Ticket]:
        """The smallest complete wheel found, as lines in numerical order."""
        ranks = np.flatnonzero(self.best_taken[self.lines.index])
        return sorted(tuple(int(number) for number in row) for row in self.lines.rows[ranks])


def symmetric_build(
    parameters: tuple[int, int, int, int],
    seconds: float = STAGE_SECONDS,
    rng: Optional[np.random.Generator] = None,
    cancel: CancelCheck = _never_cancel,
    found: Optional[Callable[[list[Ticket]], None]] = None,
    note: Optional[Callable[[str], None]] = None,
) -> list[Ticket]:
    """Build a complete wheel by way of a symmetric one.

    Every layout is tried for a short while; the one that gives the
    smallest wheel gets `seconds` more, and then the symmetry is relaxed
    stage by stage, `seconds` each - or, where the complement is a symmetry,
    the wheel is polished in complement pairs (see _polished).  found(wheel) is called with every
    smaller complete wheel and note(text) with what is being done.  Raises
    EngineError if the wheel is too large for this.
    """
    pool, pick, _, hits = parameters
    complement = pool == 2 * pick == 2 * hits
    rng = rng or np.random.default_rng()
    _seed(int(rng.integers(2**31)))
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
    for layout in layouts(pool):
        if best is not None and cancel():
            break
        try:
            search = OrbitSearch(parameters, layout.generators, complement)
        except EngineError:
            continue
        search.run(trial, BUILD_HEAT, SWEEPS_PER_TRIAL, cancel)
        say(f"{layout.name}: {search.best_lines} lines")
        if best is None or search.best_lines < best[0].best_lines:
            best = (search, layout)
    if best is None:
        raise EngineError(TOO_LARGE)
    search, layout = best
    keep(search)
    say(f"Keeping {layout.name}")
    search.run(seconds, BUILD_HEAT, SWEEPS_PER_STAGE, cancel, lambda: keep(search))
    keep(search)

    if complement:
        return _polished(parameters, wheel, seconds, cancel, keep, say)

    generators = layout.generators
    while len(generators) > 1 and not cancel():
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


def _polished(
    parameters: tuple[int, int, int, int],
    symmetric: list[Ticket],
    seconds: float,
    cancel: CancelCheck,
    keep: Callable[[OrbitSearch], None],
    say: Callable[[str], None],
) -> list[Ticket]:
    """The symmetric wheel polished in complement pairs (see OrbitSearch.polish).

    How far polishing gets is largely luck - on 20/10/10/9, runs from the
    same wheel of 3276 lines ended anywhere from 3112 to 3146, nearly all
    of it in the first few minutes.  So it is tried POLISH_ATTEMPTS times
    from the symmetric wheel, `seconds` each, and the best of those is then
    polished for as long as a stage of `seconds` still finds something.
    """
    try:
        search = OrbitSearch(parameters, (), True)
        for attempt in range(1, POLISH_ATTEMPTS + 1):
            if cancel():
                break
            search.start_from(symmetric)
            before = search.best_lines
            search.polish(seconds, cancel, lambda: keep(search))
            keep(search)
            say(f"Polishing in complement pairs, attempt {attempt} of {POLISH_ATTEMPTS}: "
                f"{search.lines_now} lines" + ("" if search.best_lines < before else " (not the best)"))
        search.back_to_best()
        while not cancel():
            before = search.best_lines
            search.polish(seconds, cancel, lambda: keep(search))
            keep(search)
            if search.best_lines >= before:
                break
            say(f"{search.best_lines} lines; still polishing")
    except EngineError:
        pass                                 # too large to polish: the wheel stays as it is
    return keep(None)
