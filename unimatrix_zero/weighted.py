"""Making a finished wheel smaller with a search that weighs draws (needs numba).

The swap search (swap.py) looks at a few lines to find one that can be done
without, and works at a heat that has to suit the wheel.  This search knows,
for every line, exactly how much it is needed - the draws only that line
covers - and keeps that up to date as lines come and go, so the least needed
line is always the one to go.  In place of heat it has weights: a draw that
stays uncovered weighs more with every step, lines are judged by the weight
they cover, and the search is pushed towards whatever it keeps failing at.

A step takes the least needed line out and puts in the line that covers the
most weight among all the lines through one of the uncovered draws.  Two
searches differ in when the step is made:

* "weighted" always makes it.  Right for wheels where each line is needed for
  a good share of what it covers (20/10/8/11: 83 lines to 68 in a few hundred
  steps).  On a wheel with a great many lines the uncovered draws can pile up
  faster than they are covered; the search then goes back to its smallest
  complete wheel and starts the weights again.
* "plateau" makes it only when the line coming in covers at least the weight
  the line going out leaves uncovered.  Of the lines that cover as much it
  takes the one that covers most of what only one other line covers, which
  makes other lines less needed.  Right for large, loosely packed wheels.

Several searches run side by side, of both kinds and with different seeds,
and the smallest wheel any of them finds is kept.  Whenever everything is
covered the least needed line is taken out and the search goes on.  Every
random choice comes from the seed and the work is counted, not timed, so the
same call gives the same wheel on any machine.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from math import comb
from typing import Callable, Optional, Sequence

import numpy as np

from . import kernel
from .cover import Ticket
from .engine import EngineError, PHYSICAL_MEMORY, minimum_lines

# Numbers are kept as the bits of one word.
MAX_RANGE = 32
# A draw's word holds the number of lines covering it in 8 bits and, while
# exactly one line covers it, that line's place in 16.
MAX_LINES = 65_535
MAX_COVERS = 250
# The kinds of search run side by side, in this order, and how many.
KINDS = ("plateau", "weighted")
SEARCHES = 8
# Work each search does for an effort of 1: draws visited, lines looked at
# and candidate lines weighed, all counted alike.
EFFORT_WORK = 60_000_000_000
# Steps between looks at whether everything is covered.
CHUNK_STEPS = 500
# A search that has not found a smaller wheel in this many steps, and in
# this many times the steps it took to find its last one, stops early.
STALL_STEPS = 100_000
STALL_FACTOR = 4
# Uncovered draws listed at a time; candidate lines weighed in full only
# while lines times draws stays below this; lines compared by what else they
# cover (plateau).
OPEN_LIST_ROWS = 1_000_000
WEIGH_LIMIT = 8_000_000
SAMPLES = 32
# Weighted search: the uncovered draws whose weight goes up each step, the
# most a weight can be, and how far the uncovered may pile up (in draws only
# one line covers, per line) before the search goes back to its best wheel.
BUMPED = 1024
HEAVIEST = 60_000
RUNAWAY = 4.0
RUNAWAYS = 3
MEMORY_BYTES = max(6_000_000_000, PHYSICAL_MEMORY // 2)

_UNLISTED = 0x7FFFFF

available = kernel.available


def _rank_tables(pool: int, hits: int) -> tuple[int, np.ndarray, np.ndarray]:
    """A place for every draw, found from the two halves of its bits: the low
    half gives where its block starts, the high half its place in the block."""
    low_bits = pool // 2
    high_bits = pool - low_bits
    held = [bin(bits).count("1") for bits in range(1 << max(low_bits, high_bits))]
    within = np.zeros(1 << high_bits, dtype=np.int64)
    seen = [0] * (high_bits + 1)
    for bits in range(1 << high_bits):
        within[bits] = seen[held[bits]]
        seen[held[bits]] += 1
    start = np.zeros(1 << low_bits, dtype=np.int64)
    total = 0
    for bits in range(1 << low_bits):
        start[bits] = total
        rest = hits - held[bits]
        if 0 <= rest <= high_bits:
            total += comb(high_bits, rest)
    return low_bits, start, within


if available:
    from numba import njit

    @njit(cache=True, nogil=True)
    def _subsets(items, count, size, out, chosen, part):
        """Every choice of `size` of the first `count` items, as bits; returns how many."""
        if size == 0:
            out[0] = 0
            return 1
        if size > count:
            return 0
        for i in range(size):
            chosen[i] = i
        start = 0
        found = 0
        while True:
            for i in range(start, size):
                part[i] = items[chosen[i]] | (part[i - 1] if i else 0)
            out[found] = part[size - 1]
            found += 1
            i = size - 1
            while i >= 0 and chosen[i] == count - size + i:
                i -= 1
            if i < 0:
                return found
            chosen[i] += 1
            for j in range(i + 1, size):
                chosen[j] = chosen[j - 1] + 1
            start = i

    @njit(cache=True, nogil=True)
    def _near(bits, pool, size, match, out, work):
        """Every set of `size` numbers that shares at least `match` with the
        set `bits`, as bits: the draws a line covers, or the lines that cover
        a draw.  Returns how many."""
        on, off, firsts, seconds, chosen, part = work
        held = others = 0
        for number in range(pool):
            if (bits >> number) & 1:
                on[held] = 1 << number
                held += 1
            else:
                off[others] = 1 << number
                others += 1
        found = 0
        for shared in range(match, min(held, size) + 1):
            rest = size - shared
            if rest > others:
                continue
            count_first = _subsets(on, held, shared, firsts, chosen, part)
            count_second = _subsets(off, others, rest, seconds, chosen, part)
            for i in range(count_first):
                first = firsts[i]
                for j in range(count_second):
                    out[found] = first | seconds[j]
                    found += 1
        return found

    @njit(cache=True, nogil=True)
    def _places(sets, count, low_bits, start, within, out):
        """The place of each draw among all draws (see _rank_tables)."""
        low_mask = (1 << low_bits) - 1
        for i in range(count):
            bits = sets[i]
            out[i] = start[bits & low_mask] + within[bits >> low_bits]

    @njit(cache=True, nogil=True)
    def _held(bits, held16):
        return held16[bits & 0xFFFF] + held16[(bits >> 16) & 0xFFFF]

    # state: 0 uncovered draws, 1 listed of them, 2 steps so far, 3 the line
    # last put in, 4 steps not made, 5 draws covered once, 6 steps made,
    # 7 set when a draw is covered too often to count, 8 work done.

    @njit(cache=True, nogil=True)
    def _put_in(index, places, count, word, weight, need, open_bits, open_place, open_weight, state):
        """Add line `index` to the counts.  A draw's word is its count of
        lines (bits 16 to 23) and, when one line covers it, that line's index
        (the low bits hold all its lines' indices combined, so the last one
        left is read straight off); an uncovered draw's word holds its place
        in the list of uncovered draws instead."""
        for i in range(count):
            place = places[i]
            value = word[place]
            lines = (value >> 16) & 0xFF
            if lines == 0:
                at = (value & 0xFFFF) | (((value >> 24) & 0x7F) << 16)
                if at != _UNLISTED:
                    weight[place] = open_weight[at]
                    last = state[1] - 1
                    if at != last:
                        open_bits[at] = open_bits[last]
                        open_place[at] = open_place[last]
                        open_weight[at] = open_weight[last]
                        word[open_place[at]] = (at & 0xFFFF) | ((at >> 16) << 24)
                    state[1] = last
                state[0] -= 1
                state[5] += 1
                need[index] += weight[place]
                word[place] = 0x10000 | index
            else:
                if lines == 1:
                    state[5] -= 1
                    need[value & 0xFFFF] -= weight[place]
                elif lines >= MAX_COVERS:
                    state[7] = 1
                word[place] = (value + 0x10000) ^ index

    @njit(cache=True, nogil=True)
    def _take_out(index, places, sets, count, word, weight, need, open_bits, open_place, open_weight, state):
        """Take line `index` out of the counts; what it alone covered is listed as uncovered."""
        for i in range(count):
            place = places[i]
            value = (word[place] - 0x10000) ^ index
            lines = (value >> 16) & 0xFF
            if lines == 0:
                state[0] += 1
                state[5] -= 1
                at = state[1]
                if at < open_bits.size:
                    open_bits[at] = sets[i]
                    open_place[at] = place
                    open_weight[at] = weight[place]
                    state[1] = at + 1
                else:
                    at = _UNLISTED
                value = (at & 0xFFFF) | ((at >> 16) << 24)
            elif lines == 1:
                state[5] += 1
                need[value & 0xFFFF] += weight[place]
            word[place] = value
        need[index] = 0

    @njit(cache=True, nogil=True)
    def _renumber(old, new, places, count, word):
        """The line counted as `old` is counted as `new` from here on."""
        both = old ^ new
        for i in range(count):
            if (word[places[i]] >> 16) & 0xFF:
                word[places[i]] ^= both

    @njit(cache=True, nogil=True)
    def _covering_line(draw, pool, pick, match, shares, inside, outside):
        """A line drawn evenly from all the lines that cover the draw."""
        held = others = 0
        for number in range(pool):
            if (draw >> number) & 1:
                inside[held] = number
                held += 1
            else:
                outside[others] = number
                others += 1
        drawn = np.random.random()
        shared = match
        while shared - match < shares.size - 1 and drawn >= shares[shared - match]:
            shared += 1
        line = 0
        for i in range(shared):
            j = i + np.random.randint(held - i)
            inside[i], inside[j] = inside[j], inside[i]
            line |= 1 << inside[i]
        for i in range(pick - shared):
            j = i + np.random.randint(others - i)
            outside[i], outside[j] = outside[j], outside[i]
            line |= 1 << outside[i]
        return line

    @njit(cache=True, nogil=True)
    def _least_needed(need, stamp, lines, barred):
        """The line needed least, the longest in the wheel of equals; not `barred`."""
        low = old = 1 << 62
        found = -1
        for i in range(lines):
            if need[i] < low or (need[i] == low and stamp[i] < old):
                if i != barred:
                    low = need[i]
                    old = stamp[i]
                    found = i
        return found

    @njit(cache=True, nogil=True)
    def _open_near(draw, at, pick, match, held16, open_bits, open_weight, listed, near_bits, near_weight):
        """The other uncovered draws a line through `draw` could cover as
        well: those sharing enough numbers with it.  Returns how many."""
        shared_at_least = 2 * match - pick
        found = 0
        span = min(listed, near_bits.size)
        first = 0 if span == listed else np.random.randint(listed)
        for step in range(span):
            other = first + step
            if other >= listed:
                other -= listed
            if other != at and _held(open_bits[other] & draw, held16) >= shared_at_least:
                near_bits[found] = open_bits[other]
                near_weight[found] = open_weight[other]
                found += 1
        return found

    @njit(cache=True, nogil=True)
    def _weigh(line, near_bits, near_weight, near, match, held16):
        """The weight of the uncovered draws in the list that the line covers."""
        total = 0
        for i in range(near):
            if _held(line & near_bits[i], held16) >= match:
                total += near_weight[i]
        return total

    @njit(cache=True, nogil=True)
    def _heavier(open_weight, listed):
        """What is still uncovered weighs more."""
        if listed <= BUMPED:
            for i in range(listed):
                if open_weight[i] < HEAVIEST:
                    open_weight[i] += 1
        else:
            for _ in range(BUMPED):
                i = np.random.randint(listed)
                if open_weight[i] < HEAVIEST:
                    open_weight[i] += 1

    @njit(cache=True, nogil=True)
    def _weighted_steps(lines_bits, lines, numbers, low_bits, start, within, held16, word, weight, need, stamp,
                        open_bits, open_place, open_weight, state, steps, seed, work, sets, places, candidates,
                        shares, near_bits, near_weight, inside, outside):
        """Steps of the weighted search: the least needed line goes, and the
        line covering the most weight through one uncovered draw comes in."""
        pool, pick, match, hits = numbers[0], numbers[1], numbers[2], numbers[3]
        np.random.seed(seed)
        for _ in range(steps):
            if state[0] == 0 or state[1] == 0 or state[7]:
                break
            state[2] += 1
            leaving = _least_needed(need, stamp, lines, state[3])
            gone = lines_bits[leaving]
            count = _near(gone, pool, hits, match, sets, work)
            _places(sets, count, low_bits, start, within, places)
            _take_out(leaving, places, sets, count, word, weight, need, open_bits, open_place, open_weight, state)
            listed = state[1]
            at = np.random.randint(listed)
            draw = open_bits[at]
            near = _open_near(draw, at, pick, match, held16, open_bits, open_weight, listed, near_bits, near_weight)
            best = -1
            chosen = 0
            ties = 0
            if near * candidates.size <= WEIGH_LIMIT:
                found = _near(draw, pool, pick, match, candidates, work)
                for c in range(found):
                    line = candidates[c]
                    if line == gone:
                        continue
                    covered = _weigh(line, near_bits, near_weight, near, match, held16)
                    if covered > best:
                        best = covered
                        chosen = line
                        ties = 1
                    elif covered == best:
                        ties += 1
                        if np.random.randint(ties) == 0:
                            chosen = line
                state[8] += found * (near + 1)
            else:
                tries = max(8, WEIGH_LIMIT // near)
                for c in range(tries):
                    line = _covering_line(draw, pool, pick, match, shares, inside, outside)
                    if line == gone:
                        continue
                    covered = _weigh(line, near_bits, near_weight, near, match, held16)
                    if covered > best:
                        best = covered
                        chosen = line
                state[8] += tries * (near + 1)
            count = _near(chosen, pool, hits, match, sets, work)
            _places(sets, count, low_bits, start, within, places)
            _put_in(leaving, places, count, word, weight, need, open_bits, open_place, open_weight, state)
            lines_bits[leaving] = chosen
            stamp[leaving] = state[2]
            state[3] = leaving
            state[6] += 1
            state[8] += 2 * count + lines
            _heavier(open_weight, state[1])

    @njit(cache=True, nogil=True)
    def _plateau_steps(lines_bits, lines, numbers, low_bits, start, within, held16, word, weight, need, stamp,
                       open_bits, open_place, open_weight, state, steps, seed, work, sets, places, candidates,
                       shares, near_bits, near_weight, inside, outside, tied):
        """Steps of the plateau search: a line through an uncovered draw
        comes in and the least needed line goes, if what comes in outweighs
        what goes; if not, what is uncovered weighs more."""
        pool, pick, match, hits = numbers[0], numbers[1], numbers[2], numbers[3]
        np.random.seed(seed)
        leaving = -1
        for _ in range(steps):
            if state[0] == 0 or state[1] == 0 or state[7]:
                break
            state[2] += 1
            listed = state[1]
            at = np.random.randint(listed)
            draw = open_bits[at]
            near = _open_near(draw, at, pick, match, held16, open_bits, open_weight, listed, near_bits, near_weight)
            # The lines through the draw that cover the most weight: a few of them, picked evenly.
            best = -1
            ties = kept = 0
            if near * candidates.size <= WEIGH_LIMIT:
                found = _near(draw, pool, pick, match, candidates, work)
                for c in range(found):
                    line = candidates[c]
                    covered = _weigh(line, near_bits, near_weight, near, match, held16) if near else 0
                    if covered > best:
                        best = covered
                        ties = kept = 1
                        tied[0] = line
                    elif covered == best:
                        ties += 1
                        if kept < tied.size:
                            tied[kept] = line
                            kept += 1
                        else:
                            j = np.random.randint(ties)
                            if j < tied.size:
                                tied[j] = line
                state[8] += found * (near + 1)
            else:
                tries = max(8, WEIGH_LIMIT // near)
                for c in range(tries):
                    line = _covering_line(draw, pool, pick, match, shares, inside, outside)
                    covered = _weigh(line, near_bits, near_weight, near, match, held16)
                    if covered > best:
                        best = covered
                        kept = 1
                        tied[0] = line
                state[8] += tries * (near + 1)
            best += open_weight[at]
            if leaving < 0:
                leaving = _least_needed(need, stamp, lines, state[3])
                state[8] += lines
            if best < need[leaving]:
                _heavier(open_weight, listed)
                state[4] += 1
                continue
            # Of those lines: the one covering most of what only one line covers now.
            chosen = tied[0]
            if kept > 1:
                top = -1
                for c in range(kept):
                    count = _near(tied[c], pool, hits, match, sets, work)
                    _places(sets, count, low_bits, start, within, places)
                    once = 0
                    for i in range(count):
                        if ((word[places[i]] >> 16) & 0xFF) == 1:
                            once += weight[places[i]]
                    if once > top:
                        top = once
                        chosen = tied[c]
                    state[8] += count
            count = _near(lines_bits[leaving], pool, hits, match, sets, work)
            _places(sets, count, low_bits, start, within, places)
            _take_out(leaving, places, sets, count, word, weight, need, open_bits, open_place, open_weight, state)
            count = _near(chosen, pool, hits, match, sets, work)
            _places(sets, count, low_bits, start, within, places)
            _put_in(leaving, places, count, word, weight, need, open_bits, open_place, open_weight, state)
            lines_bits[leaving] = chosen
            stamp[leaving] = state[2]
            state[3] = leaving
            state[6] += 1
            state[8] += 2 * count
            leaving = -1


class _Search:
    """One search: the lines it holds, and the counts that go with them."""

    def __init__(self, parameters: tuple[int, int, int, int], tickets: Sequence[Ticket], kind: str, seed: int):
        pool, pick, match, hits = parameters
        self.parameters = parameters
        self.kind, self.seed = kind, seed
        self.numbers = np.array(parameters, dtype=np.int64)
        self.low_bits, self.start, self.within = _rank_tables(pool, hits)
        self.total = comb(pool, hits)
        self.held16 = np.array([bin(bits).count("1") for bits in range(1 << 16)], dtype=np.int64)
        top = min(pick, hits)
        self.reach = sum(comb(pick, s) * comb(pool - pick, hits - s) for s in range(match, top + 1))
        through = sum(comb(hits, s) * comb(pool - hits, pick - s) for s in range(match, top + 1))
        longest = max(pick, hits)
        widest = max(
            [comb(longest, size) for size in range(longest + 1)]
            + [comb(pool - min(pick, hits), size) for size in range(longest - match + 1)]
        )

        def words(size: int) -> np.ndarray:
            return np.zeros(max(1, size), dtype=np.int64)

        self.work = (words(pool), words(pool), words(widest), words(widest), words(pool + 1), words(pool + 1))
        self.sets, self.places, self.candidates = words(self.reach), words(self.reach), words(through)
        ways = np.array([comb(hits, s) * comb(pool - hits, pick - s) for s in range(match, top + 1)], dtype=np.float64)
        self.shares = np.cumsum(ways) / ways.sum()
        listed = min(self.total, OPEN_LIST_ROWS)
        self.open_bits, self.open_place, self.open_weight = words(listed), words(listed), words(listed)
        near = min(listed, 65_536)
        self.near_bits, self.near_weight = words(near), words(near)
        self.inside, self.outside, self.tied = words(pool), words(pool), words(SAMPLES)
        self.word = np.zeros(self.total, dtype=np.int32)
        self.weight = np.ones(self.total, dtype=np.uint16)
        size = len(tickets) + 1
        self.bits, self.need, self.stamp = words(size), words(size), words(size)
        self.state = np.zeros(9, dtype=np.int64)
        self.floor = minimum_lines(*parameters)
        self.turn = 0
        self.runaways = 0
        self.best: Optional[list[Ticket]] = None
        self.best_at = 0
        self.load(tickets)

    @property
    def bytes(self) -> int:
        return (self.word.nbytes + self.weight.nbytes + self.open_bits.nbytes * 3
                + self.near_bits.nbytes * 2)

    def load(self, tickets: Sequence[Ticket]) -> None:
        """Start from these lines, with every weight 1."""
        self.word[:] = (_UNLISTED & 0xFFFF) | ((_UNLISTED >> 16) << 24)
        self.weight[:] = 1
        self.need[:] = 0
        self.stamp[:] = 0
        steps, not_made, made, work = (int(self.state[i]) for i in (2, 4, 6, 8))
        self.state[:] = (self.total, 0, steps, -1, not_made, 0, made, 0, work)
        self.lines = len(tickets)
        self.bits[:self.lines] = [sum(1 << number for number in ticket) for ticket in tickets]
        for index in range(self.lines):
            _put_in(index, self.places, self._covered(index), self.word, self.weight, self.need,
                    self.open_bits, self.open_place, self.open_weight, self.state)

    def _covered(self, index: int) -> int:
        """Fill sets and places with the draws line `index` covers; returns how many."""
        pool, _, match, hits = self.parameters
        count = _near(self.bits[index], pool, hits, match, self.sets, self.work)
        _places(self.sets, count, self.low_bits, self.start, self.within, self.places)
        return count

    @property
    def uncovered(self) -> int:
        return int(self.state[0])

    @property
    def steps(self) -> int:
        return int(self.state[2])

    def wheel(self) -> list[Ticket]:
        pool = self.parameters[0]
        return sorted(
            tuple(number for number in range(pool) if bits >> number & 1)
            for bits in self.bits[:self.lines].tolist()
        )

    def take_out(self) -> None:
        """Take the least needed line out; the last line takes its place in the arrays."""
        index = int(np.argmin(self.need[:self.lines]))
        _take_out(index, self.places, self.sets, self._covered(index), self.word, self.weight, self.need,
                  self.open_bits, self.open_place, self.open_weight, self.state)
        last = self.lines - 1
        if index != last:
            _renumber(last, index, self.places, self._covered(last), self.word)
            for values in (self.bits, self.need, self.stamp):
                values[index] = values[last]
            if self.state[3] == last:
                self.state[3] = index
        self.need[last] = 0
        self.lines = last

    def settle(self) -> bool:
        """With everything covered: remember the wheel and take the least
        needed line out, and again while everything is still covered.  False
        when the wheel cannot get smaller."""
        while self.state[0] == 0:
            if self.best is None or self.lines < len(self.best):
                self.best = self.wheel()
                self.best_at = self.steps
                self.runaways = 0
            if self.lines <= max(1, self.floor):
                return False
            self.take_out()
        return True

    def step(self, steps: int) -> bool:
        """Up to `steps` steps; False when this search has nothing more to give."""
        self.turn += 1
        seed = (self.seed * 1_000_003 + 7_919 * self.turn) % 2**31
        shared = (self.bits, self.lines, self.numbers, self.low_bits, self.start, self.within, self.held16,
                  self.word, self.weight, self.need, self.stamp, self.open_bits, self.open_place,
                  self.open_weight, self.state, steps, seed, self.work, self.sets, self.places,
                  self.candidates, self.shares, self.near_bits, self.near_weight, self.inside, self.outside)
        if self.kind == "plateau":
            _plateau_steps(*shared, self.tied)
        else:
            _weighted_steps(*shared)
        if self.state[7]:
            return False
        lost = self.state[0] > 0 and self.state[1] == 0          # more uncovered than the list holds
        if self.kind == "weighted" and (lost or self.state[0] > RUNAWAY * self.state[5] / self.lines + 50):
            # Run away: back to the smallest complete wheel, less a line, with fresh weights.
            self.runaways += 1
            if self.best is None or self.runaways >= RUNAWAYS:
                return False
            self.load(self.best)
        elif lost:
            return False
        return True


def weighted_search(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    effort: float = 1.0,
    seed: int = 0,
    cancel: Callable[[], bool] = lambda: False,
    reduced: Optional[Callable[[list[Ticket]], None]] = None,
    note: Optional[Callable[[str], None]] = None,
    kinds: Sequence[str] = KINDS,
    searches: int = SEARCHES,
) -> list[Ticket]:
    """Take lines out of a complete wheel with the weighted searches (see the
    top of this file).  Returns the smallest complete wheel found, which is
    the wheel given if nothing smaller was.

    `searches` searches run side by side, of the kinds given in turn, each
    with its own seed and each doing the same counted work, `effort` times
    EFFORT_WORK; one that stops finding anything stops early.  reduced(wheel)
    is called with every wheel smaller than any before it, and note(text)
    with what is going on.
    """
    if not available:
        raise EngineError("The weighted search needs numba, which is not installed.")
    pool, pick, match, hits = parameters
    if pool > MAX_RANGE:
        raise EngineError(f"The weighted search takes ranges up to {MAX_RANGE}.")
    wheel = sorted({tuple(sorted(ticket)) for ticket in tickets})
    if len(wheel) > MAX_LINES:
        raise EngineError(f"The weighted search takes wheels of up to {MAX_LINES} lines.")
    if comb(pool, hits) * 6 > MEMORY_BYTES:
        raise EngineError("This wheel has too many draws for the weighted search to keep count of.")
    if len(wheel) <= max(1, minimum_lines(*parameters)):
        return wheel
    first = _Search(parameters, wheel, kinds[0], 0)
    if first.uncovered:
        raise EngineError("The weighted search starts from a complete wheel.")
    if first.state[7]:
        raise EngineError("The weighted search cannot count this wheel: too many of its lines cover the same draw.")
    work = int(effort * EFFORT_WORK)
    together = max(1, min(searches, os.cpu_count() or 1, MEMORY_BYTES // max(1, first.bytes)))
    del first
    if note:
        note(f"{searches} weighted searches, {together} at a time")
    lock = threading.Lock()
    smallest = [len(wheel)]

    def search(place: int) -> tuple[Optional[list[Ticket]], int, str]:
        kind = kinds[place % len(kinds)]
        one = _Search(parameters, wheel, kind, seed * 101 + place)
        while not cancel():
            more = one.settle()
            with lock:
                if one.best is not None and len(one.best) < smallest[0]:
                    smallest[0] = len(one.best)
                    if reduced:
                        reduced(list(one.best))
            since = one.steps - one.best_at
            if (not more or one.state[8] >= work
                    or since > max(STALL_STEPS, STALL_FACTOR * one.best_at)):
                break
            if not one.step(CHUNK_STEPS):
                break
        if one.uncovered == 0:
            one.settle()
        return one.best, int(one.state[6]), kind

    with ThreadPoolExecutor(max_workers=together) as pool_of_threads:
        found = list(pool_of_threads.map(search, range(searches)))
    best = wheel
    for place, (result, made, kind) in enumerate(found):     # the first of the smallest, whatever finished first
        if note:
            note(f"Search {place + 1} ({kind}): {len(result) if result else len(wheel)} lines ({made} steps made)")
        if result is not None and len(result) < len(best):
            best = result
    return best
