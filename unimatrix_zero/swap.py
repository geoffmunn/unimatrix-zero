"""Making a finished wheel smaller by swapping whole lines (needs numba).

shrink() in anneal.py changes one number of a line at a time and cools as it
goes.  The search here differs in three ways, and reaches wheels that one
does not (20/10/8/11: 83 lines to 68):

* A change swaps a whole line.  A combination that is still uncovered is
  picked, and a new line is drawn from all the lines that would cover it;
  the line it replaces is the least needed of a few lines picked at random.
* The heat stays the same throughout.  At the right heat a wheel wanders
  for a long while and then falls into a regular arrangement that many
  lines can be taken out of at once; a search that cools has usually set
  before that happens.
* The right heat depends on the wheel, so several searches run side by
  side, each at its own heat (see HEAT_LADDER), and the smallest wheel
  any of them finds is kept.

Whenever everything is covered the least needed line is taken out, and the
search goes on from where it is.  Every random choice comes from the seed
and the work is counted, not timed, so the same call gives the same wheel
on any machine.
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
from .engine import CoverageEngine, EngineError, MAX_HITS, MAX_POOL, PHYSICAL_MEMORY, minimum_lines

# Each search works at the base heat times one of these.  The base heat is
# the mean, over the lines of the wheel it starts from, of the combinations
# only that line covers, divided by HEAT_DIVISOR: 20/10/8/11 from 83 lines
# (mean 192) falls to 68 at heats 3.5 to 5 and nowhere else, and 21/10/9/10
# from 6709 lines (mean 18.5) wants 0.3.
HEAT_LADDER = (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0)
HEAT_DIVISOR = 50.0
LOWEST_HEAT = 0.02
# Lines looked at to find one that can best be done without.
TRIES = 3
# Combinations visited by each search for an effort of 1, and the changes
# tried between looks at whether everything is covered.  A change visits
# the combinations of TRIES + 2 lines.
EFFORT_VISITS = 100_000_000_000
CHUNK_MOVES = 500
# Most uncovered combinations listed at a time, and the memory all the
# searches running at once may take for their counts.
OPEN_LIST_ROWS = 4_000_000
MEMORY_BYTES = max(6_000_000_000, PHYSICAL_MEMORY // 2)

# Numbers are kept as bits of two words (the first LOW_NUMBERS of them in
# the first), and a combination's rank is summed from a table for each
# CHUNK_BITS numbers: T[chunk, bits, numbers below] (see _rank).
CHUNK_BITS = 11
LOW_CHUNKS = 5
LOW_NUMBERS = CHUNK_BITS * LOW_CHUNKS
_BIG = int(np.iinfo(np.int64).max)

available = kernel.available


def _rank_tables(pool: int, hits: int) -> tuple[np.ndarray, np.ndarray]:
    """T[chunk, bits, below]: what the numbers of one chunk add to the colex
    rank of a combination that has `below` smaller numbers; and how many
    numbers each pattern of bits holds."""
    chunks = -(-pool // CHUNK_BITS)
    table = np.zeros((chunks, 1 << CHUNK_BITS, hits + 1), dtype=np.int64)
    held = np.array([bin(bits).count("1") for bits in range(1 << CHUNK_BITS)], dtype=np.int64)
    counts = [[min(comb(number, size), _BIG) for size in range(hits + 2)] for number in range(pool + CHUNK_BITS)]
    for chunk in range(chunks):
        numbers = [chunk * CHUNK_BITS + bit for bit in range(CHUNK_BITS)]
        for bits in range(1 << CHUNK_BITS):
            mine = [number for bit, number in enumerate(numbers) if bits >> bit & 1]
            for below in range(hits + 1):
                if below + len(mine) > hits:
                    break
                total = sum(counts[number][below + place + 1] for place, number in enumerate(mine))
                table[chunk, bits, below] = min(total, _BIG)
    return table, held


if available:
    from numba import njit

    @njit(cache=True, nogil=True)
    def _rank(low, high, chunks, table, held):
        """Colex rank of the combination whose numbers are the bits set."""
        rank = 0
        below = 0
        for chunk in range(chunks):
            if chunk < LOW_CHUNKS:
                bits = (low >> (CHUNK_BITS * chunk)) & 2047
            else:
                bits = (high >> (CHUNK_BITS * (chunk - LOW_CHUNKS))) & 2047
            if bits:
                rank += table[chunk, bits, below]
                below += held[bits]
        return rank

    @njit(cache=True, nogil=True)
    def _subsets(items_low, items_high, count, size, out_low, out_high, chosen, part_low, part_high):
        """Every choice of `size` of the first `count` items, as bits; returns how many."""
        if size == 0:
            out_low[0] = 0
            out_high[0] = 0
            return 1
        for i in range(size):
            chosen[i] = i
        start = 0
        found = 0
        while True:
            for i in range(start, size):
                part_low[i] = items_low[chosen[i]] | (part_low[i - 1] if i else 0)
                part_high[i] = items_high[chosen[i]] | (part_high[i - 1] if i else 0)
            out_low[found] = part_low[size - 1]
            out_high[found] = part_high[size - 1]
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
    def _covered(low, high, pool, pick, match, hits, chunks, table, held, bit_low, bit_high, out, work):
        """Ranks of the combinations the line covers, into `out`; returns how many."""
        on_low, on_high, off_low, off_high, a_low, a_high, b_low, b_high, chosen, part_low, part_high = work
        on = off = 0
        for number in range(pool):
            if (low & bit_low[number]) or (high & bit_high[number]):
                on_low[on] = bit_low[number]
                on_high[on] = bit_high[number]
                on += 1
            else:
                off_low[off] = bit_low[number]
                off_high[off] = bit_high[number]
                off += 1
        found = 0
        for shared in range(match, min(pick, hits) + 1):
            others = hits - shared
            if others > off:
                continue
            firsts = _subsets(on_low, on_high, on, shared, a_low, a_high, chosen, part_low, part_high)
            seconds = _subsets(off_low, off_high, off, others, b_low, b_high, chosen, part_low, part_high)
            for i in range(firsts):
                for j in range(seconds):
                    out[found] = _rank(a_low[i] | b_low[j], a_high[i] | b_high[j], chunks, table, held)
                    found += 1
        return found

    @njit(cache=True, nogil=True)
    def _covering_line(rank, pool, pick, hits, binom, shares, first_share, bit_low, bit_high, inside, outside):
        """A line drawn evenly from all the lines that cover the combination of this rank."""
        number = pool
        for size in range(hits, 0, -1):
            number -= 1
            while binom[number, size] > rank:
                number -= 1
            rank -= binom[number, size]
            inside[size - 1] = number
        at = 0
        place = hits - 1
        for number in range(pool - 1, -1, -1):
            if place >= 0 and inside[place] == number:
                place -= 1
            else:
                outside[at] = number
                at += 1
        # How many numbers the line shares with the combination.
        drawn = np.random.random()
        shared = first_share
        while shared - first_share < shares.size - 1 and drawn >= shares[shared - first_share]:
            shared += 1
        low = high = 0
        for i in range(shared):
            j = i + np.random.randint(hits - i)
            inside[i], inside[j] = inside[j], inside[i]
            low |= bit_low[inside[i]]
            high |= bit_high[inside[i]]
        for i in range(pick - shared):
            j = i + np.random.randint(pool - hits - i)
            outside[i], outside[j] = outside[j], outside[i]
            low |= bit_low[outside[i]]
            high |= bit_high[outside[i]]
        return low, high

    @njit(cache=True, nogil=True)
    def _list_open(count, open_ranks):
        """List the uncovered combinations afresh; returns how many are listed."""
        size = 0
        for rank in range(count.size):
            if count[rank] == 0:
                if size == open_ranks.size:
                    break
                open_ranks[size] = rank
                size += 1
        return size

    @njit(cache=True, nogil=True)
    def _change(low, high, by, pool, pick, match, hits, chunks, table, held, bit_low, bit_high,
                count, open_ranks, state, out, work):
        """Add the line to the counts (by = 1) or take it out (by = -1),
        keeping the number uncovered (state[0]) and the list of them
        (its length is state[1]) in step."""
        found = _covered(low, high, pool, pick, match, hits, chunks, table, held, bit_low, bit_high, out, work)
        for i in range(found):
            rank = out[i]
            if by > 0:
                if count[rank] == 0:
                    state[0] -= 1
                count[rank] += 1
            else:
                count[rank] -= 1
                if count[rank] == 0:
                    state[0] += 1
                    if state[1] == open_ranks.size:
                        state[1] = _list_open(count, open_ranks)
                    else:
                        open_ranks[state[1]] = rank
                        state[1] += 1

    @njit(cache=True, nogil=True)
    def _needs(lines_low, lines_high, lines, pool, pick, match, hits, chunks, table, held, bit_low, bit_high,
               count, out, work, needs):
        """For each line, how many combinations only it covers."""
        for index in range(lines):
            found = _covered(lines_low[index], lines_high[index], pool, pick, match, hits, chunks, table,
                             held, bit_low, bit_high, out, work)
            only = 0
            for i in range(found):
                if count[out[i]] == 1:
                    only += 1
            needs[index] = only

    @njit(cache=True, nogil=True)
    def _swaps(lines_low, lines_high, lines, pool, pick, match, hits, chunks, table, held, bit_low, bit_high,
               binom, shares, first_share, count, open_ranks, state, heat, moves, seed, tries,
               new_ranks, old_ranks, work, inside, outside):
        """Try `moves` swaps of a line for one that covers something still
        uncovered; stops as soon as nothing is uncovered.  state is
        (uncovered, length of the list of them, swaps made)."""
        np.random.seed(seed)
        for _ in range(moves):
            if state[0] == 0:
                break
            # A combination that is still uncovered: the list can hold some covered since.
            rank = -1
            while rank < 0:
                if state[1] == 0:
                    state[1] = _list_open(count, open_ranks)
                place = np.random.randint(state[1])
                if count[open_ranks[place]] == 0:
                    rank = open_ranks[place]
                else:
                    state[1] -= 1
                    open_ranks[place] = open_ranks[state[1]]
            low, high = _covering_line(rank, pool, pick, hits, binom, shares, first_share, bit_low, bit_high,
                                       inside, outside)
            found = _covered(low, high, pool, pick, match, hits, chunks, table, held, bit_low, bit_high,
                             new_ranks, work)
            gain = 0
            for i in range(found):
                if count[new_ranks[i]] == 0:
                    gain += 1
                count[new_ranks[i]] += 1
            # The line of a few that is needed least, now that the new one is there.
            loss = -1
            leaving = 0
            for _ in range(tries):
                index = np.random.randint(lines)
                found = _covered(lines_low[index], lines_high[index], pool, pick, match, hits, chunks, table,
                                 held, bit_low, bit_high, old_ranks, work)
                only = 0
                for i in range(found):
                    if count[old_ranks[i]] == 1:
                        only += 1
                        if loss >= 0 and only >= loss:
                            break
                if loss < 0 or only < loss:
                    loss = only
                    leaving = index
            change = loss - gain
            if change > 0 and np.random.random() >= np.exp(-change / heat):
                for i in range(new_ranks.size):
                    count[new_ranks[i]] -= 1
                continue
            state[0] -= gain
            _change(lines_low[leaving], lines_high[leaving], -1, pool, pick, match, hits, chunks, table, held,
                    bit_low, bit_high, count, open_ranks, state, old_ranks, work)
            lines_low[leaving] = low
            lines_high[leaving] = high
            state[2] += 1


class _Search:
    """One search at one heat: the lines it holds, and the counts that go with them."""

    def __init__(self, parameters: tuple[int, int, int, int], tickets: Sequence[Ticket], heat: float, seed: int):
        pool, pick, match, hits = parameters
        self.parameters = parameters
        self.heat, self.seed = heat, seed
        engine = CoverageEngine(*parameters, track_tables=False)
        self.reach = engine.max_gain
        self.floor = minimum_lines(*parameters)
        self.chunks = -(-pool // CHUNK_BITS)
        self.table, self.held = _rank_tables(pool, hits)
        self.bit_low = np.array([1 << n if n < LOW_NUMBERS else 0 for n in range(pool)], dtype=np.int64)
        self.bit_high = np.array([0 if n < LOW_NUMBERS else 1 << (n - LOW_NUMBERS) for n in range(pool)], dtype=np.int64)
        self.binom = np.array(
            [[min(comb(n, r), _BIG) for r in range(hits + 1)] for n in range(pool + 1)], dtype=np.int64
        )
        # How many of its numbers a covering line shares with a combination: the chances, summed.
        self.first_share = match
        ways = np.array(
            [comb(hits, shared) * comb(pool - hits, pick - shared) for shared in range(match, min(pick, hits) + 1)],
            dtype=np.float64,
        )
        self.shares = np.cumsum(ways) / ways.sum()
        firsts = max(comb(pick, shared) for shared in range(match, min(pick, hits) + 1))
        seconds = max(
            (comb(pool - pick, hits - shared) for shared in range(match, min(pick, hits) + 1)
             if hits - shared <= pool - pick), default=1,
        )
        def words(size: int) -> np.ndarray:
            return np.zeros(max(1, size), dtype=np.int64)

        self.work = (
            words(pick), words(pick), words(pool), words(pool), words(firsts), words(firsts),
            words(seconds), words(seconds), words(MAX_HITS + 1), words(MAX_HITS + 1), words(MAX_HITS + 1),
        )
        self.new_ranks, self.old_ranks = words(self.reach), words(self.reach)
        self.inside, self.outside = words(hits), words(pool)
        self.count = np.zeros(engine.total, dtype=np.int32)
        self.open_ranks = words(min(engine.total, OPEN_LIST_ROWS))
        self.state = np.array([engine.total, 0, 0], dtype=np.int64)
        self.lines = len(tickets)
        self.low = np.array([sum(int(self.bit_low[n]) for n in line) for line in tickets] + [0], dtype=np.int64)
        self.high = np.array([sum(int(self.bit_high[n]) for n in line) for line in tickets] + [0], dtype=np.int64)
        for index in range(self.lines):
            self._change(index, 1)
        self.state[1] = _list_open(self.count, self.open_ranks)
        self.best: Optional[list[Ticket]] = None
        self.turn = 0

    def _constants(self) -> tuple:
        pool, pick, match, hits = self.parameters
        return pool, pick, match, hits, self.chunks, self.table, self.held, self.bit_low, self.bit_high

    def _change(self, index: int, by: int) -> None:
        _change(self.low[index], self.high[index], by, *self._constants(), self.count, self.open_ranks,
                self.state, self.old_ranks, self.work)

    def needs(self) -> np.ndarray:
        """For each line, how many combinations only it covers."""
        needs = np.zeros(self.lines, dtype=np.int64)
        _needs(self.low, self.high, self.lines, *self._constants(), self.count, self.old_ranks, self.work, needs)
        return needs

    def wheel(self, lines: int) -> list[Ticket]:
        pool = self.parameters[0]
        return sorted(
            tuple(n for n in range(pool) if (low & int(self.bit_low[n])) or (high & int(self.bit_high[n])))
            for low, high in zip(self.low[:lines].tolist(), self.high[:lines].tolist())
        )

    def take_out(self) -> bool:
        """With everything covered: take out the least needed line, and again
        while everything is still covered.  The last complete wheel becomes
        the best.  False when the wheel cannot get smaller."""
        while self.state[0] == 0:
            if self.lines <= max(1, self.floor):
                self.best = self.wheel(self.lines)
                return False
            index = int(self.needs().argmin())
            self._change(index, -1)
            last = self.lines - 1
            for words in (self.low, self.high):
                words[index], words[last] = words[last], words[index]
            self.lines = last
        self.best = self.wheel(self.lines + 1)
        return True

    def swaps(self, moves: int) -> None:
        self.turn += 1
        pool, pick, match, hits = self.parameters
        _swaps(
            self.low, self.high, self.lines, *self._constants(), self.binom, self.shares, self.first_share,
            self.count, self.open_ranks, self.state, self.heat, moves,
            (self.seed * 1_000_003 + 7_919 * self.turn) % 2**31, TRIES,
            self.new_ranks, self.old_ranks, self.work, self.inside, self.outside,
        )


def swap_search(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    effort: float = 1.0,
    seed: int = 0,
    heat: Optional[float] = None,
    cancel: Callable[[], bool] = lambda: False,
    reduced: Optional[Callable[[list[Ticket]], None]] = None,
    note: Optional[Callable[[str], None]] = None,
) -> list[Ticket]:
    """Take lines out of a complete wheel by swapping whole lines (see the
    top of this file).  Returns the smallest complete wheel found, which is
    the wheel given if nothing smaller was.

    One search runs for each entry of HEAT_LADDER, at that many times the
    base heat - or, when `heat` is given, all at that heat with different
    seeds.  Each tries the same counted number of swaps, `effort` times
    EFFORT_VISITS combinations' worth.  reduced(wheel) is called with every
    wheel smaller than any before it, and note(text) with what is going on.
    """
    if not available:
        raise EngineError("The swap search needs numba, which is not installed.")
    pool = parameters[0]
    if pool > MAX_POOL:
        raise EngineError(f"The swap search takes ranges up to {MAX_POOL}.")
    wheel = sorted({tuple(sorted(ticket)) for ticket in tickets})
    first = _Search(parameters, wheel, 1.0, 0)
    if first.state[0]:
        raise EngineError("The swap search starts from a complete wheel.")
    base = heat if heat is not None else max(LOWEST_HEAT, float(first.needs().mean()) / HEAT_DIVISOR)
    heats = [base] * len(HEAT_LADDER) if heat is not None else [base * step for step in HEAT_LADDER]
    moves = max(CHUNK_MOVES, int(effort * EFFORT_VISITS / ((TRIES + 2) * first.reach)))
    per_search = first.count.nbytes + first.open_ranks.nbytes
    del first
    together = max(1, min(len(heats), os.cpu_count() or 1, MEMORY_BYTES // max(1, per_search)))
    if note:
        note(f"{len(heats)} searches of {moves} swaps each, at heats "
             + ", ".join(f"{value:.3g}" for value in heats))
    lock = threading.Lock()
    smallest = [len(wheel)]

    def search(place: int) -> tuple[Optional[list[Ticket]], int]:
        one = _Search(parameters, wheel, heats[place], seed * 101 + place)
        done = 0
        while done < moves and not cancel():
            if one.state[0] == 0:
                more = one.take_out()
                with lock:
                    if len(one.best) < smallest[0]:
                        smallest[0] = len(one.best)
                        if reduced:
                            reduced(list(one.best))
                if not more:
                    break
            one.swaps(min(CHUNK_MOVES, moves - done))
            done += CHUNK_MOVES
        if one.state[0] == 0:
            one.take_out()
        return one.best, int(one.state[2])

    with ThreadPoolExecutor(max_workers=together) as pool_of_threads:
        found = list(pool_of_threads.map(search, range(len(heats))))
    best = wheel
    for value, (result, made) in zip(heats, found):    # the first of the smallest, whatever finished first
        if note:
            note(f"Heat {value:.3g}: {len(result) if result else len(wheel)} lines ({made} swaps made)")
        if result is not None and len(result) < len(best):
            best = result
    return best
