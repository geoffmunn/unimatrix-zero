"""Building a wheel in blocks of four from coded pairs (needs numba).

For wheels where a line has to be among the numbers drawn (Guarantee equal
to Line length), with the numbers in blocks of four and a line two numbers
longer than half of them, less a block: 24/10/10/16 is the one this was made
for.  Neither full search nor the searches on a finished wheel get near the
smallest wheels known for these (24/10/10/16: about 1000 lines from full
search, 590 known), because those wheels are not the kind of thing a search
comes upon: most of their lines take two numbers from every block but one,
and which two is settled by a code.

A block of four has three ways of being split into two pairs.  A line of
the main kind leaves one block out and takes one pair from each of the
others, so it is written down as a word (which of the three splits, block
by block) and a side for each block (which pair of the split).  The lines
come sixteen or so at a time: one word, and every choice of sides with an
even (or an odd) number of second pairs.  Whatever numbers are missing from
the draw, a block that has lost one number leaves one pair of each split
whole, so its side is forced and its split is free; a block that has lost a
pair leaves one pair whole, so both are forced; and a block that has lost
nothing is free in both, which is what lets the count of second pairs come
out even.  Three words that differ in every block, for each block left out,
between them meet every forced split.

The wheel is built in three stages:

1. The coded lines: for each block left out, three words and their sides,
   chosen block by block to leave the fewest draws uncovered, round and
   round until no choice changes.
2. What is still uncovered is finished off greedily, the line that covers
   the most each time, counted exactly over every line there is.  A draw
   that holds a block whole counts for more than one that does not
   (WHOLE_BLOCK_WEIGHT): such draws are covered first, by lines that hold
   whole blocks, and the lines chosen for them cover many of the others on
   the way.  Counted evenly the same greedy needs a tenth more lines.  Of
   lines that cover as much the first in order is taken, never a random
   one: taken at random they come to a tenth more as well.
3. Lines that nothing depends on any more are dropped.
4. Where a line can be whole blocks and two numbers more, those lines are
   chosen again, one set of whole blocks at a time: they are taken out, and
   the draws left uncovered - all of which hold those blocks whole - are
   covered by as few pairs of the other numbers as many greedy tries find.
   That is a small problem, and the greedy of stage 2 does not solve it well
   (24/10/10/16: 154 such lines come down to 144).  Then stage 3 again.

Which coded lines stage one settles on depends on where it starts, and the
size of the finished wheel with it (24/10/10/16: 580 to 700 lines), so
several starts can be tried and the smallest wheel kept.  Everything random
comes from the seed, so the same call gives the same wheel on any machine.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
import os
from math import comb
from typing import Callable, Optional

import numpy as np

from . import kernel
from .cover import Ticket
from .engine import EngineError, PHYSICAL_MEMORY

available = kernel.available

BLOCK = 4
# The two pairs of each of the three ways of splitting a block of four.
SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
# Most draws, lines, and (coded line, draw it covers) pairs a wheel may have.
DRAW_LIMIT = 20_000_000
LINE_LIMIT = 50_000_000
TABLE_LIMIT = 400_000_000
# Most rounds of choosing the coded lines again.
ROUNDS = 8
# What a draw that holds a block whole counts for when the wheel is finished off.
WHOLE_BLOCK_WEIGHT = 5
# Greedy tries at the pairs that go with each set of whole blocks, and the most
# (pair, draw) places such a problem may have.
PAIR_TRIES = 300
PAIR_PLACES = 50_000_000

DOES_NOT_FIT = (
    "A coded build needs Guarantee equal to Line length, a Range that is a whole number of "
    "blocks of four (three at least), and lines of two numbers from every block but one."
)
TOO_LARGE = "This wheel is too large for a coded build."


def fits(parameters: tuple[int, int, int, int]) -> bool:
    """Whether the wheel has the shape a coded build is for."""
    pool, pick, match, hits = parameters
    blocks = pool // BLOCK
    return (
        pool % BLOCK == 0 and blocks >= 3 and match == pick and pick == 2 * (blocks - 1)
        and pick < hits < pool
    )


if available:
    from numba import njit

    @njit(cache=True, nogil=True)
    def _binomials(size):
        table = np.zeros((size + 1, size + 1), np.int64)
        for n in range(size + 1):
            table[n, 0] = 1
            for r in range(1, n + 1):
                table[n, r] = table[n - 1, r - 1] + table[n - 1, r]
        return table

    @njit(cache=True, nogil=True)
    def _unrank(rank, size, binom, out):
        """The set of `size` numbers with this colex rank, lowest first."""
        number = binom.shape[0] - 1
        for i in range(size, 0, -1):
            while binom[number, i] > rank:
                number -= 1
            out[i - 1] = number
            rank -= binom[number, i]

    @njit(cache=True, nogil=True)
    def _draws_of(line, pool, hits, binom, others, chosen, out):
        """The ranks of every draw that holds the line; returns how many."""
        pick = line.size
        extra = hits - pick
        inside = np.zeros(pool, np.bool_)
        for i in range(pick):
            inside[line[i]] = True
        count = 0
        for number in range(pool):
            if not inside[number]:
                others[count] = number
                count += 1
        for i in range(extra):
            chosen[i] = i
        found = 0
        while True:
            a = b = 0
            rank = 0
            for place in range(hits):
                if b >= extra or (a < pick and line[a] < others[chosen[b]]):
                    rank += binom[line[a], place + 1]
                    a += 1
                else:
                    rank += binom[others[chosen[b]], place + 1]
                    b += 1
            out[found] = rank
            found += 1
            i = extra - 1
            while i >= 0 and chosen[i] == pool - pick - extra + i:
                i -= 1
            if i < 0:
                break
            chosen[i] += 1
            for j in range(i + 1, extra):
                chosen[j] = chosen[j - 1] + 1
        return found

    @njit(cache=True, nogil=True)
    def _lines_in(draw, pick, binom, change, gain, chosen):
        """Add `change` to the gain of every line the draw holds."""
        hits = draw.size
        for i in range(pick):
            chosen[i] = i
        while True:
            rank = 0
            for i in range(pick):
                rank += binom[draw[chosen[i]], i + 1]
            gain[rank] += change
            i = pick - 1
            while i >= 0 and chosen[i] == hits - pick + i:
                i -= 1
            if i < 0:
                break
            chosen[i] += 1
            for j in range(i + 1, pick):
                chosen[j] = chosen[j - 1] + 1

    @njit(cache=True, nogil=True)
    def _covers(lines, pool, hits, binom):
        """For every line, the ranks of the draws that hold it."""
        count, pick = lines.shape
        each = binom[pool - pick, hits - pick]
        table = np.zeros((count, each), np.int32)
        others = np.zeros(pool, np.int64)
        chosen = np.zeros(hits, np.int64)
        out = np.zeros(each, np.int64)
        for i in range(count):
            _draws_of(lines[i], pool, hits, binom, others, chosen, out)
            for j in range(each):
                table[i, j] = out[j]
        return table

    @njit(cache=True, nogil=True)
    def _counted(lines, pool, hits, binom, covering):
        """Count the lines into `covering`, draw by draw."""
        if lines.shape[0] == 0:
            return
        each = binom[pool - lines.shape[1], hits - lines.shape[1]]
        others = np.zeros(pool, np.int64)
        chosen = np.zeros(hits, np.int64)
        out = np.zeros(each, np.int64)
        for i in range(lines.shape[0]):
            _draws_of(lines[i], pool, hits, binom, others, chosen, out)
            for j in range(each):
                covering[out[j]] += 1

    @njit(cache=True, nogil=True)
    def _choose(table, options, choice, covering, seed, rounds):
        """Choose the coded lines of each block left out, one block at a
        time, to leave the fewest draws uncovered given all the other lines;
        again and again until a round changes nothing.  `covering` counts the
        lines of stage one on entry and those with the chosen lines on
        return.  options[block, option] lists the lines of one choice."""
        np.random.seed(seed)
        blocks, count, size = options.shape
        each = table.shape[1]
        for block in range(blocks):
            for i in range(size):
                line = options[block, choice[block], i]
                for j in range(each):
                    covering[table[line, j]] += 1
        for _ in range(rounds):
            changed = False
            for block in np.random.permutation(blocks):
                for i in range(size):
                    line = options[block, choice[block], i]
                    for j in range(each):
                        covering[table[line, j]] -= 1
                best = -1
                best_option = choice[block]
                equal = 0
                for option in range(count):
                    gain = 0
                    for i in range(size):
                        line = options[block, option, i]
                        for j in range(each):
                            draw = table[line, j]
                            if covering[draw] == 0:
                                gain += 1
                                covering[draw] = -1          # counted once
                    for i in range(size):
                        line = options[block, option, i]
                        for j in range(each):
                            draw = table[line, j]
                            if covering[draw] == -1:
                                covering[draw] = 0
                    if gain > best:
                        best, best_option, equal = gain, option, 1
                    elif gain == best:
                        equal += 1
                        if np.random.randint(equal) == 0:
                            best_option = option
                if best_option != choice[block]:
                    changed = True
                choice[block] = best_option
                for i in range(size):
                    line = options[block, best_option, i]
                    for j in range(each):
                        covering[table[line, j]] += 1
            if not changed:
                break

    @njit(cache=True, nogil=True)
    def _finish(pool, pick, hits, binom, covering, whole_weight):
        """Cover what is uncovered with the line that covers the most each
        time, counted exactly, a draw that holds a block whole counting for
        `whole_weight`; returns the lines' ranks.  Of equals the line of
        lowest rank is taken."""
        total = covering.size
        gain = np.zeros(binom[pool, pick], np.int32)
        weight = np.zeros(total, np.int32)
        draw = np.zeros(hits, np.int64)
        line = np.zeros(pick, np.int64)
        chosen = np.zeros(hits, np.int64)
        others = np.zeros(pool, np.int64)
        held = np.zeros(pool // 4, np.int64)
        out = np.zeros(binom[pool - pick, hits - pick], np.int64)
        left = 0
        for rank in range(total):
            if covering[rank] == 0:
                left += 1
                _unrank(rank, hits, binom, draw)
                held[:] = 0
                weight[rank] = 1
                for i in range(hits):
                    held[draw[i] // 4] += 1
                    if held[draw[i] // 4] == 4:
                        weight[rank] = whole_weight
                _lines_in(draw, pick, binom, weight[rank], gain, chosen)
        added = []
        while left > 0:
            best = np.argmax(gain)
            _unrank(best, pick, binom, line)
            found = _draws_of(line, pool, hits, binom, others, chosen, out)
            for j in range(found):
                rank = out[j]
                if covering[rank] == 0:
                    left -= 1
                    _unrank(rank, hits, binom, draw)
                    _lines_in(draw, pick, binom, -weight[rank], gain, chosen)
                covering[rank] += 1
            added.append(best)
        return np.array(added, np.int64)

    @njit(cache=True, nogil=True)
    def _needed(lines, pool, hits, binom, covering):
        """Which lines to keep: a line every draw of which another line
        covers is dropped, those covering least alone looked at first."""
        count, pick = lines.shape
        each = binom[pool - pick, hits - pick]
        others = np.zeros(pool, np.int64)
        chosen = np.zeros(hits, np.int64)
        out = np.zeros(each, np.int64)
        alone = np.zeros(count, np.int64)
        for i in range(count):
            _draws_of(lines[i], pool, hits, binom, others, chosen, out)
            for j in range(each):
                if covering[out[j]] == 1:
                    alone[i] += 1
        keep = np.ones(count, np.bool_)
        for i in np.argsort(alone, kind="mergesort"):
            _draws_of(lines[i], pool, hits, binom, others, chosen, out)
            spare = True
            for j in range(each):
                if covering[out[j]] < 2:
                    spare = False
                    break
            if spare:
                keep[i] = False
                for j in range(each):
                    covering[out[j]] -= 1
        return keep


    @njit(cache=True, nogil=True)
    def _fewest_pairs(drawn, both, tries, seed):
        """The fewest pairs found, in `tries` greedy tries, such that every
        draw holds one.  A draw and a pair are the bits of a word each."""
        np.random.seed(seed)
        draws, pairs = drawn.size, both.size
        still = np.zeros(draws, np.bool_)
        gains = np.zeros(pairs, np.int64)
        chosen = np.zeros(pairs, np.int64)
        times = np.zeros(draws, np.int64)
        best = np.arange(pairs)
        for _ in range(tries):
            still[:] = True
            left = draws
            count = 0
            while left > 0:
                most = 0
                for pair in range(pairs):
                    gain = 0
                    for draw in range(draws):
                        if still[draw] and (drawn[draw] & both[pair]) == both[pair]:
                            gain += 1
                    gains[pair] = gain
                    most = max(most, gain)
                # Now and then one short of the most will do.
                enough = max(1, most - (1 if np.random.random() < 0.3 else 0))
                taken = -1
                equal = 0
                for pair in range(pairs):
                    if gains[pair] >= enough:
                        equal += 1
                        if np.random.randint(equal) == 0:
                            taken = pair
                chosen[count] = taken
                count += 1
                for draw in range(draws):
                    if still[draw] and (drawn[draw] & both[taken]) == both[taken]:
                        still[draw] = False
                        left -= 1
            # Pairs that the later ones made unnecessary go.
            times[:] = 0
            for at in range(count):
                for draw in range(draws):
                    if (drawn[draw] & both[chosen[at]]) == both[chosen[at]]:
                        times[draw] += 1
            kept = 0
            for at in range(count):
                spare = True
                for draw in range(draws):
                    if times[draw] == 1 and (drawn[draw] & both[chosen[at]]) == both[chosen[at]]:
                        spare = False
                        break
                if spare:
                    for draw in range(draws):
                        if (drawn[draw] & both[chosen[at]]) == both[chosen[at]]:
                            times[draw] -= 1
                else:
                    chosen[kept] = chosen[at]
                    kept += 1
            if kept < best.size:
                best = chosen[:kept].copy()
        return best


def _coded_options(pool: int) -> tuple[np.ndarray, np.ndarray]:
    """Every coded line, and for each block left out every choice of three
    words (differing in every block) with a parity of sides for each."""
    blocks = pool // BLOCK
    length = blocks - 1
    lines: list[Ticket] = []
    index = {}
    for out in range(blocks):
        others = [block for block in range(blocks) if block != out]
        for word in product(range(3), repeat=length):
            for sides in product(range(2), repeat=length):
                index[out, word, sides] = len(lines)
                lines.append(tuple(sorted(
                    block * BLOCK + i
                    for block, split, side in zip(others, word, sides)
                    for i in SPLITS[split][side]
                )))
    all_sides = list(product(range(2), repeat=length))
    options = []
    for out in range(blocks):
        seen = set()
        rows = []
        for word in product(range(3), repeat=length):
            for step in product((1, 2), repeat=length):
                words = frozenset(
                    tuple((word[i] + turn * step[i]) % 3 for i in range(length)) for turn in range(3)
                )
                if words in seen:
                    continue
                seen.add(words)
                ordered = sorted(words)
                for parities in product(range(2), repeat=3):
                    rows.append([
                        index[out, ordered[i], sides]
                        for i in range(3) for sides in all_sides if sum(sides) % 2 == parities[i]
                    ])
        options.append(rows)
    return np.array(lines, dtype=np.int64), np.array(options, dtype=np.int64)


def _fewer_whole_block_lines(
    wheel: list[Ticket], parameters: tuple[int, int, int, int], binom: np.ndarray,
    covering: np.ndarray, random: np.random.Generator,
) -> list[Ticket]:
    """Stage four: the lines that are whole blocks and two numbers more,
    chosen again for each set of whole blocks (see the top of this file).
    `covering` is kept up to date.  The wheel comes back unchanged where a
    line cannot be whole blocks and two numbers."""
    pool, pick, _, hits = parameters
    blocks = pool // BLOCK
    whole = (pick - 2) // BLOCK
    if (pick - 2) % BLOCK or whole < 1 or pool - whole * BLOCK > 62:
        return wheel
    lines: list[Optional[Ticket]] = list(wheel)
    table = _covers(np.array(wheel, dtype=np.int64), pool, hits, binom)
    covers = [table[at] for at in range(len(wheel))]
    held_by = [
        tuple(block for block in range(blocks) if all(block * BLOCK + i in line for i in range(BLOCK)))
        for line in wheel
    ]
    draw = np.zeros(hits, dtype=np.int64)
    for held in combinations(range(blocks), whole):
        mine = [at for at, line in enumerate(lines) if line is not None and at < len(held_by) and held_by[at] == held]
        if not mine:
            continue
        for at in mine:
            covering[covers[at]] -= 1
        reach = np.unique(np.concatenate([covers[at] for at in mine]))
        left_open = reach[covering[reach] == 0]
        others = [number for number in range(pool) if number // BLOCK not in held]
        place = {number: at for at, number in enumerate(others)}
        pairs = list(combinations(range(len(others)), 2))
        best: Optional[list[int]] = None
        if len(pairs) * left_open.size <= PAIR_PLACES:
            drawn = np.zeros(left_open.size, dtype=np.int64)
            for at, rank in enumerate(left_open):
                _unrank(int(rank), hits, binom, draw)
                drawn[at] = sum(1 << place[int(number)] for number in draw if int(number) in place)
            both = np.array([(1 << a) | (1 << b) for a, b in pairs], dtype=np.int64)
            best = [int(pair) for pair in _fewest_pairs(drawn, both, PAIR_TRIES, int(random.integers(1 << 30)))]
        if best is None or len(best) >= len(mine):
            for at in mine:
                covering[covers[at]] += 1
            continue
        base = [block * BLOCK + i for block in held for i in range(BLOCK)]
        fresh = [tuple(sorted(base + [others[pairs[pair][0]], others[pairs[pair][1]]])) for pair in best]
        for at in mine:
            lines[at] = None
        for row in _covers(np.array(fresh, dtype=np.int64), pool, hits, binom):
            covering[row] += 1
            covers.append(row)
        lines += fresh
    return [line for line in lines if line is not None]


def coded_build(
    parameters: tuple[int, int, int, int],
    seed: int = 0,
    note: Optional[Callable[[str], None]] = None,
    tries: int = 1,
) -> list[Ticket]:
    """A complete wheel built in blocks of four from coded pairs (see the top
    of this file).  `tries` wheels are built, from the seeds seed, seed + 1
    and so on, and the smallest is returned (of equals the first).  Lines are
    tuples of numbers from 0, in numerical order.  Raises EngineError where
    the wheel does not fit or is too large."""
    if not available:
        raise EngineError("A coded build needs numba, which is not installed.")
    if not fits(parameters):
        raise EngineError(DOES_NOT_FIT)
    pool, pick, _, hits = parameters
    blocks = pool // BLOCK
    say = note or (lambda text: None)
    total = comb(pool, hits)
    each = comb(pool - pick, hits - pick)
    coded = blocks * 6 ** (blocks - 1)
    if (total > DRAW_LIMIT or comb(pool, pick) > LINE_LIMIT or coded * each > TABLE_LIMIT
            or 4 * coded * each > PHYSICAL_MEMORY // 4):
        raise EngineError(TOO_LARGE)
    binom = _binomials(pool + 1)
    lines, options = _coded_options(pool)
    table = _covers(lines, pool, hits, binom)

    def build(seed_of_try: int) -> list[Ticket]:
        covering = np.zeros(total, dtype=np.int32)
        choice = np.random.default_rng(seed_of_try).integers(0, options.shape[1], blocks)
        _choose(table, options, choice, covering, seed_of_try, ROUNDS)
        first = [
            tuple(int(n) for n in lines[line])
            for block in range(blocks) for line in options[block, choice[block]]
        ]
        left = int((covering == 0).sum())
        ranks = _finish(pool, pick, hits, binom, covering, WHOLE_BLOCK_WEIGHT)
        row = np.zeros(pick, dtype=np.int64)
        second = []
        for rank in ranks:
            _unrank(int(rank), pick, binom, row)
            second.append(tuple(int(n) for n in row))
        wheel = first + second
        random = np.random.default_rng(seed_of_try)
        for again in range(2):
            rows = np.array(wheel, dtype=np.int64)
            keep = _needed(rows, pool, hits, binom, covering)
            wheel = [line for line, kept in zip(wheel, keep) if kept]
            if again:
                break
            before = len(wheel)
            wheel = _fewer_whole_block_lines(wheel, parameters, binom, covering, random)
            say(f"Seed {seed_of_try}: {len(first)} coded lines leave {left} of {total} draws, "
                f"finished off with {len(second)} lines; {before} lines without those not needed, "
                f"{len(wheel)} with the whole-block lines chosen again")
        return sorted(wheel)

    seeds = range(seed, seed + max(1, tries))
    with ThreadPoolExecutor(max_workers=min(len(seeds), max(1, (os.cpu_count() or 2) // 2))) as pool_of_threads:
        wheels = list(pool_of_threads.map(build, seeds))
    return min(wheels, key=len)
