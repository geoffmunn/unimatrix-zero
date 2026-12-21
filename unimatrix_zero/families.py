"""Wheels chosen a family of lines at a time, lonely draws first (needs numba).

For wheels where a line has to be among the numbers drawn (Guarantee equal
to Line length) and there are too many draws for the symmetric build to
tabulate: 30/10/10/15 has 155 million draws and 30 million possible lines.

The numbers are laid out as a ring of P, the largest prime the Range
holds, with the numbers left over standing still.  The ring can be turned
(every number moved on by one) and multiplied (every number x moved to
a * x, counted round the ring), P * (P - 1) ways in all.  Lines that turn
and multiply into one another are a family, and so are draws; a wheel made
of whole families covers whole families of draws, so the work is done on
families: 37,110 of lines and 191,280 of draws for 30/10/10/15, where the
ring is of 29 and there are 812 ways.

Families are taken one at a time, each the one that covers the most for
every line in it.  As in the lonely-draws-first build (see lonely.py) a
family of draws not yet covered does not count for its size alone: it
counts for more the less there is still open around it,

    weight = size * (open draws in the families of lines that hold it) ** -power

scaled so that the draws with the most around them count for their size.
The size of the wheel jumps about by a family or two from one power to the
next, so the wheel is built once for each power in FAMILY_POWERS and the
smallest is kept (30/10/10/15: from 55,013 lines to 56,637).  Families
that turn out not to be needed are dropped at the end.

Then it is all done again with half the ways: the ring multiplied only by
every second of its multipliers.  That gives twice as many families, each
half the size, and a finer choice (30/10/10/15: 54,810 lines).

Nothing is random and nothing is timed: the same call gives the same wheel.
"""

from __future__ import annotations

from math import comb
from typing import Callable, Optional, Sequence

import numpy as np

from . import kernel
from .cover import Ticket
from .engine import EngineError, PHYSICAL_MEMORY

# The powers the wheel is built with, one after another; 0 is the plain build.
FAMILY_POWERS = (0.0, 2.0, 3.0, 3.5, 4.5, 5.0, 5.5, 6.5)
# The ring is multiplied by all of its multipliers, and then by every second one only: half
# as many ways, so twice as many families, each half the size, to choose among.
FAMILY_SHARES = (1, 2)
# Masks are 32-bit whole numbers: the largest Range.
MAX_RANGE = 31
# The smallest ring worth the name.
LEAST_RING = 5
# The share of the machine's memory the tables may take.
MEMORY_SHARE = 0.4
# The most images (lines and draws, each under every way of the ring) worked out.
WORK_LIMIT = 500_000_000_000

# The parts the families of lines are worked through in, side by side, to sum what is around a draw.
SHARES = 16

available = kernel.available


def ring(pool: int) -> int:
    """The largest prime no larger than the Range."""
    for size in range(pool, 1, -1):
        if all(size % divisor for divisor in range(2, int(size ** 0.5) + 1)):
            return size
    return 0


def _ways(pool: int, share: int = 1) -> np.ndarray:
    """Every way of turning and multiplying the ring, as a row of where each number goes.
    With `share` 2 the ring is multiplied only by every second of its multipliers (the
    squares), with 1 by all of them."""
    size = ring(pool)
    root = next(
        root for root in range(1, size)
        if len({pow(root, power, size) for power in range(size - 1)}) == size - 1
    )
    multipliers = sorted({pow(root, share * power, size) for power in range(size - 1)})
    rows = [
        [(times * number + turn) % size for number in range(size)] + list(range(size, pool))
        for times in multipliers for turn in range(size)
    ]
    return np.array(rows, dtype=np.int64)


def _needs(parameters: tuple[int, int, int, int], share: int = 1) -> tuple[int, int]:
    """The bytes the tables take, about, and the images worked out."""
    pool, pick, _, hits = parameters
    size = ring(pool)
    order = size * (size - 1) // share
    lines, draws = comb(pool, pick), comb(pool, hits)
    relation = int(1.1 * lines / order + size) * comb(pool - pick, hits - pick)
    return 12 * draws + 8 * lines + 4 * relation, (lines + draws) * order


def fits(parameters: tuple[int, int, int, int]) -> bool:
    """Whether the wheel is of the kind this build is for (Guarantee equal to Line length)."""
    pool, pick, match, hits = parameters
    return 0 < match == pick < hits < pool <= MAX_RANGE and ring(pool) >= LEAST_RING


def within_reach(parameters: tuple[int, int, int, int]) -> bool:
    """Whether the wheel is of the kind, and small enough for this machine."""
    if not (fits(parameters) and available):
        return False
    memory, work = _needs(parameters)
    return memory <= PHYSICAL_MEMORY * MEMORY_SHARE and work <= WORK_LIMIT


if available:
    from numba import njit, prange

    @njit(cache=True, nogil=True)
    def _sets(size, total):
        """Every set of `size` numbers as bits, in order."""
        out = np.empty(total, dtype=np.int32)
        bits = (1 << size) - 1
        for at in range(total):
            out[at] = bits
            lowest = bits & -bits
            ripple = bits + lowest
            bits = (((ripple ^ bits) >> 2) // lowest) | ripple
        return out

    @njit(cache=True, nogil=True, parallel=True)
    def _firsts(sets, table):
        """For each set, the first (as a number) of the sets it turns and multiplies into."""
        out = np.empty(sets.size, dtype=np.int32)
        ways = table.shape[0]
        for at in prange(sets.size):
            bits = sets[at]
            a, b, c, d = bits & 255, (bits >> 8) & 255, (bits >> 16) & 255, (bits >> 24) & 255
            best = bits
            for way in range(ways):
                image = table[way, 0, a] | table[way, 1, b] | table[way, 2, c] | table[way, 3, d]
                if image < best:
                    best = image
            out[at] = best
        return out

    @njit(cache=True, nogil=True, parallel=True)
    def _families(firsts, distinct):
        """The family each set is in (its place among the distinct firsts), and the family sizes."""
        out = np.empty(firsts.size, dtype=np.int32)
        for at in prange(firsts.size):
            out[at] = np.searchsorted(distinct, firsts[at])
        sizes = np.zeros(distinct.size, dtype=np.int64)
        for family in out:
            sizes[family] += 1
        return out, sizes

    @njit(cache=True, nogil=True)
    def _covered(line, pool, pick, hits, choose, family, row):
        """The families of the draws that hold the line, each once, in order; returns how many."""
        extra = hits - pick
        free = np.empty(pool - pick, dtype=np.int64)
        spare = 0
        for number in range(pool):
            if not line >> number & 1:
                free[spare] = number
                spare += 1
        chosen = np.arange(extra)
        found = 0
        while True:
            draw = line
            for j in range(extra):
                draw |= 1 << free[chosen[j]]
            place = 0
            seen = 0
            for number in range(pool):
                if draw >> number & 1:
                    seen += 1
                    place += choose[number, seen]
            row[found] = family[place]
            found += 1
            j = extra - 1
            while j >= 0 and chosen[j] == spare - extra + j:
                j -= 1
            if j < 0:
                break
            chosen[j] += 1
            for later in range(j + 1, extra):
                chosen[later] = chosen[later - 1] + 1
        row[:found].sort()
        kept = 1
        for j in range(1, found):
            if row[j] != row[kept - 1]:
                row[kept] = row[j]
                kept += 1
        return kept

    @njit(cache=True, nogil=True, parallel=True)
    def _relation(lines, pool, pick, hits, choose, family, width):
        """For each family of lines, the families of draws it covers: starts and one flat row."""
        counts = np.zeros(lines.size, dtype=np.int64)
        for at in prange(lines.size):
            counts[at] = _covered(np.int64(lines[at]), pool, pick, hits, choose, family,
                                  np.empty(width, dtype=np.int32))
        starts = np.zeros(lines.size + 1, dtype=np.int64)
        for at in range(lines.size):
            starts[at + 1] = starts[at] + counts[at]
        flat = np.empty(starts[-1], dtype=np.int32)
        for at in prange(lines.size):
            row = np.empty(width, dtype=np.int32)
            kept = _covered(np.int64(lines[at]), pool, pick, hits, choose, family, row)
            flat[starts[at]:starts[at] + kept] = row[:kept]
        return starts, flat

    @njit(cache=True, nogil=True, parallel=True)
    def _sums(starts, flat, value, out):
        for at in prange(starts.size - 1):
            total = 0.0
            for place in range(starts[at], starts[at + 1]):
                total += value[flat[place]]
            out[at] = total

    @njit(cache=True, nogil=True, parallel=True)
    def _spread(starts, flat, value, shares, out):
        """For each family of draws, the sum of `value` over the families of lines that cover it.
        The values are whole numbers, so the sums are the same however the work is shared out."""
        columns = starts.size - 1
        parts = shares.shape[0]
        for part in prange(parts):
            share = shares[part]
            share[:] = 0.0
            for family in range(part * columns // parts, (part + 1) * columns // parts):
                for place in range(starts[family], starts[family + 1]):
                    share[flat[place]] += value[family]
        out[:] = 0.0
        for part in range(parts):
            out += shares[part]

    @njit(cache=True, nogil=True)
    def _build(starts, flat, line_size, draw_size, power):
        """Families of lines taken until every draw is covered; returns them in the order
        taken, without those that were not needed in the end."""
        columns, rows = starts.size - 1, draw_size.size
        still = draw_size.astype(np.float64)        # the size of a family of draws, 0 once covered
        weight = still.copy()
        gain = np.zeros(columns)
        around = np.zeros(rows)
        shares = np.zeros((SHARES, rows))
        score = np.zeros(columns)
        taken = np.zeros(columns, dtype=np.bool_)
        order = np.empty(columns, dtype=np.int64)
        left, picks = rows, 0
        while left > 0:
            if power > 0:
                _sums(starts, flat, still, gain)
                _spread(starts, flat, gain, shares, around)
                most = around.max()
                for draw in range(rows):
                    if still[draw] > 0:
                        weight[draw] = max(1.0, np.rint(still[draw] * (most / around[draw]) ** power))
            _sums(starts, flat, weight, score)
            best, most_each = -1, 0.0
            for family in range(columns):
                if not taken[family] and score[family] / line_size[family] > most_each:
                    best, most_each = family, score[family] / line_size[family]
            taken[best] = True
            order[picks] = best
            picks += 1
            for place in range(starts[best], starts[best + 1]):
                draw = flat[place]
                if still[draw] > 0:
                    still[draw] = 0.0
                    weight[draw] = 0.0
                    left -= 1
        covering = np.zeros(rows, dtype=np.int32)
        for at in range(picks):
            for place in range(starts[order[at]], starts[order[at] + 1]):
                covering[flat[place]] += 1
        kept = 0
        for at in range(picks - 1, -1, -1):
            family = order[at]
            needed = False
            for place in range(starts[family], starts[family + 1]):
                if covering[flat[place]] == 1:
                    needed = True
                    break
            if needed:
                kept += 1
                order[picks - kept] = family
            else:
                for place in range(starts[family], starts[family + 1]):
                    covering[flat[place]] -= 1
        return order[picks - kept:picks].copy()


def _tables(ways: np.ndarray, pool: int) -> np.ndarray:
    """table[way, part, byte]: where the numbers of that byte of a set's bits go."""
    table = np.zeros((ways.shape[0], 4, 256), dtype=np.int32)
    for part in range(4):
        for byte in range(256):
            for bit in range(8):
                number = part * 8 + bit
                if byte >> bit & 1 and number < pool:
                    table[:, part, byte] |= (1 << ways[:, number]).astype(np.int32)
    return table


def families_build(
    parameters: tuple[int, int, int, int],
    note: Optional[Callable[[str], None]] = None,
    powers: Sequence[float] = FAMILY_POWERS,
) -> tuple[list[Ticket], float, int]:
    """A complete wheel of whole families of lines, and the power and the number of ways
    of moving the ring that gave it.

    Raises EngineError where the wheel is not of the kind (see fits), numba
    is missing, or the tables would be too large for this machine."""
    pool, pick, _, hits = parameters
    if not fits(parameters):
        raise EngineError(
            "The build from families of lines is for wheels with Guarantee equal to Line length, "
            f"fewer numbers in a line than are picked, and a Range from {LEAST_RING} to {MAX_RANGE}."
        )
    if not available:
        raise EngineError("The build from families of lines needs numba.")
    memory, work = _needs(parameters)
    if memory > PHYSICAL_MEMORY * MEMORY_SHARE:
        raise EngineError(
            f"The build from families of lines needs about {memory / 1e9:.1f} GB for its tables, "
            "more than this machine has room for."
        )
    if work > WORK_LIMIT:
        raise EngineError("This wheel is too large to build from families of lines.")
    if not powers:
        raise EngineError("The build from families of lines needs at least one power.")
    say = note or (lambda text: None)
    size = ring(pool)
    choose = np.array([[comb(n, r) for r in range(hits + 2)] for n in range(pool + 1)], dtype=np.int64)
    best_lines, best_power = 0, 0.0
    best_firsts: Optional[np.ndarray] = None
    best_ways: Optional[np.ndarray] = None
    for share in FAMILY_SHARES:
        ways = _ways(pool, share)
        if best_ways is not None and (
            ways.shape[0] == best_ways.shape[0]
            or _needs(parameters, share)[0] > PHYSICAL_MEMORY * MEMORY_SHARE
        ):
            # No finer families to be had, or no room for their tables.
            continue
        table = _tables(ways, pool)
        say(f"Ring of {size}" + (f", {pool - size} standing still" if pool > size else "")
            + f": {ways.shape[0]} ways to turn and multiply it")
        firsts = _firsts(_sets(pick, comb(pool, pick)), table)
        lines, line_size = np.unique(firsts, return_counts=True)
        say(f"{lines.size:,} families of lines")
        firsts = _firsts(_sets(hits, comb(pool, hits)), table)
        family, draw_size = _families(firsts, np.unique(firsts))
        del firsts
        say(f"{draw_size.size:,} families of draws")
        starts, flat = _relation(lines, pool, pick, hits, choose, family, comb(pool - pick, hits - pick))
        del family
        line_size = line_size.astype(np.float64)
        for power in powers:
            order = _build(starts, flat, line_size, draw_size, float(power))
            count = int(line_size[order].sum())
            say(f"Power {power:g}: {count} lines in {order.size} families")
            if best_firsts is None or count < best_lines:
                best_firsts, best_ways = lines[order], ways
                best_lines, best_power = count, float(power)
        del starts, flat
    wheel = set()
    for first in best_firsts.tolist():
        numbers = [number for number in range(pool) if first >> number & 1]
        for way in best_ways[:, numbers].tolist():
            wheel.add(tuple(sorted(way)))
    return sorted(wheel), best_power, int(best_ways.shape[0])
