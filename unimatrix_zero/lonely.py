"""Full search that covers the lonely draws first (needs numba).

Full search takes, every time, the line that covers the most draws not yet
covered.  That is the best single step, and it leaves a poor end: by the
time nineteen draws in twenty are covered the rest lie scattered, a few
here and a few there, and each of them costs nearly a line of its own.  The
last hundredth of the draws takes a third of the lines.

Here a draw still open does not count for one.  It counts for more the
fewer open draws there are around it - the draws a line through it could
cover as well - because those are the draws that will be dear later:

    weight = (open draws within reach of the draw) ** -LONELY_POWER

and the line taken is the first, in order, that covers the most weight.
Lines that mop up the edges of what is already covered are preferred to
lines that bite into the middle of what is not, so the open draws stay
together in clumps that a line can still cover many of.

It is for wheels where the line is as long as the draw (Line length equal
to Picked), where "within reach" is the same thing for a draw and a line:
sharing at least Guarantee numbers.  22/10/8/10 comes to 811 lines against
838, 24/10/8/10 to 1923 against 1966.

A weight is brought up to date only when the count behind it has fallen by
a tenth (LONELY_SLACK) since it was set; nothing is random and nothing is
timed, so the same call gives the same wheel on any machine.  It takes
several times as long as full search.
"""

from __future__ import annotations

from math import comb
from typing import Callable, Optional

import numpy as np

from . import kernel
from .cover import Ticket
from .engine import EngineError, PHYSICAL_MEMORY
from .weighted import MAX_RANGE, _rank_tables

# weight = count ** -LONELY_POWER (22/10/8/10: 828 lines at 0.5, 820 at 1, 811 at 1.5 and 2, 846 at 3).
LONELY_POWER = 1.5
# The share a draw's count may fall by before its weight is worked out again.
LONELY_SLACK = 0.1
# Weights are whole numbers: the weight of a draw with everything around it open.
WEIGHT_UNIT = 256
# Bytes kept for every draw there is, and the share of the machine's memory they may take.
BYTES_PER_DRAW = 46
MEMORY_SHARE = 0.4
# Lines chosen between progress notes.
NOTE_LINES = 250

available = kernel.available


def fits(parameters: tuple[int, int, int, int]) -> bool:
    """Whether the wheel is of the kind this build is for."""
    pool, pick, match, hits = parameters
    return pick == hits and 0 < match < pick < pool <= MAX_RANGE


if available:
    from numba import njit

    from .weighted import _near, _places

    @njit(cache=True, nogil=True)
    def _all_sets(pool, size, low_bits, start, within, out):
        """The bits of every set of `size` numbers, each at its place."""
        bits = (1 << size) - 1
        limit = 1 << pool
        low_mask = (1 << low_bits) - 1
        while bits < limit:
            out[start[bits & low_mask] + within[bits >> low_bits]] = bits
            lowest = bits & -bits
            ripple = bits + lowest
            bits = (((ripple ^ bits) >> 2) // lowest) | ripple

    @njit(cache=True, nogil=True)
    def _choose(bits_at, pool, size, match, low_bits, start, within, reach, widest, slack, table,
                opened, around, weight, floor, gain, flag, dirty, count, chosen, left):
        """Up to `count` more lines, each the first that covers the most weight; returns how
        many were chosen and how many draws are still open."""
        sets = np.empty(reach, np.int64)
        places = np.empty(reach, np.int64)
        sets2 = np.empty(reach, np.int64)
        places2 = np.empty(reach, np.int64)
        work = (np.empty(pool, np.int64), np.empty(pool, np.int64), np.empty(widest, np.int64),
                np.empty(widest, np.int64), np.empty(pool + 1, np.int64), np.empty(pool + 1, np.int64))
        made = 0
        while made < count and left > 0:
            best = np.argmax(gain)
            found = _near(bits_at[best], pool, size, match, sets, work)
            _places(sets, found, low_bits, start, within, places)
            stale = 0
            for i in range(found):
                draw = places[i]
                if not opened[draw]:
                    continue
                opened[draw] = False
                left -= 1
                gone = weight[draw]
                near = _near(sets[i], pool, size, match, sets2, work)
                _places(sets2, near, low_bits, start, within, places2)
                for j in range(near):
                    other = places2[j]
                    gain[other] -= gone
                    fewer = around[other] - 1
                    around[other] = fewer
                    if fewer < floor[other] and opened[other] and not flag[other]:
                        flag[other] = True
                        dirty[stale] = other
                        stale += 1
            for a in range(stale):
                draw = dirty[a]
                flag[draw] = False
                if not opened[draw]:
                    continue
                now = around[draw]
                floor[draw] = np.int32((1.0 - slack) * now)
                change = table[now] - weight[draw]
                if change != 0:
                    weight[draw] = table[now]
                    near = _near(bits_at[draw], pool, size, match, sets2, work)
                    _places(sets2, near, low_bits, start, within, places2)
                    for j in range(near):
                        gain[places2[j]] += change
            chosen[made] = bits_at[best]
            made += 1
        return made, left

    @njit(cache=True, nogil=True)
    def _needed(lines, pool, size, match, low_bits, start, within, reach, widest, total):
        """Which lines something depends on, the last chosen looked at first."""
        sets = np.empty(reach, np.int64)
        places = np.empty(reach, np.int64)
        work = (np.empty(pool, np.int64), np.empty(pool, np.int64), np.empty(widest, np.int64),
                np.empty(widest, np.int64), np.empty(pool + 1, np.int64), np.empty(pool + 1, np.int64))
        covering = np.zeros(total, np.int32)
        for line in lines:
            found = _near(line, pool, size, match, sets, work)
            _places(sets, found, low_bits, start, within, places)
            for i in range(found):
                covering[places[i]] += 1
        keep = np.ones(lines.size, np.bool_)
        for at in range(lines.size - 1, -1, -1):
            found = _near(lines[at], pool, size, match, sets, work)
            _places(sets, found, low_bits, start, within, places)
            needed = False
            for i in range(found):
                if covering[places[i]] == 1:
                    needed = True
                    break
            if not needed:
                keep[at] = False
                for i in range(found):
                    covering[places[i]] -= 1
        return keep


def lonely_build(
    parameters: tuple[int, int, int, int],
    note: Optional[Callable[[str], None]] = None,
    power: float = LONELY_POWER,
) -> list[Ticket]:
    """A complete wheel, built by full search with the lonely draws weighted up.

    Raises EngineError where the wheel is not of the kind (see fits), numba
    is missing, or the counts would not fit in memory."""
    pool, pick, match, hits = parameters
    if not fits(parameters):
        raise EngineError("Lonely-draws-first search is for wheels with Line length equal to Picked and a smaller Guarantee.")
    if not available:
        raise EngineError("Lonely-draws-first search needs numba.")
    total = comb(pool, hits)
    if total * BYTES_PER_DRAW > PHYSICAL_MEMORY * MEMORY_SHARE:
        raise EngineError(
            f"Lonely-draws-first search keeps {BYTES_PER_DRAW} bytes for each of the {total:,} draws, "
            "more than this machine has room for."
        )
    say = note or (lambda text: None)
    low_bits, start, within = _rank_tables(pool, hits)
    bits_at = np.zeros(total, dtype=np.int64)
    _all_sets(pool, hits, low_bits, start, within, bits_at)
    reach = sum(comb(pick, shared) * comb(pool - pick, hits - shared) for shared in range(match, pick + 1))
    widest = max(
        [comb(pick, size) for size in range(pick + 1)]
        + [comb(pool - pick, size) for size in range(pick - match + 1)]
    )
    counts = np.maximum(np.arange(reach + 1), 1).astype(np.float64)
    table = np.maximum(1, np.rint(WEIGHT_UNIT * (reach / counts) ** power)).astype(np.int64)
    opened = np.ones(total, dtype=np.bool_)
    around = np.full(total, reach, dtype=np.int32)
    weight = np.full(total, table[reach], dtype=np.int64)
    floor = np.full(total, np.int32((1.0 - LONELY_SLACK) * reach), dtype=np.int32)
    gain = np.full(total, reach * table[reach], dtype=np.int64)
    flag = np.zeros(total, dtype=np.bool_)
    dirty = np.empty(total, dtype=np.int64)
    chosen = np.empty(NOTE_LINES, dtype=np.int64)
    lines: list[int] = []
    left = total
    while left > 0:
        made, left = _choose(
            bits_at, pool, hits, match, low_bits, start, within, reach, widest, LONELY_SLACK, table,
            opened, around, weight, floor, gain, flag, dirty, NOTE_LINES, chosen, left,
        )
        lines.extend(int(bits) for bits in chosen[:made])
        say(f"{len(lines)} lines, {100.0 * (total - left) / total:.2f}% covered")
    del opened, around, weight, floor, gain, flag, dirty
    array = np.array(lines, dtype=np.int64)
    keep = _needed(array, pool, hits, match, low_bits, start, within, reach, widest, total)
    if not keep.all():
        say(f"{int(keep.sum())} lines without the {int((~keep).sum())} not needed")
    return [
        tuple(number for number in range(pool) if bits >> number & 1)
        for bits in array[keep].tolist()
    ]
