"""Compiled scoring of candidate tickets (needs numba).

The engine's numpy scoring spends most of its time moving whole arrays
through memory.  Here the same sums are done ticket by ticket in compiled
loops, spread over the processor's cores.  If numba is not installed
``available`` is False and the engine keeps to numpy.

A ticket's gain is a weighted sum of table entries, one for every choice of
`lowest`..`top` of its numbers; the entry is found by the colex rank of the
chosen numbers (see engine.CoverageEngine.gains).  The tables of all sizes
are passed as three arrays, by integer width, with a width code and an
offset for each size.
"""

from __future__ import annotations

import os

import numpy as np

try:
    import numba
    from numba import njit, prange
except ImportError:                      # the engine falls back to numpy
    numba = None
    available = False
else:
    available = True

# Threads the compiled loops use, and tickets handed to a thread at a time.
KERNEL_THREADS = max(1, min(16, os.cpu_count() or 1))
KERNEL_CHUNK = 2_048


if available:
    numba.set_num_threads(min(KERNEL_THREADS, numba.config.NUMBA_NUM_THREADS))

    @njit(cache=True, nogil=True)
    def _gain(ticket, previous, lowest, top, binom, widths, offsets, weights, narrow, medium, wide,
              ranks, by_column):
        """Gain of one sorted ticket, reusing what it shares with the previous one.

        The choices of numbers are grouped by their last column.  The group
        of column j depends only on the ticket up to that column, so when
        the first column that differs from the previous ticket is d, only
        the groups from d on are worked out again - and consecutive tickets
        in numerical order mostly differ in the last column alone.

        ranks[r] holds the colex ranks of every choice of r columns, ordered
        by last column: the choices ending at column j are entries
        C(j, r) .. C(j + 1, r), each a choice of r - 1 earlier columns
        (the first C(j, r - 1) entries of ranks[r - 1]) plus C(number, r).
        by_column[j] is the part of the gain from choices ending at column j.
        previous is updated to this ticket.
        """
        columns = ticket.size
        changed = 0
        while changed < columns and ticket[changed] == previous[changed]:
            changed += 1
        for column in range(changed, columns):
            previous[column] = ticket[column]
            number = ticket[column]
            is_last = column == columns - 1
            part = 0
            for size in range(1, min(top, column + 1) + 1):
                if is_last and size < lowest:
                    continue                      # nothing later builds on these
                start = binom[column, size]
                count = binom[column, size - 1]
                term = binom[number, size]
                below = ranks[size - 1]
                here = ranks[size]
                if size < lowest:
                    for i in range(count):
                        here[start + i] = below[i] + term
                    continue
                base = offsets[size] + term
                found = 0
                if widths[size] == 0:
                    for i in range(count):
                        here[start + i] = below[i] + term
                        found += narrow[base + below[i]]
                elif widths[size] == 1:
                    for i in range(count):
                        here[start + i] = below[i] + term
                        found += medium[base + below[i]]
                else:
                    for i in range(count):
                        here[start + i] = below[i] + term
                        found += wide[base + below[i]]
                part += weights[size] * found
            by_column[column] = part
        total = 0
        for column in range(columns):
            total += by_column[column]
        return total

    @njit(cache=True, nogil=True)
    def _scratch(columns, top, binom):
        """Working arrays for _gain: (previous ticket, ranks, by_column)."""
        previous = np.full(columns, -1, np.int64)
        ranks = np.zeros((top + 1, binom[columns, min(top, columns // 2)] + 1), np.int64)
        return previous, ranks, np.zeros(columns, np.int64)

    @njit(cache=True, nogil=True, parallel=True)
    def gains_of_rows(rows, lowest, top, binom, widths, offsets, weights, narrow, medium, wide, out):
        """out[i] = gain of the sorted ticket rows[i]."""
        count, columns = rows.shape
        chunks = (count + KERNEL_CHUNK - 1) // KERNEL_CHUNK
        for chunk in prange(chunks):
            ticket = np.empty(columns, np.int64)
            previous, ranks, by_column = _scratch(columns, top, binom)
            for i in range(chunk * KERNEL_CHUNK, min(count, (chunk + 1) * KERNEL_CHUNK)):
                for column in range(columns):
                    ticket[column] = rows[i, column]
                out[i] = _gain(
                    ticket, previous, lowest, top, binom, widths, offsets, weights,
                    narrow, medium, wide, ranks, by_column,
                )

    @njit(cache=True, nogil=True, parallel=True)
    def gains_at_positions(
        positions, pool, columns, lowest, top, binom, widths, offsets, weights,
        narrow, medium, wide, out,
    ):
        """out[i] = gain of the ticket at positions[i] in numerical order."""
        count = positions.size
        # Numerical order is reverse colex order of the mirrored ticket.
        last = binom[pool, columns] - 1
        chunks = (count + KERNEL_CHUNK - 1) // KERNEL_CHUNK
        for chunk in prange(chunks):
            ticket = np.empty(columns, np.int64)
            previous, ranks, by_column = _scratch(columns, top, binom)
            for i in range(chunk * KERNEL_CHUNK, min(count, (chunk + 1) * KERNEL_CHUNK)):
                rank = last - positions[i]
                mirrored = pool
                for size in range(columns, 0, -1):
                    mirrored -= 1
                    while binom[mirrored, size] > rank:
                        mirrored -= 1
                    rank -= binom[mirrored, size]
                    ticket[columns - size] = pool - 1 - mirrored
                out[i] = _gain(
                    ticket, previous, lowest, top, binom, widths, offsets, weights,
                    narrow, medium, wide, ranks, by_column,
                )

    @njit(cache=True, nogil=True)
    def adjust_tables(rows, delta, lowest, top, binom, widths, offsets, narrow, medium, wide):
        """Add delta to the table entry of every choice of lowest..top numbers
        out of each sorted row."""
        count, columns = rows.shape
        chosen = np.empty(top, np.int64)
        ranks = np.empty(top, np.int64)
        for i in range(count):
            depth = 0
            chosen[0] = -1
            while depth >= 0:
                # Next column for this depth; columns too late to reach lowest are skipped.
                chosen[depth] += 1
                size = depth + 1
                if chosen[depth] >= columns - max(0, lowest - size):
                    depth -= 1
                    continue
                rank = binom[rows[i, chosen[depth]], size]
                if depth:
                    rank += ranks[depth - 1]
                ranks[depth] = rank
                if size >= lowest:
                    where = offsets[size] + rank
                    if widths[size] == 0:
                        narrow[where] += delta
                    elif widths[size] == 1:
                        medium[where] += delta
                    else:
                        wide[where] += delta
                if size < top:
                    depth += 1
                    chosen[depth] = chosen[depth - 1]
