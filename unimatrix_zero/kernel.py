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

    # ---- annealing (see anneal.py) ---------------------------------------

    @njit(cache=True)
    def seed_random(value):
        """Seed the random numbers the compiled annealing uses."""
        np.random.seed(value)

    @njit(cache=True, nogil=True)
    def _next_choice(chosen, size, limit):
        """Move chosen[:size], increasing indices below limit, to the next
        choice; False when there is none."""
        i = size - 1
        while i >= 0 and chosen[i] == limit - size + i:
            i -= 1
        if i < 0:
            return False
        chosen[i] += 1
        for j in range(i + 1, size):
            chosen[j] = chosen[j - 1] + 1
        return True

    @njit(cache=True, nogil=True)
    def _merged_rank(first, first_size, second, second_size, extra, binom):
        """Colex rank of the numbers of two sorted lists and one more number."""
        i = j = 0
        extra_used = False
        rank = 0
        for position in range(1, first_size + second_size + 2):
            source = -1
            lowest = 0
            if i < first_size:
                lowest, source = first[i], 0
            if j < second_size and (source < 0 or second[j] < lowest):
                lowest, source = second[j], 1
            if not extra_used and (source < 0 or extra < lowest):
                lowest, source = extra, 2
            if source == 0:
                i += 1
            elif source == 1:
                j += 1
            else:
                extra_used = True
            rank += binom[lowest, position]
        return rank

    @njit(cache=True, nogil=True)
    def _swap_ranks(
        staying, stays, stay_size, free, frees, free_size, extra, binom, count, target,
        give_up_above, ranks, stay_choice, free_choice, stay_numbers, free_numbers,
    ):
        """Ranks of the combinations made of `extra`, stay_size of the staying
        numbers and free_size of the free numbers, into `ranks`.  Returns how
        many of them have count == target - or -1, with `ranks` unfinished,
        as soon as that is more than give_up_above."""
        matching = 0
        found = 0
        for i in range(stay_size):
            stay_choice[i] = i
        while True:
            for i in range(stay_size):
                stay_numbers[i] = staying[stay_choice[i]]
            for i in range(free_size):
                free_choice[i] = i
            while True:
                for i in range(free_size):
                    free_numbers[i] = free[free_choice[i]]
                rank = _merged_rank(stay_numbers, stay_size, free_numbers, free_size, extra, binom)
                ranks[found] = rank
                found += 1
                if count[rank] == target:
                    matching += 1
                    if matching > give_up_above:
                        return -1
                if not _next_choice(free_choice, free_size, frees):
                    break
            if not _next_choice(stay_choice, stay_size, stays):
                break
        return matching

    @njit(cache=True, nogil=True)
    def anneal_moves(
        lines, movable, count, open_ranks, open_size, moves, temperature, aimed_share, aimed_lines,
        pool, match, hits, binom, uncovered, best_lines, best_uncovered,
    ):
        """Try `moves` single-number changes to the sorted lines whose indices
        are in `movable` (the others are locked and stay as they are).

        count[rank] is the number of lines covering each combination of
        `hits` numbers and is kept up to date.  The first open_size entries
        of open_ranks list the uncovered combinations, for the aimed
        changes: one is added whenever a combination loses its last line,
        and one that has been covered since is dropped when it comes up.
        (A combination can be listed twice; when the list is full it is
        made afresh from count.)  Whenever fewer combinations are uncovered
        than best_uncovered the lines are copied to best_lines.  Returns
        (uncovered, best_uncovered, open_size), at once when nothing is left
        uncovered.

        Swapping number `out` of a line for number `into` only matters to the
        combinations that hold exactly `match` of the line's numbers,
        counting the one swapped: `match - 1` of the numbers that stay, plus
        `hits - match` numbers that are not on the line before or after.
        With `out` such a combination loses this line, with `into` it gains it.

        Whether a change for the worse is accepted is drawn first, as the
        largest worsening that would be: the count of combinations losing
        their last line can then stop as soon as it is past saving, which
        is most of the time once little is left uncovered.
        """
        pick = lines.shape[1]
        stay_size, free_size = match - 1, hits - match
        free_count = pool - pick - 1
        swaps = binom[pick - 1, stay_size] * binom[free_count, free_size] if free_size <= free_count else 0
        lost = np.empty(max(1, swaps), np.int64)
        gained = np.empty(max(1, swaps), np.int64)
        staying = np.empty(pick, np.int64)
        free = np.empty(pool, np.int64)
        stay_choice = np.empty(max(1, stay_size), np.int64)
        free_choice = np.empty(max(1, free_size), np.int64)
        stay_numbers = np.empty(max(1, stay_size), np.int64)
        free_numbers = np.empty(max(1, free_size), np.int64)
        on_line = np.zeros(pool, np.bool_)
        wanted_flag = np.zeros(pool, np.bool_)
        wanted = np.empty(hits, np.int64)
        candidates = np.empty(pick, np.int64)

        for _ in range(moves):
            index = -1
            out = into = 0
            if open_size and np.random.random() < aimed_share:
                rank = -1
                while open_size:
                    place = np.random.randint(open_size)
                    if count[open_ranks[place]] == 0:
                        rank = open_ranks[place]
                        break
                    open_size -= 1
                    open_ranks[place] = open_ranks[open_size]
                if rank >= 0:
                    # The numbers of this uncovered combination.
                    number = pool
                    for size in range(hits, 0, -1):
                        number -= 1
                        while binom[number, size] > rank:
                            number -= 1
                        rank -= binom[number, size]
                        wanted[size - 1] = number
                        wanted_flag[number] = True
                    # Of a few lines, the one that has most of them.
                    shared = -1
                    for _ in range(min(aimed_lines, movable.size)):
                        candidate = movable[np.random.randint(movable.size)]
                        overlap = 0
                        for column in range(pick):
                            if wanted_flag[lines[candidate, column]]:
                                overlap += 1
                        if overlap > shared:
                            index, shared = candidate, overlap
                    spare = 0
                    for column in range(pick):
                        on_line[lines[index, column]] = True
                        if not wanted_flag[lines[index, column]]:
                            candidates[spare] = lines[index, column]
                            spare += 1
                    missing = 0
                    for i in range(hits):
                        if not on_line[wanted[i]]:
                            wanted[missing] = wanted[i]
                            missing += 1
                    for column in range(pick):
                        on_line[lines[index, column]] = False
                    for i in range(pool):
                        wanted_flag[i] = False
                    if spare and missing:
                        out = candidates[np.random.randint(spare)]
                        into = wanted[np.random.randint(missing)]
                    else:
                        index = -1
            if index < 0:
                index = movable[np.random.randint(movable.size)]
                out = lines[index, np.random.randint(pick)]
                # The number in this place among those not on the line.
                into = np.random.randint(pool - pick)
                for column in range(pick):
                    if lines[index, column] <= into:
                        into += 1

            stays = 0
            for column in range(pick):
                on_line[lines[index, column]] = True
                if lines[index, column] != out:
                    staying[stays] = lines[index, column]
                    stays += 1
            frees = 0
            for number in range(pool):
                if not on_line[number] and number != into:
                    free[frees] = number
                    frees += 1

            # The most combinations the change could newly cover: all that
            # are uncovered, or, when the list of those is short, the ones
            # on it that the changed line would cover (a combination listed
            # twice counts twice, so this can be over but never under).
            reach = min(uncovered, swaps)
            if open_size * 2 <= swaps:
                reach = 0
                for place in range(open_size):
                    rank = open_ranks[place]
                    if count[rank] != 0:
                        continue
                    number = pool
                    shared = 0
                    has_into = False
                    for size in range(hits, 0, -1):
                        number -= 1
                        while binom[number, size] > rank:
                            number -= 1
                        rank -= binom[number, size]
                        if number == into:
                            has_into = True
                        elif number == out:
                            shared = -pool
                        elif on_line[number]:
                            shared += 1
                    if has_into and shared == stay_size:
                        reach += 1
            for column in range(pick):
                on_line[lines[index, column]] = False

            # Accepted if the change in the number uncovered is at most this.
            allowed = -temperature * np.log(1.0 - np.random.random())
            change = 0
            if swaps:
                change = _swap_ranks(
                    staying, stays, stay_size, free, frees, free_size, out, binom, count, 1,
                    allowed + reach, lost,
                    stay_choice, free_choice, stay_numbers, free_numbers,
                )
                if change < 0:
                    continue
                change -= _swap_ranks(
                    staying, stays, stay_size, free, frees, free_size, into, binom, count, 0,
                    swaps, gained, stay_choice, free_choice, stay_numbers, free_numbers,
                )

            if change <= allowed:
                for i in range(swaps):
                    count[gained[i]] += 1
                    count[lost[i]] -= 1
                    if count[lost[i]] == 0:
                        if open_size == open_ranks.size:
                            open_size = 0
                            for rank in range(count.size):
                                if count[rank] == 0 and open_size < open_ranks.size:
                                    open_ranks[open_size] = rank
                                    open_size += 1
                        if open_size < open_ranks.size:
                            open_ranks[open_size] = lost[i]
                            open_size += 1
                uncovered += change
                # Keep the line sorted.
                column = 0
                for i in range(stays):
                    if staying[i] > into and column == i:
                        lines[index, column] = into
                        column += 1
                    lines[index, column] = staying[i]
                    column += 1
                if column == stays:
                    lines[index, column] = into
                if uncovered < best_uncovered:
                    best_uncovered = uncovered
                    best_lines[:, :] = lines
                    if uncovered == 0:
                        break
        return uncovered, best_uncovered, open_size
