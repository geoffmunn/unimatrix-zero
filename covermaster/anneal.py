"""Making a finished wheel smaller: simulated annealing and shrink-and-repair.

The wheel optimizer in generator.py only ever accepts a change that leaves
no more combinations uncovered than before, so it stops at the first
arrangement no single change improves.  Annealing also accepts a change for
the worse now and then - often while "hot", rarely once "cold" - which lets
it leave such dead ends.

shrink() uses that to remove lines: it takes one line out of a complete
wheel, lets annealing rearrange the numbers of the remaining lines until
everything is covered again, and repeats until that no longer succeeds in
the time allowed.
"""

from __future__ import annotations

import itertools
import math
import random
import time
from bisect import bisect_right
from math import comb
from typing import Callable, Optional, Sequence

import numpy as np

from . import kernel
from .cover import Ticket
from .engine import CancelCheck, CoverageEngine, minimum_lines

# Try the changes in compiled loops (needs numba; see kernel.anneal_moves).
USE_KERNEL = kernel.available
# Seconds of compiled changes between looks at the clock, and the most
# uncovered combinations listed for the aimed changes.
KERNEL_SLICE_SECONDS = 0.02
OPEN_LIST_ROWS = 4_000_000

# An annealing run starts at one of these temperatures, taken in turn, and
# cools to COOLING_RATIO of it.  Which start works depends on the wheel: a
# wheel that is nearly complete is usually repaired by a cool run and
# wrecked by a hot one, but some small tight wheels need the heat.  Every
# run starts again from the best arrangement found so far.  The first run
# lasts FIRST_RUN_SECONDS and each later one twice as long as the one
# before, so easy repairs are quick and hard ones get long, slow cooling.
RUN_TEMPERATURES = (0.3, 0.6, 0.3, 1.0)
COOLING_RATIO = 1 / 6
FIRST_RUN_SECONDS = 1.0
# Changes between looks at the clock (and adjustments of the temperature).
CLOCK_INTERVAL = 256
# Share of the changes that are aimed at a combination still uncovered, and
# how many lines are looked at to find one close to covering it.  The rest
# of the changes are random.  On a large wheel hardly any random change
# touches the few combinations left, so aiming matters most there.
AIMED_SHARE = 0.5
AIMED_LINES = 12
# Memory for remembered hit ranks, which make trying a change cheap.
RANK_CACHE_BYTES = 200_000_000


def _never_cancel() -> bool:
    return False


def anneal(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    seconds: float,
    rng: Optional[np.random.Generator] = None,
    cancel: CancelCheck = _never_cancel,
) -> Optional[list[Ticket]]:
    """Rearrange the numbers on the given lines until the cover is complete.

    The number of lines stays the same.  Returns the complete wheel, or
    None if none was found within the time allowed.
    """
    pool, pick, _, hits = parameters
    engine = CoverageEngine(*parameters, track_tables=False)
    lines = [tuple(sorted(ticket)) for ticket in tickets]
    for line in lines:
        engine.add_ticket(line)
    if engine.uncovered == 0:
        return lines
    if not lines:
        return None

    chooser = random.Random(int((rng or np.random.default_rng()).integers(2**63)))
    if USE_KERNEL:
        return _anneal_compiled(parameters, lines, seconds, chooser, cancel)
    cache: dict[Ticket, np.ndarray] = {}
    cache_limit = max(64, RANK_CACHE_BYTES // (engine.max_gain * 8))

    def ranks_of(line: Ticket) -> np.ndarray:
        ranks = cache.get(line)
        if ranks is None:
            if len(cache) >= cache_limit:
                cache.clear()
            ranks = cache[line] = engine.hit_ranks(line)
        return ranks

    # counts[size][number] = C(number, size), for turning a rank back into numbers.
    counts = [[comb(number, size) for number in range(pool + 1)] for size in range(hits + 1)]
    open_ranks = np.zeros(0, dtype=np.int64)

    def open_combination() -> Optional[set[int]]:
        """A combination that is still uncovered, picked at random from the
        list last taken (None if the one picked has been covered since)."""
        rank = int(open_ranks[chooser.randrange(open_ranks.size)])
        if not engine._uncovered_flag[rank]:
            return None
        combination = set()
        for size in range(hits, 0, -1):
            number = bisect_right(counts[size], rank) - 1
            combination.add(number)
            rank -= counts[size][number]
        return combination

    def aimed_change() -> Optional[tuple[int, Ticket]]:
        """A change that moves a line one number closer to an uncovered combination."""
        combination = open_combination()
        if combination is None:
            return None
        index, shared = 0, -1
        for _ in range(min(AIMED_LINES, len(lines))):
            candidate = chooser.randrange(len(lines))
            overlap = len(combination.intersection(lines[candidate]))
            if overlap > shared:
                index, shared = candidate, overlap
        old = lines[index]
        wanted = [number for number in combination if number not in old]
        spare = [number for number in old if number not in combination]
        if not wanted or not spare:
            return None
        dropped = chooser.choice(spare)
        changed = [number for number in old if number != dropped]
        return index, tuple(sorted(changed + [chooser.choice(wanted)]))

    def random_change() -> tuple[int, Ticket]:
        index = chooser.randrange(len(lines))
        old = lines[index]
        changed = list(old)
        changed[chooser.randrange(pick)] = chooser.choice(
            [number for number in numbers if number not in old]
        )
        return index, tuple(sorted(changed))

    numbers = range(pool)
    deadline = time.monotonic() + seconds
    run_seconds = FIRST_RUN_SECONDS
    best_lines, best_uncovered = list(lines), engine.uncovered
    for run in itertools.count():
        if run:
            # Back to the best arrangement so far.
            for line, best_line in zip(lines, best_lines):
                if line != best_line:
                    engine.exchange(ranks_of(line), ranks_of(best_line))
            lines = list(best_lines)
        hot = RUN_TEMPERATURES[run % len(RUN_TEMPERATURES)]
        run_start = time.monotonic()
        run_end = min(deadline, run_start + run_seconds)
        temperature = hot
        step = 0
        while True:
            if step % CLOCK_INTERVAL == 0:
                now = time.monotonic()
                if now >= deadline or cancel():
                    return None
                if now >= run_end:
                    break
                temperature = hot * COOLING_RATIO ** ((now - run_start) / (run_end - run_start))
                open_ranks = np.flatnonzero(engine._uncovered_flag)
            step += 1
            change_made = aimed_change() if chooser.random() < AIMED_SHARE else None
            index, new = change_made or random_change()
            old = lines[index]
            old_ranks, new_ranks = ranks_of(old), ranks_of(new)
            change = engine.exchange_change(old_ranks, new_ranks)
            if change <= 0 or chooser.random() < math.exp(-change / temperature):
                engine.exchange(old_ranks, new_ranks)
                lines[index] = new
                if engine.uncovered < best_uncovered:
                    best_lines, best_uncovered = list(lines), engine.uncovered
                    if best_uncovered == 0:
                        return lines
        run_seconds *= 2
    return None


def _counts(parameters: tuple[int, int, int, int], lines: np.ndarray) -> CoverageEngine:
    """An engine with the given lines (one per row) added."""
    engine = CoverageEngine(*parameters, track_tables=False)
    for line in lines:
        engine.add_ticket(tuple(int(number) for number in line))
    return engine


def _anneal_compiled(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    seconds: float,
    chooser: random.Random,
    cancel: CancelCheck,
) -> Optional[list[Ticket]]:
    """anneal() with the changes tried in compiled loops: the same runs and
    temperatures, many times more changes a second."""
    pool, _, match, hits = parameters
    kernel.seed_random(chooser.randrange(2**32))
    lines = np.array(tickets, dtype=np.int64)
    best_lines = lines.copy()
    engine = _counts(parameters, lines)
    uncovered = best_uncovered = engine.uncovered
    deadline = time.monotonic() + seconds
    run_seconds = FIRST_RUN_SECONDS
    moves = CLOCK_INTERVAL
    open_ranks = np.empty(min(engine.total, OPEN_LIST_ROWS), dtype=np.int64)
    restart = True
    for run in itertools.count():
        if run and not np.array_equal(lines, best_lines):
            # Back to the best arrangement so far.
            lines[:] = best_lines
            engine = _counts(parameters, lines)
            uncovered = engine.uncovered
            restart = True
        if restart:
            listed = np.flatnonzero(engine._count == 0)[:open_ranks.size]
            open_ranks[:listed.size] = listed
            open_size = listed.size
            restart = False
        hot = RUN_TEMPERATURES[run % len(RUN_TEMPERATURES)]
        run_start = time.monotonic()
        run_end = min(deadline, run_start + run_seconds)
        while True:
            now = time.monotonic()
            if now >= deadline or cancel():
                return None
            if now >= run_end:
                break
            temperature = hot * COOLING_RATIO ** ((now - run_start) / (run_end - run_start))
            uncovered, best_uncovered, open_size = kernel.anneal_moves(
                lines, engine._count, open_ranks, open_size, moves, temperature, AIMED_SHARE, AIMED_LINES,
                pool, match, hits, engine._binom, uncovered, best_lines, best_uncovered,
            )
            if best_uncovered == 0:
                return [tuple(int(number) for number in line) for line in best_lines]
            # Aim for KERNEL_SLICE_SECONDS between looks at the clock.
            taken = max(time.monotonic() - now, 1e-6)
            moves = int(min(max(moves * KERNEL_SLICE_SECONDS / taken, 16), 4 * moves, 10_000_000))
        run_seconds *= 2
    return None


def drop_unneeded_lines(
    parameters: tuple[int, int, int, int], tickets: Sequence[Ticket]
) -> list[Ticket]:
    """The tickets without those the cover is just as complete without.

    A ticket chosen early can end up covering nothing that later tickets do
    not also cover.  Tickets are tried in order, so earlier ones go first.
    """
    engine = CoverageEngine(*parameters, track_tables=False)
    for ticket in tickets:
        engine.add_ticket(ticket)
    kept = []
    for ticket in tickets:
        if engine.remove_ticket(ticket):
            engine.add_ticket(ticket)
            kept.append(ticket)
    return kept


def _least_needed(
    parameters: tuple[int, int, int, int], tickets: Sequence[Ticket], count: int = 1
) -> list[int]:
    """Indices of the `count` lines whose removal (one at a time) leaves the
    fewest combinations uncovered, least needed first."""
    engine = CoverageEngine(*parameters, track_tables=False)
    for ticket in tickets:
        engine.add_ticket(ticket)
    losses = []
    for ticket in tickets:
        losses.append(engine.remove_ticket(ticket))
        engine.add_ticket(ticket)
    return sorted(range(len(tickets)), key=losses.__getitem__)[:count]


def shrink(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    seconds_per_line: float,
    rng: Optional[np.random.Generator] = None,
    cancel: CancelCheck = _never_cancel,
    reduced: Optional[Callable[[list[Ticket]], None]] = None,
) -> list[Ticket]:
    """Remove lines from a complete wheel for as long as annealing can repair it.

    Each attempt takes some lines out and gets seconds_per_line to repair
    the wheel.  It starts with one line and takes out twice as many after
    every success, so a wheel with a lot to lose loses it quickly; after a
    failure it tries half as many and no longer increases.  A failure with a
    single line ends the search.  reduced(wheel) is called with every
    smaller complete wheel found.  The wheel returned is always complete
    (given that the one passed in was).
    """
    rng = rng or np.random.default_rng()
    wheel = drop_unneeded_lines(parameters, tickets)
    if reduced and len(wheel) < len(tickets):
        reduced(wheel)
    floor = minimum_lines(*parameters)
    batch, growing = 1, True
    while len(wheel) > floor and not cancel():
        batch = min(batch, len(wheel) - floor)
        removed = set(_least_needed(parameters, wheel, batch))
        without = [line for index, line in enumerate(wheel) if index not in removed]
        repaired = anneal(parameters, without, seconds_per_line, rng, cancel)
        if repaired is None:
            if batch == 1:
                break
            batch, growing = batch // 2, False
            continue
        wheel = drop_unneeded_lines(parameters, repaired)
        if reduced:
            reduced(wheel)
        if growing:
            batch *= 2
    return wheel
