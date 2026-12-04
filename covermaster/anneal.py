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
# Failed attempts in a row that end shrink() when it is used from the
# command line or the window.  With 1 the size of the result is largely luck
# (20/6/6/5 ended anywhere from 1005 to 1018 lines); with 10, four runs of
# that wheel ended at 1007, 1010, 1010 and 1010.
FAILURES_ALLOWED = 10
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
    locked: Optional[Sequence[bool]] = None,
) -> Optional[list[Ticket]]:
    """Rearrange the numbers on the given lines until the cover is complete.

    The number of lines stays the same.  Returns the complete wheel, or
    None if none was found within the time allowed.
    """
    lines, uncovered = rearrange(parameters, tickets, seconds, rng, cancel, locked)
    return lines if uncovered == 0 else None


def rearrange(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    seconds: float,
    rng: Optional[np.random.Generator] = None,
    cancel: CancelCheck = _never_cancel,
    locked: Optional[Sequence[bool]] = None,
    improved: Optional[Callable[[int], None]] = None,
) -> tuple[list[Ticket], int]:
    """Rearrange the numbers on the lines to leave as little uncovered as possible.

    Stops when everything is covered, when the time is up or on cancel.
    Returns the best arrangement found, in the order the lines were given,
    and how many combinations it leaves uncovered.  Lines flagged in
    `locked` are not changed.  improved(uncovered) is called now and then
    with the best count so far, when it has gone down.
    """
    engine = CoverageEngine(*parameters, track_tables=False)
    lines = [tuple(sorted(ticket)) for ticket in tickets]
    for line in lines:
        engine.add_ticket(line)
    movable = [index for index in range(len(lines)) if not (locked and locked[index])]
    if engine.uncovered == 0 or not movable or parameters[0] == parameters[1]:
        return lines, engine.uncovered
    chooser = random.Random(int((rng or np.random.default_rng()).integers(2**63)))
    search = _rearrange_compiled if USE_KERNEL else _rearrange_interpreted
    return search(parameters, engine, lines, movable, seconds, chooser, cancel, improved or (lambda count: None))


def _rearrange_interpreted(
    parameters: tuple[int, int, int, int],
    engine: CoverageEngine,
    lines: list[Ticket],
    movable: list[int],
    seconds: float,
    chooser: random.Random,
    cancel: CancelCheck,
    improved: Callable[[int], None],
) -> tuple[list[Ticket], int]:
    """rearrange() without numba: the changes are tried one by one in Python."""
    pool, pick, _, hits = parameters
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
        for _ in range(min(AIMED_LINES, len(movable))):
            candidate = chooser.choice(movable)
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
        index = chooser.choice(movable)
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
    reported = best_uncovered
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
                if best_uncovered < reported:
                    reported = best_uncovered
                    improved(reported)
                now = time.monotonic()
                if best_uncovered == 0 or now >= deadline or cancel():
                    return best_lines, best_uncovered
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
                        step = 0                     # reported and returned at the top
        run_seconds *= 2
    return best_lines, best_uncovered


def _counts(parameters: tuple[int, int, int, int], lines: np.ndarray) -> CoverageEngine:
    """An engine with the given lines (one per row) added."""
    engine = CoverageEngine(*parameters, track_tables=False)
    for line in lines:
        engine.add_ticket(tuple(int(number) for number in line))
    return engine


def _rearrange_compiled(
    parameters: tuple[int, int, int, int],
    engine: CoverageEngine,
    tickets: list[Ticket],
    movable: list[int],
    seconds: float,
    chooser: random.Random,
    cancel: CancelCheck,
    improved: Callable[[int], None],
) -> tuple[list[Ticket], int]:
    """rearrange() with the changes tried in compiled loops: the same runs
    and temperatures, many times more changes a second."""
    pool, _, match, hits = parameters
    kernel.seed_random(chooser.randrange(2**32))
    lines = np.array(tickets, dtype=np.int64)
    best_lines = lines.copy()
    movable_lines = np.array(movable, dtype=np.int64)
    uncovered = best_uncovered = reported = engine.uncovered

    def best() -> tuple[list[Ticket], int]:
        return [tuple(int(number) for number in line) for line in best_lines], best_uncovered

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
                return best()
            if now >= run_end:
                break
            temperature = hot * COOLING_RATIO ** ((now - run_start) / (run_end - run_start))
            uncovered, best_uncovered, open_size = kernel.anneal_moves(
                lines, movable_lines, engine._count, open_ranks, open_size, moves, temperature, AIMED_SHARE, AIMED_LINES,
                pool, match, hits, engine._binom, uncovered, best_lines, best_uncovered,
            )
            if best_uncovered < reported:
                reported = best_uncovered
                improved(reported)
            if best_uncovered == 0:
                return best()
            # Aim for KERNEL_SLICE_SECONDS between looks at the clock.
            taken = max(time.monotonic() - now, 1e-6)
            moves = int(min(max(moves * KERNEL_SLICE_SECONDS / taken, 16), 4 * moves, 10_000_000))
        run_seconds *= 2
    return best()


def _needed(
    parameters: tuple[int, int, int, int], tickets: Sequence[Ticket], locked: Sequence[bool]
) -> list[bool]:
    """For each ticket, whether it has to stay: it is locked, or the cover
    would be less complete without it.

    A ticket chosen early can end up covering nothing that later tickets do
    not also cover.  Tickets are tried in order, so earlier ones go first.
    """
    engine = CoverageEngine(*parameters, track_tables=False)
    for ticket in tickets:
        engine.add_ticket(ticket)
    needed = []
    for ticket, is_locked in zip(tickets, locked):
        stays = is_locked or engine.remove_ticket(ticket) > 0
        if stays and not is_locked:
            engine.add_ticket(ticket)
        needed.append(stays)
    return needed


def drop_unneeded_lines(
    parameters: tuple[int, int, int, int], tickets: Sequence[Ticket]
) -> list[Ticket]:
    """The tickets without those the cover is just as complete without."""
    needed = _needed(parameters, tickets, [False] * len(tickets))
    return [ticket for ticket, stays in zip(tickets, needed) if stays]


def _least_needed(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    locked: Sequence[bool],
    count: int = 1,
) -> list[int]:
    """Indices of the `count` unlocked lines whose removal (one at a time)
    leaves the fewest combinations uncovered, least needed first."""
    engine = CoverageEngine(*parameters, track_tables=False)
    for ticket in tickets:
        engine.add_ticket(ticket)
    losses = {}
    for index, ticket in enumerate(tickets):
        if not locked[index]:
            losses[index] = engine.remove_ticket(ticket)
            engine.add_ticket(ticket)
    return sorted(losses, key=losses.__getitem__)[:count]


def shrink(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    seconds_per_line: float,
    rng: Optional[np.random.Generator] = None,
    cancel: CancelCheck = _never_cancel,
    reduced: Optional[Callable[[list[Ticket]], None]] = None,
    locked: Optional[list[bool]] = None,
    failures_allowed: int = 1,
) -> list[Ticket]:
    """Remove lines from a complete wheel for as long as annealing can repair it.

    Each attempt takes some lines out and gets seconds_per_line to repair
    the wheel.  It starts with one line and takes out twice as many after
    every success, so a wheel with a lot to lose loses it quickly; after a
    failure it tries half as many and no longer increases.  The search ends
    after failures_allowed failures in a row with a single line.  How far a
    wheel gets is partly luck, and allowing more failures evens that out:
    an attempt after a failure takes its lines at random from the few least
    needed, so that it is not the same attempt again.  reduced(wheel) is called with every
    smaller complete wheel found.  The wheel returned is always complete
    (given that the one passed in was).

    Lines flagged in `locked` are neither changed nor taken out; the list
    is kept in step with the wheel, so that it matches the wheel returned
    and every wheel passed to reduced.
    """
    rng = rng or np.random.default_rng()
    wheel = [tuple(sorted(ticket)) for ticket in tickets]
    locks = list(locked) if locked is not None else [False] * len(wheel)

    def keep(lines: Sequence[Ticket], staying: Sequence[bool]) -> None:
        """Make the wheel the given lines without those not staying."""
        nonlocal wheel
        before = len(wheel)
        wheel = [line for line, stays in zip(lines, staying) if stays]
        locks[:] = [is_locked for is_locked, stays in zip(locks, staying) if stays]
        if locked is not None:
            locked[:] = locks
        if reduced and len(wheel) < before:
            reduced(list(wheel))

    keep(wheel, _needed(parameters, wheel, locks))
    floor = minimum_lines(*parameters)
    batch, growing = 1, True
    failures = 0                                  # in a row, with a single line
    retry = False
    while len(wheel) > floor and not all(locks) and not cancel():
        batch = min(batch, len(wheel) - floor)
        removed = set(_least_needed(parameters, wheel, locks, batch))
        if retry:
            few = _least_needed(parameters, wheel, locks, 3 * batch + 2)
            removed = set(int(index) for index in rng.permutation(few)[:batch])
        staying = [index not in removed for index in range(len(wheel))]
        without = [line for line, stays in zip(wheel, staying) if stays]
        without_locks = [is_locked for is_locked, stays in zip(locks, staying) if stays]
        repaired = anneal(parameters, without, seconds_per_line, rng, cancel, without_locks)
        retry = repaired is None
        if repaired is None:
            failures += batch == 1
            if failures >= failures_allowed:
                break
            batch, growing = max(1, batch // 2), False
            continue
        failures = 0
        # The lines taken out go, and so does any line the repair left unneeded.
        needed = iter(_needed(parameters, repaired, without_locks))
        repaired_lines = iter(repaired)
        keep(
            [next(repaired_lines) if stays else line for line, stays in zip(wheel, staying)],
            [stays and next(needed) for stays in staying],
        )
        if growing:
            batch *= 2
    return wheel
