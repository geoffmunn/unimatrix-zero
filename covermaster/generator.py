"""Cover generation (the "Generate Cover..." dialog) and the wheel optimizer.

These routines run on a worker thread.  They work on their own list of
tickets and report every change through an ``emit(event, *payload)``
callback so the user interface can mirror it:

    ("status", uncovered, covered_percent)   coverage after the latest change
    ("ticket", ticket)                       a ticket was appended
    ("replace", index, ticket)               auto optimize changed a ticket
    ("wheel", tickets, locked)               the wheel optimizer has a better wheel
    ("sampled", count)                       tickets examined for the last pick
    ("progress", fraction)                   progress of the current search
    ("note", text)                           status-bar text
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Callable, Optional, Sequence

import numpy as np

from .anneal import FAILURES_ALLOWED, rearrange, shrink
from .cover import Cover, CoverError, TestResult, Ticket
from .engine import CancelCheck, CoverageEngine, count_uncovered

# Selection methods, in the order of METHOD_NAMES.
METHOD_FULL_SEARCH = 0
METHOD_TIMED_RANDOM = 1
METHOD_NAMES = ("Full Search", "Timed Random Search")

# Ticket-count (stop) modes.
STOP_AT_REQUIRED_COVER = 0
STOP_AT_MAX_TICKETS = 1
STOP_AT_EITHER = 2

# Outcome of trying to improve one ticket in the optimizer.
UNCHANGED, SIDEWAYS, IMPROVED = 0, 1, 2

Emit = Callable[..., None]


@dataclass
class GenerateOptions:
    method: int = METHOD_FULL_SEARCH
    stop_mode: int = STOP_AT_REQUIRED_COVER
    required_cover: float = 100.0
    max_tickets: int = 5
    seconds: int = 3
    auto_optimize: bool = False


def measure_cover(
    cover: Cover,
    indices: Optional[Sequence[int]] = None,
    cancel: CancelCheck = lambda: False,
    progress: Optional[Callable[[float], None]] = None,
) -> Optional[TestResult]:
    """Test the whole cover, or only the given tickets; None if cancelled."""
    tickets = cover.tickets if indices is None else [cover.tickets[i] for i in indices]
    uncovered = count_uncovered(*cover.parameters, tickets, cancel, progress)
    if uncovered is None:
        return None
    return TestResult(total=cover.to_test, uncovered=uncovered)


def build_engine(parameters: tuple[int, int, int, int], tickets: Sequence[Ticket]) -> CoverageEngine:
    engine = CoverageEngine(*parameters)
    for ticket in tickets:
        engine.add_ticket(ticket)
    return engine


def _improve_ticket(
    engine: CoverageEngine,
    tickets: list[Ticket],
    index: int,
    rng: np.random.Generator,
    emit: Emit,
    cancel: CancelCheck,
) -> int:
    """Try every single-number change of one ticket, keeping improvements.

    The ticket is lifted out of the cover, then for each position every
    replacement number is scored.  A better ticket is adopted at once; equal
    ones are remembered and one of them may be taken at random afterwards.
    """
    base = tickets[index]
    engine.remove_ticket(base)
    current = engine.gain(base)
    equals: list[Ticket] = []
    outcome = UNCHANGED
    for position in range(engine.k):
        if cancel():
            break
        fixed = base[:position] + base[position + 1:]
        values = [number for number in range(engine.v) if number not in base]
        while values:
            candidates = np.sort(
                np.array([fixed + (number,) for number in values], dtype=np.uint8), axis=1
            )
            scores = engine.gains(candidates)
            better = np.flatnonzero(scores > current)
            stop_at = int(better[0]) if better.size else len(values)
            for row in candidates[:stop_at][scores[:stop_at] == current]:
                equals.append(tuple(int(number) for number in row))
            if not better.size:
                break
            current = int(scores[stop_at])
            base = tuple(int(number) for number in candidates[stop_at])
            equals = []
            outcome = IMPROVED
            values = values[stop_at + 1:]
    if equals and not cancel():
        choice = int(rng.integers(0, len(equals) + 1))
        if choice:
            base = equals[choice - 1]
            outcome = SIDEWAYS
    engine.add_ticket(base)
    if base != tickets[index]:
        tickets[index] = base
        emit("replace", index, base)
        emit("status", engine.uncovered, engine.covered_percent)
    return outcome


def optimize(
    engine: CoverageEngine,
    tickets: list[Ticket],
    locked: Sequence[bool],
    emit: Emit,
    cancel: CancelCheck,
    rng: Optional[np.random.Generator] = None,
) -> bool:
    """Wheel optimizer: cycle through unlocked tickets until none improves.

    Returns True when the search is exhausted, False when it was halted.
    """
    rng = rng or np.random.default_rng()
    unlocked = sum(1 for is_locked in locked if not is_locked)
    if not unlocked:
        raise CoverError("All lines are locked")
    emit("note", "Searching . . .")
    scans_without_improvement = 0
    index = -1
    while scans_without_improvement < unlocked:
        index = (index + 1) % len(tickets)
        if locked[index]:
            continue
        if cancel():
            emit("note", "Process Halted.")
            return False
        emit("block", index)
        outcome = _improve_ticket(engine, tickets, index, rng, emit, cancel)
        scans_without_improvement = 0 if outcome == IMPROVED else scans_without_improvement + 1
    emit("note", "Exhausted.")
    return True


def optimize_wheel(
    parameters: tuple[int, int, int, int],
    tickets: Sequence[Ticket],
    locked: Sequence[bool],
    seconds: float,
    emit: Emit,
    cancel: CancelCheck,
    rng: Optional[np.random.Generator] = None,
) -> None:
    """The Wheel Optimizer of the window, by annealing (see anneal.py).

    A wheel that is not complete has its unlocked lines rearranged for up
    to `seconds` to cover more.  Once it is complete, lines are taken out
    and the rest rearranged, `seconds` an attempt, until FAILURES_ALLOWED
    attempts in a row have failed.  Every better wheel is sent as ("wheel", tickets, locked)
    followed by its ("status", uncovered, covered_percent).
    """
    if all(locked):
        raise CoverError("All lines are locked")
    total = comb(parameters[0], parameters[3])

    def show(uncovered: int) -> None:
        emit("status", uncovered, (total - uncovered) / total * 100.0)

    def send(wheel: Sequence[Ticket], locks: Sequence[bool], uncovered: int) -> None:
        emit("wheel", list(wheel), list(locks))
        show(uncovered)

    uncovered = count_uncovered(*parameters, tickets)
    show(uncovered)
    if uncovered:
        emit("note", "Covering more . . .")
        tickets, uncovered = rearrange(parameters, tickets, seconds, rng, cancel, locked, show)
        send(tickets, locked, uncovered)
        if uncovered:
            emit("note", "Process Halted." if cancel() else "Not complete in the time allowed.")
            return
    emit("note", "Looking for a smaller wheel . . .")
    locks = list(locked)
    wheel = shrink(
        parameters, tickets, seconds, rng, cancel, lambda smaller: send(smaller, locks, 0), locks,
        FAILURES_ALLOWED,
    )
    emit("note", "Process Halted." if cancel() else f"No smaller wheel found: {len(wheel)} lines.")


def _stop_reached(options: GenerateOptions, engine: CoverageEngine, ticket_count: int) -> bool:
    if options.stop_mode in (STOP_AT_REQUIRED_COVER, STOP_AT_EITHER):
        if options.required_cover <= engine.covered_percent:
            return True
    if options.stop_mode in (STOP_AT_MAX_TICKETS, STOP_AT_EITHER):
        if options.max_tickets <= ticket_count:
            return True
    return False


def generate(
    parameters: tuple[int, int, int, int],
    tickets: list[Ticket],
    locked: list[bool],
    options: GenerateOptions,
    emit: Emit,
    cancel: CancelCheck,
    rng: Optional[np.random.Generator] = None,
) -> None:
    """Add tickets to the cover until the stop condition is met.

    Full search picks, each round, the first ticket (in numerical order)
    that covers the most still-uncovered hit combinations.  Timed random
    search picks the best of the random tickets it can score in the time
    allowed per ticket.
    """
    pool, pick, match, hits = parameters
    rng = rng or np.random.default_rng()
    engine = build_engine(parameters, tickets)
    # With match == hits the original keeps adding its last pick even when
    # nothing new is covered (so "up to max tickets" is always honoured).
    keeps_last_pick = options.method == METHOD_TIMED_RANDOM or match == hits
    optimize_above = pool // pick + 1
    last_pick: Ticket = tuple(range(pick))

    while True:
        emit("status", engine.uncovered, engine.covered_percent)
        if _stop_reached(options, engine, len(tickets)) or cancel():
            return
        if options.method == METHOD_FULL_SEARCH:
            found, _ = engine.best_ticket(cancel, lambda fraction: emit("progress", fraction))
            sampled = comb(pool, pick)
        else:
            found, _, sampled = engine.best_random_ticket(options.seconds, rng, cancel)
        if cancel():
            return
        emit("sampled", sampled)
        if found is not None:
            last_pick = found
        elif not keeps_last_pick:
            return
        engine.add_ticket(last_pick)
        tickets.append(last_pick)
        locked.append(False)
        emit("ticket", last_pick)
        if options.auto_optimize and len(tickets) > optimize_above:
            emit("status", engine.uncovered, engine.covered_percent)
            optimize(engine, tickets, locked, emit, cancel, rng)
