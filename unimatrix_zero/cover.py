"""The cover (wheel) document: parameters, tickets, locks and the text file format."""

from __future__ import annotations

import codecs
import random
from dataclasses import dataclass, field
from math import comb
from typing import Iterable, Optional, Sequence

from .engine import (
    MAX_HITS,
    MAX_MATCH,
    MAX_PICK,
    MAX_POOL,
    MIN_HITS,
    MIN_MATCH,
    MIN_PICK,
)

DEFAULT_NAME = "Untitled Cover.txt"
LOCK_MARKER = "<<"
USER_DATA_START = "#START_USER_DATA"
USER_DATA_END = "#END_USER_DATA"
Ticket = tuple[int, ...]


class CoverError(Exception):
    """A rule of the cover document was broken (bad line, bad parameters...)."""


@dataclass
class TestResult:
    """Outcome of a coverage test, formatted the way the program displays it."""

    total: int
    uncovered: int

    @property
    def covered(self) -> int:
        return self.total - self.uncovered

    @property
    def covered_percent(self) -> float:
        return self.covered / self.total * 100.0 if self.total else 0.0

    @property
    def uncovered_percent(self) -> float:
        return self.uncovered / self.total * 100.0 if self.total else 0.0


def format_count(value: int) -> str:
    return f"{value:,}"


def format_percent(value: float) -> str:
    return f"{value:.5f}"


def parse_ticket_text(text: str, pick: Optional[int] = None) -> Ticket:
    """Parse one line of numbers (1-based) into a sorted zero-based ticket."""
    try:
        numbers = [int(token) for token in text.replace(",", " ").split()]
    except ValueError:
        raise CoverError("Line is not valid.") from None
    if not numbers:
        raise CoverError("Line is not valid.")
    if any(not (1 <= number <= MAX_POOL) for number in numbers):
        raise CoverError("One or more numbers are out of range.")
    if len(set(numbers)) != len(numbers):
        raise CoverError("Line has duplicate numbers.")
    if not (MIN_PICK <= len(numbers) <= MAX_PICK):
        raise CoverError(f"A line must have between {MIN_PICK} and {MAX_PICK} numbers.")
    if pick is not None and len(numbers) != pick:
        raise CoverError("Line does not have the right number of numbers.")
    return tuple(sorted(number - 1 for number in numbers))


def parse_cover_text(text: str, bar_is_comment: bool = False) -> tuple[list[Ticket], list[bool]]:
    """Parse the text file format into (tickets, locked flags).

    ';' starts a comment, a line carrying '<<' is locked, and the block
    between #START_USER_DATA and #END_USER_DATA (own numbers) is skipped.
    """
    tickets: list[Ticket] = []
    locked: list[bool] = []
    pick: Optional[int] = None
    # The editor reads legacy files as Latin-1, while pasted text is Unicode.
    for prefix in ("\ufeff", codecs.BOM_UTF8.decode("latin-1")):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    in_user_data = False
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(";", 1)[0]
        if bar_is_comment:
            line = line.split("|", 1)[0]
        stripped = line.strip()
        if stripped.startswith(USER_DATA_START):
            in_user_data = True
            continue
        if stripped.startswith(USER_DATA_END):
            in_user_data = False
            continue
        if in_user_data or not stripped:
            continue
        is_locked = LOCK_MARKER in stripped
        stripped = stripped.replace(LOCK_MARKER, " ")
        if not any(character.isdigit() for character in stripped):
            continue
        try:
            ticket = parse_ticket_text(stripped, pick)
        except CoverError as error:
            raise CoverError(f"Line {line_number}: {error}") from None
        pick = len(ticket)
        tickets.append(ticket)
        locked.append(is_locked)
    return tickets, locked


@dataclass
class Cover:
    """Cover parameters plus the list of tickets (zero-based, sorted numbers)."""

    pool: int = 7
    pick: int = 6
    match: int = 3
    hits: int = 6
    tickets: list[Ticket] = field(default_factory=list)
    locked: list[bool] = field(default_factory=list)
    file_name: str = DEFAULT_NAME
    modified: bool = False

    # ------------------------------------------------------------ parameters

    @property
    def parameters(self) -> tuple[int, int, int, int]:
        return self.pool, self.pick, self.match, self.hits

    @property
    def to_test(self) -> int:
        """Number of hit combinations a test has to examine: C(pool, hits)."""
        return comb(self.pool, self.hits)

    @property
    def highest_number(self) -> int:
        """Highest one-based number used by any ticket (0 when empty)."""
        return max((ticket[-1] + 1 for ticket in self.tickets), default=0)

    def _normalise(self) -> None:
        """Pull the other parameters back into range after pick changed."""
        self.match = min(self.match, MAX_MATCH, self.pick)
        self.pool = max(self.pool, self.pick + 1)
        self.hits = min(max(self.hits, self.match), MAX_HITS)
        if self.match == self.pick == self.hits:
            if self.hits < MAX_HITS:
                self.hits += 1
            else:
                self.match -= 1

    def set_pool(self, value: int) -> bool:
        """Pool must exceed pick and hold every number in use."""
        if not (self.pick < value <= MAX_POOL) or value < self.highest_number:
            return False
        self.pool = value
        return True

    def set_pick(self, value: int) -> bool:
        """Pick can only change while the cover has no tickets."""
        if self.tickets or not (MIN_PICK <= value <= MAX_PICK):
            return False
        self.pick = value
        self._normalise()
        return True

    def set_match(self, value: int) -> bool:
        if not (MIN_MATCH <= value <= MAX_MATCH):
            return False
        if value > self.hits or value > self.pick or (value == self.pick == self.hits):
            return False
        self.match = value
        return True

    def set_hits(self, value: int) -> bool:
        if not (MIN_HITS <= value <= MAX_HITS) or value < self.match:
            return False
        if self.match == self.pick == value:
            return False
        self.hits = value
        return True

    # --------------------------------------------------------------- tickets

    def clear(self) -> None:
        self.tickets.clear()
        self.locked.clear()
        self.modified = False

    def _checked(self, ticket: Sequence[int]) -> Ticket:
        """Validate a ticket against the cover and return it sorted."""
        ticket = tuple(sorted(ticket))
        if len(ticket) != self.pick:
            raise CoverError("Line does not have the right number of numbers.")
        if len(set(ticket)) != len(ticket):
            raise CoverError("Line has duplicate numbers.")
        if ticket[0] < 0 or ticket[-1] >= MAX_POOL:
            raise CoverError("One or more numbers are out of range.")
        return ticket

    def add_ticket(self, ticket: Sequence[int], locked: bool = False) -> None:
        """Append a ticket; the pool grows if the ticket uses a higher number."""
        ticket = self._checked(ticket)
        self.pool = max(self.pool, ticket[-1] + 1)
        self.tickets.append(ticket)
        self.locked.append(locked)
        self.modified = True

    def replace_ticket(self, index: int, ticket: Sequence[int]) -> None:
        if self.locked[index]:
            raise CoverError("This line is locked and cannot be changed.")
        ticket = self._checked(ticket)
        self.pool = max(self.pool, ticket[-1] + 1)
        self.tickets[index] = ticket
        self.modified = True

    def delete_tickets(self, indices: Iterable[int]) -> None:
        for index in sorted(set(indices), reverse=True):
            del self.tickets[index], self.locked[index]
        self.modified = True

    def set_locked(self, indices: Iterable[int], value: bool) -> None:
        for index in indices:
            self.locked[index] = value
        self.modified = True

    def randomize(self, rng: Optional[random.Random] = None) -> None:
        """Relabel every number through a random permutation of the pool."""
        permutation = list(range(self.pool))
        (rng or random).shuffle(permutation)
        self.tickets = [
            tuple(sorted(permutation[number] for number in ticket)) for ticket in self.tickets
        ]
        self.modified = True

    def sort(self, on_last_number: bool = False) -> None:
        """Sort tickets numerically, or on their last number first."""
        key = (lambda pair: pair[0][::-1]) if on_last_number else (lambda pair: pair[0])
        pairs = sorted(zip(self.tickets, self.locked), key=key)
        self.tickets = [ticket for ticket, _ in pairs]
        self.locked = [locked for _, locked in pairs]
        self.modified = True

    def copy_from(self, other: "Cover") -> None:
        """Take over parameters and tickets (used for backup / restore)."""
        self.pool, self.pick, self.match, self.hits = other.parameters
        self.tickets = list(other.tickets)
        self.locked = list(other.locked)
        self.modified = other.modified

    def snapshot(self) -> "Cover":
        backup = Cover(file_name=self.file_name)
        backup.copy_from(self)
        return backup

    # ------------------------------------------------------------- text form

    def to_text(self, indices: Optional[Iterable[int]] = None) -> str:
        """The file / clipboard format: one right-aligned ticket per line."""
        highest = self.highest_number
        width = 1 if highest <= 9 else 2 if highest <= 99 else 3
        rows = range(len(self.tickets)) if indices is None else indices
        lines = []
        for index in rows:
            line = " ".join(f"{number + 1:{width}d}" for number in self.tickets[index])
            if self.locked[index]:
                line += " " + LOCK_MARKER
            lines.append(line)
        return "".join(line + "\r\n" for line in lines)

    def load_text(self, text: str, merge: bool = False, bar_is_comment: bool = False) -> int:
        """Replace (or merge into) the tickets from text; returns tickets read."""
        tickets, locked = parse_cover_text(text, bar_is_comment)
        if not tickets:
            if merge:
                return 0
            raise CoverError("There were errors loading the file - no lines found.")
        pick = len(tickets[0])
        if merge and self.tickets and pick != self.pick:
            raise CoverError("Line does not have the right number of numbers.")
        if not merge:
            self.tickets, self.locked = [], []
            self.pool = 0
        if not self.tickets:
            self.pick = pick
        for ticket, is_locked in zip(tickets, locked):
            self.add_ticket(ticket, is_locked)
        self._normalise()
        self.modified = merge
        return len(tickets)
