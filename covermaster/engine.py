"""Coverage engine for the CoverMaster port.

A cover (lottery wheel) has four parameters:

    pool  (v)  numbers 1..v the tickets are drawn from
    pick  (k)  numbers on each ticket
    match (t)  numbers a ticket must share with the draw to count as a win
    hits  (m)  how many of the drawn numbers are assumed to be in the pool

An m-subset of the pool is *covered* when at least one ticket shares t or
more numbers with it.  The original program tracks, for every s-subset S of
the pool with t <= s < m, how many uncovered m-subsets contain S, and scores
a candidate ticket by inclusion-exclusion over those tables.  This module
does the same with numpy arrays indexed by the colex rank of each subset.

Numbers are zero-based inside the engine (0..v-1), as in the original.
"""

from __future__ import annotations

import itertools
import time
from functools import lru_cache
from math import comb
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

MAX_POOL = 99
# The original stopped at pick 7, match 6 and hits 7.  The engine has no such
# limit, so the ranges are wider here; what is practical is decided by the
# memory check in CoverageEngine.  15 keeps C(99, r) inside 64-bit integers.
MIN_PICK, MAX_PICK = 3, 15
MIN_MATCH, MAX_MATCH = 2, 14
MIN_HITS, MAX_HITS = 2, 15
MAX_SUBSET = max(MAX_PICK, MAX_HITS)

# Rows evaluated per numpy batch when scanning candidate tickets.
BATCH_ROWS = 200_000
# Upper limit for the engine's tables; beyond this generation is refused,
# mirroring the original's "cannot allocate the required memory" failure.
MEMORY_LIMIT_BYTES = 1_500_000_000

# The fast full search keeps every candidate ticket and its current score
# in memory; above this size the search streams through them instead.
CANDIDATE_LIMIT_BYTES = 600_000_000

# An incremental score update costs about this many times more per array
# element than scoring from scratch (it has to sort and rank each ticket).
UPDATE_COST_FACTOR = 8

ALLOCATION_ERROR = (
    "CoverMaster cannot allocate the required memory for these parameters."
)

CancelCheck = Callable[[], bool]


class EngineError(Exception):
    """Raised when the engine cannot handle the requested parameters."""


def _never_cancel() -> bool:
    return False


@lru_cache(maxsize=None)
def _binom_table(max_r: int) -> np.ndarray:
    """binom[x, r] = C(x, r) for x in 0..MAX_POOL and r in 0..max_r."""
    table = np.zeros((MAX_POOL + 1, max_r + 1), dtype=np.int64)
    for x in range(MAX_POOL + 1):
        for r in range(max_r + 1):
            table[x, r] = comb(x, r)
    return table


@lru_cache(maxsize=64)
def comb_index(n: int, r: int) -> np.ndarray:
    """All r-combinations of range(n) in lexicographic order (rows x r)."""
    if r == 0:
        return np.zeros((1, 0), dtype=np.int64)
    rows = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(n), r)),
        dtype=np.int64,
        count=comb(n, r) * r,
    )
    return rows.reshape(-1, r)


def rank_rows(rows: np.ndarray) -> np.ndarray:
    """Colex rank of each sorted row: sum of C(row[i], i + 1)."""
    binom = _binom_table(MAX_SUBSET)
    ranks = np.zeros(rows.shape[0], dtype=np.int64)
    for i in range(rows.shape[1]):
        ranks += binom[rows[:, i], i + 1]
    return ranks


@lru_cache(maxsize=8)
def _colex_master(r: int, max_rows: int) -> tuple[int, np.ndarray]:
    """Colex-ordered r-combinations of range(n) for the largest useful n.

    In colex order the first C(n', r) rows are exactly the r-subsets of
    range(n'), so one table serves every smaller n'.
    """
    n = r
    while n < MAX_POOL and comb(n + 1, r) <= max_rows:
        n += 1
    rows = comb_index(n, r)
    order = np.argsort(rank_rows(rows), kind="stable")
    return n, rows[order].astype(np.uint8)


def _lex_blocks(v: int, k: int, max_rows: int) -> Iterator[np.ndarray]:
    """Yield every k-combination of range(v) in lexicographic order, in blocks."""

    def suffix_block(prefix: tuple[int, ...], start: int, need: int) -> np.ndarray:
        available = v - start
        count = comb(available, need)
        _, master = _colex_master(need, max(max_rows, MAX_POOL))
        # Lexicographic order on x is reverse colex order on y = v - 1 - x.
        suffix = (v - 1) - master[:count][::-1, ::-1].astype(np.int16)
        block = np.empty((count, k), dtype=np.uint8)
        for column, value in enumerate(prefix):
            block[:, column] = value
        block[:, len(prefix):] = suffix
        return block

    def walk(prefix: tuple[int, ...], start: int, need: int) -> Iterator[np.ndarray]:
        if need == 1 or comb(v - start, need) <= max_rows:
            yield suffix_block(prefix, start, need)
            return
        for first in range(start, v - need + 1):
            yield from walk(prefix + (first,), first + 1, need - 1)

    yield from walk((), 0, k)


def lex_batches(v: int, k: int, max_rows: int = BATCH_ROWS) -> Iterator[np.ndarray]:
    """Like _lex_blocks, but small blocks are merged up to roughly max_rows."""
    pending: list[np.ndarray] = []
    pending_rows = 0
    for block in _lex_blocks(v, k, max_rows):
        pending.append(block)
        pending_rows += block.shape[0]
        if pending_rows >= max_rows:
            yield pending[0] if len(pending) == 1 else np.concatenate(pending)
            pending, pending_rows = [], 0
    if pending:
        yield pending[0] if len(pending) == 1 else np.concatenate(pending)


def validate_parameters(v: int, k: int, t: int, m: int) -> None:
    """Raise EngineError unless (v, k, t, m) is a combination the program allows."""
    if not (MIN_PICK <= k <= MAX_PICK):
        raise EngineError("K value is out of range.")
    if not (k < v <= MAX_POOL):
        raise EngineError("Cover parameters are not valid")
    if not (MIN_MATCH <= t <= MAX_MATCH and MIN_HITS <= m <= MAX_HITS):
        raise EngineError("Cover parameters are not valid")
    if t > k or t > m or m > v or (t == k and k == m):
        raise EngineError("Cover parameters are not valid")


class CoverageEngine:
    """Tracks which m-subsets are covered and scores candidate tickets."""

    def __init__(self, v: int, k: int, t: int, m: int, track_tables: bool = True):
        validate_parameters(v, k, t, m)
        self.v, self.k, self.t, self.m = v, k, t, m
        self.total = comb(v, m)
        table_sizes = {s: comb(v, s) for s in range(t, m)} if track_tables else {}
        needed = 3 * self.total + 4 * sum(table_sizes.values())
        if needed > MEMORY_LIMIT_BYTES or self.total >= 2**31:
            raise EngineError(ALLOCATION_ERROR)

        # Every rank used is below self.total, so 32 bits are enough; larger
        # (unused) entries are clipped rather than wrapped.
        self._binom = np.minimum(_binom_table(MAX_SUBSET), 2**31 - 1).astype(np.int32)
        # Number of tickets covering each m-subset, and a 1/0 "uncovered" flag.
        self._count = np.zeros(self.total, dtype=np.uint16)
        self._uncovered_flag = np.ones(self.total, dtype=np.uint8)
        # _tables[s][rank(S)] = uncovered m-subsets containing the s-subset S.
        self._tables = {
            s: np.full(size, comb(v - s, m - s), dtype=np.int32)
            for s, size in table_sizes.items()
        }
        self.track_tables = track_tables
        self.uncovered = self.total
        self.sizes = range(t, min(k, m) + 1)
        # Most m-subsets any single ticket can cover.
        self.max_gain = sum(comb(k, j) * comb(v - k, m - j) for j in self.sizes)
        # State of the fast full search, built on first use (see best_ticket):
        # every candidate ticket in numerical order and, while _scores_exact
        # is set, the gain of each.
        self._candidates: Optional[np.ndarray] = None
        self._scores: Optional[np.ndarray] = None
        self._scores_exact = False
        # Tickets that share at least t numbers with one given m-subset.
        self._tickets_per_subset = sum(
            comb(m, j) * comb(v - m, k - j) for j in self.sizes
        )
        # Rough work, in array elements, of scoring every candidate from scratch.
        self._rescore_cost = comb(v, k) * sum(comb(k, s) * s for s in self.sizes)

    # ------------------------------------------------------------------ state

    @property
    def covered(self) -> int:
        return self.total - self.uncovered

    @property
    def covered_percent(self) -> float:
        return self.covered / self.total * 100.0

    def _hit_rows(self, ticket: Sequence[int]) -> np.ndarray:
        """Sorted rows of every m-subset sharing at least t numbers with ticket."""
        inside_numbers = np.asarray(sorted(ticket), dtype=np.int64)
        member = np.zeros(self.v, dtype=bool)
        member[inside_numbers] = True
        outside_numbers = np.flatnonzero(~member)
        parts = []
        for j in self.sizes:
            rest = self.m - j
            if rest > outside_numbers.size:
                continue
            inside = inside_numbers[comb_index(self.k, j)]
            outside = outside_numbers[comb_index(outside_numbers.size, rest)]
            merged = np.empty((inside.shape[0] * outside.shape[0], self.m), dtype=np.int64)
            merged[:, :j] = np.repeat(inside, outside.shape[0], axis=0)
            merged[:, j:] = np.tile(outside, (inside.shape[0], 1))
            merged.sort(axis=1)
            parts.append(merged)
        if not parts:
            return np.zeros((0, self.m), dtype=np.int64)
        return np.concatenate(parts)

    def _adjust_tables(self, rows: np.ndarray, delta: int) -> None:
        """Add delta to every table entry whose subset lies inside one of rows."""
        if not rows.shape[0]:
            return
        for s, table in self._tables.items():
            patterns = list(itertools.combinations(range(self.m), s))
            ranks = np.concatenate([rank_rows(rows[:, pattern]) for pattern in patterns])
            if ranks.size * 4 >= table.size:
                table += (delta * np.bincount(ranks, minlength=table.size)).astype(np.int32)
            else:
                np.add.at(table, ranks, delta)

    def _tickets_hitting(self, rows: np.ndarray) -> np.ndarray:
        """Positions (in numerical order) of every ticket sharing at least t
        numbers with each of the given m-subsets; one entry per pair."""
        count = rows.shape[0]
        outside_mask = np.ones((count, self.v), dtype=bool)
        outside_mask[np.arange(count)[:, None], rows] = False
        outside_numbers = np.nonzero(outside_mask)[1].reshape(count, self.v - self.m)
        last = comb(self.v, self.k) - 1
        parts = []
        for j in self.sizes:
            rest = self.k - j
            if rest > self.v - self.m:
                continue
            inside = rows[:, comb_index(self.m, j)]
            outside = outside_numbers[:, comb_index(self.v - self.m, rest)]
            merged = np.empty((count, inside.shape[1], outside.shape[1], self.k), dtype=np.int64)
            merged[..., :j] = inside[:, :, None, :]
            merged[..., j:] = outside[:, None, :, :]
            merged = merged.reshape(-1, self.k)
            merged.sort(axis=1)
            # Numerical order is reverse colex order of the mirrored ticket.
            parts.append(last - rank_rows((self.v - 1) - merged[:, ::-1]))
        return np.concatenate(parts)

    def _shift_scores(self, rows: np.ndarray, delta: int) -> None:
        """Keep the remembered ticket scores right after rows changed state.

        Each m-subset that became covered (delta -1) or uncovered (+1) changes
        the gain of exactly the tickets that hit it.  When that is more work
        than scoring everything again, the scores are just marked stale.
        """
        if self._scores is None or not self._scores_exact or not rows.shape[0]:
            return
        update_cost = rows.shape[0] * self._tickets_per_subset * self.k * UPDATE_COST_FACTOR
        if update_cost > self._rescore_cost:
            self._scores_exact = False
            return
        step = max(1, BATCH_ROWS // self._tickets_per_subset)
        for start in range(0, rows.shape[0], step):
            positions = self._tickets_hitting(rows[start:start + step])
            if positions.size * 8 >= self._scores.size:
                self._scores += (
                    delta * np.bincount(positions, minlength=self._scores.size)
                ).astype(np.int32)
            else:
                np.add.at(self._scores, positions, delta)

    def add_ticket(self, ticket: Sequence[int]) -> int:
        """Add a ticket; returns how many m-subsets became covered."""
        rows = self._hit_rows(ticket)
        ranks = rank_rows(rows)
        fresh = self._count[ranks] == 0
        self._count[ranks] += 1
        self._uncovered_flag[ranks[fresh]] = 0
        self._adjust_tables(rows[fresh], -1)
        self._shift_scores(rows[fresh], -1)
        gained = int(fresh.sum())
        self.uncovered -= gained
        return gained

    def remove_ticket(self, ticket: Sequence[int]) -> int:
        """Remove a previously added ticket; returns how many m-subsets it alone covered."""
        rows = self._hit_rows(ticket)
        ranks = rank_rows(rows)
        self._count[ranks] -= 1
        freed = self._count[ranks] == 0
        self._uncovered_flag[ranks[freed]] = 1
        self._adjust_tables(rows[freed], 1)
        self._shift_scores(rows[freed], 1)
        lost = int(freed.sum())
        self.uncovered += lost
        return lost

    # ---------------------------------------------------------------- scoring

    def gains(self, candidates: np.ndarray) -> np.ndarray:
        """Uncovered m-subsets each candidate ticket (sorted rows) would cover.

        gain = sum over s of (-1)^(s-t) * C(s-1, t-1) * sum of table_s over the
        s-subsets of the ticket, where table_m is the uncovered flag itself.
        """
        if not self.track_tables:
            raise EngineError("This engine was created without scoring tables.")
        candidates = np.asarray(candidates)
        rows, k = candidates.shape
        top = max(self.sizes)
        # position_terms[j][p] = C(candidate[j], p + 1): column j at sorted position p.
        position_terms = [
            [self._binom[candidates[:, j], p + 1] for p in range(min(j, top - 1) + 1)]
            for j in range(k)
        ]
        total = np.zeros(rows, dtype=np.int64)
        for s in self.sizes:
            table = self._tables[s] if s < self.m else self._uncovered_flag
            partial = np.zeros(rows, dtype=np.int64)
            for pattern in itertools.combinations(range(k), s):
                ranks = position_terms[pattern[0]][0]
                for position in range(1, s):
                    ranks = ranks + position_terms[pattern[position]][position]
                partial += table[ranks]
            coefficient = comb(s - 1, self.t - 1) * (1 if (s - self.t) % 2 == 0 else -1)
            total += coefficient * partial
        return total

    def gain(self, ticket: Sequence[int]) -> int:
        row = np.asarray(sorted(ticket), dtype=np.uint8).reshape(1, -1)
        return int(self.gains(row)[0])

    def best_ticket(
        self,
        cancel: CancelCheck = _never_cancel,
        progress: Optional[Callable[[float], None]] = None,
    ) -> tuple[Optional[tuple[int, ...]], int]:
        """Full search: the lexicographically first ticket with the largest gain.

        Returns (None, 0) when no ticket covers anything new or on cancel.
        """
        candidates_total = comb(self.v, self.k)
        if candidates_total * (self.k + 5) <= CANDIDATE_LIMIT_BYTES:
            return self._best_ticket_tracked(cancel, progress)
        return self._best_ticket_streaming(cancel, progress)

    def _best_ticket_streaming(
        self, cancel: CancelCheck, progress: Optional[Callable[[float], None]]
    ) -> tuple[Optional[tuple[int, ...]], int]:
        """Score every candidate ticket, batch by batch, keeping nothing."""
        best: Optional[tuple[int, ...]] = None
        best_gain = 0
        candidates_total = comb(self.v, self.k)
        done = 0
        for batch in lex_batches(self.v, self.k):
            if cancel():
                return None, 0
            scores = self.gains(batch)
            index = int(scores.argmax())
            if scores[index] > best_gain:
                best_gain = int(scores[index])
                best = tuple(int(x) for x in batch[index])
                if best_gain == self.max_gain:
                    break
            done += batch.shape[0]
            if progress:
                progress(done / candidates_total)
        return best, best_gain

    def _best_ticket_tracked(
        self, cancel: CancelCheck, progress: Optional[Callable[[float], None]]
    ) -> tuple[Optional[tuple[int, ...]], int]:
        """Same answer as the streaming search, from remembered scores.

        The gain of every candidate is kept between rounds and adjusted as
        tickets are added (see _shift_scores), so a round is usually just a
        search for the first maximum.  Stale scores are recomputed first.
        """
        if self._candidates is None:
            self._candidates = np.empty((comb(self.v, self.k), self.k), dtype=np.uint8)
            filled = 0
            for batch in lex_batches(self.v, self.k):
                self._candidates[filled:filled + batch.shape[0]] = batch
                filled += batch.shape[0]
        candidates = self._candidates
        if self._scores is None:
            self._scores = np.full(candidates.shape[0], self.max_gain, dtype=np.int32)
            # On an empty cover every ticket really does gain max_gain.
            self._scores_exact = self.uncovered == self.total
        scores = self._scores
        if not self._scores_exact:
            for start in range(0, candidates.shape[0], BATCH_ROWS):
                if cancel():
                    return None, 0
                batch_scores = self.gains(candidates[start:start + BATCH_ROWS])
                scores[start:start + BATCH_ROWS] = batch_scores
                top = int(batch_scores.argmax())
                if batch_scores[top] == self.max_gain:
                    # Nothing later can beat it; the rest stays stale.
                    return tuple(int(x) for x in candidates[start + top]), self.max_gain
                if progress:
                    progress(min(1.0, (start + BATCH_ROWS) / candidates.shape[0]))
            self._scores_exact = True
        best_index = int(scores.argmax())
        if scores[best_index] == 0:
            return None, 0
        return tuple(int(x) for x in candidates[best_index]), int(scores[best_index])

    def random_tickets(self, rng: np.random.Generator, rows: int) -> np.ndarray:
        """rows random tickets, each k distinct sorted numbers from the pool."""
        keys = rng.random((rows, self.v))
        picks = np.argpartition(keys, self.k - 1, axis=1)[:, : self.k]
        return np.sort(picks, axis=1).astype(np.uint8)

    def best_random_ticket(
        self,
        seconds: float,
        rng: np.random.Generator,
        cancel: CancelCheck = _never_cancel,
    ) -> tuple[Optional[tuple[int, ...]], int, int]:
        """Timed random search: best of the tickets sampled within the time limit.

        Returns (ticket or None, gain, tickets sampled).
        """
        best: Optional[tuple[int, ...]] = None
        best_gain = 0
        sampled = 0
        batch_rows = int(min(20_000, max(64, comb(self.v, self.k))))
        deadline = time.monotonic() + seconds
        while True:
            batch = self.random_tickets(rng, batch_rows)
            scores = self.gains(batch)
            index = int(scores.argmax())
            if scores[index] > best_gain:
                best_gain = int(scores[index])
                best = tuple(int(x) for x in batch[index])
            sampled += batch_rows
            if cancel() or time.monotonic() >= deadline:
                return best, best_gain, sampled


def count_uncovered_streaming(
    v: int,
    t: int,
    m: int,
    tickets: Sequence[Sequence[int]],
    cancel: CancelCheck = _never_cancel,
    progress: Optional[Callable[[float], None]] = None,
) -> Optional[int]:
    """Count uncovered m-subsets without storing them (used for huge pools).

    Marks every t-subset contained in a ticket, then walks all m-subsets and
    counts those with no marked t-subset.  Returns None if cancelled.
    """
    marked = np.zeros(comb(v, t), dtype=np.uint8)
    for ticket in tickets:
        numbers = np.asarray(sorted(ticket), dtype=np.int64)
        if numbers.size >= t:
            marked[rank_rows(numbers[comb_index(numbers.size, t)])] = 1
    patterns = list(itertools.combinations(range(m), t))
    total = comb(v, m)
    uncovered = 0
    done = 0
    for batch in lex_batches(v, m):
        if cancel():
            return None
        hit = np.zeros(batch.shape[0], dtype=bool)
        for pattern in patterns:
            hit |= marked[rank_rows(batch[:, pattern])] != 0
        uncovered += int(batch.shape[0] - hit.sum())
        done += batch.shape[0]
        if progress:
            progress(done / total)
    return uncovered


def count_uncovered(
    v: int,
    k: int,
    t: int,
    m: int,
    tickets: Sequence[Sequence[int]],
    cancel: CancelCheck = _never_cancel,
    progress: Optional[Callable[[float], None]] = None,
) -> Optional[int]:
    """Uncovered m-subsets for the given tickets, or None if cancelled."""
    try:
        engine = CoverageEngine(v, k, t, m, track_tables=False)
    except EngineError as error:
        if str(error) != ALLOCATION_ERROR:
            raise
        return count_uncovered_streaming(v, t, m, tickets, cancel, progress)
    for index, ticket in enumerate(tickets):
        if cancel():
            return None
        engine.add_ticket(ticket)
        if progress:
            progress((index + 1) / len(tickets))
    return engine.uncovered
