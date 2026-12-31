"""Coverage engine of Unimatrix Zero.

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
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from math import comb
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from . import kernel

MAX_POOL = 99
# The original stopped at pick 7, match 6 and hits 7.  The engine has no such
# limit, so the ranges are wider here; what is practical is decided by the
# memory check in CoverageEngine.  Picked goes up to 20; counts too large
# for 64-bit integers are capped in _binom_table, and belong only to wheels
# the memory check refuses anyway.
# A line of two numbers is the shortest there is a wheel for (see paired_lines).
MIN_PICK, MAX_PICK = 2, 15
MIN_MATCH, MAX_MATCH = 2, 14
MIN_HITS, MAX_HITS = 2, 20
MAX_SUBSET = max(MAX_PICK, MAX_HITS)

# Score with the compiled routines in kernel.py when numba is installed;
# otherwise (or when this is switched off) with numpy on several threads.
USE_KERNEL = kernel.available

# Rows evaluated per numpy batch when scanning candidate tickets.
BATCH_ROWS = 200_000
# Rows per scoring task in the fast full search (small enough to stay in the
# processor cache) and the number of threads those tasks are spread over.
SCORE_ROWS = 65_536
SCORE_THREADS = max(1, min(8, os.cpu_count() or 1))
# Ranks worked out per array step when scoring (patterns x tickets).
PATTERN_CELLS = 250_000
# The remembered scores are kept in blocks of this many candidates.  The
# fast full search knows the highest score in each block and only reads
# the blocks that could hold the next ticket.
SCAN_ROWS = 1_000_000
# Best candidates of one search that are scored first in the next one, in
# total and taken from each scoring task.
LEADER_ROWS = 4_096
LEADERS_PER_TASK = 256


def physical_memory() -> int:
    """Bytes of memory the machine has (no more than a container it runs in
    is allowed), or 0 where that cannot be found out."""
    found = 0
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong)
                    for name in ("physical", "free", "page", "page_free", "virtual", "virtual_free", "extended")
                ]

            status = Status()
            status.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                found = int(status.physical)
        else:
            found = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return 0
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(name) as file:
                found = min(found, int(file.read()))
        except (OSError, ValueError):
            pass                                 # no limit set, or not a container
    return max(0, found)


# The machine's memory is shared out: so much of it for the engine's tables
# and so much for the remembered scores, which leaves a quarter for the
# system and for what a search works with.  Never less than the limits the
# program had when they were fixed, whatever the machine.
PHYSICAL_MEMORY = physical_memory()
TABLE_SHARE = 0.45
SCORE_SHARE = 0.30

# Upper limit for the engine's tables; beyond this generation is refused,
# mirroring the original's "cannot allocate the required memory" failure.
MEMORY_LIMIT_BYTES = max(1_500_000_000, int(PHYSICAL_MEMORY * TABLE_SHARE))

# The fast full search keeps a score for every candidate ticket in memory;
# above this size the search streams through the candidates instead.
CANDIDATE_LIMIT_BYTES = max(3_000_000_000, int(PHYSICAL_MEMORY * SCORE_SHARE))

# An incremental score update costs about this many times more per array
# element than scoring from scratch (it has to sort and rank each ticket,
# and scoring runs on several threads).
UPDATE_COST_FACTOR = 12 * min(SCORE_THREADS, 4)
# Whole-array passes a search makes over the scores besides any scoring.
SEARCH_PASSES = 8

ALLOCATION_ERROR = "This wheel is too large: it needs more memory than this machine can give it."

CancelCheck = Callable[[], bool]


class EngineError(Exception):
    """Raised when the engine cannot handle the requested parameters."""


def _never_cancel() -> bool:
    return False


# Integer types the coverage tables are stored in, narrowest first.
TABLE_TYPES = (np.int8, np.int16, np.int32)


def _smallest_int(largest: int, at_least: type = np.int8) -> type:
    """Smallest of TABLE_TYPES, from at_least up, that holds largest."""
    for candidate in TABLE_TYPES:
        if np.dtype(candidate).itemsize >= np.dtype(at_least).itemsize and largest <= np.iinfo(candidate).max:
            return candidate
    raise EngineError(ALLOCATION_ERROR)


@lru_cache(maxsize=None)
def _score_pool() -> ThreadPoolExecutor:
    """Threads shared by every engine for scoring candidates in parallel."""
    return ThreadPoolExecutor(max_workers=SCORE_THREADS, thread_name_prefix="score")


@lru_cache(maxsize=None)
def _binom_table(max_r: int) -> np.ndarray:
    """binom[x, r] = C(x, r) for x in 0..MAX_POOL and r in 0..max_r, capped
    at the largest 64-bit integer (C(99, 17) and beyond do not fit)."""
    table = np.zeros((MAX_POOL + 1, max_r + 1), dtype=np.int64)
    largest = int(np.iinfo(np.int64).max)
    for x in range(MAX_POOL + 1):
        for r in range(max_r + 1):
            table[x, r] = min(comb(x, r), largest)
    return table


@lru_cache(maxsize=64)
def _pattern_levels(columns: int, lowest: int, top: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """How to build every choice of 1..top out of `columns` columns, level by level.

    levels[size - 1] = (parent, column): pattern i of that size is pattern
    parent[i] of the size before with column[i] added after it.  Columns
    too late for the pattern to still grow to `lowest` are left out.
    """
    levels = []
    last_columns: list[int] = []
    for size in range(1, top + 1):
        limit = columns - max(0, lowest - size)
        if size == 1:
            pairs = [(0, column) for column in range(limit)]
        else:
            pairs = [
                (index, column)
                for index, last in enumerate(last_columns)
                for column in range(last + 1, limit)
            ]
        parent = np.array([index for index, _ in pairs], dtype=np.intp)
        column = np.array([column for _, column in pairs], dtype=np.intp)
        levels.append((parent, column))
        last_columns = column.tolist()
    return levels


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


# Draws taken as covered before any line is added, for the wheels named (see given_cover).
_GIVEN: dict[tuple[int, int, int, int], np.ndarray] = {}


@contextmanager
def given_cover(v: int, k: int, t: int, m: int, covered: np.ndarray) -> Iterator[None]:
    """While this is open, every engine made for the wheel (v, k, t, m) starts with some
    draws covered already: `covered` says which, true or false for every draw by its
    rank (see rank_rows).  A search then looks for lines that cover the rest, which is
    how a wheel is made that only has to finish what other lines have begun (see
    layers.py); minimum_lines counts the draws that are left.  Not to be nested for the
    same wheel."""
    key = (v, k, t, m)
    covered = np.asarray(covered, dtype=bool)
    if covered.shape != (comb(v, m),):
        raise EngineError("The draws covered already do not match the wheel.")
    _GIVEN[key] = covered
    try:
        yield
    finally:
        _GIVEN.pop(key, None)


def minimum_lines(v: int, k: int, t: int, m: int) -> int:
    """A number of tickets no cover with these parameters can go below.

    One ticket covers at most a fixed share of the m-subsets, which gives a
    counting bound.  When t == m the cover is a covering design, and the
    Schoenheim bound applies as well; it is usually the stronger one.  With
    two numbers to a line and both of them wanted (k == t == 2) the fewest
    there can be is known exactly (see paired_lines).
    """
    one_ticket = sum(comb(k, j) * comb(v - k, m - j) for j in range(t, min(k, m) + 1))
    given = _GIVEN.get((v, k, t, m))
    if given is not None:
        # Only the draws not covered already count (see given_cover).
        return -(-(given.size - int(np.count_nonzero(given))) // one_ticket)
    if k == t == 2:
        return sum(comb(size, 2) for size in _group_sizes(v, m - 1))
    bound = -(-comb(v, m) // one_ticket)
    if t == m:
        schoenheim = 1
        for i in range(t - 1, -1, -1):
            schoenheim = -(-(v - i) * schoenheim // (k - i))
        bound = max(bound, schoenheim)
    return bound


def separate_lines(v: int, k: int, t: int, m: int) -> Optional[list[tuple[int, ...]]]:
    """The smallest wheel there can be, where lines with no number in common
    make one: 0..k-1, k..2k-1 and so on (zero-based), or None.

    With n such lines only v - n * k numbers are on no line, so at least
    m - (v - n * k) of the numbers picked are on the lines; when that is more
    than n * (t - 1), one line has t of them.  The lines are given only when n
    is minimum_lines, which no wheel can go below.
    """
    count = minimum_lines(v, k, t, m)
    if count * k > v or m - (v - count * k) <= count * (t - 1):
        return None
    return [tuple(range(at * k, (at + 1) * k)) for at in range(count)]


def _group_sizes(v: int, groups: int) -> list[int]:
    """The sizes of `groups` groups of v numbers, as near to equal as can be:
    the larger ones first."""
    size, over = divmod(v, groups)
    return [size + 1] * over + [size] * (groups - over)


def paired_lines(v: int, k: int, t: int, m: int) -> Optional[list[tuple[int, ...]]]:
    """The smallest wheel there can be where a line is two numbers and both are
    wanted (k == t == 2): every pair of numbers within each of m - 1 groups of
    the numbers, the groups as near to equal as can be (zero-based), or None
    for any other wheel.

    Of m numbers picked, two are in the same group, and those two are a line.
    No wheel has fewer lines: among the pairs that are not lines there can be
    no m numbers with every pair of them, and Turan's theorem gives the most
    pairs there can be like that -- those between m - 1 groups as near to
    equal as can be, which leaves the pairs within them as the lines.
    """
    if not k == t == 2:
        return None
    lines: list[tuple[int, ...]] = []
    first = 0
    for size in _group_sizes(v, m - 1):
        lines.extend(itertools.combinations(range(first, first + size), 2))
        first += size
    return lines


def proven_wheel(v: int, k: int, t: int, m: int) -> Optional[tuple[list[tuple[int, ...]], str]]:
    """A complete wheel that no wheel can be smaller than, where one is known
    (separate_lines, then paired_lines), and what its lines are in words, to
    follow the number of them; None where none is known."""
    lines = separate_lines(v, k, t, m)
    if lines is not None:
        return lines, " with no number in common"
    lines = paired_lines(v, k, t, m)
    if lines is not None:
        return lines, f", every two numbers within each of {m - 1} groups of the numbers"
    return None


def validate_parameters(v: int, k: int, t: int, m: int) -> None:
    """Raise EngineError unless (v, k, t, m) is a combination the program allows.

    The messages use the words the user sees: range (v), line length (k),
    guarantee (t) and picked (m).
    """
    rules = [
        (MIN_PICK <= k <= MAX_PICK, f"Line length must be between {MIN_PICK} and {MAX_PICK}."),
        (k < v <= MAX_POOL, f"Range must be more than the line length and at most {MAX_POOL}."),
        (MIN_MATCH <= t <= MAX_MATCH, f"Guarantee must be between {MIN_MATCH} and {MAX_MATCH}."),
        (MIN_HITS <= m <= MAX_HITS, f"Picked must be between {MIN_HITS} and {MAX_HITS}."),
        (t <= k, "Guarantee cannot be more than the line length."),
        (t <= m, "Guarantee cannot be more than the numbers picked."),
        (m <= v, "Picked cannot be more than the range."),
        (not t == k == m, "Line length, picked and guarantee cannot all be the same."),
    ]
    for allowed, message in rules:
        if not allowed:
            raise EngineError(message)


def fits_in_memory(v: int, k: int, t: int, m: int, track_tables: bool = True) -> bool:
    """Whether a CoverageEngine can be made for the wheel: a count is kept for every
    draw, and (with track_tables) a table for every subset size a ticket is scored by."""
    total = comb(v, m)
    tables = sum(comb(v, s) for s in range(t, min(k, m - 1) + 1)) if track_tables else 0
    return 3 * total + 4 * tables <= MEMORY_LIMIT_BYTES and total < 2**31


class CoverageEngine:
    """Tracks which m-subsets are covered and scores candidate tickets."""

    def __init__(self, v: int, k: int, t: int, m: int, track_tables: bool = True):
        validate_parameters(v, k, t, m)
        self.v, self.k, self.t, self.m = v, k, t, m
        self.total = comb(v, m)
        # A table is kept for every subset size a ticket is scored by (see
        # gains): none is larger than the ticket, so none is kept above k.
        self._top_table = min(k, m - 1)
        table_sizes = (
            {s: comb(v, s) for s in range(t, self._top_table + 1)} if track_tables else {}
        )
        if not fits_in_memory(v, k, t, m, track_tables):
            raise EngineError(ALLOCATION_ERROR)

        # Every rank used is below self.total, so 32 bits are enough; larger
        # (unused) entries are clipped rather than wrapped.
        self._binom = np.minimum(_binom_table(MAX_SUBSET), 2**31 - 1).astype(np.int32)
        # Number of tickets covering each m-subset.
        self._count = np.zeros(self.total, dtype=np.uint16)
        # _tables[s][rank(S)] = uncovered m-subsets containing the s-subset S,
        # for s < m; for s = m it is the 1/0 "uncovered" flag of each m-subset.
        # Each table starts at its largest value, C(v - s, m - s), and is
        # stored in the smallest integer type that holds it: scoring is
        # limited by how much of the tables fits in the processor cache.
        # Tables of the same type share one array (_table_store), which is
        # the form the compiled scoring routines take them in.
        largest = {s: comb(v - s, m - s) for s in table_sizes}
        largest[m] = 1
        lengths = {**table_sizes, m: self.total}
        types = {s: _smallest_int(value) for s, value in largest.items()}
        self._table_store = {}
        self._table_width = np.zeros(m + 1, dtype=np.int64)
        self._table_offset = np.zeros(m + 1, dtype=np.int64)
        tables = {}
        for width, kind in enumerate(TABLE_TYPES):
            sizes_of_kind = [s for s in sorted(types) if types[s] is kind]
            store = np.empty(sum(lengths[s] for s in sizes_of_kind), dtype=kind)
            offset = 0
            for s in sizes_of_kind:
                tables[s] = store[offset:offset + lengths[s]]
                tables[s][:] = largest[s]
                self._table_width[s], self._table_offset[s] = width, offset
                offset += lengths[s]
            self._table_store[kind] = store
        self._uncovered_flag = tables.pop(m)
        self._tables = tables
        self.track_tables = track_tables
        self.uncovered = self.total
        self.sizes = range(t, min(k, m) + 1)
        # _weights[s]: what the sum of table_s over a ticket's s-subsets counts
        # for in its gain (inclusion-exclusion; see gains).
        self._weights = np.zeros(m + 1, dtype=np.int64)
        for s in self.sizes:
            self._weights[s] = comb(s - 1, t - 1) * (1 if (s - t) % 2 == 0 else -1)
        # Most m-subsets any single ticket can cover.
        self.max_gain = sum(comb(k, j) * comb(v - k, m - j) for j in self.sizes)
        # State of the fast full search, built on first use (see best_ticket):
        # a score for every candidate ticket, by position in numerical order.
        # While _scores_exact is set each score is the candidate's gain;
        # otherwise it is an upper limit on the gain.  _leaders holds the
        # positions of the best candidates the last search came across.
        self._candidate_count = comb(v, k)
        self._score_type = _smallest_int(self.max_gain, at_least=np.int16)
        # _block_limits[b] is at least the highest score in block b of the
        # scores, where a block is _block_rows candidates.
        self._scores: Optional[np.ndarray] = None
        self._scores_exact = False
        self._block_limits: Optional[np.ndarray] = None
        self._block_rows = SCAN_ROWS
        self._leaders = np.zeros(0, dtype=np.int64)
        self._round_leaders: list[tuple[np.ndarray, np.ndarray]] = []
        # Tickets that share at least t numbers with one given m-subset.
        self._tickets_per_subset = sum(
            comb(m, j) * comb(v - m, k - j) for j in self.sizes
        )
        # Rough work, in array elements, of scoring one candidate from scratch,
        # and how many candidates the last search with inexact scores had to
        # score (every one, until a search has shown otherwise).
        self._score_cost = sum(comb(k, s) * s for s in self.sizes)
        self._rescored = self._candidate_count
        # Draws that count as covered from the start (see given_cover): each as if one
        # line that is never taken out covered it.
        given = _GIVEN.get((v, k, t, m))
        if given is not None and given.any():
            self._count[given] = 1
            self._uncovered_flag[given] = 0
            self.uncovered -= int(np.count_nonzero(given))
            if self._tables:
                for batch in lex_batches(v, m):
                    self._adjust_tables(batch[given[rank_rows(batch)]], -1)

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

    def _pattern_ranks(
        self, rows: np.ndarray, lowest: int, top: int
    ) -> Iterator[tuple[int, np.ndarray]]:
        """For each size from lowest to top, the colex ranks of every choice
        of that many columns: ranks[pattern, row].

        A pattern's rank is its prefix's rank plus one term, C(number, size),
        so each size is built from the one before in a few large array
        steps.  Large steps matter: they are what lets several threads
        score at the same time.
        """
        by_column = np.ascontiguousarray(rows.T)
        ranks: Optional[np.ndarray] = None
        levels = _pattern_levels(rows.shape[1], lowest, top)
        for size, (parent, column) in enumerate(levels, start=1):
            terms = self._binom[by_column, size]
            if ranks is None:
                ranks = terms[column]
            else:
                ranks = ranks[parent]
                ranks += terms[column]
            if size >= lowest:
                yield size, ranks

    def _pattern_step(self, columns: int, lowest: int, top: int) -> int:
        """Rows to rank at a time so the rank arrays stay near PATTERN_CELLS."""
        widest = max(column.size for _, column in _pattern_levels(columns, lowest, top))
        return max(1, PATTERN_CELLS // widest)

    def _adjust_tables(self, rows: np.ndarray, delta: int) -> None:
        """Add delta to every table entry whose subset lies inside one of rows."""
        if not rows.shape[0] or not self._tables:
            return
        if USE_KERNEL:
            binom, widths, offsets, _, *stores = self._kernel_tables()
            kernel.adjust_tables(
                np.ascontiguousarray(rows, dtype=np.int64), delta, self.t, self._top_table,
                binom, widths, offsets, *stores,
            )
            return
        step = self._pattern_step(self.m, self.t, self._top_table)
        for start in range(0, rows.shape[0], step):
            for size, ranks in self._pattern_ranks(rows[start:start + step], self.t, self._top_table):
                table = self._tables[size]
                if ranks.size * 4 >= table.size:
                    counts = np.bincount(ranks.ravel(), minlength=table.size)
                    table += (delta * counts).astype(table.dtype)
                else:
                    np.add.at(table, ranks.ravel(), delta)

    def _tickets_hitting(self, rows: np.ndarray) -> np.ndarray:
        """Positions (in numerical order) of every ticket sharing at least t
        numbers with each of the given m-subsets; one entry per pair."""
        count = rows.shape[0]
        outside_mask = np.ones((count, self.v), dtype=bool)
        outside_mask[np.arange(count)[:, None], rows] = False
        outside_numbers = np.nonzero(outside_mask)[1].reshape(count, self.v - self.m)
        last = self._candidate_count - 1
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
        than the next search is expected to need without it, the scores are
        left inexact: after a ticket was added they can only be too high, so
        they stay as upper limits; after a removal they are worthless and
        are dropped.
        """
        if self._scores is None or not rows.shape[0]:
            return
        update_cost = rows.shape[0] * self._tickets_per_subset * self.k * UPDATE_COST_FACTOR
        search_cost = self._rescored * self._score_cost + self._scores.size * SEARCH_PASSES
        if update_cost > search_cost:
            if delta < 0:
                self._scores_exact = False
            else:
                self._scores = None
            return
        if delta > 0:
            # Scores are about to rise; max_gain is the only limit still known.
            self._block_limits[:] = self.max_gain
        step = max(1, BATCH_ROWS // self._tickets_per_subset)
        for start in range(0, rows.shape[0], step):
            positions = self._tickets_hitting(rows[start:start + step])
            if positions.size * 8 >= self._scores.size:
                self._scores += (
                    delta * np.bincount(positions, minlength=self._scores.size)
                ).astype(self._scores.dtype)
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

    # -------------------------------------------------------------- exchanges
    # Used by the annealing optimizer, which swaps tickets far too often to
    # work the hit rows out every time: it keeps the ranks and passes them in.

    def hit_ranks(self, ticket: Sequence[int]) -> np.ndarray:
        """Ranks of every m-subset sharing at least t numbers with ticket."""
        return rank_rows(self._hit_rows(ticket))

    def exchange_change(self, old_ranks: np.ndarray, new_ranks: np.ndarray) -> int:
        """How the uncovered count would change if the ticket with old_ranks
        were replaced by one with new_ranks.  Nothing is changed."""
        count = self._count
        count[old_ranks] -= 1
        lost = np.count_nonzero(count[old_ranks] == 0)
        gained = np.count_nonzero(count[new_ranks] == 0)
        count[old_ranks] += 1
        return int(lost) - int(gained)

    def exchange(self, old_ranks: np.ndarray, new_ranks: np.ndarray) -> None:
        """Replace the ticket with old_ranks by one with new_ranks.

        Only for engines without scoring tables, which this does not update.
        """
        if self.track_tables:
            raise EngineError("Exchanges need an engine created without scoring tables.")
        count = self._count
        count[old_ranks] -= 1
        freed = old_ranks[count[old_ranks] == 0]
        self._uncovered_flag[freed] = 1
        fresh = new_ranks[count[new_ranks] == 0]
        count[new_ranks] += 1
        self._uncovered_flag[fresh] = 0
        self.uncovered += freed.size - fresh.size

    # ---------------------------------------------------------------- scoring

    def gains(self, candidates: np.ndarray) -> np.ndarray:
        """Uncovered m-subsets each candidate ticket (sorted rows) would cover.

        gain = sum over s of (-1)^(s-t) * C(s-1, t-1) * sum of table_s over the
        s-subsets of the ticket, where table_m is the uncovered flag itself.
        """
        if not self.track_tables:
            raise EngineError("This engine was created without scoring tables.")
        candidates = np.asarray(candidates)
        lowest, top = min(self.sizes), max(self.sizes)
        total = np.zeros(candidates.shape[0], dtype=np.int64)
        if USE_KERNEL:
            rows = np.ascontiguousarray(candidates, dtype=np.uint8)
            kernel.gains_of_rows(rows, lowest, top, *self._kernel_tables(), total)
            return total
        tables = {s: self._tables[s] if s < self.m else self._uncovered_flag for s in self.sizes}
        coefficients = {s: int(self._weights[s]) for s in self.sizes}
        step = self._pattern_step(candidates.shape[1], lowest, top)
        for start in range(0, candidates.shape[0], step):
            part = total[start:start + step]
            for size, ranks in self._pattern_ranks(candidates[start:start + step], lowest, top):
                part += coefficients[size] * tables[size][ranks].sum(axis=0, dtype=np.int64)
        return total

    def _kernel_tables(self) -> tuple:
        """The table arguments shared by the compiled scoring routines."""
        return (
            _binom_table(MAX_SUBSET), self._table_width, self._table_offset, self._weights,
            *(self._table_store[kind] for kind in TABLE_TYPES),
        )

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
        score_bytes = self._candidate_count * np.dtype(self._score_type).itemsize
        if self._scores is None and score_bytes <= CANDIDATE_LIMIT_BYTES:
            try:
                # No ticket can gain more than max_gain, and on an empty cover
                # every ticket really does.
                self._scores = np.full(self._candidate_count, self.max_gain, self._score_type)
                self._scores_exact = self.uncovered == self.total
                self._block_rows = SCAN_ROWS
                blocks = -(-self._candidate_count // self._block_rows)
                self._block_limits = np.full(blocks, self.max_gain, dtype=np.int64)
            except MemoryError:
                self._scores = None
        if self._scores is None:
            return self._best_ticket_streaming(cancel, progress)
        return self._best_ticket_tracked(cancel, progress)

    def _best_ticket_streaming(
        self, cancel: CancelCheck, progress: Optional[Callable[[float], None]]
    ) -> tuple[Optional[tuple[int, ...]], int]:
        """Score every candidate ticket, a few batches at a time, keeping nothing."""
        best: Optional[tuple[int, ...]] = None
        best_gain = 0
        done = 0
        batches = lex_batches(self.v, self.k, SCORE_ROWS)
        while best_gain < self.max_gain:
            wave = list(itertools.islice(batches, SCORE_THREADS))
            if not wave:
                break
            if cancel():
                return None, 0
            for batch, scores in zip(wave, _score_pool().map(self.gains, wave)):
                index = int(scores.argmax())
                if scores[index] > best_gain:
                    best_gain = int(scores[index])
                    best = tuple(int(x) for x in batch[index])
                    if best_gain == self.max_gain:
                        break
                done += batch.shape[0]
            if progress:
                progress(done / self._candidate_count)
        return best, best_gain

    def _tickets_at(self, positions: np.ndarray) -> np.ndarray:
        """The candidate tickets (sorted rows) at positions in numerical order."""
        # Numerical order is reverse colex order of the mirrored ticket, and
        # a colex rank is undone from its largest number down.
        ranks = (self._candidate_count - 1) - positions.astype(np.int64)
        binom = _binom_table(MAX_SUBSET)
        rows = np.empty((ranks.size, self.k), dtype=np.uint8)
        for size in range(self.k, 0, -1):
            column = binom[: self.v + 1, size]
            mirrored = np.searchsorted(column, ranks, side="right") - 1
            ranks -= column[mirrored]
            rows[:, self.k - size] = (self.v - 1) - mirrored
        return rows

    def _verify(
        self, positions: np.ndarray, best: int, first: int
    ) -> tuple[int, int]:
        """Replace the scores at positions (ascending) with exact gains.

        Returns the largest exact gain known so far and the position of the
        first candidate that has it, given the previous (best, first).
        """
        scores = self._scores
        starts = range(0, positions.size, SCORE_ROWS)
        chunks = [positions[start:start + SCORE_ROWS] for start in starts]

        def score(chunk: np.ndarray) -> np.ndarray:
            return self.gains(self._tickets_at(chunk))

        if USE_KERNEL:
            gains = np.empty(positions.size, dtype=np.int64)
            kernel.gains_at_positions(
                np.ascontiguousarray(positions, dtype=np.int64), self.v, self.k,
                min(self.sizes), max(self.sizes), *self._kernel_tables(), gains,
            )
            results = (gains[start:start + SCORE_ROWS] for start in starts)
        elif len(chunks) > 1:
            results = _score_pool().map(score, chunks)
        else:
            results = map(score, chunks)
        for chunk, exact in zip(chunks, results):
            scores[chunk] = exact
            top = int(exact.argmax())
            if exact[top] > best or (exact[top] == best and chunk[top] < first):
                best, first = int(exact[top]), int(chunk[top])
            leaders = slice(None)
            if chunk.size > LEADERS_PER_TASK:
                leaders = np.argpartition(exact, -LEADERS_PER_TASK)[-LEADERS_PER_TASK:]
            self._round_leaders.append((exact[leaders], chunk[leaders]))
        return best, first

    def _best_ticket_tracked(
        self, cancel: CancelCheck, progress: Optional[Callable[[float], None]]
    ) -> tuple[Optional[tuple[int, ...]], int]:
        """Same answer as the streaming search, from remembered scores.

        The gain of every candidate is kept between rounds and adjusted as
        tickets are added (see _shift_scores).  Where that is not possible
        the old score remains an upper limit, because adding tickets never
        raises a gain.  So only candidates whose limit reaches the best
        exact gain found so far have to be scored again.  The best
        candidates of the previous search are scored first, to make that
        bar high from the start, and blocks of candidates whose highest
        limit is below the bar are skipped without being read.
        """
        scores = self._scores
        if self._scores_exact:
            first = int(scores.argmax())
            best = int(scores[first])
        else:
            # best: largest exact gain known; first: the first candidate with it.
            self._round_leaders = []
            best, first = self._verify(self._leaders, 0, -1) if self._leaders.size else (0, -1)
            scored = 0
            limits, rows = self._block_limits, self._block_rows
            # Positions to score are gathered over several blocks, so that
            # each scoring run is big enough to use every thread.
            wave = SCORE_ROWS * SCORE_THREADS
            waiting: list[tuple[int, np.ndarray]] = []
            waiting_rows = 0

            def score_waiting() -> None:
                nonlocal best, first, scored, waiting, waiting_rows
                if waiting:
                    positions = np.concatenate([found for _, found in waiting])
                    best, first = self._verify(positions, best, first)
                    scored += positions.size
                    for index, _ in waiting:
                        limits[index] = scores[index * rows:(index + 1) * rows].max()
                    waiting, waiting_rows = [], 0

            for index, start in enumerate(range(0, scores.size, rows)):
                # A candidate that can only tie matters if it comes earlier.
                ties_matter = best > 0 and start < first
                if limits[index] < best or (limits[index] == best and not ties_matter):
                    continue
                if cancel():
                    return None, 0
                block = scores[start:start + rows]
                positions = np.flatnonzero(block >= best if ties_matter else block > best)
                if positions.size:
                    waiting.append((index, positions + start))
                    waiting_rows += positions.size
                    if waiting_rows >= wave:
                        score_waiting()
                else:
                    limits[index] = block.max()
                if progress:
                    progress(min(1.0, (start + rows) / scores.size))
            score_waiting()
            self._rescored = scored
            self._scores_exact = scored == scores.size
            if self._round_leaders:
                gains = np.concatenate([gain for gain, _ in self._round_leaders])
                places = np.concatenate([place for _, place in self._round_leaders])
                if gains.size > LEADER_ROWS:
                    places = places[np.argpartition(gains, -LEADER_ROWS)[-LEADER_ROWS:]]
                self._leaders = np.unique(places)
                self._round_leaders = []
        if best == 0:
            return None, 0
        return tuple(int(x) for x in self._tickets_at(np.array([first]))[0]), best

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
