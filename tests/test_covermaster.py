"""Cross-checks the numpy engine against a brute-force reference."""

import itertools
import random
from math import comb

import numpy as np
import pytest

import covermaster.engine as engine_module

from covermaster.cover import Cover, CoverError, parse_cover_text
from covermaster.engine import (
    CoverageEngine,
    EngineError,
    count_uncovered,
    count_uncovered_streaming,
    lex_batches,
)
from covermaster.generator import (
    METHOD_TIMED_RANDOM,
    STOP_AT_EITHER,
    STOP_AT_MAX_TICKETS,
    GenerateOptions,
    build_engine,
    full_search_name,
    generate,
    measure_cover,
    optimize,
)

PARAMETER_SETS = [
    (7, 6, 3, 6),
    (8, 3, 2, 2),
    (9, 3, 2, 3),
    (9, 4, 2, 4),
    (10, 5, 3, 4),
    (10, 6, 3, 6),
    (11, 5, 4, 6),
    (9, 4, 3, 7),
    (10, 7, 5, 6),
    (9, 3, 3, 4),
    (10, 5, 4, 4),
    (11, 8, 7, 8),
    (12, 10, 9, 10),
    (12, 9, 7, 10),
    (11, 8, 2, 9),
]


def brute_uncovered(v, t, m, tickets):
    """Set of m-subsets sharing fewer than t numbers with every ticket."""
    sets = [set(ticket) for ticket in tickets]
    return {
        subset
        for subset in itertools.combinations(range(v), m)
        if all(len(ticket & set(subset)) < t for ticket in sets)
    }


def brute_gain(v, t, m, tickets, candidate):
    return sum(
        1 for subset in brute_uncovered(v, t, m, tickets) if len(set(subset) & set(candidate)) >= t
    )


def random_tickets(v, k, count, seed):
    rng = random.Random(seed)
    return [tuple(sorted(rng.sample(range(v), k))) for _ in range(count)]


def collect(events):
    def emit(*event):
        events.append(event)

    return emit


@pytest.mark.parametrize("v,k", [(7, 3), (9, 4), (12, 5), (20, 3)])
def test_lex_batches_match_itertools(v, k):
    rows = np.concatenate(list(lex_batches(v, k, max_rows=97)))
    assert [tuple(row) for row in rows] == list(itertools.combinations(range(v), k))


@pytest.mark.parametrize("v,k,t,m", PARAMETER_SETS)
def test_uncovered_count_matches_brute_force(v, k, t, m):
    tickets = random_tickets(v, k, 4, seed=v * 100 + k)
    expected = len(brute_uncovered(v, t, m, tickets))
    assert count_uncovered(v, k, t, m, tickets) == expected
    assert count_uncovered_streaming(v, t, m, tickets) == expected


@pytest.mark.parametrize("v,k,t,m", PARAMETER_SETS)
def test_gains_match_brute_force(v, k, t, m):
    tickets = random_tickets(v, k, 3, seed=7)
    engine = build_engine((v, k, t, m), tickets)
    candidates = np.array(random_tickets(v, k, 25, seed=11), dtype=np.uint8)
    expected = [brute_gain(v, t, m, tickets, tuple(row)) for row in candidates]
    assert engine.gains(candidates).tolist() == expected


@pytest.mark.parametrize("v,k,t,m", PARAMETER_SETS)
def test_remove_ticket_restores_state(v, k, t, m):
    tickets = random_tickets(v, k, 5, seed=3)
    engine = build_engine((v, k, t, m), tickets)
    engine.remove_ticket(tickets[2])
    remaining = tickets[:2] + tickets[3:]
    reference = build_engine((v, k, t, m), remaining)
    assert engine.uncovered == reference.uncovered
    probe = np.array(random_tickets(v, k, 20, seed=5), dtype=np.uint8)
    assert engine.gains(probe).tolist() == reference.gains(probe).tolist()


@pytest.mark.parametrize("v,k,t,m", [(8, 3, 2, 3), (9, 4, 3, 4), (9, 4, 2, 2), (10, 5, 3, 6)])
def test_best_ticket_is_first_maximum(v, k, t, m):
    tickets = random_tickets(v, k, 2, seed=1)
    engine = build_engine((v, k, t, m), tickets)
    best_gain, best = 0, None
    for candidate in itertools.combinations(range(v), k):
        gain = brute_gain(v, t, m, tickets, candidate)
        if gain > best_gain:
            best_gain, best = gain, candidate
    assert engine.best_ticket() == (best, best_gain)


@pytest.mark.parametrize("v,k,t,m", [(9, 4, 2, 3), (10, 5, 3, 4), (10, 4, 3, 3), (11, 6, 5, 6)])
def test_tracked_search_matches_streaming_search_every_round(v, k, t, m):
    tracked = CoverageEngine(v, k, t, m)
    plain = CoverageEngine(v, k, t, m)
    for _ in range(40):
        expected = plain._best_ticket_streaming(lambda: False, None)
        assert tracked.best_ticket() == expected
        if expected[0] is None:
            break
        tracked.add_ticket(expected[0])
        plain.add_ticket(expected[0])
    assert tracked.uncovered == plain.uncovered


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("v,k,t,m", [(9, 4, 2, 3), (10, 5, 3, 4), (10, 4, 3, 3), (11, 6, 5, 6), (12, 6, 3, 6)])
def test_search_from_upper_limits_matches_streaming_search(v, k, t, m, threads, monkeypatch):
    # Never adjust scores incrementally, and score in tiny chunks, so every
    # round goes through the probe and several waves of re-scoring.
    monkeypatch.setattr(engine_module, "SCORE_ROWS", 5)
    monkeypatch.setattr(engine_module, "SCORE_THREADS", threads)
    lazy = CoverageEngine(v, k, t, m)
    monkeypatch.setattr(lazy, "_score_cost", 0)
    plain = CoverageEngine(v, k, t, m)
    removed = False
    for round_number in range(40):
        expected = plain._best_ticket_streaming(lambda: False, None)
        assert lazy.best_ticket() == expected
        if expected[0] is None:
            break
        lazy.add_ticket(expected[0])
        plain.add_ticket(expected[0])
        if round_number == 3 and not removed:
            # A removal makes the remembered limits worthless.
            removed = True
            lazy.remove_ticket(expected[0])
            plain.remove_ticket(expected[0])
    assert lazy.uncovered == plain.uncovered


@pytest.mark.parametrize("v,k,t,m", PARAMETER_SETS)
def test_remembered_scores_stay_exact_through_adds_and_removes(v, k, t, m, monkeypatch):
    engine = CoverageEngine(v, k, t, m)
    monkeypatch.setattr(engine, "_score_cost", float("inf"))
    engine.best_ticket()
    tickets = random_tickets(v, k, 6, seed=21)
    for ticket in tickets:
        engine.add_ticket(ticket)
    engine.remove_ticket(tickets[1])
    engine.remove_ticket(tickets[4])
    assert engine._verified.all()
    assert engine._scores.tolist() == engine.gains(engine._candidates).tolist()


def test_tracked_search_stays_correct_after_a_ticket_is_removed():
    engine = build_engine((10, 4, 2, 3), random_tickets(10, 4, 5, seed=6))
    first, _ = engine.best_ticket()
    engine.add_ticket(first)
    engine.best_ticket()
    engine.remove_ticket(first)
    assert engine.best_ticket() == engine._best_ticket_streaming(lambda: False, None)


def test_optimizer_improves_a_poor_wheel():
    parameters = (16, 6, 3, 4)
    tickets = random_tickets(16, 6, 18, seed=1)
    engine = build_engine(parameters, tickets)
    before = engine.uncovered
    optimize(engine, tickets, [False] * 18, collect([]), lambda: False, np.random.default_rng(1))
    assert engine.uncovered < before / 2
    assert build_engine(parameters, tickets).uncovered == engine.uncovered


def test_first_ticket_on_empty_cover_is_lowest_numbers():
    engine = CoverageEngine(12, 6, 3, 6)
    assert engine.best_ticket() == ((0, 1, 2, 3, 4, 5), engine.max_gain)


def test_full_search_reaches_complete_cover():
    tickets, locked, events = [], [], []
    generate((7, 6, 3, 6), tickets, locked, GenerateOptions(), collect(events), lambda: False)
    assert tickets == [(0, 1, 2, 3, 4, 5)]
    assert events[-1] == ("status", 0, 100.0)


def test_full_search_stops_when_nothing_new_is_covered():
    tickets, locked = [], []
    options = GenerateOptions(stop_mode=STOP_AT_MAX_TICKETS, max_tickets=500)
    generate((8, 4, 2, 3), tickets, locked, options, collect([]), lambda: False)
    assert len(tickets) < 500
    assert not brute_uncovered(8, 2, 3, tickets)


def test_match_equals_hits_pads_to_max_tickets():
    tickets, locked = [], []
    options = GenerateOptions(stop_mode=STOP_AT_MAX_TICKETS, max_tickets=20)
    generate((7, 3, 2, 2), tickets, locked, options, collect([]), lambda: False)
    assert len(tickets) == 20
    assert not brute_uncovered(7, 2, 2, tickets)


def test_either_mode_stops_at_ticket_limit():
    tickets, locked = [], []
    options = GenerateOptions(stop_mode=STOP_AT_EITHER, max_tickets=3)
    generate((12, 5, 3, 5), tickets, locked, options, collect([]), lambda: False)
    assert len(tickets) == 3


def test_timed_random_search_adds_valid_tickets():
    tickets, locked, events = [], [], []
    options = GenerateOptions(
        method=METHOD_TIMED_RANDOM, stop_mode=STOP_AT_MAX_TICKETS, max_tickets=3, seconds=0
    )
    generate(
        (10, 4, 2, 3), tickets, locked, options, collect(events), lambda: False,
        np.random.default_rng(1),
    )
    assert len(tickets) == 3
    assert all(len(set(ticket)) == 4 and ticket == tuple(sorted(ticket)) for ticket in tickets)
    assert any(event[0] == "sampled" and event[1] > 0 for event in events)


def test_generate_continues_from_existing_tickets():
    tickets, locked = [(0, 1, 2, 3)], [True]
    generate((8, 4, 2, 3), tickets, locked, GenerateOptions(), collect([]), lambda: False)
    assert tickets[0] == (0, 1, 2, 3) and locked[0] is True
    assert not brute_uncovered(8, 2, 3, tickets)


def test_cancel_stops_generation():
    tickets, locked = [], []
    generate((10, 5, 3, 5), tickets, locked, GenerateOptions(), collect([]), lambda: True)
    assert tickets == []


def test_optimizer_never_loses_coverage_and_respects_locks():
    parameters = (10, 4, 2, 3)
    tickets = random_tickets(10, 4, 6, seed=9)
    locked = [True, False, False, False, False, False]
    before = len(brute_uncovered(10, 2, 3, tickets))
    first = tickets[0]
    engine = build_engine(parameters, tickets)
    assert optimize(engine, tickets, locked, collect([]), lambda: False, np.random.default_rng(2))
    after = len(brute_uncovered(10, 2, 3, tickets))
    assert after <= before
    assert engine.uncovered == after
    assert tickets[0] == first


def test_optimizer_refuses_fully_locked_cover():
    engine = build_engine((8, 4, 2, 3), [(0, 1, 2, 3)])
    with pytest.raises(CoverError):
        optimize(engine, [(0, 1, 2, 3)], [True], collect([]), lambda: False, np.random.default_rng())


def test_oversized_parameters_are_refused():
    with pytest.raises(EngineError):
        CoverageEngine(99, 6, 3, 6)


def test_measure_cover_whole_and_selected():
    cover = Cover(pool=8, pick=4, match=2, hits=3)
    for ticket in [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 4, 5)]:
        cover.add_ticket(ticket)
    whole = measure_cover(cover)
    assert whole.total == comb(8, 3)
    assert whole.uncovered == len(brute_uncovered(8, 2, 3, cover.tickets))
    selected = measure_cover(cover, [0])
    assert selected.uncovered == len(brute_uncovered(8, 2, 3, cover.tickets[:1]))
    assert whole.covered + whole.uncovered == whole.total


def test_large_pick_text_round_trip():
    cover = Cover()
    lines = ["1 2 3 4 5 6 7 8 9 10", "11 12 13 14 15 16 17 18 19 20"]
    assert cover.load_text("\n".join(lines)) == 2
    assert (cover.pool, cover.pick) == (20, 10)
    assert cover.set_hits(10) and cover.set_match(9)
    assert measure_cover(cover).covered == 2 * (1 + 10 * 10)


def test_method_title_follows_parameters():
    assert full_search_name(6, 3, 6) == "CoverMaster QScan"
    assert full_search_name(6, 3, 3) == "Best Play - Full Search"
    assert full_search_name(6, 3, 7) == "Best Play - Full Search"


def test_text_round_trip_keeps_locks_and_alignment():
    cover = Cover(pool=12, pick=3, match=2, hits=3)
    cover.add_ticket((0, 4, 11))
    cover.add_ticket((1, 2, 3), locked=True)
    text = cover.to_text()
    assert text == " 1  5 12\r\n 2  3  4 <<\r\n"
    loaded = Cover()
    assert loaded.load_text(text) == 2
    assert loaded.tickets == cover.tickets and loaded.locked == [False, True]
    assert (loaded.pool, loaded.pick) == (12, 3)


def test_parser_handles_comments_and_user_data():
    text = "; header\n1 2 3 ; note\n#START_USER_DATA\n9 9 9\n#END_USER_DATA\n\n4 5 6 <<\n"
    tickets, locked = parse_cover_text(text)
    assert tickets == [(0, 1, 2), (3, 4, 5)] and locked == [False, True]


@pytest.mark.parametrize(
    "text", ["1 2 2\n", "1 2 3\n4 5\n", "1 2 100\n", "1 2\n", "1 2 x\n"]
)
def test_parser_rejects_bad_lines(text):
    with pytest.raises(CoverError):
        parse_cover_text(text)


def test_parameter_rules():
    cover = Cover()
    assert not cover.set_match(7) and not cover.set_hits(2)
    assert cover.set_pick(3) and (cover.match, cover.hits) == (3, 6)
    assert not cover.set_hits(16) and not cover.set_match(15)
    assert cover.set_pool(90) and cover.set_hits(7)
    cover.add_ticket((0, 1, 49))
    assert not cover.set_pick(4) and not cover.set_pool(49)
    square = Cover(pool=10, pick=4, match=4, hits=5)
    assert not square.set_hits(4)


def test_randomize_keeps_coverage():
    cover = Cover(pool=9, pick=4, match=2, hits=3)
    for ticket in random_tickets(9, 4, 5, seed=4):
        cover.add_ticket(ticket)
    before = measure_cover(cover).uncovered
    cover.randomize(random.Random(8))
    assert measure_cover(cover).uncovered == before
    assert all(ticket == tuple(sorted(ticket)) for ticket in cover.tickets)


def test_sort_orders_tickets_and_locks_together():
    cover = Cover(pool=9, pick=3, match=2, hits=3)
    cover.add_ticket((2, 3, 4), locked=True)
    cover.add_ticket((0, 1, 8))
    cover.sort()
    assert cover.tickets == [(0, 1, 8), (2, 3, 4)] and cover.locked == [False, True]
    cover.sort(on_last_number=True)
    assert cover.tickets == [(2, 3, 4), (0, 1, 8)] and cover.locked == [True, False]
