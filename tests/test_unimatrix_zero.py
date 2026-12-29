"""Cross-checks the numpy engine against a brute-force reference."""

import itertools
import os
import random
import re
import shutil
from math import comb

import numpy as np
import pytest

import unimatrix_zero
import unimatrix_zero.compose as compose_module
import unimatrix_zero.engine as engine_module
import unimatrix_zero.report as report_module
import unimatrix_zero.symmetric as symmetric_module
import unimatrix_zero.swap as swap_module
import unimatrix_zero.weighted as weighted_module
import unimatrix_zero.coded as coded_module
import unimatrix_zero.families as families_module
import unimatrix_zero.lonely as lonely_module
from unimatrix_zero import cli
from unimatrix_zero.anneal import anneal, drop_unneeded_lines, shrink
from unimatrix_zero.cover import Cover, CoverError, parse_cover_text
from unimatrix_zero.engine import (
    CoverageEngine,
    EngineError,
    count_uncovered,
    count_uncovered_streaming,
    lex_batches,
)
from unimatrix_zero.symmetric import (
    OrbitSearch, layouts, polish_wheel, subset_orbits, symmetric_build,
)
from unimatrix_zero.generator import (
    METHOD_TIMED_RANDOM,
    STOP_AT_EITHER,
    STOP_AT_MAX_TICKETS,
    GenerateOptions,
    build_engine,
    generate,
    measure_cover,
    optimize,
    optimize_wheel,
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
    # Lines of two numbers.
    (8, 2, 2, 3),
    (9, 2, 2, 4),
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


@pytest.mark.parametrize("v,k", [(7, 3), (9, 4), (12, 6), (11, 10)])
def test_tickets_at_follows_numerical_order(v, k):
    engine = CoverageEngine(v, k, 2, 2)
    expected = list(itertools.combinations(range(v), k))
    positions = np.arange(len(expected))[::-1]
    assert [tuple(row) for row in engine._tickets_at(positions).tolist()] == expected[::-1]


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


@pytest.mark.parametrize("v,k,t,m", [(8, 3, 2, 3), (9, 4, 3, 4), (9, 4, 2, 2), (10, 5, 3, 6), (8, 2, 2, 3)])
def test_best_ticket_is_first_maximum(v, k, t, m):
    tickets = random_tickets(v, k, 2, seed=1)
    engine = build_engine((v, k, t, m), tickets)
    best_gain, best = 0, None
    for candidate in itertools.combinations(range(v), k):
        gain = brute_gain(v, t, m, tickets, candidate)
        if gain > best_gain:
            best_gain, best = gain, candidate
    assert engine.best_ticket() == (best, best_gain)


@pytest.mark.parametrize("v,k,t,m", [(9, 4, 2, 3), (10, 5, 3, 4), (10, 4, 3, 3), (11, 6, 5, 6), (9, 2, 2, 4)])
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
    monkeypatch.setattr(engine_module, "SCAN_ROWS", 37)
    monkeypatch.setattr(engine_module, "LEADER_ROWS", 6)
    monkeypatch.setattr(engine_module, "LEADERS_PER_TASK", 2)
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
    assert engine._scores_exact
    candidates = engine._tickets_at(np.arange(comb(v, k)))
    assert engine._scores.tolist() == engine.gains(candidates).tolist()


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


def test_oversized_parameters_are_refused(monkeypatch):
    # More than the machine's share of memory for the tables (the least it can be).
    monkeypatch.setattr(engine_module, "MEMORY_LIMIT_BYTES", 1_500_000_000)
    with pytest.raises(EngineError):
        CoverageEngine(99, 6, 3, 6)
    # Too many combinations to number, whatever the memory.
    monkeypatch.setattr(engine_module, "MEMORY_LIMIT_BYTES", 10**18)
    with pytest.raises(EngineError):
        CoverageEngine(40, 10, 5, 20)


def test_the_memory_limits_follow_the_machine_and_never_go_below_what_they_were():
    memory = engine_module.physical_memory()
    assert memory == engine_module.PHYSICAL_MEMORY and memory > 2**28
    assert engine_module.MEMORY_LIMIT_BYTES == max(1_500_000_000, int(memory * 0.45))
    assert engine_module.CANDIDATE_LIMIT_BYTES == max(3_000_000_000, int(memory * 0.30))
    assert swap_module.MEMORY_BYTES == max(6_000_000_000, memory // 2)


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
    "text", ["1 2 2\n", "1 2 3\n4 5\n", "1 2 100\n", "1\n", "1 2 x\n"]
)
def test_parser_rejects_bad_lines(text):
    with pytest.raises(CoverError):
        parse_cover_text(text)


def test_parameter_rules():
    cover = Cover()
    assert not cover.set_match(7) and not cover.set_hits(2)
    assert cover.set_pick(3) and (cover.match, cover.hits) == (3, 6)
    assert not cover.set_hits(21) and not cover.set_match(15)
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


def test_parameter_messages_use_the_wheel_terms():
    for parameters, word in [((10, 6, 7, 5), "Guarantee"), ((10, 20, 3, 6), "Line length"),
                             ((6, 6, 3, 6), "Range"), ((10, 6, 3, 11), "Picked"),
                             ((10, 1, 1, 3), "Line length must be between 2 and 15")]:
        with pytest.raises(EngineError, match=word):
            engine_module.validate_parameters(*parameters)
    # Two numbers to a line is the shortest line there is.
    engine_module.validate_parameters(10, 2, 2, 3)


def test_a_cover_takes_lines_of_two_numbers():
    cover = Cover(pool=7, pick=3, match=2, hits=2)
    # Guarantee, line length and picked cannot all be two: picked moves up.
    assert cover.set_pick(2) and cover.parameters == (7, 2, 2, 3)
    assert not cover.set_hits(2) and not cover.set_pick(1)
    assert parse_cover_text("1 2" + chr(10) + "3 4" + chr(10))[0] == [(0, 1), (2, 3)]
    with pytest.raises(CoverError, match="between 2 and 15"):
        parse_cover_text("5" + chr(10))


def test_drop_unneeded_lines_keeps_the_cover_complete():
    parameters = (9, 4, 2, 3)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    padded = [(0, 1, 2, 3), (0, 1, 2, 4)] + tickets
    kept = drop_unneeded_lines(parameters, padded)
    assert len(kept) < len(padded)
    assert count_uncovered(*parameters, kept) == 0
    assert all(count_uncovered(*parameters, kept[:i] + kept[i + 1:]) for i in range(len(kept)))


def _saved(directory, *wheel):
    """The file of the smallest wheel saved in directory for these numbers."""
    from pathlib import Path
    return Path(cli.saved_wheel_path(str(directory), wheel))


def _partial(directory, *wheel):
    from pathlib import Path
    return Path(cli.checkpoint_path(str(directory), wheel))


def _example_result():
    """An earlier generator's results file: (range, line length, picked, cover, text)."""
    path = os.path.join(os.path.dirname(__file__), "data", "Wheel 10 6 4 4.txt")
    with open(path) as file:
        return 10, 6, 4, 4, file.read()


def test_result_file_matches_the_earlier_layout():
    number_range, line_length, picked, guarantee, example = _example_result()
    rows = [row for row in example.splitlines() if re.match(r"\d+ \(", row)]
    tickets = [tuple(int(n) - 1 for n in row.split(": ")[1].split()) for row in rows]
    text = cli.format_result(number_range, line_length, picked, guarantee, tickets, 1.5)

    def without_run_details(result: str) -> list[str]:
        return [row for row in result.splitlines() if not row.startswith(("Version:", "Time taken:"))]

    assert without_run_details(text) == without_run_details(example)
    assert f"Version: {unimatrix_zero.__version__}" in text.splitlines()
    assert text.endswith("Time taken: 1.5 seconds")


@pytest.mark.parametrize("seconds,text", [
    (0.2518, "0.25 seconds"), (1, "1 second"), (59.4, "59.4 seconds"),
    (59.999, "1 minute, 0 seconds"), (61, "1 minute, 1 second"), (922.37, "15 minutes, 22 seconds"),
    (3600, "1 hour, 0 minutes, 0 seconds"), (8682.69, "2 hours, 24 minutes, 43 seconds"),
])
def test_time_taken_is_written_in_words(seconds, text):
    assert cli.format_duration(seconds) == text


def test_command_line_writes_a_complete_wheel(tmp_path, capsys):
    arguments = ["10", "6", "4", "5", "--results", str(tmp_path)]
    assert cli.main(arguments) == 0
    path = _saved(tmp_path, 10, 6, 5, 4)
    plain = path.read_text()
    # range 10, line length 6, picked 5, guarantee 4 -> engine order (10, 6, 4, 5)
    lines = [tuple(int(n) - 1 for n in row.split(": ")[1].split())
             for row in plain.splitlines() if re.match(r"\d+ \(", row)]
    assert count_uncovered(10, 6, 4, 5, lines) == 0
    assert f"Total number of lines: {len(lines)}" in plain

    assert cli.main(arguments) == 1                      # will not replace a wheel unasked
    assert path.read_text() == plain
    assert cli.main(arguments + ["--optimise", "--optimise-seconds", "0.5", "--optimise-attempts", "2", "--overwrite"]) == 0
    # The optimizer is random, so only the outcome is checked: a complete wheel.
    optimised = [row for row in path.read_text().splitlines() if re.match(r"\d+ \(", row)]
    assert optimised[-1].startswith(f"{len(optimised)} (100.0%)")


def test_command_line_rejects_impossible_wheels(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["10", "6", "7", "5", "--results", str(tmp_path)])
    assert "Guarantee cannot be more than" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("v,k,t,m,count", [(9, 4, 2, 3, 4), (10, 5, 3, 4, 6), (8, 3, 3, 4, 9), (10, 6, 5, 7, 4)])
def test_coverage_report_matches_brute_force(v, k, t, m, count, monkeypatch):
    monkeypatch.setattr(report_module, "REPORT_CELLS", 50)       # several batches
    tickets = random_tickets(v, k, count, seed=4)
    tickets.append(tickets[0])
    result = report_module.build_report(v, k, m, t, tickets)
    expected = []
    for size in range(2, m + 1):
        right = [[len(set(combination) & set(ticket)) for ticket in tickets]
                 for combination in itertools.combinations(range(v), size)]
        for needed in range(2, min(size, t) + 1):
            lines = [sum(1 for hits in row if hits >= needed) for row in right]
            expected.append((needed, size, len(lines), sum(1 for n in lines if n), max(lines), min(lines), sum(lines)))
    assert [(r.needed, r.picked, r.tested, r.covered, r.most, r.fewest, r.total) for r in result.rows] == expected
    assert result.best_match == [sum(1 for row in right if max(row) == n) for n in range(m + 1)]
    assert result.guarantee_met == (count_uncovered(v, k, t, m, tickets) == 0)
    assert result.duplicate_lines == len(tickets) - len(set(tickets)) >= 1
    assert result.number_use == [sum(1 for ticket in tickets if n in ticket) for n in range(v)]


def test_report_is_attached_once_and_says_whether_the_guarantee_holds(tmp_path, capsys):
    arguments = ["9", "4", "2", "3", "--results", str(tmp_path)]
    assert cli.main(arguments + ["--report"]) == 1                # nothing saved yet
    assert cli.main(arguments + ["--no-report"]) == 0
    path = _saved(tmp_path, 9, 4, 3, 2)
    plain = path.read_text()
    assert "Coverage report" not in plain
    assert cli.main(arguments + ["--report"]) == 0
    assert cli.main(arguments + ["--report"]) == 0                # refreshed, not repeated
    reported = path.read_text()
    # The command joins the record of commands, once, and the report follows.
    noted = f"\n  2: [{unimatrix_zero.__version__}] python -m unimatrix_zero 9 4 2 3 --report"
    assert reported.startswith(plain + noted + "\n*****\nCoverage report")
    assert reported.count("Coverage report") == 1
    assert "Guarantee MET" in reported and "2 if 3 | 84 " in reported

    # Without its last line the wheel no longer covers everything.
    rows = plain.splitlines()
    last = max(i for i, row in enumerate(rows) if re.match(r"\d+ \(", row))
    path.write_text("\n".join(rows[:last] + rows[last + 1:]))
    assert cli.main(arguments + ["--report"]) == 0
    assert "Guarantee NOT MET" in path.read_text()


def test_saved_wheels_are_named_in_engine_order_and_the_smallest_is_used(tmp_path, capsys):
    assert cli.result_file_name(20, 10, 10, 9, 3080) == "20,10,09,10=3080.txt"
    assert cli.saved_wheel_path(str(tmp_path), (9, 4, 3, 2)) is None
    arguments = ["9", "4", "2", "3", "--no-report", "--results", str(tmp_path)]
    earlier = tmp_path / "Wheel 9 4 3 2.txt"
    assert cli.main(arguments) == 0
    built = _saved(tmp_path, 9, 4, 3, 2)
    lines = cli.load_saved_wheel(str(built), 9, 4)[0]
    assert built.name == f"09,04,02,03={len(lines)}.txt"
    # A file of an earlier version is used only when there is nothing else ...
    built.rename(earlier)
    assert _saved(tmp_path, 9, 4, 3, 2) == earlier
    # ... and of several wheels the one with the fewest lines, plain lines of numbers included.
    plain = "\n".join(" ".join(f"{n + 1:02d}" for n in line) for line in lines) + "\n"
    (tmp_path / "09,04,02,03=999.txt").write_text(plain + "1 2 3 4\n")
    (tmp_path / f"09,04,02,03={len(lines)}.txt").write_text(plain)
    (tmp_path / "09,04,03,02=1.txt").write_text("1 2 3 4\n")          # other numbers
    assert _saved(tmp_path, 9, 4, 3, 2).name == f"09,04,02,03={len(lines)}.txt"
    assert cli.load_saved_wheel(str(_saved(tmp_path, 9, 4, 3, 2)), 9, 4)[0] == lines
    assert cli.main(arguments + ["--report"]) == 0
    assert "Guarantee MET" in _saved(tmp_path, 9, 4, 3, 2).read_text()
    assert cli.load_saved_wheel(str(_saved(tmp_path, 9, 4, 3, 2)), 9, 4)[0] == lines


def test_new_wheels_get_a_report_by_default(tmp_path, capsys):
    assert cli.main(["8", "3", "3", "4", "--results", str(tmp_path)]) == 0
    assert "Guarantee MET" in _saved(tmp_path, 8, 3, 4, 3).read_text()


def test_stopped_build_continues_from_its_saved_lines(tmp_path, capsys, monkeypatch):
    arguments = ["12", "6", "4", "5", "--no-report", "--results", str(tmp_path)]
    assert cli.main(arguments) == 0
    path = _saved(tmp_path, 12, 6, 5, 4)
    whole = [row for row in path.read_text().splitlines() if re.match(r"\d+ \(", row)]
    assert len(whole) > 6
    path.unlink()

    real_generate = cli.generate

    def stop_after_five_lines(parameters, tickets, locked, options, emit, cancel):
        def stopping_emit(event, *payload):
            emit(event, *payload)
            if event == "ticket" and len(tickets) == 5:
                raise KeyboardInterrupt

        real_generate(parameters, tickets, locked, options, stopping_emit, cancel)

    monkeypatch.setattr(cli, "generate", stop_after_five_lines)
    assert cli.main(arguments) == 130
    partial = _partial(tmp_path, 12, 6, 5, 4)
    assert not path.exists()
    saved, seconds = cli.load_checkpoint(str(partial), 12, 6)
    assert len(saved) == 5 and seconds >= 0

    monkeypatch.setattr(cli, "generate", real_generate)
    assert cli.main(arguments) == 0
    assert "Continuing from 5 lines" in capsys.readouterr().out
    assert [row for row in path.read_text().splitlines() if re.match(r"\d+ \(", row)] == whole
    assert not partial.exists()


def test_lines_are_saved_while_a_wheel_is_built(tmp_path, capsys, monkeypatch):
    saves = []
    real_save = cli.save_checkpoint
    monkeypatch.setattr(cli, "CHECKPOINT_INTERVAL", 0.0)
    monkeypatch.setattr(cli, "save_checkpoint", lambda path, tickets, seconds: (
        saves.append(len(tickets)), real_save(path, tickets, seconds)))
    assert cli.main(["9", "4", "2", "3", "--no-report", "--results", str(tmp_path)]) == 0
    assert saves and saves == sorted(saves)
    assert [item.name for item in tmp_path.iterdir()] == [_saved(tmp_path, 9, 4, 3, 2).name]


def test_unusable_saved_lines_are_not_continued(tmp_path, capsys):
    partial = _partial(tmp_path, 9, 4, 3, 2)
    partial.write_text("1 2 3 4 5\n")
    arguments = ["9", "4", "2", "3", "--no-report", "--results", str(tmp_path)]
    assert cli.main(arguments) == 1
    assert "--restart" in capsys.readouterr().out
    assert cli.main(arguments + ["--restart"]) == 0
    assert not partial.exists()


def test_minimum_lines_on_known_wheels():
    minimum_lines = engine_module.minimum_lines
    assert minimum_lines(7, 3, 2, 2) == 7            # the Fano plane meets it
    assert minimum_lines(10, 6, 4, 4) == 19          # Schoenheim; the true minimum is 20
    assert minimum_lines(10, 7, 5, 6) == 3           # counting only: guarantee below picked
    assert minimum_lines(40, 10, 5, 6) == 494
    assert minimum_lines(9, 2, 2, 4) == 9            # lines of two: the true minimum (Turan)
    assert minimum_lines(30, 2, 2, 6) == 75          # counting alone says 29


def test_annealing_repairs_a_wheel_with_a_line_removed():
    parameters = (10, 6, 6, 8)                       # range 10, lines of 6, 6 right if 8 picked
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    assert len(tickets) == 10                        # full search; 9 is possible
    repaired = anneal(parameters, tickets[1:], 20.0, np.random.default_rng(3))
    assert repaired is not None and len(repaired) == 9
    assert count_uncovered(*parameters, repaired) == 0


def test_aimed_changes_keep_lines_valid_and_repair_a_wheel(monkeypatch):
    # Every change aimed at an uncovered combination, none random.
    import unimatrix_zero.anneal as anneal_module
    monkeypatch.setattr(anneal_module, "AIMED_SHARE", 1.0)
    parameters = (12, 6, 3, 4)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    repaired = anneal(parameters, tickets[1:], 20.0, np.random.default_rng(1))
    assert repaired is not None and len(repaired) == len(tickets) - 1
    assert all(len(set(line)) == 6 and 0 <= line[0] and line[-1] < 12 for line in repaired)
    assert all(line == tuple(sorted(line)) for line in repaired)
    assert count_uncovered(*parameters, repaired) == 0


def test_annealing_without_compiled_loops_repairs_a_wheel(monkeypatch):
    import unimatrix_zero.anneal as anneal_module
    monkeypatch.setattr(anneal_module, "USE_KERNEL", False)
    parameters = (12, 6, 3, 4)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    repaired = anneal(parameters, tickets[1:], 20.0, np.random.default_rng(1))
    assert repaired is not None and len(repaired) == len(tickets) - 1
    assert count_uncovered(*parameters, repaired) == 0


def test_compiled_changes_keep_the_counts_right():
    # After many changes the cover counts must match a recount from the lines.
    from unimatrix_zero import kernel
    if not kernel.available:
        pytest.skip("numba is not installed")
    import unimatrix_zero.anneal as anneal_module
    for parameters in [(12, 6, 3, 5), (11, 5, 4, 4), (9, 4, 2, 3), (10, 6, 6, 8)]:
        pool, pick, match, hits = parameters
        rng = np.random.default_rng(7)
        lines = np.sort(np.array([rng.permutation(pool)[:pick] for _ in range(6)], dtype=np.int64), axis=1)
        engine = anneal_module._counts(parameters, lines)
        best = lines.copy()
        kernel.seed_random(11)
        # A short list of uncovered combinations, so that it fills up and is remade.
        open_ranks = np.flatnonzero(engine._count == 0)[:5].copy()
        fixed = lines[0].copy()                          # line 0 is locked
        uncovered, best_uncovered, open_size = kernel.anneal_moves(
            lines, np.arange(1, 6), engine._count, open_ranks, open_ranks.size, 2_000, 0.5, 0.5, 4,
            pool, match, hits, engine._binom, engine.uncovered, best, engine.total,
        )
        assert 0 <= open_size <= open_ranks.size
        assert np.array_equal(lines[0], fixed) and np.array_equal(best[0], fixed)
        assert all(len(set(line)) == pick and list(line) == sorted(line) for line in lines.tolist())
        recount = anneal_module._counts(parameters, lines)
        assert np.array_equal(recount._count, engine._count)
        assert uncovered == recount.uncovered >= best_uncovered
        assert anneal_module._counts(parameters, best).uncovered == best_uncovered


def test_shrink_takes_out_several_lines_at_a_time(monkeypatch):
    import unimatrix_zero.anneal as anneal_module
    parameters = (10, 6, 4, 4)
    wheel = [tuple(range(6))] * 40                      # stands in for a wheel; anneal is replaced
    attempts = []

    def fake_anneal(parameters, tickets, seconds, rng, cancel, locked):
        attempts.append(len(tickets))
        return list(tickets) if len(tickets) >= 28 else None

    monkeypatch.setattr(anneal_module, "anneal", fake_anneal)
    monkeypatch.setattr(anneal_module, "_needed", lambda parameters, tickets, locked: [True] * len(tickets))
    smaller = shrink(parameters, wheel, 1.0)
    # 1, 2, 4 lines out; 8 fails; 4 works, then fails; 2 fails; 1 works, then fails.
    assert attempts == [39, 37, 33, 25, 29, 25, 27, 28, 27]
    assert len(smaller) == 28


def test_optimise_makes_a_saved_wheel_smaller_without_rebuilding(tmp_path, capsys):
    results = str(tmp_path)
    assert cli.main(["10", "6", "4", "4", "--results", results, "--no-report"]) == 0
    path = _saved(tmp_path, 10, 6, 4, 4)
    before = path.read_text()
    assert cli.main(["10", "6", "4", "4", "--results", results]) == 1          # still refused
    assert "--optimise" in capsys.readouterr().out
    assert cli.main(["10", "6", "4", "4", "--results", results, "--optimise", "--optimise-seconds", "2", "--optimise-attempts", "1"]) == 0
    assert "Starting from the 23 lines" in capsys.readouterr().out
    # The smaller wheel is a new file named after its line count; the first is kept.
    first, path = path, _saved(tmp_path, 10, 6, 4, 4)
    _, tickets = report_module.read_result(path.read_text())
    assert len(tickets) < 23 and count_uncovered(10, 6, 4, 4, tickets) == 0
    assert (first.name, path.name) == ("10,06,04,04=23.txt", f"10,06,04,04={len(tickets)}.txt")
    assert first.read_text() == before
    assert not _partial(tmp_path, 10, 6, 4, 4).exists()
    # The file records the run and its settings ...
    text = path.read_text()
    assert re.search(
        r"^Optimisation runs:\n  1: 23 to %d lines in .+ \(2 seconds per attempt, "
        r"stop after 1 failed attempt\)$" % len(tickets), text, re.MULTILINE,
    )
    # ... and a later run that finds nothing smaller is added, wheel and report kept.
    report_before = text.partition("Coverage report")[2]
    assert cli.main(["10", "6", "4", "4", "--results", results, "--optimise",
                     "--optimise-seconds", "0.3", "--optimise-attempts", "2"]) in (0,)
    text = _saved(tmp_path, 10, 6, 4, 4).read_text()
    _, again = report_module.read_result(text)
    assert len(again) <= len(tickets) and count_uncovered(10, 6, 4, 4, again) == 0
    assert "  2: %d to %d lines in " % (len(tickets), len(again)) in text
    assert "(0.3 seconds per attempt, stop after 2 failed attempts)" in text
    if len(again) == len(tickets):
        assert again == tickets and text.partition("Coverage report")[2] == report_before
    assert cli.load_saved_wheel(str(path), 10, 6)[2] == [
        row.split(": ", 1)[1]
        for row in text.partition(report_module.COMMANDS_HEADING)[0].splitlines()
        if re.match(r"  \d+: ", row)
    ]


def test_durations_can_be_read_back():
    for seconds in (0.25, 59.0, 181.0, 7209.0, 6915.0):
        assert cli.parse_duration(cli.format_duration(seconds)) == seconds
    assert cli.parse_duration("nonsense") == 0.0


@pytest.mark.parametrize("compiled", [True, False])
def test_rearranging_leaves_locked_lines_alone_and_keeps_the_best(monkeypatch, compiled):
    import unimatrix_zero.anneal as anneal_module
    from unimatrix_zero import kernel
    if compiled and not kernel.available:
        pytest.skip("numba is not installed")
    monkeypatch.setattr(anneal_module, "USE_KERNEL", compiled)
    parameters = (12, 6, 3, 4)
    rng = np.random.default_rng(4)
    tickets = [tuple(sorted(int(n) for n in rng.permutation(12)[:6])) for _ in range(7)]
    locked = [True, False, True, False, False, False, False]
    before = count_uncovered(*parameters, tickets)
    seen = []
    lines, uncovered = anneal_module.rearrange(
        parameters, tickets, 1.0, np.random.default_rng(2), locked=locked, improved=seen.append
    )
    assert lines[0] == tickets[0] and lines[2] == tickets[2] and len(lines) == 7
    assert uncovered == count_uncovered(*parameters, lines) < before
    assert seen == sorted(seen, reverse=True) and seen[-1] == uncovered
    # Nothing can be done when every line is locked.
    assert anneal_module.rearrange(parameters, tickets, 1.0, locked=[True] * 7) == (tickets, before)


def test_shrink_keeps_locked_lines_and_their_flags_in_step():
    parameters = (10, 6, 4, 4)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    locked = [index in (0, 5, 22) for index in range(len(tickets))]
    kept = [tickets[0], tickets[5], tickets[22]]
    wheels = []
    smaller = shrink(parameters, tickets, 1.0, np.random.default_rng(5), reduced=wheels.append, locked=locked)
    assert count_uncovered(*parameters, smaller) == 0 and len(smaller) < len(tickets)
    assert len(locked) == len(smaller) and wheels[-1] == smaller
    assert [line for line, is_locked in zip(smaller, locked) if is_locked] == kept


def test_window_optimizer_completes_a_wheel_then_makes_it_smaller(monkeypatch):
    parameters = (10, 6, 4, 4)
    full: list = []
    generate(parameters, full, [], GenerateOptions(), collect([]), lambda: False)
    tickets = full[:-1]                                # one line short of complete
    locked = [index == 0 for index in range(len(tickets))]
    events: list = []
    monkeypatch.setattr("unimatrix_zero.generator.FAILURES_ALLOWED", 1)
    optimize_wheel(parameters, tickets, locked, 2.0, collect(events), lambda: False, np.random.default_rng(1))
    wheels = [event for event in events if event[0] == "wheel"]
    statuses = [event[1] for event in events if event[0] == "status"]
    final, final_locks = wheels[-1][1], wheels[-1][2]
    assert statuses[0] > 0 and statuses[-1] == 0
    assert count_uncovered(*parameters, final) == 0 and len(final) < len(tickets)
    assert final[0] == tickets[0] and final_locks == [True] + [False] * (len(final) - 1)
    assert events[-1][0] == "note" and "No smaller wheel found" in events[-1][1]


def test_window_optimizer_refuses_a_fully_locked_wheel():
    with pytest.raises(CoverError):
        optimize_wheel((10, 6, 4, 4), [(0, 1, 2, 3, 4, 5)], [True], 1.0, collect([]), lambda: False)


def test_shrink_ends_after_the_failures_allowed(monkeypatch):
    import unimatrix_zero.anneal as anneal_module
    wheel = [tuple(range(6))] * 30                      # stands in for a wheel; anneal is replaced
    attempts = []

    def fake_anneal(parameters, tickets, seconds, rng, cancel, locked):
        attempts.append(len(tickets))
        return list(tickets) if len(tickets) >= 28 else None

    monkeypatch.setattr(anneal_module, "anneal", fake_anneal)
    monkeypatch.setattr(anneal_module, "_needed", lambda parameters, tickets, locked: [True] * len(tickets))
    smaller = shrink((10, 6, 4, 4), wheel, 1.0, failures_allowed=3)
    # 29 works; 27 fails (two lines out); 28 works; then 27 fails three times running.
    assert attempts == [29, 27, 28, 27, 27, 27]
    assert len(smaller) == 28


def test_annealing_gives_up_when_time_runs_out():
    assert anneal((10, 6, 4, 4), [(0, 1, 2, 3, 4, 5)], 0.2, np.random.default_rng(0)) is None


def test_shrink_never_returns_an_incomplete_or_larger_wheel():
    parameters = (10, 6, 4, 4)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    seen = []
    smaller = shrink(parameters, tickets, 1.0, np.random.default_rng(5), reduced=lambda wheel: seen.append(len(wheel)))
    assert count_uncovered(*parameters, smaller) == 0
    assert engine_module.minimum_lines(*parameters) <= len(smaller) < len(tickets)
    assert seen == sorted(seen, reverse=True) and seen[-1] == len(smaller)


def test_percentages_are_never_rounded_onto_complete_or_nothing():
    assert report_module.shown_percent(91388 / 91390 * 100) == 99.99
    assert report_module.shown_percent(1 / 3838380 * 100) == 0.01
    assert report_module.shown_percent(100.0) == 100.0
    assert report_module.shown_percent(0.0) == 0.0
    assert report_module.shown_percent(62.2075) == 62.21
    # A row that is two combinations short of complete must not read 100.00.
    row = report_module.HitRow(4, 4, tested=91390, covered=91388, fewest=0)
    report = report_module.CoverageReport(40, 10, 4, 4, 1, rows=[row], best_match=[2, 0, 0, 0, 91388], number_use=[1] * 40)
    text = report_module.format_report(report)
    assert "| 99.99 " in text and "| 100.00 " not in text


def test_report_states_the_fewest_possible_lines():
    fano = [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)]
    text = report_module.format_report(report_module.build_report(7, 3, 2, 2, fano))
    assert "fewer than 7 lines: this one is as small as possible" in text
    text = report_module.format_report(report_module.build_report(7, 3, 2, 2, fano + [(0, 1, 3)]))
    assert "fewer than 7 lines (a floor" in text


@pytest.mark.parametrize("v,k,t,m", PARAMETER_SETS)
def test_numpy_scoring_matches_compiled_scoring(v, k, t, m, monkeypatch):
    if not engine_module.kernel.available:
        pytest.skip("numba is not installed")
    engine = build_engine((v, k, t, m), random_tickets(v, k, 3, seed=8))
    # Random order, repeats and neighbours: every way two tickets can overlap.
    rows = np.array(random_tickets(v, k, 60, seed=9) + sorted(random_tickets(v, k, 60, seed=10)), dtype=np.uint8)
    rows = np.concatenate([rows, rows[:5], rows[:5]])
    positions = np.arange(comb(v, k))
    compiled = engine.gains(rows).tolist()
    engine.best_ticket()
    compiled_scores = engine.gains(engine._tickets_at(positions)).tolist()
    monkeypatch.setattr(engine_module, "USE_KERNEL", False)
    assert engine.gains(rows).tolist() == compiled
    assert engine.gains(engine._tickets_at(positions)).tolist() == compiled_scores


@pytest.mark.parametrize("v,k,t,m", [(9, 4, 2, 3), (10, 5, 3, 4), (11, 6, 5, 6), (12, 6, 3, 6)])
def test_full_search_is_the_same_without_compiled_scoring(v, k, t, m, monkeypatch):
    def wheel():
        tickets: list = []
        generate((v, k, t, m), tickets, [], GenerateOptions(), collect([]), lambda: False)
        return tickets

    compiled = wheel()
    monkeypatch.setattr(engine_module, "USE_KERNEL", False)
    assert wheel() == compiled


@pytest.mark.parametrize("pool", [7, 9, 12, 20, 31])
def test_symmetric_layouts_rearrange_the_numbers(pool):
    found = list(layouts(pool))
    assert found
    for layout in found:
        assert layout.generators
        assert all(sorted(generator) == list(range(pool)) for generator in layout.generators)


def _in_blocks(pool):
    """The layouts without the ring with a number outside, the ring with opposite numbers
    swapped and the two sixes, which come last where there are any."""
    return [layout for layout in layouts(pool)
            if not any(word in layout.name for word in ("outside", "opposite", "sixes"))]


def _named(pool, word):
    return next(layout for layout in layouts(pool) if word in layout.name)


def _orders(layout):
    """Every order the layout can put the numbers in."""
    reached = {tuple(range(len(layout.generators[0])))}
    frontier = list(reached)
    while frontier:
        new = [tuple(generator[n] for n in order) for order in frontier
               for generator in layout.generators]
        frontier = [order for order in set(new) if order not in reached]
        reached.update(frontier)
    return reached


def test_a_ring_with_opposite_numbers_swapped_gives_the_smallest_16_6_6_8_known():
    layout = _named(16, "opposite")
    assert layout.apart and layout.name == "one ring of 16: opposite numbers swapped along a quarter of it"
    assert len(_orders(layout)) == 256
    assert not any("opposite" in layout.name for layout in layouts(14))      # in fours only
    search = OrbitSearch((16, 6, 6, 8), layout.generators, False)
    search.run(3, (0.5, 0.03), 3, lambda: False)
    wheel = search.wheel()
    assert count_uncovered(16, 6, 6, 8, wheel) == 0 and len(wheel) <= 460


def test_two_sixes_moved_together_give_the_smallest_14_6_6_7_known():
    layout = _named(14, "sixes")
    assert layout.apart and layout.name.endswith("2 numbers left over")
    orders = _orders(layout)
    assert len(orders) == 360
    # Every even order of the first six, each with one order of the second; the rest stay.
    assert len({order[:6] for order in orders}) == 360 == len({order[6:12] for order in orders})
    assert all(order[12:] == (12, 13) and sorted(order[:6]) == list(range(6)) for order in orders)
    assert not any("sixes" in layout.name for layout in layouts(11))
    search = OrbitSearch((14, 6, 6, 7), layout.generators, False)
    search.run(3, (0.5, 0.03), 3, lambda: False)
    wheel = search.wheel()
    assert count_uncovered(14, 6, 6, 7, wheel) == 0 and len(wheel) <= 480


def test_a_ring_with_a_number_outside_changes_places_in_many_ways():
    # 20 numbers: a ring of 19 and one outside, 20 x 19 x 9 orders of them.  6 numbers: 60.
    for pool, orders in ((20, 3420), (6, 60)):
        layout = _named(pool, "outside")
        assert layout.apart and layout.name == (
            f"one ring of {pool - 1} and a number outside: turned, multiplied and turned inside out")
        reached = {tuple(range(pool))}
        frontier = list(reached)
        while frontier:
            new = [tuple(generator[n] for n in order) for order in frontier
                   for generator in layout.generators]
            frontier = [order for order in set(new) if order not in reached]
            reached.update(frontier)
        assert len(reached) == orders
    # Only where the ring is a prime number long.
    for pool in (10, 16, 21):
        assert not any("outside" in layout.name for layout in layouts(pool))
    # The few groups of lines it leaves are enough for a complete wheel.
    search = OrbitSearch((8, 4, 4, 5), _named(8, "outside").generators, False)
    search.run(0.2, (0.5, 0.03), 3, lambda: False)
    assert count_uncovered(8, 4, 4, 5, search.wheel()) == 0


def test_blocks_in_any_order_can_be_put_in_every_order():
    apart = [layout for layout in _in_blocks(14) if layout.apart]
    assert [layout.name for layout in apart] == [
        "3 blocks of 4 in any order, 2 numbers left over",
        "3 blocks of 4 in any order, 2 numbers left over: pairs swapped in all at once",
    ]
    # Layouts that were there before come first, and none of them is tried apart.
    names = [layout.name for layout in _in_blocks(14)]
    assert names[-2:] == [layout.name for layout in apart]
    reached = {tuple(range(14))}
    frontier = list(reached)
    while frontier:
        new = [tuple(generator[n] for n in order) for order in frontier
               for generator in apart[0].generators]
        frontier = [order for order in set(new) if order not in reached]
        reached.update(frontier)
    # The three blocks in all six orders, the numbers within a block staying in step.
    assert len(reached) == 6
    assert all(order[12:] == (12, 13) for order in reached)
    assert {tuple(n // 4 for n in order[:12:4]) for order in reached} == set(itertools.permutations(range(3)))
    assert all(order[at + step] == order[at] + step for order in reached
               for at in (0, 4, 8) for step in range(4))
    assert not list(layout for layout in layouts(11) if layout.apart)      # two blocks only


def test_blocks_turned_and_stepped_change_places_in_twenty_ways():
    names = [layout.name for layout in _in_blocks(20)]
    assert names[-1] == "5 blocks of 4 turned and stepped: pairs swapped in all at once"
    assert not any("stepped" in layout.name for layout in layouts(16))      # four blocks only
    layout = _in_blocks(20)[-1]
    assert layout.apart
    reached = {tuple(range(20))}
    frontier = list(reached)
    while frontier:
        new = [tuple(generator[n] for n in order) for order in frontier
               for generator in layout.generators]
        frontier = [order for order in set(new) if order not in reached]
        reached.update(frontier)
    # Twenty orders of the blocks, each with the four ways of swapping the pairs.
    assert len(reached) == 80
    assert len({tuple(n // 4 for n in order[::4]) for order in reached}) == 20
    # Seven blocks go to twice their place, eight to three times it (twice would
    # land two together), and six to neither.
    for pool, expected in ((28, 2), (32, 3)):
        stepped = _in_blocks(pool)[-1]
        assert "turned and stepped" in stepped.name
        assert sorted(stepped.generators[2]) == list(range(pool))
        assert stepped.generators[2][4] == expected * 4
    assert not any("stepped" in layout.name for layout in layouts(24))


def test_a_search_kept_to_smaller_orbits_builds_from_those_alone():
    parameters = (12, 6, 5, 6)
    search = OrbitSearch(parameters, next(layouts(12)).generators, True)
    sizes = symmetric_module._smaller_sizes(search)
    assert sizes and max(sizes) < search.line_size.max()
    assert len(sizes) <= symmetric_module.SMALLER_BUILDS
    symmetric_module._seed(5)
    search.keep_to(sizes[0])
    search._try(1.0, 0.1, 2_000)
    assert search.taken.any() and search.line_size[search.taken].max() <= sizes[0]
    # Starting from nothing lets every orbit in again.
    search._empty()
    assert search._free.size == search.line_size.size


def test_trying_a_layout_leaves_the_search_on_its_smallest_wheel():
    parameters = (12, 6, 5, 6)
    search = OrbitSearch(parameters, next(layouts(12)).generators, True)
    symmetric_module._seed(5)
    symmetric_module._tried(search, 0.2, lambda: False)
    wheel = search.wheel()
    assert len(wheel) == search.best_lines == search.lines_now
    assert count_uncovered(*parameters, wheel) == 0
    assert search._free.size == search.line_size.size


def test_lines_of_a_wheel_built_in_blocks():
    fixed, choose = symmetric_module.block_lines(5)
    # Two whole blocks and a pair of a third: 5 x 6 x 2.  A pair of every block, evenly: 16.
    assert len(fixed) == len(set(fixed)) == 60 + 16
    assert len(choose) == len(set(choose)) == 4 ** 5
    assert all(len(set(line)) == 10 and list(line) == sorted(line) for line in fixed + choose)
    in_blocks = [[sum(1 for number in line if number // 4 == block) for block in range(5)]
                 for line in fixed]
    assert sum(1 for counts in in_blocks if sorted(counts) == [0, 0, 2, 4, 4]) == 60
    assert (0, 1, 2, 3, 4, 5, 6, 7, 10, 11) in fixed and (0, 1, 2, 3, 4, 5, 6, 7, 9, 10) not in fixed
    pairs = [line for line in fixed if all(number ^ 1 in line for number in line)
             and all(sum(1 for number in line if number // 4 == block) == 2 for block in range(5))]
    assert len(pairs) == 16
    assert all(sum(1 for number in line if number % 4 == 2) % 2 == 0 for line in pairs)
    # To choose from: one number of each pair of every block.
    assert all(sum(1 for number in line if number // 2 == pair) == 1
               for line in choose for pair in range(10))
    fixed, choose = symmetric_module.block_lines(3)
    assert (len(fixed), len(choose)) == (3 * 2 * 2 + 4, 64)


def test_block_build_is_seeded_and_complete_and_only_for_wheels_that_suit():
    parameters = (12, 6, 4, 6)
    notes: list[str] = []
    wheel = symmetric_module.block_build(parameters, 0.2, 3, note=notes.append)
    assert wheel and len(set(wheel)) == len(wheel) and count_uncovered(*parameters, wheel) == 0
    assert wheel == symmetric_module.block_build(parameters, 0.2, 3)
    fixed, choose = symmetric_module.block_lines(3)
    assert set(fixed) <= set(wheel) <= set(fixed) | set(choose)
    assert notes[0] == "3 blocks of 4 as two pairs each: 16 lines are fixed, the rest are chosen from 64"
    assert notes[-1] == f"3 blocks of 4 as two pairs each: {len(wheel)} lines"
    assert symmetric_module.block_build(parameters, 0.2, 3, cancel=lambda: True) is None
    # Only wanted if smaller than a wheel there already is: 16 lines are always there.
    assert symmetric_module.block_build(parameters, 0.2, 3, below=16) is None
    assert symmetric_module.block_build(parameters, 0.2, 3, below=17) == wheel
    # Nearly every number right: the lines to choose from cannot cover what is left.
    assert symmetric_module.block_build((12, 6, 5, 6), 0.2) is None
    # An even number of blocks, numbers left over, a line that is not half, another number picked.
    for unsuitable in ((16, 8, 6, 8), (14, 7, 5, 7), (12, 5, 4, 6), (12, 6, 4, 5)):
        assert symmetric_module.block_build(unsuitable, 0.2) is None


def test_symmetric_build_keeps_the_smaller_of_the_two_builds(monkeypatch):
    small = [(0, 1, 2, 3, 4, 5)]
    large = [(0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)]
    larger = large + [(0, 1, 2, 6, 7, 8)]

    def layouts_give(wheels):
        def build(parameters, seconds, seed, cancel, found, note):
            for wheel in wheels:
                found(list(wheel))
            return list(wheels[-1])
        monkeypatch.setattr(symmetric_module, "_layout_build", build)

    def blocks_give(wheel):
        monkeypatch.setattr(symmetric_module, "block_build", lambda *args: wheel)

    def halves_give(wheel):
        monkeypatch.setattr(symmetric_module, "half_build", lambda *args: wheel)

    halves_give(None)

    seen: list[int] = []
    notes: list[str] = []
    blocks_give(large)
    layouts_give([larger, large])
    # The same size: the symmetric wheel.  Nothing as large as the block wheel is passed on.
    result = symmetric_build((12, 6, 4, 6), found=lambda wheel: seen.append(len(wheel)))
    assert result == large and seen == [2]
    layouts_give([larger])
    assert symmetric_build((12, 6, 4, 6), note=notes.append) == large
    assert notes == ["Keeping the wheel that was not built by symmetry: 2 lines, against 3"]
    seen.clear()
    layouts_give([larger, small])
    assert symmetric_build((12, 6, 4, 6), found=lambda wheel: seen.append(len(wheel))) == small
    assert seen == [2, 1]
    blocks_give(None)
    seen.clear()
    assert symmetric_build((12, 6, 4, 6), found=lambda wheel: seen.append(len(wheel))) == small
    assert seen == [3, 1]

    def too_large(*args):
        raise EngineError("too large")
    monkeypatch.setattr(symmetric_module, "_layout_build", too_large)
    with pytest.raises(EngineError):
        symmetric_build((12, 6, 4, 6))
    blocks_give(large)
    assert symmetric_build((12, 6, 4, 6)) == large
    # Of the halves and the blocks, the smaller; the halves if they are the same size.
    monkeypatch.setattr(symmetric_module, "_layout_build", lambda *args: list(larger))
    halves_give(small)
    assert symmetric_build((12, 6, 4, 6)) == small
    halves_give(larger)
    assert symmetric_build((12, 6, 4, 6)) == large
    halves_give([(6, 7, 8, 9, 10, 11), (0, 1, 2, 3, 4, 5)])
    assert symmetric_build((12, 6, 4, 6)) == [(6, 7, 8, 9, 10, 11), (0, 1, 2, 3, 4, 5)]


def test_lines_made_from_the_halves_of_a_grid():
    grid = symmetric_module.half_lines(4, 0)
    # 30 halves of 16 points; with each its other half; two points together in 7.
    assert len(set(grid)) == 30 and all(len(line) == 8 for line in grid)
    assert all(tuple(sorted(set(range(16)) - set(line))) in grid for line in grid)
    assert {sum(1 for line in grid if a in line and b in line)
            for a, b in itertools.combinations(range(16), 2)} == {7}
    lines = symmetric_module.half_lines(4, 2)
    assert len(set(lines)) == 30 and all(len(set(line)) == 10 for line in lines)
    assert {number for line in lines for number in line} == set(range(20))
    assert all(tuple(sorted(set(range(20)) - set(line))) in lines for line in lines)
    # A point made into three numbers: its first two go together, the third without them.
    for first in (0, 3):
        assert all((first in line) == (first + 1 in line) != (first + 2 in line) for line in lines)


def test_half_build_gives_the_halves_where_they_cover_everything():
    notes: list[str] = []
    wheel = symmetric_module.half_build((12, 6, 4, 6), note=notes.append)
    assert wheel == sorted(symmetric_module.half_lines(3, 2))
    assert count_uncovered(12, 6, 4, 6, wheel) == 0
    assert notes == ["Halves of a grid of yes/no answers: 14 lines"]
    # The smallest grid whose halves are enough is taken.
    assert len(symmetric_module.half_build((12, 6, 3, 6))) == 6
    # Nearly every number right, a line that is not half, another number picked: none.
    for unsuitable in ((12, 6, 5, 6), (12, 5, 4, 6), (12, 6, 4, 5)):
        assert symmetric_module.half_build(unsuitable) is None
    assert symmetric_module.half_build((12, 6, 4, 6), cancel=lambda: True) is None


def test_a_wheel_that_leaves_a_little_uncovered_is_mended():
    parameters = (10, 5, 4, 5)
    wheel = sorted(symmetric_module.half_lines(3, 1))
    everything = set(range(10))
    # Spoil it: one number of a line swapped for another, and its complement to match.
    for line in wheel:
        spoilt = tuple(sorted(set(line) - {line[-1]} | {min(everything - set(line))}))
        others = [other for other in wheel
                  if set(other) not in (set(line), everything - set(line))]
        damaged = sorted(others + [spoilt, tuple(sorted(everything - set(spoilt)))])
        if len(set(damaged)) == len(wheel) and count_uncovered(*parameters, damaged):
            break
    else:
        pytest.fail("no line spoils the wheel")
    mended = symmetric_module._mended(parameters, damaged, 0.5, 3, lambda: False)
    assert mended and len(set(mended)) == len(wheel)
    assert count_uncovered(*parameters, mended) == 0
    assert all(tuple(sorted(everything - set(line))) in mended for line in mended)
    assert mended == symmetric_module._mended(parameters, damaged, 0.5, 3, lambda: False)
    assert symmetric_module._mended(parameters, damaged, 0.5, 3, lambda: True) is None


def test_building_again_is_seeded_and_gives_a_complete_wheel():
    parameters = (12, 6, 5, 6)
    search = OrbitSearch(parameters, next(layouts(12)).generators, True)
    again = symmetric_module._built_again(search, 0.2, 3, lambda: False)
    assert again and count_uncovered(*parameters, again) == 0
    assert again == symmetric_module._built_again(search, 0.2, 3, lambda: False)
    # The search it was given is left as it was.
    assert search.best_lines == symmetric_module.NO_WHEEL
    assert symmetric_module._built_again(search, 0.2, 3, lambda: True) is None


def test_work_done_apart_leaves_the_random_numbers_of_this_thread_alone():
    def draw():
        return [float(value) for value in symmetric_module._random_numbers(3)]

    symmetric_module._seed(11)
    expected = draw() + draw()
    symmetric_module._seed(11)
    first = draw()
    apart: list = []
    symmetric_module._apart(lambda: apart.extend(draw()), 11)
    assert first + draw() == expected
    assert apart == first                              # seeded the same, in its own thread


@pytest.mark.parametrize("pool,r,complement", [(9, 4, False), (8, 4, True), (10, 3, False)])
def test_subset_orbits_match_brute_force(pool, r, complement):
    generators = next(layouts(pool)).generators
    orbits = subset_orbits(pool, r, generators, complement)

    def images(subset):
        yield from (tuple(sorted(generator[n] for n in subset)) for generator in generators)
        if complement:
            yield tuple(n for n in range(pool) if n not in subset)

    expected = {}
    for subset in itertools.combinations(range(pool), r):
        if subset not in expected:
            orbit, waiting = {subset}, [subset]
            while waiting:
                for image in images(waiting.pop()):
                    if image not in orbit:
                        orbit.add(image)
                        waiting.append(image)
            expected.update(dict.fromkeys(orbit, frozenset(orbit)))
    rows = [tuple(int(n) for n in row) for row in orbits.rows]
    assert sorted(rows) == sorted(expected)
    for orbit in range(orbits.size.size):
        members = {rows[rank] for rank in np.flatnonzero(orbits.index == orbit)}
        assert members == expected[rows[orbits.first[orbit]]]
        assert orbits.size[orbit] == len(members)


def test_orbit_search_keeps_the_counts_right_and_the_wheel_symmetric():
    parameters = (12, 6, 5, 6)                       # the complement is a symmetry here
    generators = next(layouts(12)).generators
    search = OrbitSearch(parameters, generators, True)
    search.run(1.0, (0.5, 0.03), 3)
    wheel = search.wheel()
    assert len(wheel) == search.best_lines and count_uncovered(*parameters, wheel) == 0
    lines = set(wheel)
    for line in wheel:
        assert tuple(n for n in range(12) if n not in line) in lines
        assert all(tuple(sorted(g[n] for n in line)) in lines for g in generators)
    # The running totals agree with the wheel the search is on now.
    now = np.flatnonzero(search.taken)
    assert search.state[1] == search.line_size[now].sum()
    covering = np.zeros_like(search.covering)
    for orbit in now:
        covering[search.flat[search.starts[orbit]:search.starts[orbit + 1]]] += 1
    assert np.array_equal(covering, search.covering)
    assert search.state[2] == search.draw_size[covering == 0].sum()


def test_polishing_in_complement_pairs_keeps_the_wheel_complete():
    parameters = (12, 6, 5, 6)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    search = OrbitSearch(parameters, (), True)
    search.start_from(tickets)                       # made symmetric: every line and its complement
    start = search.best_lines
    assert start <= 2 * len(tickets) and search.lines_now == start
    search.polish(1.5)
    wheel = search.wheel()
    assert len(wheel) == search.best_lines < start
    assert count_uncovered(*parameters, wheel) == 0
    assert all(tuple(n for n in range(12) if n not in line) in set(wheel) for line in wheel)
    search.back_to_best()
    assert search.lines_now == search.best_lines and search.state[2] == 0


def test_twin_searches_share_the_orbits_and_keep_their_own_wheels():
    parameters = (12, 6, 5, 6)
    search = OrbitSearch(parameters, (), True)
    search.run(0.5, (0.5, 0.03), 2)
    lines = search.best_lines
    twin = search.twin()
    assert twin.flat is search.flat and twin.lines is search.lines
    assert twin.best_lines == symmetric_module.NO_WHEEL and not twin.taken.any()
    twin.start_from(search.wheel())
    twin.polish(0.5)
    assert search.best_lines == lines and search.wheel() != [] and twin.best_lines <= lines
    assert count_uncovered(*parameters, twin.wheel()) == 0


@pytest.mark.parametrize("workers", [1, 3])
def test_polish_wheel_works_in_rounds_and_returns_the_smallest_wheel(workers):
    parameters = (12, 6, 5, 6)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    notes: list = []
    smaller: list = []
    wheel = polish_wheel(
        parameters, tickets, 0.4, found=smaller.append, note=notes.append, workers=workers,
        chains=1
    )
    assert count_uncovered(*parameters, wheel) == 0
    assert len(wheel) <= len(tickets)
    assert all(count_uncovered(*parameters, found) == 0 for found in smaller)
    assert (smaller[-1] == wheel) if smaller else (wheel == sorted(tickets))
    rounds = [note for note in notes if note.startswith("Polishing in complement pairs, round")]
    # It stops after three rounds in a row that found nothing.
    assert len(rounds) >= 3 and all("(nothing smaller)" in note for note in rounds[-3:])
    assert all("(nothing smaller)" not in note for note in rounds[:-3][-1:])


def test_polish_wheel_done_several_times_over_gives_the_smallest_of_them():
    parameters = (12, 6, 5, 6)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    alone = [polish_wheel(parameters, tickets, 0.4, workers=2, seed=seed, chains=1) for seed in (7, 8)]
    notes: list = []
    smaller: list = []
    both = polish_wheel(parameters, tickets, 0.4, found=smaller.append, note=notes.append,
                        workers=2, seed=7, chains=2)
    # Each is the polish it would be alone, with seeds 7 and 8; the first wins a tie.
    assert both == min(alone, key=len)
    assert (smaller[-1] == both) if smaller else (both == sorted(tickets))
    assert [len(found) for found in smaller] == sorted({len(found) for found in smaller}, reverse=True)
    assert any(note.startswith("Polishing in complement pairs, search 2 of 2, round 1 ") for note in notes)


def test_polish_wheel_refuses_an_incomplete_wheel():
    with pytest.raises(EngineError):
        polish_wheel((12, 6, 5, 6), [(0, 1, 2, 3, 4, 5)], 0.2, workers=1)


def test_command_line_polishes_a_saved_wheel(tmp_path, capsys):
    arguments = ["12", "6", "5", "6", "--results", str(tmp_path)]
    assert cli.main(arguments) == 0
    path = _saved(tmp_path, 12, 6, 6, 5)

    def saved_lines():
        return [tuple(int(n) - 1 for n in row.split(": ")[1].split())
                for row in path.read_text().splitlines() if re.match(r"\d+ \(", row)]

    before = saved_lines()
    capsys.readouterr()
    assert cli.main(arguments + ["--symmetric", "--symmetric-seconds", "0.4"]) == 0
    printed = capsys.readouterr().out
    after = saved_lines()
    assert f"Polishing the {len(before)} lines in complement pairs" in printed
    assert "Keeping " not in printed                 # nothing was built
    assert count_uncovered(12, 6, 5, 6, after) == 0 and len(after) <= len(before)
    assert f"{len(before)} to {len(after)} lines in " in path.read_text()
    assert "polished in complement pairs, 0.4 seconds per round" in path.read_text()
    assert not list(tmp_path.glob("*.partial.txt"))


def test_command_line_seed_decides_the_symmetric_wheel(tmp_path):
    def build(folder, seed):
        arguments = ["12", "6", "5", "6", "--symmetric", "--symmetric-seconds", "0.3", "--no-report",
                     "--seed", str(seed), "--results", str(tmp_path / folder)]
        assert cli.main(arguments) == 0
        text = _saved(tmp_path / folder, 12, 6, 6, 5).read_text()
        return [row.split(": ")[1] for row in text.splitlines() if re.match(r"\d+ \(", row)]

    assert build("a", 7) == build("b", 7)


def test_command_line_does_not_polish_a_saved_wheel_without_complement_pairs(tmp_path, capsys):
    arguments = ["9", "3", "2", "3", "--results", str(tmp_path)]
    assert cli.main(arguments) == 0
    assert cli.main(arguments + ["--symmetric"]) == 1
    assert "already exists" in capsys.readouterr().out


@pytest.mark.parametrize("parameters", [(12, 6, 5, 6), (10, 5, 3, 4), (9, 3, 2, 3)])
def test_symmetric_build_gives_a_complete_wheel(parameters):
    notes: list = []
    smaller: list = []
    wheel = symmetric_build(
        parameters, 0.6, 5, found=smaller.append, note=notes.append
    )
    assert wheel and len(set(wheel)) == len(wheel)
    assert count_uncovered(*parameters, wheel) == 0
    assert smaller[-1] == wheel
    assert [len(found) for found in smaller] == sorted((len(found) for found in smaller), reverse=True)
    assert any(note.startswith("Keeping ") for note in notes)


def test_the_same_seed_gives_the_same_symmetric_wheel():
    parameters = (12, 6, 5, 6)                       # relaxed and polished by several threads
    first = symmetric_build(parameters, 0.5, 3)
    assert symmetric_build(parameters, 0.5, 3) == first
    assert count_uncovered(*parameters, first) == 0
    plain = (10, 5, 3, 4)                            # relaxed in stages, one search
    assert symmetric_build(plain, 0.5, 3) == symmetric_build(plain, 0.5, 3)


def test_frozen_lines_stay_in_the_wheel_and_the_rest_is_searched():
    parameters = (12, 6, 5, 6)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    search = OrbitSearch(parameters, (), True)
    search.start_from(tickets)
    whole = search.wheel()
    frozen = whole[:20] + [tuple(n for n in range(12) if n not in line) for line in whole[:20]]
    frozen = sorted(set(frozen))
    search.freeze(frozen)
    assert search.best_lines == symmetric_module.NO_WHEEL and not search.taken.any()
    # What the frozen lines cover is covered already, and they are not tried.
    assert search.state[2] == count_uncovered(*parameters, frozen)
    assert not search._frozen[search._free].any()
    search.start_from(whole)
    assert search.lines_now == len(whole) and search.state[1] == len(whole) - len(frozen)
    search.polish(1.0)
    search.run(0.5, (0.22, 0.045), 2)
    wheel = search.wheel()
    assert len(wheel) == search.best_lines <= len(whole)
    assert set(frozen) <= set(wheel) and count_uncovered(*parameters, wheel) == 0
    search.freeze(())                                # let go of them again
    search.start_from(wheel)
    assert search.lines_now == len(wheel) == search.state[1]


def test_polish_wheel_keeps_frozen_lines_until_the_last_rounds():
    parameters = (12, 6, 5, 6)
    tickets: list = []
    generate(parameters, tickets, [], GenerateOptions(), collect([]), lambda: False)
    search = OrbitSearch(parameters, (), True)
    search.start_from(tickets)
    whole = search.wheel()
    frozen = sorted(set(whole[:10] + [tuple(n for n in range(12) if n not in line) for line in whole[:10]]))
    notes: list = []
    smaller: list = []
    wheel = polish_wheel(parameters, whole, 0.3, found=smaller.append, note=notes.append,
                         workers=2, frozen=frozen, chains=1)
    assert count_uncovered(*parameters, wheel) == 0 and len(wheel) <= len(whole)
    thaw = notes.index("Letting go of the frozen lines")
    assert thaw >= 3 and "(nothing smaller)" in notes[-1]
    # Every wheel found while they were frozen has them all.
    before_thaw = [found for found in smaller if len(found) >= len(wheel)]
    assert all(count_uncovered(*parameters, found) == 0 for found in smaller)
    assert wheel == polish_wheel(parameters, whole, 0.3, workers=2, frozen=frozen, chains=1)


def test_lines_in_whole_orbits_of_a_layout_are_found():
    generators = next(layouts(12)).generators
    orbits = subset_orbits(12, 6, generators, True)
    first = [tuple(int(n) for n in row) for row in orbits.rows[orbits.index == 0]]
    second = [tuple(int(n) for n in row) for row in orbits.rows[orbits.index == 5]]
    wheels = [sorted(first + second), sorted(first + second[:-1])]
    assert sorted(symmetric_module._whole_orbits(12, generators, wheels)) == sorted(first)


def test_the_symmetric_core_of_a_wheel_is_its_whole_orbits_and_never_all_of_it():
    generators = next(layouts(12)).generators
    orbits = subset_orbits(12, 6, generators, True)
    first = [tuple(int(n) for n in row) for row in orbits.rows[orbits.index == 0]]
    second = [tuple(int(n) for n in row) for row in orbits.rows[orbits.index == 5]]
    core = symmetric_module.symmetric_core((12, 6, 5, 6), sorted(first + second[:-1]))
    assert set(first) <= set(core) and not set(second) & set(core)
    # A wheel that is all whole orbits under a layout is not frozen whole by it.
    assert len(symmetric_module.symmetric_core((12, 6, 5, 6), sorted(first + second))) < len(first + second)


def test_a_search_cut_short_still_gives_a_complete_wheel():
    parameters = (12, 6, 5, 6)
    wheel = symmetric_build(parameters, 5.0, cancel=lambda: True)
    assert count_uncovered(*parameters, wheel) == 0


def test_symmetric_build_refuses_wheels_that_are_too_large():
    with pytest.raises(EngineError):
        symmetric_build((40, 10, 5, 6), 0.1)


def test_command_line_builds_a_symmetric_wheel(tmp_path, capsys):
    arguments = ["12", "6", "5", "6", "--symmetric", "--symmetric-seconds", "0.5",
                 "--results", str(tmp_path)]
    assert cli.main(arguments) == 0
    plain = _saved(tmp_path, 12, 6, 6, 5).read_text()
    lines = [tuple(int(n) - 1 for n in row.split(": ")[1].split())
             for row in plain.splitlines() if re.match(r"\d+ \(", row)]
    assert count_uncovered(12, 6, 5, 6, lines) == 0
    printed = capsys.readouterr().out
    assert "Guarantee MET" in plain and "Keeping " in printed
    assert not list(tmp_path.glob("*.partial.txt"))
    # Full search ran as well, and the smaller of the two wheels was saved.
    counts = re.search(r"Symmetric build: (\d+) lines; full search: (\d+) lines; keeping the (.+) wheel", printed)
    full: list = []
    generate((12, 6, 5, 6), full, [], GenerateOptions(), collect([]), lambda: False)
    assert int(counts.group(2)) == len(full)
    assert len(lines) == min(int(counts.group(1)), len(full))
    assert counts.group(3) == ("full search" if len(full) < int(counts.group(1)) else "symmetric")


def test_constructed_wheels_keep_to_a_limit_of_their_own(monkeypatch):
    # The symmetric search takes larger wheels than the constructions do.
    assert symmetric_module.CONSTRUCTED_LIMIT < symmetric_module.SUBSET_LIMIT
    assert symmetric_module.half_build((12, 6, 4, 6)) is not None
    monkeypatch.setattr(symmetric_module, "CONSTRUCTED_LIMIT", 10)
    assert symmetric_module.half_build((12, 6, 4, 6)) is None
    assert symmetric_module.block_build((12, 6, 4, 6), seconds=0.2) is None
    # The layouts are still tried.
    assert OrbitSearch((12, 6, 4, 6), next(layouts(12)).generators, True).line_size.size


def test_symmetric_pairs_sets_how_large_a_symmetry_may_leave_the_wheel(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(symmetric_module, "RELATION_LIMIT", symmetric_module.RELATION_LIMIT)
    arguments = ["10", "6", "4", "5", "--symmetric", "--symmetric-seconds", "0.3", "--no-report",
                 "--results", str(tmp_path)]
    # So few pairs that no layout is small enough: full search only, as for a wheel too large.
    assert cli.main(arguments + ["--symmetric-pairs", "0.00001"]) == 0
    assert symmetric_module.RELATION_LIMIT == 10
    assert "Building with full search only" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(arguments + ["--symmetric-pairs", "0"])


def test_a_search_that_runs_out_of_memory_is_too_large(monkeypatch):
    def no_memory(*args):
        raise MemoryError

    monkeypatch.setattr(symmetric_module, "_relation", no_memory)
    with pytest.raises(EngineError, match="too large"):
        OrbitSearch((12, 6, 4, 6), next(layouts(12)).generators, True)


def test_symmetric_falls_back_to_full_search_when_the_wheel_is_too_large(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(symmetric_module, "SUBSET_LIMIT", 10)
    arguments = ["10", "6", "4", "5", "--symmetric", "--symmetric-seconds", "0.5",
                 "--results", str(tmp_path)]
    assert cli.main(arguments) == 0
    assert "Building with full search only" in capsys.readouterr().out
    assert "Guarantee MET" in _saved(tmp_path, 10, 6, 5, 4).read_text()


def test_export_writes_only_the_lines_beside_the_results_file(tmp_path, capsys):
    from unimatrix_zero import export

    assert cli.main(["9", "4", "2", "3", "--results", str(tmp_path)]) == 0
    saved = cli.saved_wheel_path(str(tmp_path), (9, 4, 3, 2))
    before = open(saved).read()
    tickets = cli.read_wheel(before)[1]
    capsys.readouterr()
    assert export.main([saved]) == 0
    target = saved[:-len(".txt")] + ".export.txt"
    assert f"{len(tickets)} lines written to {target}" in capsys.readouterr().out
    # One line a row, two digits a number, and nothing else; the results file as it was.
    rows = open(target).read().splitlines()
    assert rows == [" ".join(f"{number + 1:02d}" for number in ticket) for ticket in tickets]
    assert open(saved).read() == before
    # A file with no wheel in it, or no file: said, and nothing written.
    empty = tmp_path / "empty.txt"
    empty.write_text("nothing here\n")
    assert export.main([str(empty), str(tmp_path / "missing.txt")]) == 1
    assert "not exported" in capsys.readouterr().err
    assert not (tmp_path / "empty.export.txt").exists()
    # An exported file is not taken for a saved wheel.
    assert cli.saved_wheel_path(str(tmp_path), (9, 4, 3, 2)) == saved


def test_join_builds_a_wheel_from_two_saved_wheels_of_one_number_fewer(tmp_path, capsys):
    """--join: draws without the highest number are covered by the saved wheel
    of one number fewer, draws with it by the saved wheel of one fewer of
    everything with the highest number added to its lines."""
    results = str(tmp_path)
    # Neither part is saved yet: the join says what to build and builds nothing.
    assert cli.main(["9", "4", "3", "4", "--join", "--results", results]) == 1
    said = capsys.readouterr().out
    assert "8 4 3 4" in said and "8 3 2 3" in said
    assert cli.saved_wheel_path(results, (9, 4, 4, 3)) is None
    assert cli.main(["8", "4", "3", "4", "--no-report", "--results", results]) == 0
    assert cli.main(["8", "3", "2", "3", "--no-report", "--results", results]) == 0
    without = cli.load_saved_wheel(cli.saved_wheel_path(results, (8, 4, 4, 3)), 8, 4)[0]
    with_it = cli.load_saved_wheel(cli.saved_wheel_path(results, (8, 3, 3, 2)), 8, 3)[0]
    assert cli.main(["9", "4", "3", "4", "--join", "--no-report", "--results", results]) == 0
    joined = cli.load_saved_wheel(cli.saved_wheel_path(results, (9, 4, 4, 3)), 9, 4)[0]
    assert count_uncovered(9, 4, 3, 4, joined) == 0
    assert set(joined) == set(without) | {ticket + (8,) for ticket in with_it}


def test_join_is_refused_where_a_part_would_not_be_a_wheel(tmp_path, capsys):
    assert cli.joined_parts((21, 10, 10, 9)) == ((20, 10, 10, 9), (20, 9, 9, 8))
    # The second part would guarantee one number fewer than a wheel may.
    assert cli.joined_parts((9, 4, 3, 2)) == ()
    assert cli.main(["9", "4", "2", "3", "--join", "--results", str(tmp_path)]) == 1
    assert "cannot be joined" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["9", "4", "3", "4", "--join", "--symmetric", "--results", str(tmp_path)])


def test_reference_starts_from_a_wheel_in_the_reference_directory(tmp_path, capsys):
    """--reference: the wheel in results/reference stands in for a build; a
    smaller wheel goes in the results, and the reference is left as it is."""
    results = tmp_path / "results"
    elsewhere = str(tmp_path / "elsewhere")
    # No reference wheel yet.
    assert cli.main(["9", "4", "2", "3", "--reference", "--results", str(results)]) == 1
    assert "No reference wheel" in capsys.readouterr().out
    assert cli.main(["9", "4", "2", "3", "--no-report", "--results", elsewhere]) == 0
    wheel = cli.load_saved_wheel(cli.saved_wheel_path(elsewhere, (9, 4, 3, 2)), 9, 4)[0]
    # A reference with lines to spare: the wheel and every line it lacks from 1 2 3 x.
    spare = [(0, 1, 2, last) for last in range(3, 9) if (0, 1, 2, last) not in wheel]
    padded = sorted(wheel + spare)
    directory = results / cli.REFERENCE_DIRECTORY
    directory.mkdir(parents=True)
    reference = directory / f"09,04,02,03={len(padded)}.txt"
    text = "".join(" ".join(f"{number + 1:02d}" for number in ticket) + chr(10) for ticket in padded)
    reference.write_text(text)
    # Without --optimise nothing is gained: the reference itself is saved as the result.
    capsys.readouterr()
    assert cli.main(["9", "4", "2", "3", "--reference", "--no-rebuild", "--no-report",
                     "--results", str(results)]) == 0
    assert "the reference wheel is saved as the result" in capsys.readouterr().out
    kept = cli.saved_wheel_path(str(results), (9, 4, 3, 2))
    assert kept.endswith(f"09,04,02,03={len(padded)}.txt")
    assert sorted(cli.load_saved_wheel(kept, 9, 4)[0]) == padded
    assert "lines of the reference wheel, unchanged" in open(kept).read()
    # That result is as small as the reference, so --optimise carries on from it.
    assert cli.main(["9", "4", "2", "3", "--reference", "--no-rebuild", "--optimise",
                     "--optimise-seconds", "1", "--optimise-attempts", "1", "--no-report",
                     "--results", str(results)]) == 0
    saved = cli.saved_wheel_path(str(results), (9, 4, 3, 2))
    smaller = cli.load_saved_wheel(saved, 9, 4)[0]
    assert len(smaller) < len(padded) and count_uncovered(9, 4, 2, 3, smaller) == 0
    assert "reference wheel" in open(saved).read()
    assert reference.read_text() == text
    # The saved wheel is now the smaller: the reference is passed over.
    capsys.readouterr()
    assert cli.main(["9", "4", "2", "3", "--reference", "--results", str(results)]) == 1
    assert "already as small" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["9", "4", "2", "3", "--reference", "--join", "--results", str(results)])


def test_near_symmetries_of_a_wheel_are_found_and_it_is_rebuilt_with_them(tmp_path, capsys):
    """A wheel that a turn of the ring leaves unchanged, with a few lines taken
    out: the turn is no longer a symmetry but is found as a near one, and the
    rebuilt wheel is complete."""
    pool, pick = 9, 4
    turn = tuple((number + 1) % pool for number in range(pool))
    search = symmetric_module.OrbitSearch((pool, pick, 3, 4), (turn,), False)
    symmetric_module._seed(3)
    search.run(1.0, symmetric_module.BUILD_HEAT, 2)
    whole = search.wheel()
    assert count_uncovered(pool, pick, 3, 4, whole) == 0
    wheel = whole[2:]                                 # no longer symmetric
    near = symmetric_module.near_symmetries(pool, wheel)
    assert near == sorted(near) and tuple(range(pool)) not in [change for _, change in near]
    lines = set(wheel)
    for missed, change in near[:5]:
        moved = {tuple(sorted(change[number] for number in line)) for line in wheel}
        assert missed == len(moved - lines)
    generators, grown = symmetric_module.rebuild_symmetry(pool, wheel)
    assert generators and set(wheel) <= set(grown)
    for change in generators:
        assert {tuple(sorted(change[number] for number in line)) for line in grown} == set(grown)
    rebuilt = symmetric_module.rebuild_wheel((pool, pick, 3, 4), grown, 0.5, seed=1)
    assert rebuilt is not None and count_uncovered(pool, pick, 3, 4, rebuilt) == 0
    assert rebuilt == symmetric_module.rebuild_wheel((pool, pick, 3, 4), grown, 0.5, seed=1)
    # From the command line: the reference is rebuilt before anything else.
    directory = tmp_path / cli.REFERENCE_DIRECTORY
    directory.mkdir()
    (directory / f"09,04,03,04={len(grown)}.txt").write_text(
        "".join(" ".join(f"{number + 1:02d}" for number in line) + chr(10) for line in grown))
    assert cli.main(["9", "4", "3", "4", "--reference", "--symmetric-seconds", "0.5", "--no-report",
                     "--results", str(tmp_path)]) == 0
    assert "near symmetr" in capsys.readouterr().out


SWAP_START = [
    (0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (1, 2, 5, 6, 9), (3, 4, 7, 8, 9),
    (1, 2, 3, 4, 5), (1, 2, 6, 7, 8), (0, 1, 2, 3, 9), (0, 1, 2, 4, 9),
]


@pytest.mark.skipif(not swap_module.available, reason="needs numba")
def test_swap_search_takes_a_line_out_and_gives_the_same_wheel_every_time():
    """10/5/3/4: the 8 lines a plain build gives come down to 7, the fewest there can be."""
    parameters = (10, 5, 3, 4)
    assert count_uncovered(*parameters, SWAP_START) == 0
    seen, notes = [], []
    wheel = swap_module.swap_search(parameters, SWAP_START, 0.0002, seed=2, reduced=seen.append, note=notes.append)
    assert len(wheel) == 7 and len(set(wheel)) == 7 and count_uncovered(*parameters, wheel) == 0
    assert seen and len(seen[-1]) == 7
    # One search for each step of the ladder, reported in its order.
    assert len(notes) == 1 + len(swap_module.HEAT_LADDER) and notes[0].startswith("8 searches")
    assert swap_module.swap_search(parameters, SWAP_START, 0.0002, seed=2) == wheel
    # One heat for every search, when it is given.
    again = []
    swap_module.swap_search(parameters, SWAP_START, 0.0001, seed=3, heat=0.2, note=again.append)
    assert again[0].endswith(", ".join(["0.2"] * len(swap_module.HEAT_LADDER)))
    with pytest.raises(EngineError):
        swap_module.swap_search(parameters, SWAP_START[:5], 0.0001)


@pytest.mark.skipif(not swap_module.available, reason="needs numba")
def test_swap_search_counts_the_combinations_of_a_line_as_the_engine_does():
    """Ranges past 55 keep their numbers in two words; the ranks must still be the engine's."""
    for parameters, line in (((60, 4, 2, 3), (0, 20, 54, 59)), ((12, 5, 3, 6), (1, 4, 6, 10, 11))):
        search = swap_module._Search(parameters, [line], 1.0, 0)
        engine = CoverageEngine(*parameters, track_tables=False)
        engine.add_ticket(line)
        assert np.array_equal(search.count > 0, engine._count > 0)
        assert int(search.state[0]) == engine.uncovered
        assert search.wheel(1) == [line]


@pytest.mark.skipif(not swap_module.available, reason="needs numba")
def test_swap_and_auto_from_the_command_line(tmp_path, capsys):
    results = str(tmp_path / "results")
    rows = [f"{index} (0%): {' '.join(str(number + 1) for number in line)}" for index, line in enumerate(SWAP_START, 1)]
    os.makedirs(results)
    with open(os.path.join(results, "10,05,03,04=8.txt"), "w") as file:
        file.write(chr(10).join(["*****"] + rows + ["*****", "Total number of lines: 8"]))
    # A saved wheel is made smaller, and the run is on its record.
    assert cli.main(["10", "5", "3", "4", "--swap", "--swap-effort", "0.0002", "--no-report",
                     "--results", results]) == 0
    saved = cli.saved_wheel_path(results, (10, 5, 4, 3))
    assert saved.endswith("10,05,03,04=7.txt") and "swap search, effort 0.0002, seed 2" in open(saved).read()
    # --auto with a wheel saved: --optimise and --swap on that wheel.
    capsys.readouterr()
    assert cli.main(["10", "5", "3", "4", "--auto", "--symmetric-seconds", "0.5", "--optimise-seconds", "0.2",
                     "--optimise-attempts", "1", "--swap-effort", "0.0001", "--no-report",
                     "--results", results]) == 0
    out = capsys.readouterr().out
    assert "Auto: a wheel is already saved" in out and "by swapping lines" in out
    # The wheel from smaller wheels is tried as well, and the smaller of the two kept.
    assert "Wheel so far: 7 lines; now building from smaller wheels" in out
    assert cli.saved_wheel_path(results, (10, 5, 4, 3)).endswith("10,05,03,04=7.txt")
    # 10/5/3/4 is not a wheel --lonely is for (Line length is not Picked).
    assert "lonely" not in out
    # --auto with nothing saved: a symmetric build first.  (In a directory of its
    # own: the run above saved the smaller wheels it built.)
    results = str(tmp_path / "nothing saved")
    assert cli.main(["9", "4", "2", "3", "--auto", "--symmetric-seconds", "0.5", "--optimise-seconds", "0.2",
                     "--optimise-attempts", "1", "--swap-effort", "0.0001", "--no-report",
                     "--results", results]) == 0
    assert "Auto: nothing is saved" in capsys.readouterr().out
    assert cli.saved_wheel_path(results, (9, 4, 3, 2)) is not None


@pytest.mark.skipif(not weighted_module.available, reason="needs numba")
def test_weighted_search_takes_a_line_out_and_gives_the_same_wheel_every_time():
    """10/5/3/4: the 8 lines a plain build gives come down to 7, the fewest there can be."""
    parameters = (10, 5, 3, 4)
    seen, notes = [], []
    wheel = weighted_module.weighted_search(
        parameters, SWAP_START, 0.0001, seed=2, reduced=seen.append, note=notes.append)
    assert len(wheel) == 7 and len(set(wheel)) == 7 and count_uncovered(*parameters, wheel) == 0
    assert seen and len(seen[-1]) == 7
    # Every search is reported, in its order, and the kinds take turns.
    assert len(notes) == 1 + weighted_module.SEARCHES and notes[0].startswith("8 weighted searches")
    assert "(plateau)" in notes[1] and "(weighted)" in notes[2]
    assert weighted_module.weighted_search(parameters, SWAP_START, 0.0001, seed=2) == wheel
    # One kind alone, and fewer searches, when asked.
    alone = []
    weighted_module.weighted_search(parameters, SWAP_START, 0.0001, kinds=("weighted",), searches=2, note=alone.append)
    assert len(alone) == 3 and all("(weighted)" in note for note in alone[1:])
    # A wheel that cannot be smaller comes back as it is, and an incomplete one is refused.
    assert weighted_module.weighted_search((6, 3, 3, 6), [(0, 1, 2)], 0.0001) == [(0, 1, 2)]
    with pytest.raises(EngineError):
        weighted_module.weighted_search(parameters, SWAP_START[:5], 0.0001)
    with pytest.raises(EngineError, match="ranges up to"):
        weighted_module.weighted_search((40, 5, 2, 5), [(0, 1, 2, 3, 4)], 0.0001)


@pytest.mark.skipif(not weighted_module.available, reason="needs numba")
def test_weighted_search_keeps_count_of_what_only_one_line_covers():
    """The counts, and how much each line is needed, stay right as lines come and go."""
    parameters = (12, 5, 3, 6)
    rng = random.Random(5)
    lines = sorted({tuple(sorted(rng.sample(range(12), 5))) for _ in range(14)})
    search = weighted_module._Search(parameters, lines, "weighted", 1)

    def check():
        engine = CoverageEngine(*parameters, track_tables=False)
        held = search.wheel()
        for line in held:
            engine.add_ticket(line)
        covered = (search.word >> 16) & 0xFF
        assert np.array_equal(covered[: engine._count.size] > 0, engine._count > 0)
        assert search.uncovered == engine.uncovered
        assert int(search.state[5]) == int((covered == 1).sum())
        # A line is needed for the draws nothing else covers (every weight is still 1).
        for index in range(search.lines):
            alone = CoverageEngine(*parameters, track_tables=False)
            for other in range(search.lines):
                if other != index:
                    alone.add_ticket(tuple(n for n in range(12) if search.bits[other] >> n & 1))
            assert int(search.need[index]) == alone.uncovered - engine.uncovered

    check()
    search.take_out()
    assert search.lines == len(lines) - 1
    check()
    search.take_out()
    check()


@pytest.mark.skipif(not weighted_module.available, reason="needs numba")
def test_weighted_from_the_command_line(tmp_path, capsys):
    results = str(tmp_path / "results")
    rows = [f"{index} (0%): {' '.join(str(number + 1) for number in line)}" for index, line in enumerate(SWAP_START, 1)]
    os.makedirs(results)
    with open(os.path.join(results, "10,05,03,04=8.txt"), "w") as file:
        file.write(chr(10).join(["*****"] + rows + ["*****", "Total number of lines: 8"]))
    assert cli.main(["10", "5", "3", "4", "--weighted", "--weighted-effort", "0.0001", "--no-report",
                     "--results", results]) == 0
    saved = cli.saved_wheel_path(results, (10, 5, 4, 3))
    assert saved.endswith("10,05,03,04=7.txt")
    assert "weighted searches, effort 0.0001, seed 2" in open(saved).read()
    assert "weighted searches" in capsys.readouterr().out


def test_coded_build_is_complete_and_the_same_every_time():
    for parameters in ((12, 4, 4, 8), (16, 6, 6, 10), (16, 6, 6, 11)):
        wheel = coded_module.coded_build(parameters, seed=2)
        assert count_uncovered(*parameters, wheel) == 0
        assert wheel == sorted(set(wheel)) and all(len(line) == parameters[1] for line in wheel)
        assert wheel == coded_module.coded_build(parameters, seed=2)
        # No line can be done without.
        for at in range(len(wheel)):
            assert count_uncovered(*parameters, wheel[:at] + wheel[at + 1:]) > 0


def test_coded_build_keeps_the_smallest_of_several_tries():
    parameters = (16, 6, 6, 10)
    notes = []
    several = coded_module.coded_build(parameters, seed=2, note=notes.append, tries=3)
    singles = [coded_module.coded_build(parameters, seed=seed) for seed in (2, 3, 4)]
    assert several == min(singles, key=len)
    assert len(notes) == 3 and all(note.startswith('Seed ') for note in notes)


def test_whole_block_lines_are_chosen_again_with_fewer():
    # 16/6/6/10: a line can be one whole block and two numbers more.  A wheel
    # padded with every such line of the first block gets most of them back out.
    parameters = (16, 6, 6, 10)
    wheel = coded_module.coded_build(parameters, seed=2)
    padded = sorted(set(wheel) | {
        (0, 1, 2, 3) + pair for pair in itertools.combinations(range(4, 16), 2)
    })
    binom = coded_module._binomials(17)
    covering = np.zeros(comb(16, 10), dtype=np.int32)
    coded_module._counted(np.array(padded, dtype=np.int64), 16, 10, binom, covering)
    fewer = coded_module._fewer_whole_block_lines(
        padded, parameters, binom, covering, np.random.default_rng(1))
    assert count_uncovered(*parameters, fewer) == 0
    assert len(fewer) < len(wheel) + 15 < len(padded)
    # The count of lines covering each draw was kept up to date.
    again = np.zeros_like(covering)
    coded_module._counted(np.array(fewer, dtype=np.int64), 16, 10, binom, again)
    assert (again == covering).all()
    # Nothing to choose again where a line is not whole blocks and two numbers.
    other = coded_module.coded_build((20, 8, 8, 13), seed=2)
    assert coded_module._fewer_whole_block_lines(
        other, (20, 8, 8, 13), coded_module._binomials(21), np.zeros(1, dtype=np.int32),
        np.random.default_rng(1)) == other


def test_coded_build_only_for_wheels_that_fit():
    assert coded_module.fits((24, 10, 10, 16))
    for parameters in ((24, 10, 8, 16), (22, 10, 10, 16), (24, 8, 8, 16), (8, 2, 2, 4)):
        assert not coded_module.fits(parameters)
        with pytest.raises(EngineError):
            coded_module.coded_build(parameters)


def test_coded_from_the_command_line(tmp_path, capsys):
    results = str(tmp_path / "results")
    assert cli.main(["16", "6", "6", "10", "--coded", "--coded-tries", "2", "--no-report",
                     "--results", results]) == 0
    saved = cli.saved_wheel_path(results, (16, 6, 10, 6))
    wheel = cli.load_saved_wheel(saved, 16, 6)[0]
    assert count_uncovered(16, 6, 6, 10, wheel) == 0
    assert len(wheel) == len(coded_module.coded_build((16, 6, 6, 10), seed=2, tries=2))
    assert "built in blocks of four from coded pairs, 2 tries from seed 2" in open(saved).read()
    assert "Coded build" in capsys.readouterr().out
    # --auto with nothing saved, for a wheel of this shape: a coded build first.
    assert cli.main(["12", "4", "4", "8", "--auto", "--optimise-seconds", "0.2", "--optimise-attempts", "1",
                     "--weighted-effort", "0.0001", "--swap-effort", "0.0001", "--no-report",
                     "--results", results]) == 0
    assert "a new build with --coded" in capsys.readouterr().out
    assert cli.saved_wheel_path(results, (12, 4, 8, 4)) is not None
    # A wheel that does not fit is built with full search, and says so.
    assert cli.main(["10", "5", "3", "4", "--coded", "--no-report", "--results", results]) == 0
    assert "Building with full search" in capsys.readouterr().out


def test_lonely_build_is_complete_the_same_every_time_and_no_larger_than_full_search():
    parameters = (16, 6, 4, 6)
    wheel = lonely_module.lonely_build(parameters)
    assert count_uncovered(*parameters, wheel) == 0
    assert wheel == lonely_module.lonely_build(parameters)
    # With no weighting up it is full search itself, less the lines not needed at the end.
    plain = lonely_module.lonely_build(parameters, power=0.0)
    assert count_uncovered(*parameters, plain) == 0
    assert len(wheel) <= len(plain)
    # Every line is needed: without any one of them a draw is left uncovered.
    for at in range(0, len(wheel), 7):
        assert count_uncovered(*parameters, wheel[:at] + wheel[at + 1:]) > 0


def test_lonely_build_only_for_wheels_with_lines_as_long_as_the_draw():
    assert lonely_module.fits((30, 10, 8, 10))
    for parameters in ((24, 10, 10, 16), (20, 10, 8, 11), (16, 6, 6, 6)):
        assert not lonely_module.fits(parameters)
        with pytest.raises(EngineError):
            lonely_module.lonely_build(parameters)


def test_lonely_from_the_command_line(tmp_path, capsys):
    results = str(tmp_path / "results")
    assert cli.main(["14", "6", "4", "6", "--lonely", "--lonely-power", "2", "--no-report",
                     "--results", results]) == 0
    saved = cli.saved_wheel_path(results, (14, 6, 6, 4))
    wheel = cli.load_saved_wheel(saved, 14, 6)[0]
    assert count_uncovered(14, 6, 4, 6, wheel) == 0
    assert wheel == lonely_module.lonely_build((14, 6, 4, 6), power=2.0)
    assert "built by full search with the lonely draws weighted up (power 2)" in open(saved).read()
    assert "Lonely-draws-first build" in capsys.readouterr().out
    # A wheel of another kind is built with full search, and says so.
    assert cli.main(["10", "5", "3", "4", "--lonely", "--no-report", "--results", results]) == 0
    assert "Building with full search" in capsys.readouterr().out


def test_auto_tries_the_lonely_build_once_for_a_wheel_it_is_for(tmp_path, capsys):
    results = str(tmp_path / "results")
    arguments = ["12", "5", "4", "5", "--auto", "--symmetric-seconds", "0.5", "--optimise-seconds", "0.2",
                 "--optimise-attempts", "1", "--weighted-effort", "0.0001", "--swap-effort", "0.0001",
                 "--no-report", "--results", results]
    assert cli.main(arguments) == 0
    out = capsys.readouterr().out
    lonely = len(lonely_module.lonely_build((12, 5, 4, 5)))
    assert "and the one with the lonely draws first (--lonely)" in out
    assert f"lonely-draws-first build: {lonely} lines" in out
    saved = cli.saved_wheel_path(results, (12, 5, 5, 4))
    wheel = cli.load_saved_wheel(saved, 12, 5)[0]
    assert count_uncovered(12, 5, 4, 5, wheel) == 0 and len(wheel) <= lonely
    assert f"full search with the lonely draws weighted up (power 1.5) gave {lonely} lines" in open(saved).read()
    # It is on the wheel's record, and gives the same wheel every time: not built again.
    assert cli.main(arguments) == 0
    assert "now building with the lonely draws first" not in capsys.readouterr().out


def test_report_built_a_size_at_a_time_is_the_report_counted_line_by_line(monkeypatch):
    import random
    import unimatrix_zero.report as report_module
    chosen = random.Random(3)
    for pool, pick, picked, guarantee, count in (
        (12, 5, 6, 4, 30), (14, 6, 7, 6, 80), (10, 3, 5, 3, 12), (9, 2, 4, 2, 7), (11, 5, 3, 3, 9), (13, 4, 13, 4, 20),
    ):
        tickets = [tuple(sorted(chosen.sample(range(pool), pick))) for _ in range(count)]
        tickets.append(tickets[0])
        assert report_module.quick_report(pool, pick, picked, tickets)
        quick = report_module.build_report(pool, pick, picked, guarantee, tickets)
        with monkeypatch.context() as patch:
            # No room for the counts: every line is counted against every combination.
            patch.setattr(report_module, "PHYSICAL_MEMORY", 0)
            assert not report_module.quick_report(pool, pick, picked, tickets)
            assert quick == report_module.build_report(pool, pick, picked, guarantee, tickets)


def test_a_wheel_too_large_to_search_is_put_together_from_smaller_wheels(tmp_path, capsys, monkeypatch):
    import unimatrix_zero.engine as engine_module
    results = str(tmp_path / "results")
    arguments = ["20", "6", "4", "8", "--auto", "--symmetric-seconds", "0.5", "--results", results]
    with monkeypatch.context() as patch:
        # With this little memory 20/6/4/8 cannot be kept track of; its smaller wheels can.
        patch.setattr(engine_module, "MEMORY_LIMIT_BYTES", 500_000)
        assert not engine_module.fits_in_memory(20, 6, 4, 8) and engine_module.fits_in_memory(11, 6, 4, 5)
        assert cli.main(arguments) == 0
        out = capsys.readouterr().out
        assert "more than can be kept track of on this machine" in out
        assert "Building the smaller wheel" in out and "No coverage report" in out
        assert "Cannot build this wheel" not in out
        saved = cli.saved_wheel_path(results, (20, 6, 8, 4))
        # Run again, nothing is written: the wheel saved is as small as the smaller wheels give.
        assert cli.main(arguments) == 0
        assert "is already saved with" in capsys.readouterr().out
        # A way to come by the wheel that was asked for by name is still tried as asked.
        assert cli.main(arguments + ["--symmetric", "--overwrite"]) == 1
        assert "Cannot build this wheel" in capsys.readouterr().out
        # Moved to the folder for its range, it is the wheel kept: nothing is written.
        folder = tmp_path / "results" / "v=20"
        folder.mkdir()
        saved = shutil.move(saved, str(folder))
        assert cli.main(arguments) == 0
        assert f"{saved} is already saved with" in capsys.readouterr().out
        assert cli.saved_wheel_path(results, (20, 6, 8, 4)) == saved and os.listdir(folder) == [os.path.basename(saved)]
        assert not any(name.startswith("20,06,04,08=") for name in os.listdir(results))
    wheel = cli.load_saved_wheel(saved, 20, 6)[0]
    assert count_uncovered(20, 6, 4, 8, wheel) == 0
    text = open(saved).read()
    assert "Made from smaller wheels" in text
    assert report_module.saved_commands(text)[-1].endswith("python -m unimatrix_zero 20 6 4 8 --auto --symmetric-seconds 0.5")
    plan = compose_module.Plan((20, 6, 8, 4), {
        key: value for key, value in compose_module.saved_wheels(results).items() if key != (20, 6, 8, 4)
    })
    assert len(wheel) == plan.lines_of()


def test_families_build_is_complete_made_of_whole_families_and_the_same_every_time():
    parameters = (16, 6, 6, 8)
    notes = []
    wheel, power, ways = families_module.families_build(parameters, note=notes.append)
    assert count_uncovered(*parameters, wheel) == 0
    assert (wheel, power, ways) == families_module.families_build(parameters)
    # The ring is tried with all its multipliers, and then with every second one.
    assert ways == 156 and any(note.startswith("Ring of 13, 3 standing still: 78 ways") for note in notes)
    # The ring is of 13, with three numbers standing still: turned or doubled, the wheel is itself.
    assert families_module.ring(16) == 13 and notes[0].startswith("Ring of 13, 3 standing still: 156 ways")
    lines = set(wheel)
    for line in wheel:
        for move in (lambda n: (n + 1) % 13, lambda n: 2 * n % 13):
            assert tuple(sorted(move(n) if n < 13 else n for n in line)) in lines
    # The smallest of the powers is the one kept.
    sizes = {p: len(families_module.families_build(parameters, powers=(p,))[0]) for p in (0.0, 2.0)}
    assert len(wheel) == min(sizes.values()) and len(wheel) <= sizes[0.0]


def test_families_build_only_for_wheels_with_a_line_among_the_numbers_drawn(monkeypatch):
    assert families_module.fits((30, 10, 10, 15)) and families_module.within_reach((16, 6, 6, 8))
    for parameters in ((30, 10, 8, 10), (16, 6, 6, 6), (33, 10, 10, 15), (4, 2, 2, 3)):
        assert not families_module.fits(parameters) and not families_module.within_reach(parameters)
        with pytest.raises(EngineError):
            families_module.families_build(parameters)
    # A wheel of the kind with more lines and draws than may be worked through is left alone.
    monkeypatch.setattr(families_module, "WORK_LIMIT", 1000)
    assert families_module.fits((16, 6, 6, 8)) and not families_module.within_reach((16, 6, 6, 8))
    with pytest.raises(EngineError):
        families_module.families_build((16, 6, 6, 8))


def test_families_from_the_command_line(tmp_path, capsys):
    results = str(tmp_path / "results")
    assert cli.main(["14", "5", "5", "7", "--families", "--no-report", "--results", results]) == 0
    saved = cli.saved_wheel_path(results, (14, 5, 7, 5))
    wheel = cli.load_saved_wheel(saved, 14, 5)[0]
    assert count_uncovered(14, 5, 5, 7, wheel) == 0
    built, power, ways = families_module.families_build((14, 5, 5, 7))
    assert wheel == built
    record = f"built from whole families of lines round a ring, the lonely draws first (power {power:g}, {ways} ways)"
    assert record in open(saved).read()
    assert "Build from families of lines" in capsys.readouterr().out
    # A wheel of another kind is built with full search, and says so.
    assert cli.main(["10", "5", "3", "4", "--families", "--no-report", "--results", results]) == 0
    assert "Building with full search" in capsys.readouterr().out


def test_auto_tries_the_families_build_once_for_a_wheel_it_is_for(tmp_path, capsys):
    results = str(tmp_path / "results")
    arguments = ["11", "4", "4", "6", "--auto", "--symmetric-seconds", "0.5", "--optimise-seconds", "0.2",
                 "--optimise-attempts", "1", "--weighted-effort", "0.0001", "--swap-effort", "0.0001",
                 "--no-report", "--results", results]
    assert cli.main(arguments) == 0
    out = capsys.readouterr().out
    families = len(families_module.families_build((11, 4, 4, 6))[0])
    assert "and the one from families of lines (--families)" in out
    assert f"build from families of lines: {families} lines" in out
    saved = cli.saved_wheel_path(results, (11, 4, 6, 4))
    wheel = cli.load_saved_wheel(saved, 11, 4)[0]
    assert count_uncovered(11, 4, 4, 6, wheel) == 0 and len(wheel) <= families
    assert f"whole families of lines round a ring, the lonely draws first (power 0, 110 ways) gave {families} lines" in open(saved).read()
    # It is on the wheel's record, and gives the same wheel every time: not built again.
    assert cli.main(arguments) == 0
    assert "now building from families of lines" not in capsys.readouterr().out


def test_a_layout_with_too_many_coverings_to_count_is_passed_over_at_once(monkeypatch):
    # 30/10/2/20: a line covers 30 million combinations, and no layout leaves
    # few enough orbits of lines; nothing may be tabulated to find that out.
    def tabulated(*arguments, **named):
        raise AssertionError("orbits were worked out")

    monkeypatch.setattr(symmetric_module, "subset_orbits", tabulated)
    for layout in layouts(30):
        with pytest.raises(EngineError, match="too large"):
            OrbitSearch((30, 10, 2, 20), layout.generators, False)
    # With the limit lower than its orbits, a small wheel is passed over too.
    monkeypatch.undo()
    monkeypatch.setattr(symmetric_module, "RELATION_WORK_LIMIT", 100)
    with pytest.raises(EngineError, match="too large"):
        OrbitSearch((12, 6, 4, 6), next(layouts(12)).generators, True)
    with pytest.raises(EngineError, match="too large"):
        OrbitSearch((12, 6, 4, 6), (), True)


def test_separate_lines_are_given_only_where_they_are_the_smallest_wheel():
    # 30/10/2/20: ten numbers at most are on neither line, so ten are on the two.
    assert engine_module.separate_lines(30, 10, 2, 20) == [tuple(range(10)), tuple(range(10, 20))]
    assert engine_module.separate_lines(10, 8, 2, 8) == [tuple(range(8))]
    # 10/5/3/4 needs seven lines, and only two can have no number in common.
    assert engine_module.separate_lines(10, 5, 3, 4) is None
    # Whatever is given is a complete wheel of the fewest lines there can be.
    given = 0
    for v, k, t, m in itertools.product(range(4, 13), range(2, 7), range(2, 5), range(2, 9)):
        try:
            engine_module.validate_parameters(v, k, t, m)
        except EngineError:
            continue
        lines = engine_module.separate_lines(v, k, t, m)
        if lines is not None:
            given += 1
            assert len(lines) == engine_module.minimum_lines(v, k, t, m)
            assert count_uncovered(v, k, t, m, lines) == 0
    assert given > 20


def test_a_new_build_is_separate_lines_where_no_wheel_can_be_smaller(tmp_path, capsys):
    results = str(tmp_path)
    assert cli.main(["12", "4", "2", "8", "--auto", "--results", results]) == 0
    printed = capsys.readouterr().out
    assert "2 lines with no number in common" in printed and "Auto:" in printed
    path = cli.saved_wheel_path(results, (12, 4, 8, 2))
    assert path.endswith("=2.txt")
    assert cli.load_saved_wheel(path, 12, 4)[0] == [(0, 1, 2, 3), (4, 5, 6, 7)]


def test_lines_of_two_are_every_pair_within_groups_and_no_wheel_has_fewer():
    paired_lines, minimum_lines = engine_module.paired_lines, engine_module.minimum_lines
    assert paired_lines(9, 2, 2, 4) == [
        (0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (6, 7), (6, 8), (7, 8),
    ]
    # Groups as near to equal as can be, the larger first: 3, 2 and 2 of seven numbers.
    assert paired_lines(7, 2, 2, 4) == [(0, 1), (0, 2), (1, 2), (3, 4), (5, 6)]
    assert paired_lines(10, 3, 2, 4) is None
    # A complete wheel of the fewest lines there can be, for every wheel of two-number lines.
    for v, m in itertools.product(range(3, 13), range(3, 9)):
        if m <= v:
            engine_module.validate_parameters(v, 2, 2, m)
            lines = paired_lines(v, 2, 2, m)
            assert len(lines) == minimum_lines(v, 2, 2, m)
            assert count_uncovered(v, 2, 2, m, lines) == 0
            assert engine_module.proven_wheel(v, 2, 2, m)[0] in (lines, engine_module.separate_lines(v, 2, 2, m))
    # No wheel has fewer: one line fewer leaves a draw without a line, whichever
    # pairs are taken (wheels small enough to try them all).
    for v, m in [(5, 3), (6, 3), (6, 4), (7, 4)]:
        pairs = list(itertools.combinations(range(v), 2))
        draws = [set(itertools.combinations(draw, 2)) for draw in itertools.combinations(range(v), m)]
        assert not any(
            all(draw.intersection(chosen) for draw in draws)
            for chosen in itertools.combinations(pairs, minimum_lines(v, 2, 2, m) - 1)
        )
    # A wheel made from smaller wheels comes to the same count, and never fewer than it.
    plan = compose_module.Plan((30, 2, 8, 2))
    for v, m in [(9, 4), (20, 5), (30, 8)]:
        assert plan.lines_of((v, 2, m, 2)) == minimum_lines(v, 2, 2, m) == compose_module.lowest_lines((v, 2, m, 2))


def test_a_wheel_of_two_number_lines_is_built_at_once_and_a_saved_one_is_made_smaller(tmp_path, capsys):
    results = str(tmp_path)
    assert cli.main(["9", "2", "2", "4", "--auto", "--results", results]) == 0
    printed = capsys.readouterr().out
    assert "9 lines, every two numbers within each of 3 groups of the numbers: a complete wheel" in printed
    assert "this one is as small as possible" in printed
    path = cli.saved_wheel_path(results, (9, 2, 4, 2))
    assert path.endswith("=9.txt")
    tickets, _, runs, _ = cli.load_saved_wheel(path, 9, 2)
    assert tickets == engine_module.paired_lines(9, 2, 2, 4)
    assert runs == ["built as 9 lines, every two numbers within each of 3 groups of the numbers: "
                    "no wheel can have fewer lines"]
    # A saved wheel with more lines than are needed: every pair of six numbers but one.
    larger = list(itertools.combinations(range(6), 2))[1:]
    assert count_uncovered(6, 2, 2, 3, larger) == 0
    (tmp_path / "06,02,02,03=14.txt").write_text(cli.format_result(6, 2, 3, 2, larger, 1.0))
    assert cli.main(["6", "2", "2", "3", "--weighted", "--results", results]) == 0
    smaller = cli.load_saved_wheel(cli.saved_wheel_path(results, (6, 2, 3, 2)), 6, 2)[0]
    assert 6 <= len(smaller) < 14 and count_uncovered(6, 2, 2, 3, smaller) == 0
    # One number to a line is still refused.
    with pytest.raises(SystemExit):
        cli.main(["9", "1", "1", "4", "--results", results])


# --- wheels made from smaller wheels (compose) ---------------------------------


def _every_draw_is_covered(lines, number_range, picked, guarantee):
    held = [set(int(number) for number in line) for line in lines]
    return all(
        any(len(line.intersection(draw)) >= guarantee for line in held)
        for draw in itertools.combinations(range(number_range), picked)
    )


@pytest.mark.parametrize("wheel", [(12, 5, 6, 4), (14, 6, 7, 5), (16, 5, 8, 4), (15, 5, 7, 3)])
def test_wheels_made_from_smaller_wheels_are_complete(wheel):
    # Every wheel in the plan, not only the one asked for, is checked draw by draw.
    plan = compose_module.Plan(wheel)
    number_range, line_length, picked, guarantee = wheel
    checked = 0
    for s in range(2, number_range + 1):
        for a in range(1, min(line_length, s) + 1):
            for j in range(1, min(a, picked, guarantee) + 1):
                if picked > s or comb(s, picked) > 20000 or plan.sizes[s][a, picked, j] > 500:
                    continue
                lines = plan.lines((s, a, picked, j))
                assert lines.shape == (plan.lines_of((s, a, picked, j)), a)
                assert lines.max() < s and (np.diff(lines.astype(int), axis=1) > 0).all()
                assert _every_draw_is_covered(lines, s, picked, j)
                checked += 1
    assert checked > 20


def test_a_saved_wheel_is_used_where_it_is_smaller(tmp_path):
    results = str(tmp_path)
    without = compose_module.Plan((16, 5, 8, 4)).lines_of()
    # 8/5/3/4 from the engine: smaller than the same wheel made from pairs.
    assert cli.main(["8", "5", "3", "4", "--results", results, "--no-report"]) == 0
    saved = compose_module.saved_wheels(results)
    assert list(saved) == [(8, 5, 4, 3)]
    plan = compose_module.Plan((16, 5, 8, 4), saved)
    assert plan.lines_of((8, 5, 4, 3)) == saved[(8, 5, 4, 3)][0]
    assert plan.made_from((8, 5, 4, 3)) == ("saved", saved[(8, 5, 4, 3)][1])
    assert plan.lines_of() <= without
    assert _every_draw_is_covered(plan.lines((16, 5, 8, 4)), 16, 8, 4)


def test_reference_wheels_can_be_left_out_and_the_wheel_itself_is_never_a_part(tmp_path, capsys):
    results = tmp_path / "results"
    reference = results / "reference"
    reference.mkdir(parents=True)
    # One line holding all eight numbers: a reference wheel for 8/5/3/4 no build would give.
    rows = "01 02 03 04 05" + chr(10) + "04 05 06 07 08" + chr(10)
    (reference / "08,05,03,04=2.txt").write_text(rows)
    with_reference = compose_module.saved_wheels(str(results))
    assert with_reference[(8, 5, 4, 3)][0] == 2
    assert compose_module.saved_wheels(str(results), reference=False) == {}
    # The wheel asked for is made from smaller wheels even when it is saved itself.
    (results / "16,05,04,08=1.txt").write_text("01 02 03 04 05" + chr(10))
    assert compose_module.main(["16", "5", "4", "8", "--plan", "--no-reference", "--results", str(results)]) == 0
    printed = capsys.readouterr().out
    assert "0 saved wheels" in printed and "16/5/4/8 from smaller wheels: 1 lines" not in printed
    assert compose_module.main(["16", "5", "4", "8", "--plan", "--results", str(results)]) == 0
    assert "1 saved wheels" in capsys.readouterr().out


def test_saved_wheels_are_found_in_the_folders_named_for_a_range(tmp_path):
    results = tmp_path / "results"
    for folder in ("v=8", "v=9", "v=10", "old", "v=8/deeper", "reference/v=8"):
        (results / folder).mkdir(parents=True)
    (results / "v=11").write_text("a file, not a folder")
    # (A saved wheel is known by the name of its file alone.)
    for name in (
        "08,05,03,04=6.txt", "v=8/08,05,03,04=5.txt", "old/08,05,03,04=1.txt", "v=8/deeper/08,05,03,04=1.txt",
        "reference/v=8/08,05,03,04=2.txt", "09,05,03,04=7.txt", "v=9/09,05,03,04=7.txt",
        "v=10/07,05,03,04=3.txt", "v=8/Wheel 8 4 4 3.txt", "reference/10,05,03,04=4.txt",
    ):
        (results / name).write_text("01 02 03 04 05" + chr(10))
    directory = str(results)

    def inside(*names):
        return os.path.join(directory, *names)

    # The folders for a range, the lowest range first, then the directory itself; no other folder.
    assert report_module.range_folders(directory) == [inside("v=8"), inside("v=9"), inside("v=10")]
    assert report_module.wheel_folders(directory) == [inside("v=8"), inside("v=9"), inside("v=10"), directory]
    assert report_module.wheel_folders(inside("none")) == [inside("none")]
    # The smallest wheel, whichever of them it is in; of two as small, the one kept in a folder for a range.
    assert cli.saved_wheel_path(directory, (8, 5, 4, 3)) == inside("v=8", "08,05,03,04=5.txt")
    assert cli.saved_wheel_path(directory, (9, 5, 4, 3)) == inside("v=9", "09,05,03,04=7.txt")
    # A wheel is known by the name of its file, not of its folder; an earlier name is read there too.
    assert cli.saved_wheel_path(directory, (7, 5, 4, 3)) == inside("v=10", "07,05,03,04=3.txt")
    assert cli.saved_wheel_path(directory, (8, 4, 4, 3)) == inside("v=8", "Wheel 8 4 4 3.txt")
    assert cli.saved_wheel_path(directory, (8, 6, 4, 3)) is None
    assert cli.saved_wheel_path(inside("none"), (8, 5, 4, 3)) is None
    # The reference directory is read the same way.
    assert cli.saved_wheel_path(inside("reference"), (8, 5, 4, 3)) == inside("reference", "v=8", "08,05,03,04=2.txt")
    assert compose_module.saved_wheels(directory) == {
        (8, 5, 4, 3): (2, inside("reference", "v=8", "08,05,03,04=2.txt")),
        (9, 5, 4, 3): (7, inside("v=9", "09,05,03,04=7.txt")),
        (7, 5, 4, 3): (3, inside("v=10", "07,05,03,04=3.txt")),
        (10, 5, 4, 3): (4, inside("reference", "10,05,03,04=4.txt")),
    }
    assert compose_module.saved_wheels(directory, reference=False) == {
        (8, 5, 4, 3): (5, inside("v=8", "08,05,03,04=5.txt")),
        (9, 5, 4, 3): (7, inside("v=9", "09,05,03,04=7.txt")),
        (7, 5, 4, 3): (3, inside("v=10", "07,05,03,04=3.txt")),
    }
    # The wheel kept for a set of numbers is the one in a folder for a range, if there is one.
    assert cli.kept_wheel(directory, (8, 5, 4, 3)) == (5, inside("v=8", "08,05,03,04=5.txt"))
    assert cli.kept_wheel(directory, (10, 5, 4, 3)) is None and cli.kept_wheel(inside("none"), (8, 5, 4, 3)) is None
    # A smaller wheel takes its place, and the file it had goes.
    assert cli.place_to_save(directory, (8, 5, 4, 3), 4) == (
        inside("v=8", "08,05,03,04=4.txt"), [inside("v=8", "08,05,03,04=5.txt")],
        "It takes the place of " + inside("v=8", "08,05,03,04=5.txt") + ", now removed.",
    )
    # Any other wheel is saved in the directory itself, and nothing goes: one no smaller,
    # one that came from a reference wheel, one with no wheel kept for its numbers.
    for lines, own, why in ((5, True, "has no more lines (5)"), (4, False, "comes from a reference wheel")):
        path, replaced, note = cli.place_to_save(directory, (8, 5, 4, 3), lines, own=own)
        assert path == inside(f"08,05,03,04={lines}.txt") and replaced == [] and why in note
        assert inside("v=8", "08,05,03,04=5.txt") in note and "stays as it is" in note
    assert cli.place_to_save(directory, (10, 5, 4, 3), 3) == (inside("10,05,03,04=3.txt"), [], "")
    assert cli.place_to_save(inside("none"), (8, 5, 4, 3), 3) == (inside("none", "08,05,03,04=3.txt"), [], "")


def test_a_smaller_wheel_takes_the_place_of_the_one_kept_in_the_folder_for_its_range(tmp_path, capsys):
    results = tmp_path / "results"
    six, nine = results / "v=6", results / "v=9"
    six.mkdir(parents=True)
    nine.mkdir()
    # Every pair of six numbers but one: a wheel of 6/2/2/3 with more lines than are needed.
    larger = six / "06,02,02,03=14.txt"
    larger.write_text(cli.format_result(6, 2, 3, 2, list(itertools.combinations(range(6), 2))[1:], 1.0))
    six_arguments = ["6", "2", "2", "3", "--no-report", "--results", str(results)]
    assert cli.main(six_arguments + ["--weighted"]) == 0
    said = capsys.readouterr().out
    assert f"Starting from the 14 lines saved in {larger}" in said
    # The smaller wheel takes its place: the folder holds that wheel alone, and nothing is written elsewhere.
    smaller = cli.saved_wheel_path(str(results), (6, 2, 3, 2))
    assert os.listdir(six) == [os.path.basename(smaller)] and os.path.dirname(smaller) == str(six)
    assert f"It takes the place of {larger}, now removed." in said
    assert 6 <= len(cli.load_saved_wheel(smaller, 6, 2)[0]) < 14
    assert sorted(os.listdir(results)) == ["v=6", "v=9"]
    # A wheel no search can make smaller: the run is noted in the file where it is,
    # and a report is added to it there.
    least = nine / "09,02,02,04=9.txt"
    least.write_text(cli.format_result(9, 2, 4, 2, engine_module.paired_lines(9, 2, 2, 4), 1.0))
    nine_arguments = ["9", "2", "2", "4", "--results", str(results)]
    assert cli.main(nine_arguments + ["--weighted", "--no-report"]) == 0
    assert f"the run is noted in {least}" in capsys.readouterr().out
    assert cli.main(nine_arguments + ["--report"]) == 0
    assert f"Report added to {least}" in capsys.readouterr().out
    # Built again, it comes to no fewer lines: that wheel is saved in the results directory
    # itself, for comparison, and the wheel kept stays as it is.
    kept = least.read_text()
    assert cli.main(nine_arguments + ["--overwrite", "--no-report"]) == 0
    assert f"The wheel kept in {least} has no more lines (9) and stays as it is." in capsys.readouterr().out
    assert os.listdir(nine) == ["09,02,02,04=9.txt"] and least.read_text() == kept
    assert sorted(os.listdir(results)) == ["09,02,02,04=9.txt", "v=6", "v=9"]
    # A wheel with none kept for its numbers goes in the results directory itself.
    assert cli.main(["8", "2", "2", "3", "--no-report", "--results", str(results)]) == 0
    assert sorted(os.listdir(results)) == ["08,02,02,03=12.txt", "09,02,02,04=9.txt", "v=6", "v=9"]


def test_a_trial_smaller_than_the_wheel_kept_is_carried_on_from_and_a_reference_wheel_never_takes_its_place(
    tmp_path, capsys
):
    results = tmp_path / "results"
    nine, reference = results / "v=9", results / "reference"
    nine.mkdir(parents=True)
    reference.mkdir()
    # 9/2/2/4 with three lines more than are needed is the wheel kept; a trial in the
    # results directory itself has two more than are needed.
    least = engine_module.paired_lines(9, 2, 2, 4)
    kept = nine / "09,02,02,04=12.txt"
    kept.write_text(cli.format_result(9, 2, 4, 2, sorted(least + [(0, 3), (0, 4), (0, 5)]), 1.0))
    trial = results / "09,02,02,04=11.txt"
    trial.write_text(cli.format_result(9, 2, 4, 2, sorted(least + [(0, 3), (0, 4)]), 1.0))
    # The reference wheel is smaller than both. What comes of a run started from it is not
    # this program's own work, so it is saved in the results directory itself.
    (reference / "09,02,02,04=9.txt").write_text(cli.format_result(9, 2, 4, 2, least, 1.0))
    arguments = ["9", "2", "2", "4", "--no-report", "--results", str(results)]
    assert cli.main(arguments + ["--reference", "--no-rebuild"]) == 0
    said = capsys.readouterr().out
    assert f"The wheel kept in {kept} (12 lines) stays as it is: this one comes from a reference wheel." in said
    assert os.listdir(nine) == ["09,02,02,04=12.txt"] and (results / "09,02,02,04=9.txt").is_file()
    # Without it, the smallest wheel saved is the one carried on from: the trial. The
    # smaller wheel made from it takes the place of the wheel kept; the trial stays.
    os.remove(results / "09,02,02,04=9.txt")
    shutil.rmtree(reference)
    assert cli.main(arguments + ["--weighted"]) == 0
    said = capsys.readouterr().out
    assert f"Starting from the 11 lines saved in {trial}" in said
    assert f"It takes the place of {kept}, now removed." in said
    made = cli.saved_wheel_path(str(results), (9, 2, 4, 2))
    assert os.listdir(nine) == [os.path.basename(made)] and len(cli.load_saved_wheel(made, 9, 2)[0]) < 11
    assert sorted(os.listdir(results)) == ["09,02,02,04=11.txt", "v=9"]


def test_one_more_number_is_the_lowest_not_held():
    lines = np.array([[0, 1, 2], [0, 2, 5], [1, 2, 3]], dtype=np.uint8)
    assert compose_module._with_one_more(lines).tolist() == [[0, 1, 2, 3], [0, 1, 2, 5], [0, 1, 2, 3]]


def test_compose_saves_a_wheel_the_program_reads(tmp_path, capsys):
    results = str(tmp_path)
    assert compose_module.main(["20", "6", "4", "8", "--plan", "--results", results]) == 0
    assert os.listdir(results) == [] and "from smaller wheels" in capsys.readouterr().out
    assert compose_module.main(["20", "6", "4", "8", "--results", results]) == 0
    path = cli.saved_wheel_path(results, (20, 6, 8, 4))
    tickets = cli.load_saved_wheel(path, 20, 6)[0]
    assert path.endswith(f"={len(tickets)}.txt")
    assert cli.cover_after_each_line((20, 6, 4, 8), tickets)[-1] == 100.0
    with open(path) as file:
        assert "Made from smaller wheels" in file.read()
    # Kept in the folder for its range and made again, it comes to the same lines: the
    # wheel kept stays, and the one made now is saved in the results directory itself.
    folder = tmp_path / "v=20"
    folder.mkdir()
    name = os.path.basename(path)
    shutil.copy(path, str(folder))
    assert compose_module.main(["20", "6", "4", "8", "--results", results]) == 0
    assert "has no more lines" in capsys.readouterr().out
    assert sorted(os.listdir(results)) == [name, "v=20"] and os.listdir(folder) == [name]
    # A wheel kept with more lines gives way to it: the folder holds the smaller wheel alone.
    larger = folder / "20,06,04,08=9999.txt"
    os.replace(folder / name, larger)
    os.remove(path)
    assert compose_module.main(["20", "6", "4", "8", "--results", results]) == 0
    assert f"It takes the place of {larger}, now removed." in capsys.readouterr().out
    assert os.listdir(results) == ["v=20"] and os.listdir(folder) == [name]


def test_compose_adds_a_coverage_report_when_asked(tmp_path, capsys):
    results = str(tmp_path)
    assert compose_module.main(["20", "6", "4", "8", "--results", results, "--report"]) == 0
    assert "Report added to" in capsys.readouterr().out
    with open(cli.saved_wheel_path(results, (20, 6, 8, 4))) as file:
        text = file.read()
    assert "Made from smaller wheels" in text and report_module.REPORT_MARKER in text
    row = next(row for row in text.splitlines() if row.startswith("4 if 8"))
    assert row.split("|")[3].strip() == "100.00"


def test_report_counts_the_same_with_and_without_the_compiled_loop(monkeypatch):
    wheel = (12, 6, 8, 6)
    tickets = [tuple(range(start, start + 6)) for start in range(7)] + [(0, 2, 4, 6, 8, 10)]
    compiled = report_module.build_report(*wheel, tickets)

    class NoKernel:
        available = False

    monkeypatch.setattr(report_module, "kernel", NoKernel)
    assert report_module.build_report(*wheel, tickets) == compiled


def test_results_file_records_the_commands_that_made_the_wheel(tmp_path, capsys):
    results = str(tmp_path)
    assert cli.main(["9", "4", "4", "6", "--results", results, "--no-report"]) == 0
    path = cli.saved_wheel_path(results, (9, 4, 6, 4))
    first = f"[{unimatrix_zero.__version__}] python -m unimatrix_zero 9 4 4 6 --no-report"
    with open(path) as file:
        assert report_module.saved_commands(file.read()) == [first]
    # A later run on the saved wheel adds its command; the runs are still read apart.
    assert cli.main(["9", "4", "4", "6", f"--results={results}", "--weighted", "--no-report"]) == 0
    path = cli.saved_wheel_path(results, (9, 4, 6, 4))
    second = f"[{unimatrix_zero.__version__}] python -m unimatrix_zero 9 4 4 6 --weighted --no-report"
    with open(path) as file:
        assert report_module.saved_commands(file.read()) == [first, second]
    runs = cli.load_saved_wheel(path, 9, 4)[2]
    assert runs and not any("python -m" in run for run in runs)
    # --report joins the record once, and the report follows it.
    for _ in range(2):
        assert cli.main(["9", "4", "4", "6", "--results", results, "--report"]) == 0
    third = f"[{unimatrix_zero.__version__}] python -m unimatrix_zero 9 4 4 6 --report"
    with open(path) as file:
        text = file.read()
    assert report_module.saved_commands(text) == [first, second, third]
    assert text.index(report_module.COMMANDS_HEADING) < text.index(report_module.REPORT_MARKER)
    assert cli.load_saved_wheel(path, 9, 4)[2] == runs


def test_compose_records_the_commands_of_the_wheels_it_draws_on(tmp_path, capsys):
    results = str(tmp_path)
    version = unimatrix_zero.__version__
    # 9/5/3/4 is made from the saved 8/5/3/4 and wheels simple enough to write down.
    assert cli.main(["8", "5", "3", "4", "--results", results, "--no-report"]) == 0
    built = f"[{version}] python -m unimatrix_zero 8 5 3 4 --no-report"
    composed = f"[{version}] python -m unimatrix_zero.compose 9 5 3 4"
    saved = compose_module.saved_wheels(results)
    part = saved[(8, 5, 4, 3)][1]
    plan = compose_module.Plan((9, 5, 4, 3), saved)
    assert plan.saved_used() == [part]
    assert compose_module.commands_behind(plan, composed) == [built, composed]
    assert compose_module.main(["9", "5", "3", "4", "--results", results]) == 0
    with open(cli.saved_wheel_path(results, (9, 5, 4, 3))) as file:
        text = file.read()
    assert report_module.saved_commands(text) == [built, composed]
    assert text.index("Made from smaller wheels") < text.index(report_module.COMMANDS_HEADING)
    # A saved wheel with no record of its own is named instead.
    with open(part) as file:
        bare = file.read().partition(report_module.COMMANDS_HEADING)[0]
    with open(part, "w") as file:
        file.write(bare)
    assert compose_module.commands_behind(plan, composed) == [
        f"[?] no command is recorded in {os.path.basename(part)}", composed,
    ]


def test_parts_builds_the_smaller_wheels_and_puts_the_wheel_together(tmp_path, capsys):
    results = str(tmp_path)
    without = compose_module.Plan((16, 5, 8, 4)).lines_of()
    arguments = ["16", "5", "4", "8", "--parts", "--symmetric-seconds", "10", "--no-report", "--results", results]
    assert cli.main(arguments) == 0
    said = capsys.readouterr().out
    assert "Building the smaller wheel" in said and "From smaller wheels:" in said
    path = cli.saved_wheel_path(results, (16, 5, 8, 4))
    tickets, _, runs, _ = cli.load_saved_wheel(path, 16, 5)
    assert len(tickets) <= without and count_uncovered(16, 5, 4, 8, tickets) == 0
    assert runs[0].startswith("made from smaller wheels")
    # The smaller wheels it built are saved beside it, each with its own command.
    parts = [name for name in os.listdir(results) if not name.startswith("16,")]
    assert parts
    with open(os.path.join(results, parts[0])) as file:
        assert "--symmetric --weighted --symmetric-seconds 1 " in report_module.saved_commands(file.read())[0]
    # Moved to folders for their ranges (v=5, v=6, ...) the smaller wheels are drawn on as
    # they were: none is built again, and the wheel is the one made before.
    moved = tmp_path / "moved"
    for name in parts:
        folder = moved / f"v={int(name[:2])}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(os.path.join(results, name), folder)
    assert cli.main(arguments[:-1] + [str(moved)]) == 0
    said = capsys.readouterr().out
    assert "Building the smaller wheel" not in said and "From smaller wheels:" in said
    assert [name for name in os.listdir(moved) if not name.startswith("v=")] == [os.path.basename(path)]
    assert sum(len(os.listdir(moved / name)) for name in os.listdir(moved) if name.startswith("v=")) == len(parts)
    assert cli.load_saved_wheel(cli.saved_wheel_path(str(moved), (16, 5, 8, 4)), 16, 5)[0] == tickets
    with pytest.raises(SystemExit):
        cli.main(["16", "5", "4", "8", "--parts", "--symmetric", "--results", results])


def test_a_search_can_start_with_draws_covered_already():
    import numpy as np
    import unimatrix_zero.engine as engine_module
    from unimatrix_zero.anneal import shrink
    parameters = (9, 4, 3, 5)
    # The draws a line covers, by rank: taken as covered, the line itself is not needed.
    line = (0, 1, 2, 3)
    one = engine_module.CoverageEngine(*parameters, track_tables=False)
    one.add_ticket(line)
    covered = one._count > 0
    plain = engine_module.minimum_lines(*parameters)
    with engine_module.given_cover(*parameters, covered):
        engine = engine_module.CoverageEngine(*parameters)
        assert engine.uncovered == comb(9, 5) - covered.sum() == one.uncovered
        assert engine.add_ticket(line) == 0 and engine.remove_ticket(line) == 0
        assert engine_module.minimum_lines(*parameters) < plain
        candidates = np.array(list(itertools.combinations(range(9), 4)))
    with_line = engine_module.CoverageEngine(*parameters)
    with_line.add_ticket(line)
    assert (engine.gains(candidates) == with_line.gains(candidates)).all()
    with engine_module.given_cover(*parameters, covered):
        # Full search covers the rest, and a search for a smaller wheel keeps it complete.
        tickets: list = []
        generate(parameters, tickets, [], GenerateOptions(), lambda *event: None, lambda: False)
        assert count_uncovered(*parameters, tickets) == 0
        smaller = shrink(parameters, tickets, 0.5, rng=np.random.default_rng(1))
        assert len(smaller) <= len(tickets) and count_uncovered(*parameters, smaller) == 0
    # Outside, nothing is covered to start with: the lines found are not a wheel alone,
    # and are one with the line whose draws were given.
    assert engine_module.CoverageEngine(*parameters).uncovered == comb(9, 5)
    assert engine_module.minimum_lines(*parameters) == plain
    assert count_uncovered(*parameters, smaller) > 0
    assert count_uncovered(*parameters, [line, *smaller]) == 0


def test_parts_scouts_the_small_wheels_a_larger_wheel_might_be_put_together_from(tmp_path, capsys, monkeypatch):
    results = str(tmp_path)
    scouted = tmp_path / compose_module.SCOUTED_DIRECTORY
    arguments = ["16", "5", "4", "8", "--parts", "--symmetric-seconds", "10", "--no-report", "--results", results]
    # 16/5/4/8 has 12870 draws: with wheels of up to 1500 scouted, it is one to scout for.
    monkeypatch.setattr(cli, "SCOUT_DRAWS", 1500)
    assert cli.main(arguments) == 0
    said = capsys.readouterr().out
    assert "quickly, to plan with" in said and "From smaller wheels:" in said
    # The wheels scouted are saved apart, each with the command that built it.
    names = sorted(os.listdir(scouted))
    assert names and all(compose_module._NAME.match(name) for name in names)
    with open(scouted / names[0]) as file:
        assert "--weighted --weighted-effort 0.001 " in report_module.saved_commands(file.read())[0]
    # Their sizes are planned with: the wheel is smaller than the plan from nothing, and complete.
    tickets = cli.load_saved_wheel(cli.saved_wheel_path(results, (16, 5, 8, 4)), 16, 5)[0]
    assert len(tickets) < compose_module.Plan((16, 5, 8, 4)).lines_of()
    assert count_uncovered(16, 5, 4, 8, tickets) == 0
    # A scouted wheel is one to plan with, not the wheel saved for its numbers.
    part = tuple(int(number) for number in compose_module._NAME.match(names[0]).groups()[:4])
    wheel = (part[0], part[1], part[3], part[2])
    assert wheel in compose_module.saved_wheels(results)
    assert os.path.isfile(os.path.join(results, names[0])) or cli.saved_wheel_path(results, wheel) is None
    # Run again, nothing is left to scout: every wheel the plan could lean on is built.
    assert cli.main(arguments + ["--overwrite"]) == 0
    assert "quickly, to plan with" not in capsys.readouterr().out
    assert sorted(os.listdir(scouted)) == names
    # A wheel with no more draws than a scouted wheel may have is not scouted for.
    monkeypatch.setattr(cli, "SCOUT_DRAWS", 100_000)
    assert cli._scout((16, 5, 8, 4), cli._parse(arguments[:4] + ["--results", str(tmp_path / "other")])) == 0
    assert not os.path.exists(tmp_path / "other")


def test_the_plan_takes_wheels_not_built_at_the_fewest_lines_they_could_have_when_asked():
    wheel = (16, 5, 8, 4)
    hoped = compose_module.Plan(wheel, guess=True, factor=1, most_draws=1500, most_lines=1500)
    assert hoped.lines_of() < compose_module.Plan(wheel).lines_of()
    parts = hoped.to_build()
    assert parts and all(hoped.made_from(part)[0] == "to build" for part in parts)
    assert all(hoped.lines_of(part) == max(2, compose_module.lowest_lines(part)) for part in parts)
    assert all(comb(part[0], part[2]) <= 1500 and comb(part[0], part[1]) <= 1500 for part in parts)
    # A wheel that is barred is not taken as built.
    again = compose_module.Plan(wheel, guess=True, factor=1, most_draws=1500, most_lines=1500,
                                barred=frozenset(parts))
    assert not set(again.to_build()) & set(parts) and again.lines_of() >= hoped.lines_of()


def test_a_wheel_far_too_large_to_search_is_planned():
    # 3.4e13 draws; planned without looking at one of them.
    plan = compose_module.Plan((60, 6, 12, 5))
    assert compose_module.lowest_lines((60, 6, 12, 5)) <= plan.lines_of() < comb(60, 6)
    assert plan.describe()[0].startswith("Numbers 1 to")


def test_the_plan_can_guess_at_wheels_not_yet_built(tmp_path, capsys):
    plain = compose_module.Plan((30, 6, 10, 5))
    hoped = compose_module.Plan((30, 6, 10, 5), guess=True)
    assert hoped.guessed and hoped.lines_of() < plain.lines_of()
    used = hoped.worth_building()
    assert used and all(hoped.made_from(part)[0] == "to build" for _, part, _ in used)
    # A guessed wheel has no lines to give.
    with pytest.raises(compose_module.ComposeError):
        hoped.lines((30, 6, 10, 5))
    assert compose_module.main(["30", "6", "5", "10", "--plan", "--results", str(tmp_path)]) == 0
    assert "(a guess)" in capsys.readouterr().out and os.listdir(str(tmp_path)) == []


def test_a_smaller_wheel_listed_as_worth_building_is_marked_if_it_is_saved_already(tmp_path, capsys):
    def planned(wheel, name=None):
        # Only the names of the saved wheels are read for a plan.
        results = tmp_path / (name or "nothing")
        results.mkdir(exist_ok=True)
        if name:
            (results / (name + ".txt")).write_text("")
        assert compose_module.main([*wheel, "--plan", "--results", str(results)]) == 0
        return capsys.readouterr().out

    # Worth building first: 9/6/4/4, which the plan makes by joining smaller wheels.
    command = "python -m unimatrix_zero 9 6 4 4"
    assert command + chr(10) in planned(["20", "6", "4", "8"])
    # Saved with more lines than joining gives, it is not used: listed still, and marked.
    printed = planned(["20", "6", "4", "8"], "09,06,04,04=40")
    assert command + "  (already saved with 40 lines)" + chr(10) in printed
    assert "and is not used" in printed
    # Saved with fewer, it is used and no longer listed.
    printed = planned(["20", "6", "4", "8"], "09,06,04,04=12")
    assert command not in printed and "already saved" not in printed
    # The guess: 21/6/5/9 at 136 lines.  A saved wheel of more is listed still, and marked.
    command = "136 lines:  python -m unimatrix_zero 21 6 5 9"
    assert command + chr(10) in planned(["22", "6", "5", "9"])
    printed = planned(["22", "6", "5", "9"], "21,06,05,09=137")
    assert command + "  (already saved with 137 lines)" + chr(10) in printed
    assert "more lines than the guess" in printed
    assert "python -m unimatrix_zero 21 6 5 9" not in planned(["22", "6", "5", "9"], "21,06,05,09=136")


def test_a_wheel_is_made_a_layer_at_a_time_from_one_on_fewer_numbers():
    import unimatrix_zero.layers as layers_module

    # 9/6/6/8 from the single line of 7/6/6/7: the draws with both new numbers are left.
    said = []
    wheel = layers_module.more_numbers(
        [tuple(range(6))], (9, 6, 6, 8), (7, 6, 6, 7), seconds=0.2, attempts=1, note=said.append,
    )
    assert count_uncovered(9, 6, 6, 8, wheel) == 0
    assert tuple(range(6)) in wheel and "2 of the 2 new numbers" in said[0]
    # Three numbers more: lines for each two of them, then for all three, each line
    # with its new numbers and the rest from below.
    larger = layers_module.more_numbers(wheel, (12, 6, 6, 9), (9, 6, 6, 8), seconds=0.2, attempts=1, tries=2)
    assert count_uncovered(12, 6, 6, 9, larger) == 0
    assert set(wheel) <= set(larger)
    assert {sum(number >= 9 for number in line) for line in larger} == {0, 2, 3}
    # Not from a wheel that leaves draws with too few of the new numbers uncovered,
    # nor where the guarantee is not the line length.
    with pytest.raises(EngineError):
        layers_module.more_numbers(wheel, (10, 6, 6, 7), (9, 6, 6, 8))
    with pytest.raises(EngineError):
        layers_module.more_numbers(wheel, (12, 6, 5, 9), (9, 6, 5, 8))


def test_the_rest_of_a_wheel_covers_what_is_left_and_can_start_from_a_whole_wheel():
    import unimatrix_zero.layers as layers_module

    covered = layers_module.covered_by(12, 8, [([(0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)], 6)])
    assert 0 < np.count_nonzero(covered) < covered.size
    whole = []
    generate((12, 4, 4, 8), whole, [], GenerateOptions(), lambda *event: None, lambda: False)
    for seed, start in ((1, None), (2, None), (3, whole)):
        said = []
        rest = layers_module.rest_of_wheel((12, 4, 4, 8), covered, 0.2, 1, seed, said.append, start)
        assert 0 < len(rest) < len(whole)
        assert (covered | layers_module.covered_by(12, 8, [(rest, 4)])).all()
        assert ("left of a whole wheel" in said[0]) == (start is not None)
    # Nothing left, no lines; lines as long as a draw are the draws left.
    assert layers_module.rest_of_wheel((12, 4, 4, 8), np.ones_like(covered), 0.2, 1) == []
    few = layers_module.covered_by(6, 4, [([(0, 1, 2)], 3)])
    assert sorted(layers_module.rest_of_wheel((6, 4, 4, 4), few)) == [
        draw for draw in itertools.combinations(range(6), 4) if not {0, 1, 2} <= set(draw)
    ]


def test_the_wheels_a_layered_wheel_is_made_from_and_the_sets_of_new_numbers():
    import unimatrix_zero.layers as layers_module

    chain, wheel = [], (30, 10, 10, 19)
    while wheel is not None:
        chain.append(wheel)
        wheel = layers_module.level_below(wheel)
    assert chain == [(30, 10, 10, 19), (23, 10, 10, 15), (19, 10, 10, 14), (16, 10, 10, 13),
                     (13, 10, 10, 12), (11, 10, 10, 11)]
    assert layers_module.layered((30, 10, 10, 19)) and not layers_module.layered((30, 10, 8, 20))
    assert layers_module.level_below((30, 10, 8, 20)) is None
    # Draws with five of seven new numbers: seven fours with one in every five do for
    # the twenty-one fives.  With four new numbers, each pair has lines of its own.
    tops = layers_module._tops(7, 5, 23, 10, 19, None)
    assert {len(top) for top in tops} == {4} and len(tops) < 21
    assert all(any(set(top) <= set(five) for top in tops) for five in itertools.combinations(range(7), 5))
    assert layers_module._tops(4, 2, 19, 10, 15, None) == list(itertools.combinations(range(4), 2))


def test_layers_builds_a_wheel_from_a_single_line_up_and_saves_each_on_the_way(tmp_path, capsys, monkeypatch):
    results = str(tmp_path)
    monkeypatch.setattr(cli, "LAYER_SECONDS", 0.2)
    monkeypatch.setattr(cli, "LAYER_WORKERS", 1)
    assert cli.main(["14", "8", "8", "11", "--layers", "--no-report", "--results", results]) == 0
    said = capsys.readouterr().out
    assert "Building 11/8/8/10 first" in said and "From 11/8/8/10 (" in said and "A layer at a time:" in said
    for wheel in ((11, 8, 10, 8), (14, 8, 11, 8)):
        tickets = cli.load_saved_wheel(cli.saved_wheel_path(results, wheel), wheel[0], 8)[0]
        assert count_uncovered(wheel[0], 8, 8, wheel[2], tickets) == 0
    with open(cli.saved_wheel_path(results, (14, 8, 11, 8))) as file:
        assert "made a layer at a time from 11/8/8/10" in file.read()
    # A wheel saved for the numbers below is built on as it is.
    assert cli.main(["14", "8", "8", "11", "--layers", "--overwrite", "--no-report", "--results", results]) == 0
    assert "Building 11/8/8/10 first" not in capsys.readouterr().out
    # Not a wheel for it: the guarantee is below the line length.
    assert cli.main(["9", "4", "3", "5", "--layers", "--no-report", "--results", results]) == 0
    assert "not one to make a layer at a time" in capsys.readouterr().out


def test_the_wheels_auto_makes_a_layer_at_a_time_and_the_time_a_small_search_gets(monkeypatch):
    import unimatrix_zero.layers as layers_module

    # The wheels below go down to a single line, each with few searches.
    assert all(layers_module.within_reach(wheel) for wheel in ((30, 10, 10, 19), (10, 5, 5, 7), (9, 6, 6, 8)))
    # 30/10/10/18 has more sets of new numbers than are taken on unasked; 49/6/6/30
    # would be thousands of searches; 30/10/8/20 is not a wheel for it, and
    # 11/10/10/11 is one line.
    assert not any(layers_module.within_reach(wheel)
                   for wheel in ((30, 10, 10, 18), (49, 6, 6, 30), (30, 10, 8, 20), (11, 10, 10, 11)))
    # The wheel leaving eleven out with few enough draws, 22/10/10/11, cannot be made
    # from a single line up: the one leaving eight out is taken.  25/10/10/16 leaves
    # nine out, and is made from the same wheel with two numbers added.
    assert layers_module.level_below((30, 10, 10, 18)) == (23, 10, 10, 15)
    assert layers_module.level_below((25, 10, 10, 16)) == (23, 10, 10, 15)
    # 8/4/4/5 is made from the single line 4/4/4/4, not from the five lines of 5/4/4/4.
    assert layers_module.level_below((8, 4, 4, 5)) == (4, 4, 4, 4) and layers_module.within_reach((11, 4, 4, 6))
    # A search among seven draws is not given the thirty seconds a large one gets.
    seconds = []
    search = layers_module._rest_task

    def timed(task):
        seconds.append(task[2])
        return search(task)

    monkeypatch.setattr(layers_module, "_rest_task", timed)
    wheel = layers_module.more_numbers([tuple(range(6))], (9, 6, 6, 8), (7, 6, 6, 7), seconds=30.0)
    assert seconds == [layers_module.QUICK_SECONDS] and count_uncovered(9, 6, 6, 8, wheel) == 0


def test_auto_makes_the_wheel_a_layer_at_a_time_once_for_the_wheel_below(tmp_path, capsys, monkeypatch):
    results = str(tmp_path / "results")
    monkeypatch.setattr(cli, "LAYER_SECONDS", 0.2)
    monkeypatch.setattr(cli, "LAYER_WORKERS", 1)
    arguments = ["10", "5", "5", "7", "--auto", "--symmetric-seconds", "0.5", "--optimise-seconds", "0.2",
                 "--optimise-attempts", "1", "--weighted-effort", "0.0001", "--swap-effort", "0.0001",
                 "--no-report", "--results", results]
    assert cli.main(arguments) == 0
    out = capsys.readouterr().out
    assert "and the one made a layer at a time (--layers)" in out
    assert "now building a layer at a time" in out and "Building 7/5/5/6 first" in out
    assert re.search(r"lines so far; a layer at a time: \d+ lines; keeping the wheel", out)
    saved = cli.saved_wheel_path(results, (10, 5, 7, 5))
    assert count_uncovered(10, 5, 5, 7, cli.load_saved_wheel(saved, 10, 5)[0]) == 0
    below = cli.load_saved_wheel(cli.saved_wheel_path(results, (7, 5, 6, 5)), 7, 5)[0]
    assert count_uncovered(7, 5, 5, 6, below) == 0
    assert f"a layer at a time from 7/5/5/6 ({len(below)} lines)" in open(saved).read()
    # It is on the wheel's record with the wheel below as it is now: not made again.
    assert cli.main(arguments) == 0
    assert "now building a layer at a time" not in capsys.readouterr().out
    # With another wheel below (here one line more) it is made again.
    own = cli._own_lines
    monkeypatch.setattr(
        cli, "_own_lines",
        lambda wheel, options: own(wheel, options) + [(2, 3, 4, 5, 6)] if wheel == (7, 5, 6, 5) else own(wheel, options),
    )
    assert cli.main(arguments) == 0
    out = capsys.readouterr().out
    assert "now building a layer at a time" in out and f"From 7/5/5/6 ({len(below) + 1} lines)" in out


def test_the_plane_of_21_points_and_the_eights_a_layer_is_chosen_from():
    import unimatrix_zero.plane as plane_module

    lines = plane_module.plane_lines()
    assert len(lines) == 21 and {len(line) for line in lines} == {5}
    assert all(len(first & second) == 1 for first, second in itertools.combinations(lines, 2))
    ovals = plane_module.hyperovals(lines)
    assert len(ovals) == 168 and all(len(oval) == 6 and max(len(oval & line) for line in lines) == 2 for oval in ovals)
    # Two lines without their shared point (210), and a hyperoval with two of the four other numbers.
    eights = plane_module.family()
    assert len(eights) == len(set(eights)) == 210 + 168 * 6
    assert {len(line) for line in eights} == {8} and max(max(line) for line in eights) == 24
    assert sorted({sum(number >= 21 for number in line) for line in eights}) == [0, 2]
    assert sum(1 for line in eights if line[-1] < 21) == 210
    # They are for searches for lines of eight on 25 numbers, in wheels of 30 numbers or more.
    assert plane_module.design_for((25, 8, 8, 15)) == eights
    assert plane_module.design_for((23, 8, 8, 13)) is None and plane_module.design_for((25, 8, 7, 15)) is None
    assert plane_module.plane_below((30, 10, 10, 18)) == (25, 10, 10, 16)
    assert not any(plane_module.plane_below(wheel)
                   for wheel in ((29, 10, 10, 18), (30, 9, 9, 18), (30, 10, 9, 18), (30, 10, 10, 12)))


def test_lines_are_chosen_from_a_design_before_the_search_for_the_rest():
    import unimatrix_zero.layers as layers_module
    import unimatrix_zero.plane as plane_module

    covered = layers_module.covered_by(12, 8, [([(0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)], 6)])
    left = covered.size - np.count_nonzero(covered)
    design = list(itertools.combinations(range(12), 4))[::7]
    # Each line taken has to be worth it: one draw no other covers, or twenty.
    sizes = []
    for worth in (1, 20):
        chosen, after = plane_module.fitted(design, 12, 8, covered, np.random.default_rng(1), worth, 20_000)
        assert set(chosen) <= set(design) and len(chosen) == len(set(chosen))
        assert (after == (covered | layers_module.covered_by(12, 8, [(chosen, 4)]))).all()
        assert np.count_nonzero(after) > np.count_nonzero(covered)
        sizes.append(len(chosen))
    assert sizes[0] > sizes[1] > 0
    # No line is worth more draws than there are; and nothing changes without the compiled changes.
    assert plane_module.fitted(design, 12, 8, covered, np.random.default_rng(1), covered.size + 1)[0] == []
    first = plane_module.fitted(design, 12, 8, covered, np.random.default_rng(1), 20, 0)[0]
    assert first and set(first) <= set(design)
    # The search for the rest starts from the lines chosen and says so.
    said = []
    rest = layers_module.rest_of_wheel((12, 4, 4, 8), covered, 0.2, 1, 4, said.append, design=design)
    assert (covered | layers_module.covered_by(12, 8, [(rest, 4)])).all()
    assert f"{left} of {covered.size} draws" in said[0] and "chosen from a design of" in said[0]
    assert "by full search" in said[0] or "no search needed" in said[0]
    # A design is only for lines that have to be among the numbers drawn.
    said = []
    layers_module.rest_of_wheel((12, 5, 4, 8), np.zeros(comb(12, 8), dtype=bool), 0, 1, 4, said.append, design=design)
    assert "chosen from a design" not in said[0]
    # A wheel a layer at a time, the lines for each pair of new numbers chosen first.
    below = layers_module.more_numbers([tuple(range(6))], (9, 6, 6, 8), (7, 6, 6, 7), seconds=0.2, attempts=1)
    said = []
    wheel = layers_module.more_numbers(
        below, (12, 6, 6, 9), (9, 6, 6, 8), seconds=0.2, attempts=1, note=said.append,
        design_for=lambda part: list(itertools.combinations(range(9), 4)) if part[1] == 4 else None,
    )
    assert count_uncovered(12, 6, 6, 9, wheel) == 0
    assert sum("chosen from a design of 126" in text for text in said) == 3


def test_plane_builds_from_the_wheel_on_25_numbers_with_lines_of_the_design(tmp_path, capsys, monkeypatch):
    import unimatrix_zero.plane as plane_module

    results = str(tmp_path / "results")
    monkeypatch.setattr(cli, "LAYER_SECONDS", 0.2)
    monkeypatch.setattr(cli, "LAYER_WORKERS", 1)
    # Not a wheel for it: it is built with full search.
    assert cli.main(["12", "6", "6", "9", "--plane", "--no-report", "--results", str(tmp_path / "other")]) == 0
    assert "not one to make a layer at a time from a wheel on 25 numbers" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["30", "10", "10", "18", "--plane", "--layers", "--no-report", "--results", results])
    capsys.readouterr()
    # The same steps on a small wheel, with a wheel below and a design to stand in.
    monkeypatch.setattr(plane_module, "plane_below", lambda parameters: (9, 6, 6, 8))
    monkeypatch.setattr(
        plane_module, "design_for",
        lambda part: list(itertools.combinations(range(9), 4)) if part[1] == 4 else None,
    )
    assert cli.main(["12", "6", "6", "9", "--plane", "--no-report", "--results", results]) == 0
    said = capsys.readouterr().out
    assert "Building 9/6/6/8 first" in said and "From 9/6/6/8 (" in said and "chosen from a design of 126" in said
    saved = cli.saved_wheel_path(results, (12, 6, 9, 6))
    assert count_uncovered(12, 6, 6, 9, cli.load_saved_wheel(saved, 12, 6)[0]) == 0
    with open(saved) as file:
        assert "lines chosen from the plane of 21 points first" in file.read()


def test_an_unfinished_wheel_is_saved_from_several_threads_and_a_refused_save_is_not_the_end(
    tmp_path, capsys, monkeypatch
):
    import threading

    path = str(tmp_path / "scouted" / "13,07,07,09.partial.txt")
    wheels = [[tuple(range(start, start + 7))] * (start + 1) for start in range(6)]
    threads = [
        threading.Thread(target=lambda wheel=wheel: [cli.save_checkpoint(path, wheel, 1.0) for _ in range(40)])
        for wheel in wheels
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # One of the wheels whole, and nothing left beside it.
    assert cli.load_checkpoint(path, 13, 7)[0] in wheels
    assert os.listdir(tmp_path / "scouted") == ["13,07,07,09.partial.txt"]
    # Windows refuses to put the file in place while another program has it open:
    # tried again, and if it is still refused the checkpoint before stays and the
    # build goes on.
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    replace, refusals = os.replace, [3]

    def refused(source, target):
        if refusals[0]:
            refusals[0] -= 1
            raise PermissionError(5, "Access is denied")
        replace(source, target)

    monkeypatch.setattr(cli.os, "replace", refused)
    cli.save_checkpoint(path, wheels[2], 2.0)
    assert cli.load_checkpoint(path, 13, 7) == (wheels[2], 2.0)
    refusals[0] = 10 ** 6
    cli.save_checkpoint(path, wheels[4], 3.0)
    assert cli.load_checkpoint(path, 13, 7) == (wheels[2], 2.0)
    assert os.listdir(tmp_path / "scouted") == ["13,07,07,09.partial.txt"]
    assert "Could not save the unfinished wheel" in capsys.readouterr().err
