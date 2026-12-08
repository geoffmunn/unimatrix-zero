"""Smallest wheel a symmetry group leaves unchanged: annealing over whole orbits.

    python orb.py GROUP SECONDS OUT [START_FILE] [HOT] [COLD] [SWEEP_SECONDS]

Cost = lines + PENALTY * uncovered draws, so adding and removing orbits of
lines trade off against what they cover.  HOT and COLD are temperatures in
lines.  Each sweep cools from HOT to COLD; the best complete wheel is kept.
"""
import sys
import time

import numpy as np
from numba import njit

import sym

PENALTY = 1.02


def relation(rep, size):
    """CSR lists: for every orbit, the orbits within one swap of it."""
    reps = np.nonzero(size)[0]
    index = np.full(sym.SIZE, -1, np.int64)
    index[reps] = np.arange(reps.size)
    return reps, index, *_relation(rep, reps, index)


@njit(cache=True)
def _relation(rep, reps, index):
    buf = np.empty(101, np.int64)
    start = np.zeros(reps.size + 1, np.int64)
    flat = np.empty(reps.size * 101, np.int32)
    at = 0
    for j in range(reps.size):
        sym.near(reps[j], rep, buf)
        found = np.unique(index[buf])
        for d in found:
            flat[at] = d
            at += 1
        start[j + 1] = at
    return start, flat[:at].copy()


@njit(cache=True)
def flip_change(j, x, cnt, weight, start, flat, penalty):
    """Change in cost if orbit j were added (when out) or removed (when in)."""
    if x[j]:
        freed = 0
        for p in range(start[j], start[j + 1]):
            if cnt[flat[p]] == 1:
                freed += weight[flat[p]]
        return -weight[j] + penalty * freed
    fresh = 0
    for p in range(start[j], start[j + 1]):
        if cnt[flat[p]] == 0:
            fresh += weight[flat[p]]
    return weight[j] - penalty * fresh


@njit(cache=True)
def flip(j, x, cnt, weight, start, flat, chosen, where, state):
    """Add or remove orbit j; state = [chosen count, lines, uncovered draws]."""
    if x[j]:
        x[j] = False
        last = chosen[state[0] - 1]
        chosen[where[j]] = last
        where[last] = where[j]
        state[0] -= 1
        state[1] -= weight[j]
        for p in range(start[j], start[j + 1]):
            d = flat[p]
            cnt[d] -= 1
            if cnt[d] == 0:
                state[2] += weight[d]
    else:
        x[j] = True
        where[j] = state[0]
        chosen[state[0]] = j
        state[0] += 1
        state[1] += weight[j]
        for p in range(start[j], start[j + 1]):
            d = flat[p]
            if cnt[d] == 0:
                state[2] -= weight[d]
            cnt[d] += 1


@njit(cache=True)
def sweep(x, cnt, weight, start, flat, chosen, where, state, hot, cold, moves, penalty, best_x, best):
    """`moves` changes while cooling from hot to cold; best[0] is the fewest
    lines of a complete wheel seen, kept in best_x."""
    n = x.size
    ratio = (cold / hot) ** (1.0 / moves)
    temperature = hot
    for _ in range(moves):
        temperature *= ratio
        kind = np.random.random()
        if kind < 0.4 and state[0] > 0:
            # Move an orbit that is in to one next to it that is out.
            j = chosen[np.random.randint(state[0])]
            k = flat[np.random.randint(start[j], start[j + 1])]
            if x[k]:
                continue
            delta = flip_change(j, x, cnt, weight, start, flat, penalty)
            flip(j, x, cnt, weight, start, flat, chosen, where, state)
            delta += flip_change(k, x, cnt, weight, start, flat, penalty)
            if delta <= 0 or np.random.random() < np.exp(-delta / temperature):
                flip(k, x, cnt, weight, start, flat, chosen, where, state)
            else:
                flip(j, x, cnt, weight, start, flat, chosen, where, state)
        else:
            if kind < 0.7 and state[0] > 0:
                j = chosen[np.random.randint(state[0])]
            else:
                j = np.random.randint(n)
            delta = flip_change(j, x, cnt, weight, start, flat, penalty)
            if delta <= 0 or np.random.random() < np.exp(-delta / temperature):
                flip(j, x, cnt, weight, start, flat, chosen, where, state)
        if state[2] == 0 and state[1] < best[0]:
            best[0] = state[1]
            best_x[:] = x


def main():
    name, seconds, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    start_file = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    started = time.time()
    rep, size = sym.orbit_table(*sym.group(name))
    reps, index, start, flat = relation(rep, size)
    n = reps.size
    weight = size[reps].astype(np.int64)
    hot = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5 * weight.max()
    cold = float(sys.argv[6]) if len(sys.argv) > 6 else 0.03 * weight.max()
    sweep_seconds = float(sys.argv[7]) if len(sys.argv) > 7 else 20.0
    x = np.zeros(n, np.bool_)
    cnt = np.zeros(n, np.int32)
    chosen = np.empty(n, np.int64)
    where = np.zeros(n, np.int64)
    state = np.array([0, 0, int(weight.sum())], np.int64)
    if start_file:
        for j in sorted({int(index[rep[m]]) for m in sym.load(start_file)}):
            flip(j, x, cnt, weight, start, flat, chosen, where, state)
    print(f"{name}: {n} orbits (largest {weight.max()}); start {state[1]} lines, {state[2]} draws uncovered; "
          f"hot {hot:g} cold {cold:g}", flush=True)
    best = np.array([10**9], np.int64)
    best_x = np.zeros(n, np.bool_)
    saved = 10**9

    def save():
        wheel = np.nonzero(np.isin(rep, reps[best_x]))[0]
        with open(out, "w") as file:
            for m in wheel:
                file.write(" ".join(f"{b + 1:02d}" for b in range(sym.V) if int(m) >> b & 1) + chr(10))

    # How many moves fit in a sweep of the wanted length.
    clock = time.time()
    sweep(x, cnt, weight, start, flat, chosen, where, state, hot, hot, 200_000, PENALTY, best_x, best)
    rate = 200_000 / max(time.time() - clock, 1e-3)
    moves = int(rate * sweep_seconds)
    sweeps = 0
    while time.time() - started < seconds:
        sweep(x, cnt, weight, start, flat, chosen, where, state, hot, cold, moves, PENALTY, best_x, best)
        sweeps += 1
        print(f"{time.time() - started:.0f}s sweep {sweeps}: now {state[1]} lines + {state[2]} uncovered; "
              f"best complete {best[0] if best[0] < 10**9 else '-'}", flush=True)
        if best[0] < saved:
            saved = int(best[0])
            save()
        # Carry on from the best wheel, reheated less each time.
        if best[0] < 10**9 and sweeps % 2 == 0:
            for j in range(n):
                if x[j] != best_x[j]:
                    flip(j, x, cnt, weight, start, flat, chosen, where, state)
    print(f"done: {saved} lines written to {out}", flush=True)


main()
