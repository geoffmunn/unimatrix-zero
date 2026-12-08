"""Experiment: shrink a 20/10/9/10 wheel that a symmetry group leaves unchanged.

    python sym.py GROUP TEMPERATURE SECONDS OUT [START_FILE]

GROUP is a name from group() below ("id" for no symmetry); a trailing "+c"
adds the complement (the other 10 numbers).  The wheel is held as whole
orbits of lines.  One orbit is taken out at a time and the rest are
rearranged by annealing until every draw is covered again.  Without
START_FILE the start is a greedy build.  See also orb.py.
"""
import re
import sys
import time

import numpy as np
from numba import njit

V, K = 20, 10
FULL = (1 << V) - 1
SIZE = 1 << V


@njit(cache=True)
def canon(m, paired):
    return paired[m]


@njit(cache=True)
def permute(m, perm):
    x = 0
    for b in range(V):
        if (m >> b) & 1:
            x |= 1 << perm[b]
    return x


@njit(cache=True)
def orbit_table(perms, complement):
    """rep[m]: the smallest member of m's orbit, for every 10-set m (else -1);
    size[rep]: how many 10-sets are in that orbit."""
    rep = np.full(SIZE, -1, np.int32)
    size = np.zeros(SIZE, np.int32)
    stack = np.empty(SIZE, np.int64)
    for m in range(SIZE):
        if rep[m] >= 0:
            continue
        c = 0
        x = m
        while x:
            x &= x - 1
            c += 1
        if c != K:
            continue
        rep[m] = m
        stack[0] = m
        top = 1
        members = 0
        while top:
            top -= 1
            y = stack[top]
            members += 1
            for g in range(perms.shape[0] + (1 if complement else 0)):
                z = permute(y, perms[g]) if g < perms.shape[0] else y ^ FULL
                if rep[z] < 0:
                    rep[z] = m
                    stack[top] = z
                    top += 1
        size[m] = members
    return rep, size


@njit(cache=True)
def split(m, ins, outs):
    i = o = 0
    for b in range(V):
        if (m >> b) & 1:
            ins[i] = b
            i += 1
        else:
            outs[o] = b
            o += 1


@njit(cache=True)
def near(m, paired, out):
    """The 101 (classes of) 10-sets sharing at least 9 numbers with m."""
    ins = np.empty(K, np.int64)
    outs = np.empty(V - K, np.int64)
    split(m, ins, outs)
    out[0] = canon(m, paired)
    n = 1
    for a in ins:
        base = m ^ (1 << a)
        for b in outs:
            out[n] = canon(base | (1 << b), paired)
            n += 1


@njit(cache=True)
def universe(paired):
    out = []
    for m in range(SIZE):
        c = 0
        x = m
        while x:
            x &= x - 1
            c += 1
        if c == K and paired[m] == m:
            out.append(m)
    return np.array(out, dtype=np.int64)


@njit(cache=True)
def greedy(paired):
    uni = universe(paired)
    gain = np.zeros(SIZE, np.int32)
    covered = np.zeros(SIZE, np.bool_)
    for m in uni:
        gain[m] = 101
    lines = []
    a = np.empty(101, np.int64)
    b = np.empty(101, np.int64)
    while True:
        best, best_gain = -1, 0
        for m in uni:
            if gain[m] > best_gain:
                best, best_gain = m, gain[m]
        if best < 0:
            break
        near(best, paired, a)
        fresh = 0
        for d in a:
            if not covered[d]:
                fresh += 1
        gain[best] = 0
        if fresh == 0:
            continue
        lines.append(best)
        for d in a:
            if not covered[d]:
                covered[d] = True
                near(d, paired, b)
                for c in b:
                    gain[c] -= 1
    return np.array(lines, dtype=np.int64)


@njit(cache=True)
def apply(m, d, count, pos, openl, osz, paired, buf):
    """Add (d=1) or take away (d=-1) line m; returns how many draws became
    covered / uncovered.  Keeps the list of uncovered draws exact."""
    near(m, paired, buf)
    n = 0
    for c in buf:
        if d == 1:
            if count[c] == 0:
                n += 1
                p = pos[c]
                last = openl[osz[0] - 1]
                openl[p] = last
                pos[last] = p
                pos[c] = -1
                osz[0] -= 1
            count[c] += 1
        else:
            count[c] -= 1
            if count[c] == 0:
                n += 1
                pos[c] = osz[0]
                openl[osz[0]] = c
                osz[0] += 1
    return n


@njit(cache=True)
def setup(lines, n, paired, count, pos, openl, osz, line_at):
    uni = universe(paired)
    count[:] = 0
    pos[:] = -1
    line_at[:] = -1
    for i in range(uni.size):
        openl[i] = uni[i]
        pos[uni[i]] = i
    osz[0] = uni.size
    buf = np.empty(101, np.int64)
    for i in range(n):
        line_at[lines[i]] = i
        apply(lines[i], 1, count, pos, openl, osz, paired, buf)


@njit(cache=True)
def popcount(x):
    c = 0
    while x:
        x &= x - 1
        c += 1
    return c


@njit(cache=True)
def anneal(lines, n, paired, count, pos, openl, osz, line_at, temperature, moves):
    buf = np.empty(101, np.int64)
    ins = np.empty(K, np.int64)
    outs = np.empty(V - K, np.int64)
    for _ in range(moves):
        if osz[0] == 0:
            return
        index = -1
        new = 0
        if np.random.random() < 0.5:
            target = openl[np.random.randint(osz[0])]
            # A place next to the uncovered draw, and a line already next to that place.
            split(target, ins, outs)
            place = (target ^ (1 << ins[np.random.randint(K)])) | (1 << outs[np.random.randint(V - K)])
            if line_at[canon(place, paired)] >= 0:
                continue
            split(place, ins, outs)
            start = np.random.randint(K * (V - K))
            for step in range(K * (V - K)):
                j = (start + step) % (K * (V - K))
                x = canon((place ^ (1 << ins[j // (V - K)])) | (1 << outs[j % (V - K)]), paired)
                if line_at[x] >= 0:
                    index = line_at[x]
                    new = canon(place, paired)
                    break
            if index < 0:
                # None: of a few lines, move the closest one a step nearer.
                best_shared = -1
                x = 0
                for _ in range(12):
                    i = np.random.randint(n)
                    line = lines[i]
                    shared = popcount(line & target)
                    if shared > best_shared:
                        best_shared, index, x = shared, i, line
                if best_shared >= K - 1:
                    continue
                away = x & ~target
                toward = target & ~x
                na = np.random.randint(popcount(away))
                nb = np.random.randint(popcount(toward))
                for b in range(V):
                    if (away >> b) & 1:
                        if na == 0:
                            x ^= 1 << b
                        na -= 1
                    if (toward >> b) & 1:
                        if nb == 0:
                            x |= 1 << b
                        nb -= 1
                new = canon(x, paired)
        else:
            index = np.random.randint(n)
            split(lines[index], ins, outs)
            new = canon(
                (lines[index] ^ (1 << ins[np.random.randint(K)])) | (1 << outs[np.random.randint(V - K)]),
                paired,
            )
        if line_at[new] >= 0:
            continue
        old = lines[index]
        lost = apply(old, -1, count, pos, openl, osz, paired, buf)
        gained = apply(new, 1, count, pos, openl, osz, paired, buf)
        delta = lost - gained
        if delta > 0 and np.random.random() >= np.exp(-delta / temperature):
            apply(new, -1, count, pos, openl, osz, paired, buf)
            apply(old, 1, count, pos, openl, osz, paired, buf)
        else:
            lines[index] = new
            line_at[old] = -1
            line_at[new] = index


@njit(cache=True)
def drop_one(lines, n, paired, count, pos, openl, osz, line_at):
    """Take out the line that fewest draws depend on; returns the new n."""
    buf = np.empty(101, np.int64)
    best, best_alone = -1, 1000
    for i in range(n):
        near(lines[i], paired, buf)
        alone = 0
        for c in buf:
            if count[c] == 1:
                alone += 1
        if alone < best_alone:
            best, best_alone = i, alone
    apply(lines[best], -1, count, pos, openl, osz, paired, buf)
    line_at[lines[best]] = -1
    lines[best] = lines[n - 1]
    if best != n - 1:
        line_at[lines[best]] = best
    return n - 1


def load(path):
    masks = []
    for row in open(path):
        row = re.sub(r"^\d+ \([\d.]+%\):", "", row)
        if not re.fullmatch(r"[\d ]+\s*", row):
            continue
        numbers = [int(x) for x in row.split()]
        if len(numbers) == K:
            masks.append(sum(1 << (x - 1) for x in numbers))
    return masks


def cycles(*lengths):
    """A permutation of 0..19 made of cycles of these lengths, in order; the rest fixed."""
    perm = list(range(V))
    at = 0
    for length in lengths:
        for i in range(length):
            perm[at + i] = at + (i + 1) % length
        at += length
    return perm


def lin(*blocks, a=(1, 0, 0, 1), shift=(0, 0)):
    """The map (x, y) -> (a0 x + a1 y, a2 x + a3 y) + shift on the 3x3 grids
    that start at the given numbers; everything else stays."""
    perm = list(range(V))
    for at in blocks:
        for i in range(9):
            x, y = i % 3, i // 3
            perm[at + i] = at + (a[0] * x + a[1] * y + shift[0]) % 3 + 3 * ((a[2] * x + a[3] * y + shift[1]) % 3)
    return perm


tx = lambda *blocks: lin(*blocks, shift=(1, 0))
ty = lambda *blocks: lin(*blocks, shift=(0, 1))
neg = lambda *blocks: lin(*blocks, a=(2, 0, 0, 2))
FLIP = list(range(18)) + [19, 18]
SWAP = [(i + 9) % 18 for i in range(18)] + [18, 19]


def group(name):
    """Generators for a named group; a trailing "+c" adds the complement."""
    complement = name.endswith("+c")
    name = name[:-2] if complement else name
    mult19 = lambda f: [(i * f) % 19 for i in range(19)] + [19]
    table = {
        "id": [],
        "c20": [cycles(20)],
        "d20": [cycles(20), [(-i) % 20 for i in range(20)]],
        "c19": [cycles(19)],
        "c19x3": [cycles(19), mult19(7)],
        "c19x9": [cycles(19), mult19(4)],
        "c10": [cycles(10, 10)],
        "c10s": [cycles(10, 10), [(i + 10) % 20 for i in range(20)]],
        "c5": [cycles(5, 5, 5, 5)],
        "c5s": [cycles(5, 5, 5, 5), [(i + 5) % 20 for i in range(20)]],
        "c4": [cycles(4, 4, 4, 4, 4)],
        "c2": [cycles(*[2] * 10)],
        "c3": [cycles(3, 3, 3, 3, 3, 3)],
        "c9": [cycles(9, 9)],
        "c9s": [cycles(9, 9), [(i + 9) % 18 for i in range(18)] + [19, 18]],
        "c9f": [cycles(9, 9), list(range(18)) + [19, 18]],
        "c18": [cycles(18)],
        "c18f": [cycles(18, 2)],
        "c6": [cycles(6, 6, 6)],
        "c7": [cycles(7, 7)],
        "ag": [tx(0), ty(0), tx(9), ty(9)],
        "agA": [tx(0), ty(0)],
        "agn": [tx(0), ty(0), tx(9), ty(9), neg(0, 9)],
        "agnn": [tx(0), ty(0), tx(9), ty(9), neg(0), neg(9)],
        "agf": [tx(0), ty(0), tx(9), ty(9), FLIP],
        "ags": [tx(0), ty(0), tx(9), ty(9), SWAP],
        "agsf": [tx(0), ty(0), tx(9), ty(9), SWAP, FLIP],
        "agnsf": [tx(0), ty(0), tx(9), ty(9), neg(0, 9), SWAP, FLIP],
        "agl": [tx(0), ty(0), tx(9), ty(9), lin(0, 9, a=(0, 2, 1, 0)), lin(0, 9, a=(1, 1, 0, 1))],
        "agll": [tx(0), ty(0), tx(9), ty(9), lin(0, a=(0, 2, 1, 0)), lin(0, a=(1, 1, 0, 1)),
                 lin(9, a=(0, 2, 1, 0)), lin(9, a=(1, 1, 0, 1))],
        "agq": [tx(0), ty(0), tx(9), ty(9), lin(0, 9, a=(0, 2, 1, 0))],
        "agqq": [tx(0), ty(0), tx(9), ty(9), lin(0, a=(0, 2, 1, 0)), lin(9, a=(0, 2, 1, 0))],
        "agd": [tx(0, 9), ty(0, 9)],
        "ag27a": [tx(0), ty(0), tx(9)],
        "ag27b": [tx(0), tx(9), ty(9)],
        "ag27d": [tx(0), tx(9), ty(0, 9)],
        "ag9x": [tx(0), tx(9)],
        "ag9m": [tx(0), ty(9)],
        "agB": [tx(9), ty(9)],
        "ag9e": [tx(0), ty(0, 9)],
        "ag3": [tx(0, 9)],
        "ag3a": [tx(0)],
        "ag3b": [tx(9)],
        "c3x3": [cycles(3, 3, 3, 3, 3, 3), [(i + 3) % 9 for i in range(9)] + [9 + (i + 3) % 9 for i in range(9)] + [18, 19]],
    }
    return np.array(table[name], dtype=np.int64).reshape(-1, V), complement


def main():
    mode, temperature, seconds, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    started = time.time()
    rep, size = orbit_table(*group(mode))
    if len(sys.argv) > 5:
        start = sorted({int(rep[m]) for m in load(sys.argv[5])})
        first = np.array(start, dtype=np.int64)
    else:
        first = greedy(rep)
    lines = np.empty(100_000, np.int64)
    n = first.size
    lines[:n] = first
    count = np.zeros(SIZE, np.int16)
    pos = np.empty(SIZE, np.int32)
    openl = np.empty(200_000, np.int64)
    osz = np.zeros(1, np.int64)
    line_at = np.empty(SIZE, np.int32)
    setup(lines, n, rep, count, pos, openl, osz, line_at)
    buf = np.empty(101, np.int64)
    while osz[0]:                       # finish an incomplete start
        m = openl[0]
        lines[n] = m
        line_at[m] = n
        n += 1
        apply(m, 1, count, pos, openl, osz, rep, buf)
    total = lambda k: int(size[lines[:k]].sum())
    print(f"{mode}: {int((rep >= 0).sum() and (size > 0).sum())} orbits; start {total(n)} lines "
          f"in {n} orbits after {time.time() - started:.0f}s", flush=True)
    best = None
    best_total = 10**9
    last = time.time()

    def save():
        wheel = np.nonzero(np.isin(rep, best))[0]
        rows = sorted(sorted(b + 1 for b in range(V) if int(m) >> b & 1) for m in wheel)
        with open(out, "w") as file:
            for row in rows:
                file.write(" ".join(f"{x:02d}" for x in row) + chr(10))

    saved_total = 10**9
    while time.time() - started < seconds:
        if osz[0] == 0:
            if total(n) < best_total:
                best, best_total = lines[:n].copy(), total(n)
            n = drop_one(lines, n, rep, count, pos, openl, osz, line_at)
        anneal(lines, n, rep, count, pos, openl, osz, line_at, temperature, 200_000)
        if time.time() - last > 60:
            last = time.time()
            if best_total < saved_total:
                save()
                saved_total = best_total
            print(f"{time.time() - started:.0f}s: best {best_total}, trying {total(n)} "
                  f"with {osz[0]} orbits uncovered", flush=True)
    if best is None:
        print("no complete wheel")
        return
    save()
    print(f"done: {best_total} lines written to {out}", flush=True)


if __name__ == "__main__":
    main()
