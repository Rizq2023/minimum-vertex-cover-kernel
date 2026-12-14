import os
import sys


def solve_sparse(n, adj):
    # adj: list of int bitmasks, no self loops, symmetric.
    best = [n]

    # Greedy upper bound: repeatedly take a highest-degree vertex.
    alive = (1 << n) - 1
    cnt = 0
    a = adj[:]
    while True:
        bv = -1
        bd = 0
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            d = (a[v] & alive).bit_count()
            if d > bd:
                bd = d
                bv = v
            m ^= lsb
        if bd == 0:
            break
        cnt += 1
        alive &= ~(1 << bv)
    if cnt < best[0]:
        best[0] = cnt

    sys.setrecursionlimit(10000)
    seen = {}

    def rec(alive, chosen):
        prev = seen.get(alive)
        if prev is not None and prev <= chosen:
            return
        seen[alive] = chosen
        # Reductions: isolated vertices drop out; a leaf forces its
        # neighbour into every minimum cover.
        while True:
            if chosen >= best[0]:
                return
            leaf_nb = -1
            m = alive
            changed = False
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                nb = adj[v] & alive
                if nb == 0:
                    alive &= ~lsb
                    changed = True
                elif nb & (nb - 1) == 0:
                    leaf_nb = nb.bit_length() - 1
                    break
                m ^= lsb
            if leaf_nb >= 0:
                chosen += 1
                alive &= ~(1 << leaf_nb)
                continue
            if not changed:
                break
        if alive == 0:
            if chosen < best[0]:
                best[0] = chosen
            return
        if chosen + 1 >= best[0]:
            # Still need to know whether one more vertex can finish;
            # fall through only if a single vertex covers all edges.
            pass
        # Lower bound: greedy maximal matching.
        used = 0
        lb = 0
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            if used & lsb:
                continue
            nb = adj[v] & alive & ~used
            if nb:
                lb += 1
                used |= lsb | (nb & -nb)
                if chosen + lb >= best[0]:
                    return
        # Branch on a highest-degree vertex v: take v, or take all
        # of v's neighbours (v itself stays out).
        bv = -1
        bd = -1
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            d = (adj[v] & alive).bit_count()
            if d > bd:
                bd = d
                bv = v
            m ^= lsb
        nb = adj[bv] & alive
        # Try the cheaper-looking side first.
        if bd <= 2:
            rec(alive & ~nb & ~(1 << bv), chosen + bd)
            rec(alive & ~(1 << bv), chosen + 1)
        else:
            rec(alive & ~(1 << bv), chosen + 1)
            rec(alive & ~nb & ~(1 << bv), chosen + bd)

    rec((1 << n) - 1, 0)
    return best[0]


def max_independent(n, adj):
    # Maximum clique of the complement graph, Tomita-style colour bound.
    full = (1 << n) - 1
    comp = [full & ~adj[v] & ~(1 << v) for v in range(n)]
    best = [0]

    def expand(size, cand):
        order = []
        colors = []
        p = cand
        color = 0
        while p:
            color += 1
            q = p
            while q:
                lsb = q & -q
                v = lsb.bit_length() - 1
                order.append(v)
                colors.append(color)
                p &= ~lsb
                q &= ~lsb
                q &= ~comp[v]
        for i in range(len(order) - 1, -1, -1):
            if size + colors[i] <= best[0]:
                return
            v = order[i]
            new = cand & comp[v]
            if new:
                expand(size + 1, new)
            elif size + 1 > best[0]:
                best[0] = size + 1
            cand &= ~(1 << v)

    expand(0, full)
    return best[0]


def solve_one(n, adj):
    edges2 = sum(a.bit_count() for a in adj)
    if n and edges2 >= 5 * n:
        return n - max_independent(n, adj)
    return solve_sparse(n, adj)


def main():
    data = None
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            with open(os.path.join("/input", name), "rb") as f:
                data = f.read()
            out_path = os.path.join("/output", name[:-3] + ".out")
            break
    if data is None:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    t = nums[0]
    pos = 1
    answers = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(solve_one(n, adj)))
    text = "\n".join(answers) + "\n"
    if out_path is not None:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
