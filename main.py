# SPDX-License-Identifier: MIT
"""Exact minimum set cover, least CPU.

Method: reduce (dedupe, drop dominated subsets), greedy upper bounds,
then iterative-deepening DFS (IDA*) branching on the uncovered element
with the fewest covering subsets. Two lower bounds prune: the counting
bound ceil(uncovered / best gain) and a packing bound (a maximal set of
uncovered elements no two of which share a subset needs one subset
each). A transposition table remembers the shallowest visit of each
uncovered mask within an iteration.
"""
import os
import sys
sys.setrecursionlimit(10000)


def solve_one(U, masks):
    full = (1 << U) - 1
    if full == 0:
        return 0
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Dedupe, drop empty, drop dominated (subset of another) masks.
    masks = list({m for m in masks if m})
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        dominated = False
        for k in kept:
            if m & ~k == 0:
                dominated = True
                break
        if not dominated:
            kept.append(m)
    masks = kept
    if full in masks:
        return 1
    # Subsets covering each element.
    coverers = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            coverers[b.bit_length() - 1].append(i)
            mm ^= b
    # Co-coverable closure per element (for the packing bound).
    co = [0] * U
    for e in range(U):
        c = 0
        for i in coverers[e]:
            c |= masks[i]
        co[e] = c

    # Greedy upper bounds: plain greedy plus cost-effectiveness variants.
    def greedy(weight):
        uncovered = full
        cnt = 0
        while uncovered:
            best_i = -1
            best_v = -1.0
            for i, m in enumerate(masks):
                gain = (m & uncovered).bit_count()
                if gain:
                    v = gain / weight[i]
                    if v > best_v:
                        best_v = v
                        best_i = i
            uncovered &= ~masks[best_i]
            cnt += 1
        return cnt

    ub = greedy([1.0] * len(masks))
    if ub == 1:
        return 1
    sizes = [m.bit_count() for m in masks]
    ub = min(ub, greedy([1.0 / s for s in sizes]))
    ub = min(ub, greedy([float(s) for s in sizes]))

    max_size = sizes[0]

    def lower_bound(uncovered):
        cnt = uncovered.bit_count()
        lb = (cnt + max_size - 1) // max_size
        # Packing bound.
        rest = uncovered
        pack = 0
        while rest:
            b = rest & -rest
            pack += 1
            rest &= ~co[b.bit_length() - 1]
        return lb if lb > pack else pack

    lb0 = lower_bound(full)
    if lb0 >= ub:
        return ub

    # IDA*: can we cover within `limit` subsets?
    for limit in range(lb0, ub):
        seen = {}

        def dfs(uncovered, depth):
            if uncovered == 0:
                return True
            remaining = limit - depth
            if remaining <= 0:
                return False
            prev = seen.get(uncovered)
            if prev is not None and prev <= depth:
                return False
            seen[uncovered] = depth
            if lower_bound(uncovered) > remaining:
                return False
            # Branch on uncovered element with fewest covering subsets.
            rest = uncovered
            best_opts = None
            while rest:
                b = rest & -rest
                opts = coverers[b.bit_length() - 1]
                if best_opts is None or len(opts) < len(best_opts):
                    best_opts = opts
                    if len(opts) <= 2:
                        break
                rest ^= b
            # Try subsets by descending gain on the uncovered set;
            # equal gains keep the larger subset first (masks are
            # size-sorted), which tends to close branches sooner.
            cand = sorted(
                best_opts,
                key=lambda i: (-(masks[i] & uncovered).bit_count(), i),
            )
            tried = set()
            for i in cand:
                new_unc = uncovered & ~masks[i]
                if new_unc in tried:
                    continue
                tried.add(new_unc)
                if dfs(new_unc, depth + 1):
                    return True
            return False

        if dfs(full, 0):
            return limit
    return ub


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        if pos >= len(nums):
            break
        U = nums[pos]
        M = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << nums[pos]
                pos += 1
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    return ("\n".join(out) + "\n").encode()


def main():
    in_dir = "/input"
    name = None
    try:
        for n in os.listdir(in_dir):
            if n.endswith(".in"):
                name = n
                break
    except OSError:
        name = None
    if name is None:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        answer = solve(fh.read())
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", name[:-3] + ".out"), "wb") as fh:
        fh.write(answer)


if __name__ == "__main__":
    main()
