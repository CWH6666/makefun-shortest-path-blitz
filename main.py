"""Single-source shortest path solver for the Shortest Path Blitz bounty.

Reads one case from the input directory (the single *.in file in /input,
or $MAKEFUN_INPUT_DIR for local runs) and writes one answer line per query
to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR). Exact integer weights,
directed edges, zero weights and parallel edges all supported.
"""

import os
from heapq import heappop, heappush

INF = 1 << 62


def solve():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = os.listdir(in_dir)
    case_id = names[0]
    with open(os.path.join(in_dir, case_id), "rb") as f:
        nums = list(map(int, f.read().split()))
    # Indexing a list beats pulling from an iterator in the parse loop.
    n = nums[0]
    m = nums[1]
    q = nums[2]
    pos = 3

    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = nums[pos]
        v = nums[pos + 1]
        w = nums[pos + 2]
        pos += 3
        adj[u].append((v, w))

    # Group queries by source, then by target, in a single pass: each
    # source's dict maps a target to the query indexes asking for it.
    # Building this once avoids a second per-source regrouping pass.
    by_source = {}
    for qi in range(q):
        s = nums[pos]
        t = nums[pos + 1]
        pos += 2
        by_source.setdefault(s, {}).setdefault(t, []).append(qi)

    answers = [-1] * q
    if m == 0:
        # No edges at all: only s == t is reachable, at distance 0.
        for s, targets in by_source.items():
            if s in targets:
                for qi in targets[s]:
                    answers[qi] = 0
        os.makedirs(out_dir, exist_ok=True)
        out_name = case_id.rsplit(".in", 1)[0] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write("\n".join(str(a) for a in answers))
            if answers:
                f.write("\n")
        return

    heappop_local = heappop
    heappush_local = heappush
    for s, needed in by_source.items():
        if s in needed:
            for qi in needed.pop(s):
                answers[qi] = 0
        if not needed:
            continue
        if not adj[s]:
            # Source has no outgoing edge: nothing else is reachable.
            continue
        # A bytearray lookup beats a dict membership test on every pop; the
        # dict is only consulted when the popped node is actually a target.
        is_target = bytearray(n)
        for t in needed:
            is_target[t] = 1
        # A plain list beats a dict here: the hot loop indexes it, and a
        # fresh list per source is one fast C-level allocation.
        dist = [INF] * n
        dist[s] = 0
        heap = [(0, s)]
        remaining = len(needed)
        while heap and remaining:
            d, u = heappop_local(heap)
            if d != dist[u]:
                continue
            if is_target[u]:
                for qi in needed.pop(u):
                    answers[qi] = d
                remaining -= 1
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heappush_local(heap, (nd, v))

    os.makedirs(out_dir, exist_ok=True)
    out_name = case_id.rsplit(".in", 1)[0] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
        f.write("\n".join(str(a) for a in answers))
        if answers:
            f.write("\n")


if __name__ == "__main__":
    solve()
