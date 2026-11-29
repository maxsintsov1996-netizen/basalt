"""E3: offline cache simulator. Demand stream = per-window union targets.

Policies per layer (capacity S):
  lru       evict least recently used
  prob      evict lowest predicted prob (blend scores)
  hybrid    among bottom 25% by prob, evict LRU
Prefetch: after serving demand, load uncached experts with p > theta,
  capped at budget extra reads per window per layer; speculative reads
  count in total I/O.
Belady:   evict the expert used farthest in the future (oracle).
"""
import numpy as np
import common as C
import e1_probes as E1


def simulate(name, S, scores=None, policy="lru", theta=None, budget=64):
    d = C.load(name)
    uni = d["uni"]
    W, L, E = uni.shape
    demand_misses = 0
    spec_reads = 0
    total_demand = 0
    for l in range(L):
        cache = set()
        last_use = {}
        if policy == "belady":
            future = [set(np.nonzero(uni[k, l])[0]) for k in range(W)]
        for k in range(W):
            need = set(np.nonzero(uni[k, l])[0])
            total_demand += len(need)
            miss = need - cache
            demand_misses += len(miss)
            for e in miss:
                cache.add(e)
            for e in need:
                last_use[e] = k
            if theta is not None and k + 1 < W:
                b = int(-theta)  # negative theta = bounded top-b mode
                cand = [(scores[k, l, e], e) for e in range(E)
                        if e not in cache]
                cand.sort(reverse=True)
                for _, e in cand[:b]:
                    cache.add(e)
                    spec_reads += 1
            while len(cache) > S:
                if policy == "lru" or policy == "belady":
                    if policy == "lru":
                        victim = min(cache, key=lambda e: last_use.get(e, -1))
                    else:
                        nxt = {e: next((k2 for k2 in range(k + 1, W)
                                        if e in future[k2]), W)
                               for e in cache}
                        victim = max(nxt, key=lambda e: nxt[e])
                else:
                    sc = {e: scores[k, l, e] for e in cache}
                    if policy == "prob":
                        victim = min(sc, key=sc.get)
                    else:  # hybrid: LRU among bottom quartile by prob
                        srt = sorted(sc, key=sc.get)
                        bottom = srt[: max(1, len(srt) // 4)]
                        victim = min(bottom, key=lambda e: last_use.get(e, -1))
                cache.discard(victim)
    return demand_misses, total_demand, spec_reads


def main():
    tr, va, te = C.stratified_split()
    z = np.load("models_h3_m2.npz")
    w, mu, P, Ws = z["w"], z["mu"], z["P"], z["Ws"]
    S = 118
    for name in te:
        d = C.load(name)
        H = E1.h3_scores(name, w)
        M = E1.m2_scores(name, mu, P, Ws)
        B = 0.6 * H + 0.4 * M
        rows = []
        for label, sc, pol, th in [
                ("lru", None, "lru", None),
                ("belady", None, "belady", None),
                ("prob-evict", B, "prob", None),
                ("hybrid-evict", B, "hybrid", None),
                ("lru+prefetch-b2", B, "lru", -2),
                ("lru+prefetch-b4", B, "lru", -4),
                ("lru+prefetch-b8", B, "lru", -8),
                ("hybrid+prefetch-b4", B, "hybrid", -4)]:
            dm, td, sr = simulate(name, S, sc, pol, th)
            rows.append((label, dm, td, sr))
        base = rows[0][1]
        print(f"[{name}] S={S} demand-experts={rows[0][2]}")
        for label, dm, td, sr in rows:
            print(f"  {label:<18} miss {100*dm/td:5.2f}%  "
                  f"vs LRU {100*(dm-base)/base:+5.1f}%  spec={sr}")


if __name__ == "__main__":
    main()
