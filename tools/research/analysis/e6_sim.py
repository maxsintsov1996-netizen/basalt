"""E6 sim: per-layer prefetch during window execution.

Window k executes layers 0..39 in order. At the start of layer l, prefetch
the top-b uncached experts predicted for layer l+DELTA (blend of H3
history + cross-layer transitions with distances >= DELTA, so the
prediction only uses already-executed layers). Reads are assumed to
complete within DELTA layers of compute (2-7.5 ms/layer vs 1-5 ms NVMe
read). Eviction LRU (or hybrid: LRU among bottom quartile by score).
"""
import numpy as np
import common as C
import e1_probes as E1
import e6_combined as E6

DELTA = 2
S = 118


def fit_models(tr):
    z = np.load("models_h3_m2.npz")
    w_h3 = z["w"]
    m2zero = lambda n: np.zeros_like(C.load(n)["uni"])
    Ds = (DELTA, DELTA + 1, DELTA + 2)
    trans = E6.fit_transitions(tr, Ds=Ds)
    km = np.zeros(E6.BASE, np.float32); km[[6, 7, 8]] = 1
    F = E6.F
    XtX = np.zeros((F, F)); XtY = np.zeros(F); nr = 0
    for n in tr:
        d = C.load(n)
        B = E6.base_features(n, trans, m2zero(n), Ds) * km[None, None, None, :]
        B, g = E6.design(B, d)
        for k in range(len(d["pos"])):
            X = E6.design_k(B[k], g[k]).reshape(-1, F)
            y = d["uni"][k].reshape(-1).astype(np.float32)
            XtX += X.T @ X; XtY += X.T @ y; nr += len(y)
    w_xl = np.linalg.solve(XtX + E6.REG * nr * np.eye(F), XtY)
    return w_h3, w_xl, trans, Ds, m2zero


def blend_scores(n, w_h3, w_xl, trans, Ds, m2zero):
    d = C.load(n)
    H = E1.h3_scores(n, w_h3)
    B = E6.base_features(n, trans, m2zero(n), Ds)
    B = B * (np.array([0]*6 + [1]*3 + [0], np.float32))[None, None, None, :]
    B, g = E6.design(B, d)
    X = np.zeros((len(d["pos"]), C.N_LAYERS, C.N_EXPERTS), np.float32)
    for k in range(len(d["pos"])):
        X[k] = 1/(1+np.exp(-np.einsum("lef,f->le", E6.design_k(B[k], g[k]), w_xl)))
    return 0.5*H + 0.5*X


def sim(name, scores, b, hybrid=False):
    d = C.load(name)
    uni = d["uni"]
    W, L, E = uni.shape
    dm = td = sr = 0
    for l in range(L):
        cache = set()
        last = {}
        for k in range(W):
            need = set(np.nonzero(uni[k, l])[0])
            td += len(need)
            dm += len(need - cache)
            cache |= need
            for e in need:
                last[e] = k
            if b and l + DELTA < L:
                tgt = l + DELTA
                sc = scores[k, tgt]
                cand = sorted(((sc[e], e) for e in range(E) if e not in cache),
                              reverse=True)[:b]
                for _, e in cand:
                    cache.add(e)
                    sr += 1
            while len(cache) > S:
                if hybrid:
                    srt = sorted(cache, key=lambda e: scores[k, l, e])
                    bottom = srt[:max(1, len(srt)//4)]
                    victim = min(bottom, key=lambda e: last.get(e, -1))
                else:
                    victim = min(cache, key=lambda e: last.get(e, -1))
                cache.discard(victim)
    return dm, td, sr


def main():
    tr, va, te = C.stratified_split()
    w_h3, w_xl, trans, Ds, m2zero = fit_models(tr)
    agg = {}
    for n in te:
        sc = blend_scores(n, w_h3, w_xl, trans, Ds, m2zero)
        for label, b, hy in [("lru", 0, False), ("prefetch b=2", 2, False),
                             ("prefetch b=4", 4, False),
                             ("prefetch b=2 + hybrid-evict", 2, True)]:
            dm, td, sr = sim(n, sc, b, hy)
            a = agg.setdefault(label, [0, 0, 0])
            a[0] += dm; a[1] += td; a[2] += sr
    base = agg["lru"][0]
    print(f"per-layer prefetch, DELTA={DELTA}, S={S}, pooled over {len(te)} test prompts")
    for label, (dm, td, sr) in agg.items():
        print(f"  {label:<28} miss {100*dm/td:5.2f}%  vs LRU {100*(dm-base)/base:+5.1f}%"
              f"  spec={sr}  totalIO={(dm+sr)/dm:.2f}x-demand")


if __name__ == "__main__":
    main()
