"""E2: combine H3 and M2. Blend sweeps and conf-gated blend."""
import numpy as np
import common as C
import e1_probes as E1


def blend(h, m, alpha):
    return alpha * h + (1 - alpha) * m


def eval_scores(fn, names):
    ms = [C.recall_at_k(fn(n), C.load(n)["uni"]) for n in names]
    return C.pool(ms)


def main():
    tr, va, te = C.stratified_split()
    z = np.load("models_h3_m2.npz")
    w, mu, P, Ws = z["w"], z["mu"], z["P"], z["Ws"]

    H = {n: E1.h3_scores(n, w) for n in va + te}
    M = {n: E1.m2_scores(n, mu, P, Ws) for n in va + te}

    # convex blend sweep, tune on va
    print("blend sweep (tuned on val):")
    best = (None, -1)
    for alpha in np.arange(0, 1.01, 0.1):
        r = eval_scores(lambda n: blend(H[n], M[n], alpha), va)
        print(f"  alpha={alpha:.1f}  r@24={r[24]:.3f} r@48={r[48]:.3f}")
        if r[24] > best[1]:
            best = (alpha, r[24])
    alpha = best[0]
    print(f"chosen alpha={alpha:.1f}")
    r = eval_scores(lambda n: blend(H[n], M[n], alpha), te)
    print("TEST blend " + " ".join(f"r@{k}={v:.3f}" for k, v in r.items()))

    # conf-gated: alpha per window from mean draft conf of the window
    def gated(n, lo, hi):
        d = C.load(n)
        mc = np.array([d["conf"][k, :max(1, d["n_dr"][k])].mean()
                       if d["n_dr"][k] else 0.5 for k in range(len(d["pos"]))])
        a = np.clip((hi - mc[:, None, None]) / (hi - lo), 0, 1)  # conf lo->hist
        return a * blend(H[n], M[n], 0.7) + (1 - a) * blend(H[n], M[n], 0.3)
    for lo, hi in [(0.5, 0.8)]:
        r = eval_scores(lambda n: gated(n, lo, hi), te)
        print(f"TEST gated({lo},{hi}) " + " ".join(f"r@{k}={v:.3f}" for k, v in r.items()))

    # rank fusion: average of per-window/layer ranks
    def rankfuse(n):
        rh = np.argsort(np.argsort(-H[n], axis=2), axis=2).astype(np.float32)
        rm = np.argsort(np.argsort(-M[n], axis=2), axis=2).astype(np.float32)
        return -(rh + rm)
    r = eval_scores(rankfuse, te)
    print("TEST rankfusion " + " ".join(f"r@{k}={v:.3f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
