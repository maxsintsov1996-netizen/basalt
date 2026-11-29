"""E6a+c: combined ridge = history features + cross-layer transitions +
window globals, pooled with layer interactions.

Per-expert base features (13):
  ewma4, ewma16, ewma64, gap, lfu, prev,          (history, 6)
  xl1, xl2, xl3,                                   (same-window layer l-1/2/3 transition scores, 3)
  m2 (MTP probe prob),                             (1)
  T/norm, k/W, mean_conf                           (window globals, 3)
Cross-layer features are causal only at layer-execution time within the
window; they are 0 for layers < D (no transition available).
"""
import numpy as np
import common as C
import e1_probes as E1

REG = 1e-3
BASE = 10
F = BASE * (1 + C.N_LAYERS) + 3  # base + interactions + 3 globals


def fit_transitions(tr, Ds=(1, 2, 3)):
    out = {}
    for D in Ds:
        Ws = []
        for l in range(D, C.N_LAYERS):
            Xs, Ys = [], []
            for n in tr:
                uni = C.load(n)["uni"].astype(np.float32)
                Xs.append(uni[:, l - D]); Ys.append(uni[:, l])
            X = np.concatenate(Xs); Y = np.concatenate(Ys)
            W = np.linalg.solve(X.T @ X + 1e-2 * len(X) * np.eye(C.N_EXPERTS),
                                X.T @ Y)
            Ws.append(W.astype(np.float32))
        out[D] = Ws
    return out


def base_features(name, trans, m2sc, Ds=(1, 2, 3)):
    """-> [W, L, E, BASE] causal features."""
    d = C.load(name)
    uni = d["uni"]
    W, L, E = uni.shape
    B = np.zeros((W, L, E, BASE), np.float32)
    ew = {hl: np.zeros((L, E), np.float32) for hl in E1.HIST_HLS}
    lfu = np.zeros((L, E), np.float32)
    gap = np.full((L, E), 32.0, np.float32)
    prev = np.zeros((L, E), np.float32)
    unif = uni.astype(np.float32)
    for k in range(W):
        f = np.stack([ew[hl] for hl in E1.HIST_HLS] +
                     [gap / 32.0, np.log1p(lfu) / 5.0, prev], axis=-1)
        B[k, :, :, :6] = f
        for i, D in enumerate(Ds):
            sc = np.zeros((L, E), np.float32)
            if D in trans:
                for j, l in enumerate(range(D, L)):
                    sc[l] = unif[k, l - D] @ trans[D][j]
            B[k, :, :, 6 + i] = sc
        B[k, :, :, 9] = m2sc[k]
        for hl in E1.HIST_HLS:
            ew[hl] = ew[hl] * 0.5 ** (1.0 / hl) + unif[k]
        lfu += unif[k]
        gap = np.where(uni[k], 0, gap + 1).clip(0, 32)
        prev = unif[k]
    return B


def design(B, d):
    """-> (B [W,L,E,BASE], g [W,3]); per-window design in design_k."""
    W, L, E, _ = B.shape
    g = np.stack([d["T"] / 6.0,
                  np.arange(W) / max(1, W - 1),
                  np.array([d["conf"][k, :max(1, d["n_dr"][k])].mean()
                            if d["n_dr"][k] else 0.5
                            for k in range(W)])], axis=1)  # [W,3]
    return B, g


def design_k(Bk, gk):
    """one window: [L,E,BASE] + [3] -> [L,E,F]"""
    L, E, _ = Bk.shape
    X = np.zeros((L, E, F), np.float32)
    X[..., :BASE] = Bk
    for l in range(L):
        X[l, :, BASE * (1 + l):BASE * (2 + l)] = Bk[l]
    X[..., -3:] = gk[None, None, :]
    return X


def fit(tr, trans, m2fun):
    XtX = np.zeros((F, F))
    XtY = np.zeros(F)
    n_rows = 0
    for n in tr:
        d = C.load(n)
        B, g = design(base_features(n, trans, m2fun(n)), d)
        for k in range(len(d["pos"])):
            X = design_k(B[k], g[k]).reshape(-1, F)
            y = d["uni"][k].reshape(-1).astype(np.float32)
            XtX += X.T @ X
            XtY += X.T @ y
            n_rows += len(y)
        print(f"  fit {n}", flush=True)
    return np.linalg.solve(XtX + REG * n_rows * np.eye(F), XtY)


def scores(name, w, trans, m2fun):
    d = C.load(name)
    B, g = design(base_features(name, trans, m2fun(name)), d)
    s = np.zeros((len(d["pos"]), C.N_LAYERS, C.N_EXPERTS), np.float32)
    for k in range(len(d["pos"])):
        X = design_k(B[k], g[k])
        s[k] = 1 / (1 + np.exp(-np.einsum("lef,f->le", X, w)))
    return s


def main():
    tr, va, te = C.stratified_split()
    z = np.load("models_h3_m2.npz")
    mu, P, Ws = z["mu"], z["P"], z["Ws"]
    m2fun = lambda n: E1.m2_scores(n, mu, P, Ws)
    trans = fit_transitions(tr)
    print("transitions fit", flush=True)
    w = fit(tr, trans, m2fun)
    for split, names in (("val", va), ("test", te)):
        ms = [C.recall_at_k(scores(n, w, trans, m2fun), C.load(n)["uni"])
              for n in names]
        p = C.pool(ms)
        print(f"E6 combined ({split}) " +
              " ".join(f"r@{k}={v:.3f}" for k, v in p.items()))
    np.save("models_e6_w.npy", w)
    import pickle
    pickle.dump(trans, open("models_e6_trans.pkl", "wb"))


if __name__ == "__main__":
    main()
