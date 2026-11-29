"""E1: learned probes, ridge closed form, strictly causal features.

M1: drafter direct picks (control).
M2: per-draft-row ridge: PCA(hidden,256)+conf -> per-layer probs; window
    score = max over rows.
H3: per-(window,layer,expert) ridge on [ewma4,ewma16,ewma64,gap,lfu,prev]
    with layer one-hot interactions.
"""
import numpy as np
import common as C

REG = 1e-3
NCOMP = 256
FEATS = 6


# ---------- M1: direct drafter picks ----------
def m1_scores(name):
    d = C.load(name)
    W, L, E = d["uni"].shape
    s = np.zeros((W, L, E), np.float32)
    for k in range(W):
        for j in range(d["n_dr"][k]):
            for st in range(3):
                for e in d["droutes"][k, st, j]:
                    s[k, :, e] += d["conf"][k, j]  # same pick for all layers
    return s


# ---------- M2: hidden-state probes ----------
def m2_rows(names, mu=None, P=None):
    """-> X rows, Y targets [L,E] per valid row, plus row->(name,k,j) map."""
    X, Y, meta = [], [], []
    for n in names:
        d = C.load(n)
        for k in range(len(d["pos"])):
            for j in range(d["n_dr"][k]):
                t = j + 1
                if t >= d["T"][k]:
                    continue  # not verified
                X.append(np.concatenate([d["hid"][k, j].astype(np.float32),
                                         [d["conf"][k, j]]]))
                Y.append(d["act"][k, t].astype(np.float32))
                meta.append((n, k, j))
    X = np.stack(X)
    Y = np.stack(Y)
    return X, Y, meta


def m2_fit(train_names):
    X, Y, _ = m2_rows(train_names)
    mu = X[:, :-1].mean(axis=0)
    Xc = X[:, :-1] - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Vt[:NCOMP].T.astype(np.float32)
    XP = np.concatenate([Xc @ P, X[:, -1:]], axis=1)
    Ws = []
    for l in range(C.N_LAYERS):
        Ws.append(np.linalg.solve(
            XP.T @ XP + REG * len(XP) * np.eye(XP.shape[1]),
            XP.T @ Y[:, l]))
    return mu, P, np.stack(Ws)  # [L, NCOMP+1, E]


def m2_scores(name, mu, P, Ws):
    d = C.load(name)
    W, L, E = d["uni"].shape
    s = np.zeros((W, L, E), np.float32)
    for k in range(W):
        for j in range(d["n_dr"][k]):
            x = np.concatenate([(d["hid"][k, j].astype(np.float32) - mu) @ P,
                                [d["conf"][k, j]]])
            logits = np.einsum("f,lfe->le", x, Ws)  # [L, E]
            prob = 1 / (1 + np.exp(-logits))
            s[k] = np.maximum(s[k], prob)
    return s


# ---------- H3: history probes ----------
HIST_HLS = (4, 16, 64)


def h3_rows(names):
    """stream: accumulate XtX, XTy for one pooled ridge with layer
    interactions. Features per expert: 6 base x (1 + L) -> 246 cols."""
    F = FEATS * (1 + C.N_LAYERS)
    XtX = np.zeros((F, F))
    XtY = np.zeros(F)
    n_rows = 0
    for n in names:
        d = C.load(n)
        uni = d["uni"]
        W, L, E = uni.shape
        ew = {hl: np.zeros((L, E), np.float32) for hl in HIST_HLS}
        lfu = np.zeros((L, E), np.float32)
        gap = np.full((L, E), 32.0, np.float32)
        prev = np.zeros((L, E), np.float32)
        for k in range(W):
            base = np.stack([ew[hl] for hl in HIST_HLS] +
                            [gap / 32.0, np.log1p(lfu) / 5.0, prev])
            # vectorized proper accumulation
            f6 = base.transpose(1, 2, 0)          # [L, E, 6]
            oh = np.zeros((L, E, FEATS, 1 + L), np.float32)
            oh[..., 0] = f6
            idx = np.arange(L)
            oh[idx, :, :, 1 + idx] = f6
            Xf = oh.reshape(L, E, F)              # [L, E, F]
            yv = uni[k].astype(np.float32)        # [L, E]
            XtX += np.einsum("lef,leg->fg", Xf, Xf)
            XtY += np.einsum("lef,le->f", Xf, yv)
            n_rows += L * E
            for hl in HIST_HLS:
                ew[hl] = ew[hl] * 0.5 ** (1.0 / hl) + uni[k]
            lfu += uni[k]
            gap = np.where(uni[k], 0, gap + 1).clip(0, 32)
            prev = uni[k].astype(np.float32)
    w = np.linalg.solve(XtX + REG * n_rows * np.eye(F), XtY)
    return w


def h3_scores(name, w):
    d = C.load(name)
    uni = d["uni"]
    W, L, E = uni.shape
    s = np.zeros((W, L, E), np.float32)
    ew = {hl: np.zeros((L, E), np.float32) for hl in HIST_HLS}
    lfu = np.zeros((L, E), np.float32)
    gap = np.full((L, E), 32.0, np.float32)
    prev = np.zeros((L, E), np.float32)
    for k in range(W):
        base = np.stack([ew[hl] for hl in HIST_HLS] +
                        [gap / 32.0, np.log1p(lfu) / 5.0, prev])
        f6 = base.transpose(1, 2, 0)
        oh = np.zeros((L, E, FEATS, 1 + C.N_LAYERS), np.float32)
        oh[..., 0] = f6
        idx = np.arange(L)
        oh[idx, :, :, 1 + idx] = f6
        Xf = oh.reshape(L, E, -1)
        s[k] = 1 / (1 + np.exp(-np.einsum("lef,f->le", Xf, w)))
        for hl in HIST_HLS:
            ew[hl] = ew[hl] * 0.5 ** (1.0 / hl) + uni[k]
        lfu += uni[k]
        gap = np.where(uni[k], 0, gap + 1).clip(0, 32)
        prev = uni[k].astype(np.float32)
    return s


def main():
    tr, va, te = C.stratified_split()
    eval_set = va + te

    ms = [C.recall_at_k(m1_scores(n), C.load(n)["uni"]) for n in eval_set]
    print("M1 picks  " + " ".join(f"r@{k}={v:.3f}" for k, v in C.pool(ms).items()))

    mu, P, Ws = m2_fit(tr)
    ms = [C.recall_at_k(m2_scores(n, mu, P, Ws), C.load(n)["uni"]) for n in eval_set]
    print("M2 probe  " + " ".join(f"r@{k}={v:.3f}" for k, v in C.pool(ms).items()))

    w = h3_rows(tr)
    ms = [C.recall_at_k(h3_scores(n, w), C.load(n)["uni"]) for n in eval_set]
    print("H3 probe  " + " ".join(f"r@{k}={v:.3f}" for k, v in C.pool(ms).items()))

    np.savez("models_h3_m2.npz", w=w, mu=mu, P=P, Ws=Ws)


if __name__ == "__main__":
    main()
