"""E0: history-only baselines, window-level recall@k of the union target."""
import numpy as np
import common as C


def scores_baseline(name, kind, hl=16, profile=None):
    d = C.load(name)
    uni = d["uni"]
    W, L, E = uni.shape
    s = np.zeros((W, L, E), np.float32)
    counts = np.zeros((L, E), np.float32)
    ewma = np.zeros((L, E), np.float32)
    decay = 0.5 ** (1.0 / hl)
    for k in range(W):
        if kind == "prev":
            s[k] = counts * 0  # placeholder; set below
            if k > 0:
                s[k] = uni[k - 1]
        elif kind == "lfu":
            s[k] = counts
        elif kind == "ewma":
            s[k] = ewma
        elif kind == "profile":
            s[k] = profile[None]
        elif kind == "random":
            s[k] = np.random.random((L, E))
        counts += uni[k]
        ewma = ewma * decay + uni[k]
    return s


def main():
    tr, va, te = C.stratified_split()
    print(f"split: train={len(tr)} val={len(va)} test={len(te)}")
    # profile = activation frequency over train prompts
    prof = np.zeros((C.N_LAYERS, C.N_EXPERTS), np.float32)
    for n in tr:
        prof += C.load(n)["uni"].sum(axis=0)

    eval_set = va + te
    for kind, kw in [("random", {}), ("profile", {"profile": prof}),
                     ("prev", {}), ("lfu", {}),
                     ("ewma", {"hl": 4}), ("ewma", {"hl": 16}),
                     ("ewma", {"hl": 64})]:
        ms = []
        label = kind + (f"({kw['hl']})" if "hl" in kw else "")
        for n in eval_set:
            s = scores_baseline(n, kind, **kw)
            ms.append(C.recall_at_k(s, C.load(n)["uni"]))
        pooled = C.pool(ms)
        print(f"{label:<10} " + " ".join(f"r@{k}={v:.3f}" for k, v in pooled.items()))


if __name__ == "__main__":
    main()
