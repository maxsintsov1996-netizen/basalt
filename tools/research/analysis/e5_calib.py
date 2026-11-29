"""E5: calibration and mass-rule coverage for the blend predictor."""
import numpy as np
import common as C
import e1_probes as E1


def main():
    tr, va, te = C.stratified_split()
    z = np.load("models_h3_m2.npz")
    w, mu, P, Ws = z["w"], z["mu"], z["P"], z["Ws"]

    probs, truth = [], []
    for n in te:
        H = E1.h3_scores(n, w)
        M = E1.m2_scores(n, mu, P, Ws)
        B = 0.6 * H + 0.4 * M
        probs.append(B.ravel())
        truth.append(C.load(n)["uni"].ravel())
    p = np.concatenate(probs)
    y = np.concatenate(truth).astype(bool)

    # reliability in 10 bins
    print("calibration (predicted bin mean -> empirical rate):")
    bins = np.linspace(0, 1, 11)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() > 100:
            print(f"  [{lo:.1f},{hi:.1f})  n={m.sum():>8}  pred={p[m].mean():.3f} "
                  f"emp={y[m].mean():.3f}")
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            ece += m.sum() * abs(p[m].mean() - y[m].mean())
    print(f"ECE={ece/len(p):.4f}   base rate={y.mean():.4f}")

    # mass-rule: per (window, layer) sort probs desc, cumulative mass tau ->
    # mean set size and coverage of the actual union
    print("mass rule (tau -> mean set size / mean coverage of union):")
    for tau in (0.5, 0.7, 0.8, 0.9, 0.95):
        sizes, covs = [], []
        for n in te:
            d = C.load(n)
            H = E1.h3_scores(n, w)
            M = E1.m2_scores(n, mu, P, Ws)
            B = 0.6 * H + 0.4 * M
            uni = d["uni"]
            W, L, E = uni.shape
            psort = np.sort(-B, axis=2) * -1
            cum = np.cumsum(psort, axis=2)
            k_needed = (cum < tau).sum(axis=2) + 1
            sizes.append(k_needed.mean())
            # coverage: fraction of union experts within top-k_needed
            topk = np.argsort(-B, axis=2)
            hit = 0.0
            tot = 0.0
            for kk in range(W):
                for l in range(L):
                    sel = topk[kk, l, :k_needed[kk, l]]
                    u = np.nonzero(uni[kk, l])[0]
                    hit += len(set(sel) & set(u))
                    tot += len(u)
            covs.append(hit / tot)
        print(f"  tau={tau:<4}  size={np.mean(sizes):6.1f}  coverage={np.mean(covs):.3f}")


if __name__ == "__main__":
    main()
