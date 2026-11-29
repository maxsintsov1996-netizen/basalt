"""Isotonic calibration of blend scores, fit on val, applied anywhere."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
import common as C
import e1_probes as E1


def fit_calibrators(va, alpha=0.6):
    z = np.load("models_h3_m2.npz")
    w, mu, P, Ws = z["w"], z["mu"], z["P"], z["Ws"]
    isos = []
    for l in range(C.N_LAYERS):
        X, Y = [], []
        for n in va:
            B = alpha * E1.h3_scores(n, w) + (1 - alpha) * E1.m2_scores(n, mu, P, Ws)
            X.append(B[:, l].ravel())
            Y.append(C.load(n)["uni"][:, l].ravel())
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.concatenate(X), np.concatenate(Y))
        isos.append(iso)
    return isos


def apply(isos, B):
    out = np.empty_like(B)
    for l in range(C.N_LAYERS):
        out[:, l] = isos[l].predict(B[:, l].ravel()).reshape(B[:, l].shape)
    return out
