"""Shared dataset loading, splits, and scoring helpers."""
import json
import numpy as np

N_LAYERS = 40
N_EXPERTS = 384
DOMAINS = {}


def prompts():
    ps = json.load(open("../prompts.json"))
    for p in ps:
        DOMAINS[p["name"]] = p["domain"]
    return ps


def load(name):
    d = np.load(f"cache/{name}.npz")
    return dict(pos=d["pos"], T=d["T"], uni=d["uni"], act=d["act"], hid=d["hid"],
                conf=d["conf"], n_dr=d["n_dr"], droutes=d["droutes"],
                tok=d["tok"])


def stratified_split(seed=0):
    """train/val/test by prompt, stratified by domain (approx 15/5/5)."""
    rng = np.random.RandomState(seed)
    ps = prompts()
    by_dom = {}
    for p in ps:
        by_dom.setdefault(p["domain"], []).append(p["name"])
    tr, va, te = [], [], []
    for dom, names in sorted(by_dom.items()):
        names = list(names)
        rng.shuffle(names)
        n = len(names)
        n_te = max(1, round(n * 0.2))
        n_va = max(1, round(n * 0.2)) if n >= 3 else 0
        te += names[:n_te]
        va += names[n_te:n_te + n_va]
        tr += names[n_te + n_va:]
    return tr, va, te


def recall_at_k(scores, uni):
    """scores [W, L, E] float, uni [W, L, E] bool -> recall at several k."""
    ks = [6, 12, 18, 24, 32, 48, 64]
    W, L, E = scores.shape
    out = {}
    denom = uni.sum(axis=2).clip(1)
    for k in ks:
        topk = np.argpartition(-scores, k, axis=2)[:, :, :k]
        hit = np.take_along_axis(uni, topk, axis=2).sum(axis=2)
        out[k] = (hit / denom).mean()
    return out


def pool(metric_dicts):
    ks = metric_dicts[0].keys()
    return {k: float(np.mean([m[k] for m in metric_dicts])) for k in ks}
