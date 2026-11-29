"""Builds aligned per-window dataset from traces.

For each prompt: ordered verify windows k = 0..W-1. Per window k:
  pos[k], T[k]
  act[k]:  bool [T, N_LAYERS, N_EXPERTS] expanded targets (per token)
  uni[k]:  bool [N_LAYERS, N_EXPERTS] window-level union target
  state:   drafter block at pos[k] (or None): tok[n], conf[n],
           hid[n, 5120], droutes[3, n, used]
Drafter draft row j of block k predicts token at pos[k]+1+j.
"""
import numpy as np
import tracelib as tl


def build(routes_path, states_path):
    routes = tl.read_routes(routes_path)
    states = tl.read_states(states_path)
    ws = tl.windows(routes)
    by = {}
    for pos, layer, T, K, ids in routes:
        by.setdefault(pos, {})[layer] = ids[:, : tl.TOPK]
    smap = {s[0]: s for s in states}

    W = len(ws)
    uni = np.zeros((W, tl.N_LAYERS, tl.N_EXPERTS), dtype=bool)
    act = []
    st_out = []
    for k, (pos, T) in enumerate(ws):
        a = np.zeros((T, tl.N_LAYERS, tl.N_EXPERTS), dtype=bool)
        for l in range(tl.N_LAYERS):
            ids = by[pos][l]
            for t in range(T):
                a[t, l, ids[t]] = True
        act.append(a)
        uni[k] = a.any(axis=0)
        s = smap.get(pos)
        if s is None:
            st_out.append(None)
        else:
            pos2, n, dim, used, tok, conf, hid, dr = s
            st_out.append(dict(tok=tok, conf=conf, hid=hid, droutes=dr))
    poss = np.array([p for p, _ in ws], dtype=np.int64)
    Ts = np.array([t for _, t in ws], dtype=np.int32)
    return dict(pos=poss, T=Ts, act=act, uni=uni, states=st_out)
