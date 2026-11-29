"""Shared parsing/alignment for the v2 MoE trace dataset."""
import json
import os
import struct
import numpy as np

N_LAYERS = 40
N_EXPERTS = 384
TOPK = 6


def read_routes(path):
    """-> list of (pos, layer, T, K, ids[T,K] int32) in file order."""
    recs = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(20)
            if not hdr:
                break
            pos, layer, T, K = struct.unpack("<qiii", hdr)
            ids = np.frombuffer(f.read(4 * T * K), dtype=np.int32).reshape(T, K)
            recs.append((pos, layer, T, K, ids))
    return recs


def read_states(path):
    """-> list of (pos, n, dim, used, tok[n], conf[n], hid[n,dim], routes[3,n,used])."""
    recs = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(20)
            if not hdr:
                break
            pos, n, dim, used = struct.unpack("<qiii", hdr)
            tok = np.frombuffer(f.read(4 * n), dtype=np.int32)
            conf = np.frombuffer(f.read(4 * n), dtype=np.float32)
            hid = np.frombuffer(f.read(4 * n * dim), dtype=np.float32).reshape(n, dim)
            routes = np.frombuffer(f.read(4 * 3 * n * used), dtype=np.int32).reshape(3, n, used)
            recs.append((pos, n, dim, used, tok, conf, hid, routes))
    return recs


def windows(routes):
    """route records -> ordered unique windows [(pos, T)], layer-complete."""
    seen = {}
    for pos, layer, T, K, ids in routes:
        seen.setdefault(pos, T)
    ws = sorted(seen.items())
    out = []
    for pos, T in ws:
        out.append((pos, T))
    return out


def targets_per_window(routes):
    """-> list over windows of act[T, N_LAYERS, TOPK] int32 (expert ids)."""
    ws = windows(routes)
    by = {}
    for pos, layer, T, K, ids in routes:
        by.setdefault(pos, {})[layer] = ids
    out = []
    for pos, T in ws:
        act = np.stack([by[pos][l][:, :TOPK] for l in range(N_LAYERS)], axis=1)
        out.append(act)
    return ws, out
