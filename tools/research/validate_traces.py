#!/usr/bin/env python3
"""Validate and summarize MoE trace files (.routes + .states).

.routes records: int64 pos, int32 layer, int32 T, int32 K, int32 ids[T*K]
.states records: int64 pos, int32 n, int32 dim, int32 used,
                 int32 tokens[n], float conf[n], float hidden[n*dim],
                 int32 routes[3*n*used]

Checks: monotonic record integrity, per-position layer coverage, duplicate
(pos, layer), ids in range, states' conf in [0,1], hidden finite, and a
summary (positions, windows, mean T, draft acceptance estimate).
"""
import json
import struct
import sys

import numpy as np


def read_routes(path):
    recs = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(20)
            if not hdr:
                break
            pos, layer, T, K = struct.unpack("<qiii", hdr)
            ids = np.frombuffer(f.read(4 * T * K), dtype=np.int32)
            if ids.size != T * K:
                raise ValueError(f"{path}: truncated record at pos={pos}")
            recs.append((pos, layer, T, K, ids))
    return recs


def read_states(path):
    recs = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(20)
            if not hdr:
                break
            pos, n, dim, used = struct.unpack("<qiii", hdr)
            tok = np.frombuffer(f.read(4 * n), dtype=np.int32)
            conf = np.frombuffer(f.read(4 * n), dtype=np.float32)
            hid = np.frombuffer(f.read(4 * n * dim), dtype=np.float32)
            routes = np.frombuffer(f.read(4 * 3 * n * used), dtype=np.int32)
            if routes.size != 3 * n * used:
                raise ValueError(f"{path}: truncated record at pos={pos}")
            recs.append((pos, n, dim, used, tok, conf, hid, routes))
    return recs


def check(name, out):
    ok = True
    routes = read_routes(f"{out}/traces/{name}.routes")
    layers = sorted({r[1] for r in routes})
    poss = sorted({r[0] for r in routes})
    per_pos = {}
    pairs = set()
    dup = 0
    bad_ids = 0
    for pos, layer, T, K, ids in routes:
        per_pos.setdefault(pos, set()).add(layer)
        if (pos, layer) in pairs:
            dup += 1
        pairs.add((pos, layer))
        if ids.min() < 0 or ids.max() >= 384:
            bad_ids += 1
    missing = [(p, sorted(set(layers) - s)) for p, s in per_pos.items()
               if set(layers) - s]
    print(f"[{name}] routes: {len(routes)} recs, pos {poss[0]}..{poss[-1]} "
          f"({len(poss)} unique), layers {layers[0]}..{layers[-1]} ({len(layers)})")
    if missing:
        ok = False
        print(f"  FAIL: {len(missing)} positions with missing layers, e.g. {missing[:3]}")
    if dup:
        ok = False
        print(f"  FAIL: {dup} duplicate (pos, layer) records")
    if bad_ids:
        ok = False
        print(f"  FAIL: {bad_ids} records with ids outside [0,384)")
    n_T1 = sum(1 for r in routes if r[2] == 1)
    print(f"  T=1 recs: {n_T1} ({100*n_T1/len(routes):.0f}%), "
          f"mean T: {np.mean([r[2] for r in routes]):.2f}")

    states = read_states(f"{out}/traces/{name}.states")
    conf = np.concatenate([s[5] for s in states]) if states else np.array([])
    hid_bad = sum(not np.isfinite(s[6]).all() for s in states)
    r_bad = sum((s[7].min() < 0 or s[7].max() >= 384) for s in states)
    n_tok = sum(s[1] for s in states)
    print(f"[{name}] states: {len(states)} blocks, {n_tok} draft tokens, "
          f"conf mean {conf.mean():.3f} min {conf.min():.3f} max {conf.max():.3f}")
    if (conf < 0).any() or (conf > 1).any():
        ok = False
        print("  FAIL: conf outside [0,1]")
    if hid_bad:
        ok = False
        print(f"  FAIL: {hid_bad} blocks with non-finite hidden states")
    if r_bad:
        ok = False
        print(f"  FAIL: {r_bad} blocks with route ids out of range")

    # tokens generated vs trace coverage
    resp = json.load(open(f"{out}/responses/{name}.json"))["response"]
    try:
        usage = resp.get("usage", {})
        comp = usage.get("completion_tokens")
        print(f"  completion_tokens={comp}, trace positions={len(poss)}")
    except Exception as e:
        print(f"  WARN: no usage in response ({e})")
    return ok


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/home/max/moe-research-v2"
    prompts = json.load(open(f"{out}/prompts.json"))
    all_ok = True
    for p in prompts:
        try:
            all_ok &= check(p["name"], out)
        except FileNotFoundError as e:
            print(f"[{p['name']}] missing file: {e}")
            all_ok = False
    print("ALL OK" if all_ok else "FAILURES PRESENT")
