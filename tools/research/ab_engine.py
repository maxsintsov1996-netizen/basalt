#!/usr/bin/env python3
"""Engine A/B: xl_prefetch on vs off, ABBA sessions, warm 6-prompt suites.

Per session: fresh server (flag on or off), then the 6 test prompts
sequentially. Per request parse the server log's done line (t/s, ssd%,
hit%). After each session read the engine log's TIER final (reads,
prefetched). Writes ab_results.jsonl.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request

BIN = "/home/max/repos/basalt/bin/basalt"
PY = "/home/max/repos/basalt/.venv/bin/python"
MODEL = "/home/max/models/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt"
PACK = "/home/max/moe-research-v2/xl_pack.bin"
PORT = 18080
OUT = "/home/max/moe-research-v2/ab_results.jsonl"

PROMPTS = ["js_debounce", "story_lighthouse", "dialogue",
           "longctx_doc", "logic_knights", "plan_trip"]


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def kill_server():
    # pkill -f matches the invoking shell too: keep the pattern split
    pat = "serve" "." "server"
    sh(f"pkill -f '{pat}'")
    time.sleep(1)
    sh("pkill -x basalt")
    for _ in range(60):
        if not sh("pgrep -x basalt").stdout.strip():
            break
        time.sleep(1)
    time.sleep(8)


def wait_loaded(logf, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if json.load(r).get("loaded"):
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def run_session(xl_on, tag):
    args = [BIN, "serve", "--model", MODEL, "--python", PY,
            "--host", "127.0.0.1", "--port", str(PORT),
            "--gpu", "0,1", "--gpu-mode", "peer",
            "--max-context", "8192", "--kv", "fp8", "--ram-reserve-mib", "4096"]
    if xl_on:
        args += ["--exp", "xl_prefetch=1", "--xl-model", PACK]
    slog = f"/tmp/ab-{tag}.server.log"
    with open(slog, "w") as lf:
        srv = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT)
    if not wait_loaded(slog):
        print("server failed", flush=True)
        kill_server()
        return
    with open(slog) as f:
        banner = f.read()
    if "is in use" in banner or (xl_on and "xl-model" not in banner) or \
            (not xl_on and "xl-model" in banner):
        print(f"{tag}: stale server on the port, aborting session", flush=True)
        kill_server()
        return
    engine_log = None
    m = re.search(r"engine log: (\S+)", banner)
    if m:
        engine_log = m.group(1)
    health = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health"))
    model = health["model"]
    prompts = json.load(open("/home/max/moe-research-v2/prompts.json"))
    by_name = {p["name"]: p for p in prompts}
    for name in PROMPTS:
        p = by_name[name]
        req = {"model": model, "messages": p["messages"],
               "temperature": 0.0, "max_tokens": p["max_tokens"], "stream": False}
        t0 = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/v1/chat/completions",
                    data=json.dumps(req).encode(),
                    headers={"Content-Type": "application/json"}), timeout=900) as resp:
                body = json.load(resp)
        except Exception as e:
            print(f"{name}: request failed: {e}", flush=True)
            continue
        tim = body.get("timings", {})
        usage = body.get("usage", {})
        # the server's done line has ssd= and hit=
        done = None
        with open(slog) as f:
            for line in f:
                if " done " in line and "ssd=" in line:
                    done = line  # last so far; per-request below
        ssd = hit = None
        with open(slog) as f:
            dones = [l for l in f if " done " in l and "ssd=" in l]
        if dones:
            m = re.search(r"ssd=(\d+\.\d+)%", dones[-1])
            ssd = float(m.group(1)) if m else None
            m = re.search(r"hit=(\d+\.\d+)%", dones[-1])
            hit = float(m.group(1)) if m else None
        rec = dict(tag=tag, xl=xl_on, prompt=name,
                   tps=tim.get("predicted_per_second"),
                   comp_tokens=usage.get("completion_tokens"),
                   acc=tim.get("draft_n_accepted"), draft_n=tim.get("draft_n"),
                   ssd=ssd, hit=hit, wall=time.time() - t0)
        with open(OUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(tag, name, rec["tps"], "ssd=", ssd, flush=True)
    kill_server()
    if engine_log:
        try:
            with open(engine_log) as f:
                txt = f.read()
            m = re.findall(r"(\d+) experts read into the RAM tier, (\d+) of them prefetched", txt)
            if m:
                print(tag, "tier reads:", m[-1], flush=True)
        except FileNotFoundError:
            pass


def main():
    order = sys.argv[1:] or ["off", "on", "on", "off"]
    for i, mode in enumerate(order):
        run_session(mode == "on", f"s{i}-{mode}")


if __name__ == "__main__":
    main()
