#!/usr/bin/env python3
"""Collects MoE routing + DSpark drafter traces from a running basalt serve.

One prompt per fresh server so trace positions never collide. The server is
started with --draft-log and the trace experiment gates; after one greedy
chat completion the server is torn down and the next prompt starts.

Usage:
    python3 tools/research/collect_traces.py --out DIR [--bin PATH]
        [--model PATH] [--from N] [--to M]

Requires: prompts.json in --out (see gen_prompts.py), a built bin/basalt,
and a .basalt pack. Writes traces/{name}.routes|states, responses/{name}.json
and logs/{name}.server.log under --out.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def gpu_free():
    out = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
    try:
        return sum(int(x) for x in out.stdout.split()) < 500
    except ValueError:
        return False


def kill_server():
    # the serve wrapper respawns a killed engine: kill the wrapper first
    sh("pkill -f serve.server")
    time.sleep(1)
    sh("pkill -x basalt")
    for _ in range(30):
        if not sh("pgrep -x basalt").stdout.strip():
            break
        time.sleep(1)
    for _ in range(60):
        if gpu_free():
            return
        time.sleep(1)


def wait_loaded(port, log):
    deadline = time.time() + 600
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=5) as r:
                h = json.load(r)
            if h.get("loaded"):
                return h
        except Exception:
            pass
        if log.poll() is not None:
            return None  # server died
        time.sleep(2)
    return None


def request(port, model, prompt, timeout=900):
    req = {"model": model, "messages": prompt["messages"],
           "temperature": prompt["temperature"],
           "max_tokens": prompt["max_tokens"], "stream": False}
    r = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(req).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.load(resp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", default="/home/max/repos/basalt/bin/basalt")
    ap.add_argument("--python", default="/home/max/repos/basalt/.venv/bin/python")
    ap.add_argument("--model", default="/home/max/models/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--from", dest="frm", type=int, default=0)
    ap.add_argument("--to", type=int, default=10**9)
    a = ap.parse_args()

    out = a.out
    for d in ("traces", "responses", "logs"):
        subprocess.run(["mkdir", "-p", f"{out}/{d}"], check=True)
    prompts = json.load(open(f"{out}/prompts.json"))

    for idx, p in enumerate(prompts):
        if idx < a.frm or idx > a.to:
            continue
        name = p["name"]
        log_prefix = f"{out}/traces/{name}"
        print(f"=== [{idx}] {name} ===", flush=True)
        sh(f"rm -f {log_prefix}.routes {log_prefix}.states")

        with open(f"{out}/logs/{name}.server.log", "w") as lf:
            srv = subprocess.Popen(
                [a.bin, "serve", "--model", a.model, "--python", a.python,
                 "--host", "127.0.0.1", "--port", str(a.port),
                 "--gpu", "0,1", "--gpu-mode", "peer",
                 "--max-context", "8192", "--kv", "fp8",
                 "--ram-reserve-mib", "4096",
                 "--draft-log", log_prefix,
                 "--exp", "route_trace=1,dspark_trace=1"],
                stdout=lf, stderr=subprocess.STDOUT)
        health = wait_loaded(a.port, srv)
        if health is None:
            print(f"FAIL: server did not come up for {name}", flush=True)
            kill_server()
            continue
        try:
            resp = request(a.port, health["model"], p)
        except Exception as e:
            print(f"request failed: {e}", flush=True)
            resp = {}
        with open(f"{out}/responses/{name}.json", "w") as f:
            json.dump({"prompt": p, "response": resp}, f,
                      ensure_ascii=False, indent=1)
        kill_server()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
