import json
import statistics as st

rows = [json.loads(l) for l in open("/home/max/moe-research-v2/ab_results.jsonl")]
for mode in (False, True):
    rs = [r for r in rows if r["xl"] == mode]
    tps = [r["tps"] for r in rs if r["tps"]]
    ssd = [r["ssd"] for r in rs if r["ssd"] is not None]
    print(f"xl={mode}: n={len(rs)}  tps mean {st.mean(tps):.2f}  ssd mean {st.mean(ssd):.2f}%")
print()
print("per prompt (off -> on):")
for p in ["js_debounce", "story_lighthouse", "dialogue", "longctx_doc", "logic_knights", "plan_trip"]:
    off = [r for r in rows if r["prompt"] == p and not r["xl"]]
    on = [r for r in rows if r["prompt"] == p and r["xl"]]
    if off and on:
        print(f"  {p:<16} tps {st.mean(r['tps'] for r in off):5.1f} -> {st.mean(r['tps'] for r in on):5.1f}   "
              f"ssd {st.mean(r['ssd'] for r in off):4.1f} -> {st.mean(r['ssd'] for r in on):4.1f}")
print()
for tag in sorted({r["tag"] for r in rows}):
    rs = [r for r in rows if r["tag"] == tag]
    print(tag, "tps", round(st.mean(r["tps"] for r in rs), 1),
          "ssd", round(st.mean(r["ssd"] for r in rs), 2))
