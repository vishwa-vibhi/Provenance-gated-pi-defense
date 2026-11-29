"""
fix_latency_ratios.py -- Part 1, fix 1: correct the "65x-315x faster" range.
Reads ONLY results/v3/compare/item_E_latency.json (already-verified same-machine, same-protocol
single-thread CPU numbers) and computes deberta_cpu_single_thread_ms_per_doc / ours_cpu_single_thread_ms_per_doc
per protocol. Writes results/v3/compare/item_E_latency_ratios.json. Does not touch item_E_latency.json.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS

OUT = RESULTS / "v3" / "compare"
e = json.load(open(str(OUT / "item_E_latency.json")))

ratios = {}
for proto, row in e["per_protocol"].items():
    d = row["deberta_cpu_single_thread_ms_per_doc"]
    o = row["ours_cpu_single_thread_ms_per_doc"]
    ratios[proto] = dict(
        deberta_cpu_single_thread_ms_per_doc=d,
        ours_cpu_single_thread_ms_per_doc=o,
        ratio_deberta_over_ours=d / o,
    )

vals = [v["ratio_deberta_over_ours"] for v in ratios.values()]
summary = dict(
    per_protocol=ratios,
    min_ratio=min(vals),
    max_ratio=max(vals),
    range_statement=f"{min(vals):.0f}x-{max(vals):.0f}x",
    source="results/v3/compare/item_E_latency.json (per_protocol.*.{deberta,ours}_cpu_single_thread_ms_per_doc)",
)
with open(str(OUT / "item_E_latency_ratios.json"), "w") as f:
    json.dump(summary, f, indent=2)

for proto, v in ratios.items():
    print(f"  {proto:16s} deberta={v['deberta_cpu_single_thread_ms_per_doc']:.1f} ms/doc  "
          f"ours={v['ours_cpu_single_thread_ms_per_doc']:.1f} ms/doc  "
          f"ratio={v['ratio_deberta_over_ours']:.1f}x")
print(f"\nCorrected range: {summary['range_statement']} (was mis-stated as '65x-315x')")
