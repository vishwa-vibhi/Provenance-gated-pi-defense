"""
five_way_table_nested.py -- updates the TF-IDF/ProtectAI/DeBERTa-small/DeBERTa-base/ours comparison table
(four_way_table.py, deberta_base_vs_ours.py) to use the PRIMARY (nested-selected, where applicable) ours
numbers from primary_lobo_results.py, instead of the disclosed W8+aug400 numbers. Both are shown so the
change is visible, not silently swapped.

Reads only existing files. Writes report_v4/phase4_prep/five_way_table_nested.{md,json}.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(PID_V2, "results")

tfidf = json.load(open(os.path.join(RESULTS, "v4", "tfidf_lr_tuned_sweep.json"), encoding="utf-8"))
protectai = json.load(open(os.path.join(RESULTS, "v3_protectai_zeroshot", "item1_protectai.json"), encoding="utf-8"))
small = json.load(open(os.path.join(RESULTS, "v3", "item3_baselines.json"), encoding="utf-8"))
base_fold_dir = os.path.join(RESULTS, "v3_deberta_base", "runs")
primary = json.load(open(os.path.join(RESULTS, "v4", "primary_lobo_results.json"), encoding="utf-8"))
primary_by_proto = {r["protocol"]: r for r in primary}

FIXED = tfidf["config_fixed_in_advance"]
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo", "R2"]
LOBO_KEY = {"BIPIA": "LOBO_BIPIA", "InjecAgent": "LOBO_InjecAgent", "AgentDojo": "LOBO_AgentDojo", "R2": "R2"}


def mean_seeds(vals):
    return sum(vals) / len(vals)


rows = []
for p in PROTOCOLS:
    lobo_key = LOBO_KEY[p]
    tfidf_auroc = mean_seeds([tfidf["results"][FIXED][p][str(s)]["auroc"] for s in (0, 1, 2)]) if p in tfidf["results"][FIXED] else None
    pa = protectai["results"][lobo_key]
    pa_window = mean_seeds([pa[str(s)]["modes"]["window"]["auroc"] for s in (0, 1, 2)])
    pa_doc = mean_seeds([pa[str(s)]["modes"]["doc"]["auroc"] for s in (0, 1, 2)])
    db_small = mean_seeds([small[lobo_key][str(s)]["auroc"] for s in (0, 1, 2)])
    db_base = mean_seeds([json.load(open(os.path.join(base_fold_dir, f"{lobo_key}_seed{s}.json"), encoding="utf-8"))["auroc"] for s in (0, 1, 2)])
    pr = primary_by_proto[p]
    ours_primary = pr["primary_auroc_mean"]
    ours_disclosed = pr["disclosed_auroc_mean"] if pr["disclosed_auroc_mean"] is not None else ours_primary
    rows.append(dict(protocol=p, tfidf_fixed=tfidf_auroc, protectai_window=pa_window, protectai_doc=pa_doc,
                      deberta_small=db_small, deberta_base=db_base,
                      ours_primary_nested=ours_primary, ours_disclosed_w8aug400=ours_disclosed))

with open(os.path.join(HERE, "five_way_table_nested.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, default=float)

lines = ["| Protocol | TF-IDF+LR (fixed) | ProtectAI (window) | ProtectAI (doc) | DeBERTa-v3-small | DeBERTa-v3-base | "
         "Ours -- PRIMARY (nested) | Ours -- disclosed (W8+aug400) |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    tfidf_s = f"{r['tfidf_fixed']:.3f}" if r["tfidf_fixed"] is not None else "n/a"
    same_note = "" if r["protocol"] != "R2" else " (same; R2 never part of the selection sweep)"
    lines.append(f"| {r['protocol']} | {tfidf_s} | {r['protectai_window']:.3f} | {r['protectai_doc']:.3f} | "
                 f"{r['deberta_small']:.3f} | {r['deberta_base']:.3f} | **{r['ours_primary_nested']:.3f}** | "
                 f"{r['ours_disclosed_w8aug400']:.3f}{same_note} |")
md = "\n".join(lines) + "\n"
with open(os.path.join(HERE, "five_way_table_nested.md"), "w", encoding="utf-8") as f:
    f.write(md)
print(md)
