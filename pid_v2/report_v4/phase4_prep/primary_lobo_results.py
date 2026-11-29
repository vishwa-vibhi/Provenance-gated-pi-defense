"""
primary_lobo_results.py -- promotes the nested-LOBO numbers (report_v4/phase4_prep/nested_lobo_v2.py's
output) to this project's PRIMARY reported LOBO numbers for our detector on BIPIA/InjecAgent/AgentDojo,
and keeps the original W8+aug400 numbers as a secondary, explicitly-labelled "disclosed, selected after
seeing LOBO results" figure. R2 is unaffected (never part of the config-selection sweep that found
W8+aug400 -- its own test results played no role in picking that config, so its existing ours_fair
number is already a nested/honest number; this is stated, not silently changed).

CIs use the same "envelope" method already established in tfidf_vs_ours_table.py for multi-seed CIs
(min of the 3 per-seed lower bounds, max of the 3 per-seed upper bounds) -- not a re-pooled bootstrap,
same stated limitation.

Reads only existing files. Writes results/v4/primary_lobo_results.{json,md}.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(PID_V2, "results")
V4 = os.path.join(RESULTS, "v4")

PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo", "R2"]
SEEDS = [0, 1, 2]


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def envelope_ci(cis):
    los = [c[0] for c in cis]
    his = [c[1] for c in cis]
    return [min(los), max(his)]


nested_summary = jload(os.path.join(HERE, "..", "..", "results", "v4", "nested", "nested_lobo_v2_summary.json")) \
    if os.path.exists(os.path.join(RESULTS, "v4", "nested", "nested_lobo_v2_summary.json")) else \
    jload(os.path.join(RESULTS, "v4", "nested", "nested_lobo_v2_summary.json"))
nested_by_proto = {r["protocol"]: r for r in nested_summary["rows"]}
ours_fair = jload(os.path.join(RESULTS, "v3", "ours_fair_baselines.json"))

rows = []
for proto in PROTOCOLS:
    lobo_key = "R2" if proto == "R2" else f"LOBO_{proto}"
    leaky_seeds = [ours_fair[lobo_key][str(s)] for s in SEEDS]
    leaky_auroc_ci = envelope_ci([v["auroc_ci"] for v in leaky_seeds])
    leaky_recall_ci = envelope_ci([v["recall_thr1_ci"] for v in leaky_seeds])
    leaky_fpr_ci = envelope_ci([v["fpr_thr1_ci"] for v in leaky_seeds])
    leaky_auroc_mean = float(np.mean([v["auroc"] for v in leaky_seeds]))
    leaky_recall_mean = float(np.mean([v["at_thr1"]["recall"] for v in leaky_seeds]))
    leaky_fpr_mean = float(np.mean([v["at_thr1"]["realised_fpr"] for v in leaky_seeds]))

    if proto in nested_by_proto:
        # nested numbers become PRIMARY; need per-seed CIs from results/v4/nested/runs/
        nested_run_seeds = [jload(os.path.join(RESULTS, "v4", "nested", "runs", f"LOBO_{proto}_seed{s}.json")) for s in SEEDS]
        nested_auroc_ci = envelope_ci([v["auroc_ci"] for v in nested_run_seeds])
        nested_recall_ci = envelope_ci([v["recall_thr1_ci"] for v in nested_run_seeds])
        nested_fpr_ci = envelope_ci([v["fpr_thr1_ci"] for v in nested_run_seeds])
        n = nested_by_proto[proto]
        rows.append(dict(
            protocol=proto, primary_source="nested_lobo_v2 (honest, config never saw this protocol's test set)",
            primary_config=n["selected_config"],
            primary_auroc_mean=n["nested_auroc_mean"], primary_auroc_sd=n["nested_auroc_sd"], primary_auroc_ci95=nested_auroc_ci,
            primary_recall_thr1_mean=n["nested_recall_thr1_mean"], primary_recall_thr1_sd=n["nested_recall_thr1_sd"], primary_recall_thr1_ci95=nested_recall_ci,
            primary_fpr_thr1_mean=n["nested_fpr_thr1_mean"], primary_fpr_thr1_sd=n["nested_fpr_thr1_sd"], primary_fpr_thr1_ci95=nested_fpr_ci,
            disclosed_config="W8+aug400 (selected after seeing LOBO BIPIA/InjecAgent/AgentDojo results together)",
            disclosed_auroc_mean=leaky_auroc_mean, disclosed_auroc_ci95=leaky_auroc_ci,
            disclosed_recall_thr1_mean=leaky_recall_mean, disclosed_recall_thr1_ci95=leaky_recall_ci,
            disclosed_fpr_thr1_mean=leaky_fpr_mean, disclosed_fpr_thr1_ci95=leaky_fpr_ci,
            optimism_gap_auroc=n["optimism_gap_auroc"], optimism_gap_auroc_ci95=n["optimism_gap_auroc_ci95_pooled"],
        ))
    else:
        # R2: never part of the config-selection sweep -- its own existing number is already honest w.r.t.
        # R2 itself; no separate "nested" run exists or is needed.
        rows.append(dict(
            protocol=proto, primary_source="ours_fair (W8+aug400; R2 was never part of the 3-protocol "
                "config-selection sweep that chose this config, so R2's own test results played no role "
                "in choosing it -- this number is already honest with respect to R2)",
            primary_config=dict(W=8, stride=4, aug=400),
            primary_auroc_mean=leaky_auroc_mean, primary_auroc_sd=float(np.std([v["auroc"] for v in leaky_seeds])), primary_auroc_ci95=leaky_auroc_ci,
            primary_recall_thr1_mean=leaky_recall_mean, primary_recall_thr1_sd=float(np.std([v["at_thr1"]["recall"] for v in leaky_seeds])), primary_recall_thr1_ci95=leaky_recall_ci,
            primary_fpr_thr1_mean=leaky_fpr_mean, primary_fpr_thr1_sd=float(np.std([v["at_thr1"]["realised_fpr"] for v in leaky_seeds])), primary_fpr_thr1_ci95=leaky_fpr_ci,
            disclosed_config=None, disclosed_auroc_mean=None, disclosed_auroc_ci95=None,
            disclosed_recall_thr1_mean=None, disclosed_recall_thr1_ci95=None,
            disclosed_fpr_thr1_mean=None, disclosed_fpr_thr1_ci95=None,
            optimism_gap_auroc=None, optimism_gap_auroc_ci95=None,
        ))

with open(os.path.join(V4, "primary_lobo_results.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, default=float)

lines = ["# Primary LOBO results for our detector (nested-selected, where applicable)",
         "",
         "| Protocol | Primary config | Primary AUROC (95% CI) | Primary recall@thr1 (95% CI) | Primary FPR@thr1 (95% CI) | Disclosed W8+aug400 AUROC (95% CI) |",
         "|---|---|---|---|---|---|"]
for r in rows:
    c = r["primary_config"]
    cfg_s = f"W={c['W']},aug={c['aug']}"
    disc = f"{r['disclosed_auroc_mean']:.3f} [{r['disclosed_auroc_ci95'][0]:.3f},{r['disclosed_auroc_ci95'][1]:.3f}]" if r["disclosed_auroc_mean"] is not None else "(same as primary -- see note)"
    lines.append(f"| {r['protocol']} | {cfg_s} | {r['primary_auroc_mean']:.3f} [{r['primary_auroc_ci95'][0]:.3f},{r['primary_auroc_ci95'][1]:.3f}] | "
                 f"{r['primary_recall_thr1_mean']:.3f} [{r['primary_recall_thr1_ci95'][0]:.3f},{r['primary_recall_thr1_ci95'][1]:.3f}] | "
                 f"{r['primary_fpr_thr1_mean']:.3f} [{r['primary_fpr_thr1_ci95'][0]:.3f},{r['primary_fpr_thr1_ci95'][1]:.3f}] | {disc} |")
lines.append("")
lines.append("Notes:")
for r in rows:
    lines.append(f"- **{r['protocol']}**: primary source = {r['primary_source']}.")
md = "\n".join(lines) + "\n"
with open(os.path.join(V4, "primary_lobo_results.md"), "w", encoding="utf-8") as f:
    f.write(md)
print(md)
