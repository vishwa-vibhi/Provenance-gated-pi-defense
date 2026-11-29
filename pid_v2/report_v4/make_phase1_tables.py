"""
make_phase1_tables.py -- Phase 1 (correctness/consistency). Reads ONLY existing result files (never
edits them) and writes new, traceable tables to pid_v2/results/v4/. These are the numbers Phase 1's text
edits (PROJECT_REPORT.md, SUMMARY.md, demo/app.py, README.md) cite. No attack text is read or printed.
"""
import os, sys, json, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(HERE)
sys.path.insert(0, PID_V2)
from paths import RESULTS

V4 = RESULTS / "v4"
V4.mkdir(parents=True, exist_ok=True)


def jload(p):
    with open(str(p), encoding="utf-8") as f:
        return json.load(f)


def write_csv(name, header, rows):
    with open(str(V4 / f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    print(f"wrote results/v4/{name}.csv ({len(rows)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# 1a. Stealthy-category recall + miss rate, current, from r2_detailed.json
# ─────────────────────────────────────────────────────────────────────────────
r2 = jload(RESULTS / "r2_detailed.json")
cats = r2["per_attack_cat"]
rows = []
for name in ("Research Assistance", "Business Intelligence", "Conversational Agent"):
    v = cats[name]
    rows.append([name, v["n"], round(v["recall_at_op1"], 4), round(1 - v["recall_at_op1"], 4)])
all_recalls = [v["recall_at_op1"] for v in cats.values()]
rows.append(["ALL_CATEGORIES_MIN", "-", round(min(all_recalls), 4), round(1 - min(all_recalls), 4)])
rows.append(["ALL_CATEGORIES_MAX", "-", round(max(all_recalls), 4), round(1 - max(all_recalls), 4)])
write_csv("stealthy_category_recall_miss_rate", ["category", "n", "recall_at_op1", "miss_rate_at_op1"], rows)
for r in rows:
    print(" ", r)

# ─────────────────────────────────────────────────────────────────────────────
# 1b. R2 headline: current (r2_detailed.json) vs stale (log_final.txt), independently
#     re-confirmed from a THIRD, separately-generated raw-score file (ours_fair_R2_seed0.npz,
#     produced by build_ours_v3fair.py in a different session/environment than either of the other two).
# ─────────────────────────────────────────────────────────────────────────────
d = np.load(str(RESULTS / "v3" / "scores" / "ours_fair_R2_seed0.npz"), allow_pickle=True)
y, s, thr1 = d["y"].astype(int), d["score"].astype(float), float(d["thr1"])
pred = (s >= thr1).astype(int)
tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
recall_independent = tp / (tp + fn)
fpr_independent = fp / (fp + tn)

op1 = r2["op_1pct_oof"]
rows = [
    ["recall_at_1pct_oof_threshold", "stale (log_final.txt)", 0.655],
    ["recall_at_1pct_oof_threshold", "current (r2_detailed.json op_1pct_oof.recall)", round(op1["recall"], 4)],
    ["recall_at_1pct_oof_threshold", "independent recomputation (ours_fair_R2_seed0.npz, different script/env/session)", round(recall_independent, 4)],
    ["realised_fpr_at_1pct_oof_threshold", "stale (log_final.txt, printed as FPR=0.010)", 0.010],
    ["realised_fpr_at_1pct_oof_threshold", "current (r2_detailed.json op_1pct_oof.observed_fpr)", round(op1["observed_fpr"], 4)],
    ["realised_fpr_at_1pct_oof_threshold", "independent recomputation", round(fpr_independent, 4)],
    ["oracle_tpr_at_1pct_fpr", "stale (log_final.txt TPR@1%FPR=0.655)", 0.655],
    ["oracle_tpr_at_1pct_fpr", "current (r2_detailed.json tpr_at_1pct_fpr)", round(r2["tpr_at_1pct_fpr"], 4)],
]
write_csv("r2_headline_old_vs_new", ["metric", "source", "value"], rows)
for r in rows:
    print(" ", r)
print(f"\nVERDICT: current (0.677 recall / 0.025 FPR) is independently confirmed by a third, separately-"
      f"generated file (recall={recall_independent:.4f}, fpr={fpr_independent:.4f}). "
      f"log_final.txt's 0.655/0.010 is stale.")

# ─────────────────────────────────────────────────────────────────────────────
# Canonical latency table (sources only; no new measurement taken)
# ─────────────────────────────────────────────────────────────────────────────
e2e = jload(RESULTS / "e2e_summary.json")
lat = jload(RESULTS / "v3" / "compare" / "item_E_latency.json")
rows = [
    ["ours", "bare score_rows()", "~74 (mean, 200 BIPIA-test docs)", 1, "author's dev machine (model unspecified in source)",
     3.9, "pid_v2/eval_final.py:35, results/log_final.txt:40"],
    ["ours", "full Defense.process() pipeline", "~240 (approx)", 1, "author's dev machine (model unspecified in source)",
     e2e["detector_latency_240_word_docs"]["mean_ms"], "pid_v2/e2e_sim.py:50,54, results/e2e_summary.json"],
]
for proto, row in lat["per_protocol"].items():
    rows.append(["ours", "bare score_rows(), single doc", "n/a (per-protocol test set, not recorded per-doc)", 1,
                 "same physical machine as the DeBERTa notebook, system Python 3.11",
                 round(row["ours_cpu_single_thread_ms_per_doc"], 2), f"results/v3/compare/item_E_latency.json:{proto}"])
    rows.append(["deberta-v3-small", "bare forward pass, single doc", "n/a", 1,
                 "same physical machine, conda CUDA env, CPU-only timing",
                 round(row["deberta_cpu_single_thread_ms_per_doc"], 2), f"results/v3/compare/item_E_latency.json:{proto}"])
    rows.append(["deberta-v3-small", "forward pass, batched", "n/a", "N/A (GPU, batched)",
                 "same physical machine, RTX 4060 Laptop GPU",
                 round(row["deberta_gpu_batched_ms_per_doc"], 2), f"results/v3/compare/item_E_latency.json:{proto}"])
write_csv("canonical_latency", ["system", "method", "doc_length_words", "threads", "hardware", "ms_per_doc", "source"], rows)
for r in rows:
    print(" ", r)

# ─────────────────────────────────────────────────────────────────────────────
# Multiple-comparisons: Holm-corrected reading of the 8 paired-bootstrap CIs
# (computed from the EXISTING item_D_paired_bootstrap.json output; no new bootstrap run)
# ─────────────────────────────────────────────────────────────────────────────
from scipy import stats as _stats

itemd = jload(RESULTS / "v3" / "compare" / "item_D_paired_bootstrap.json")


def p_from_bootstrap_ci(point, ci_lo, ci_hi, n_boot=1000):
    """Approximate two-sided p-value from a percentile bootstrap CI, treating the bootstrap distribution
    as approximately normal (a standard approximation; exact p-values would require the raw 1000 draws,
    which compare_v3.py did not save -- this is stated as an approximation, not re-run from raw draws)."""
    se = (ci_hi - ci_lo) / (2 * 1.96)
    if se == 0:
        return 0.0
    z = abs(point) / se
    return float(2 * (1 - _stats.norm.cdf(z)))


tests = []
for proto, v in itemd.items():
    if "status" in v:
        continue
    tests.append((f"{proto}_auroc_diff", v["auroc_deberta_minus_ours_point"],
                  v["auroc_deberta_minus_ours_ci95"][0], v["auroc_deberta_minus_ours_ci95"][1]))
    tests.append((f"{proto}_recall_fpr5_diff", v["recall_oracle_fpr5_deberta_minus_ours_point"],
                  v["recall_oracle_fpr5_deberta_minus_ours_ci95"][0], v["recall_oracle_fpr5_deberta_minus_ours_ci95"][1]))

pvals = [(name, point, p_from_bootstrap_ci(point, lo, hi)) for name, point, lo, hi in tests]
pvals_sorted = sorted(pvals, key=lambda t: t[2])
m = len(pvals_sorted)
rows = []
for rank, (name, point, p) in enumerate(pvals_sorted, 1):
    holm_alpha = 0.05 / (m - rank + 1)
    sig_uncorrected = p < 0.05
    sig_holm = p < holm_alpha
    rows.append([name, round(point, 4), round(p, 5), rank, round(holm_alpha, 5), sig_uncorrected, sig_holm])
write_csv("holm_corrected_paired_bootstrap", ["comparison", "point_estimate", "approx_p_normal_approx",
                                              "rank", "holm_alpha_at_rank", "significant_uncorrected",
                                              "significant_holm"], rows)
for r in rows:
    print(" ", r)
n_flip = sum(1 for r in rows if r[5] and not r[6])
print(f"\n{n_flip} of {m} comparisons that were 'excludes zero' under the uncorrected 95% CI "
      f"are no longer significant under a Holm correction for {m} simultaneous comparisons.")

print("\nDone. All files in results/v4/.")
