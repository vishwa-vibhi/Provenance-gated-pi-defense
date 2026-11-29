"""
recompute_sample.py -- READ-ONLY independent recomputation of a sample of headline numbers, from raw
.npz/.json files directly, without importing or calling any of the project's own computation scripts
(eval_lobo2.py, metrics_v3.py, compare_v3.py, etc. are not imported here -- only numpy/scipy/sklearn and
raw file reads). Writes nothing outside this script's own stdout; the audit report copies the printed
table by hand into AUDIT_PUBLISHABILITY.md's Appendix J.
"""
import json, math
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = r"C:\Users\gpvib\OneDrive - Amrita vishwa vidyapeetham\SEM 7_END SEM\Applied cryptography\prompt_injection_defense"
PID = ROOT + r"\pid_v2"

rows = []

def check(name, project_val, my_val, tol=1e-6, note=""):
    match = abs(project_val - my_val) <= tol if project_val is not None and my_val is not None else None
    rows.append((name, project_val, my_val, match, note))
    print(f"{name:55s} project={project_val}  mine={my_val}  match={match}  {note}")


# 1. ours_fair LOBO_BIPIA seed0: AUROC, recomputed with sklearn directly from the .npz
d = np.load(PID + r"\results\v3\scores\ours_fair_LOBO_BIPIA_seed0.npz", allow_pickle=True)
y, s, thr1 = d["y"].astype(int), d["score"].astype(float), float(d["thr1"])
my_auroc = roc_auc_score(y, s)
proj = json.load(open(PID + r"\results\v3\compare\item_A_per_seed.json"))
proj_auroc = proj["LOBO_BIPIA"]["ours"]["0"]["auroc"]
check("ours LOBO_BIPIA seed0 AUROC", proj_auroc, my_auroc)

# 2. same file: realised FPR at thr1, recomputed with plain numpy (pred = score >= thr1)
pred = (s >= thr1).astype(int)
fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
my_fpr = fp / max(fp + tn, 1)
proj_fpr = proj["LOBO_BIPIA"]["ours"]["0"]["realised_fpr_at_thr1"]
check("ours LOBO_BIPIA seed0 realised FPR @thr1", proj_fpr, my_fpr)

# 3. deberta LOBO_InjecAgent seed1: recall at thr1 independently (expected exactly 0.0, the seed-variance claim)
d2 = np.load(PID + r"\results\v3\scores\deberta_LOBO_InjecAgent_seed1.npz", allow_pickle=True)
y2, s2, thr1b = d2["y"].astype(int), d2["score"].astype(float), float(d2["thr1"])
tp = int(((s2 >= thr1b) & (y2 == 1)).sum()); fn = int(((s2 < thr1b) & (y2 == 1)).sum())
my_recall = tp / max(tp + fn, 1)
proj_recall = proj["LOBO_InjecAgent"]["deberta"]["1"]["recall_at_thr1"]
check("deberta LOBO_InjecAgent seed1 recall @thr1", proj_recall, my_recall,
      note="(this is the claimed 0.000 seed-variance anomaly)")

# 4. Wilson 95% CI for hard negatives (n=27, k=0), hand-rolled formula vs. stored value
hn = json.load(open(PID + r"\results\v3\item2_hardneg.json"))
n, k, z = hn["hn_test_count"], hn["hn_flagged"], 1.96
p = k / n
denom = 1 + z**2 / n
centre = (p + z**2 / (2 * n)) / denom
half = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
my_ci = (max(0.0, centre - half), min(1.0, centre + half))
proj_ci = tuple(hn["hn_fpr_ci_wilson"])
check("hard-neg Wilson CI upper bound (n=27,k=0)", proj_ci[1], my_ci[1], tol=1e-4)

# 5. Paired AUROC diff point estimate (deberta - ours), LOBO_BIPIA, scores averaged across 3 seeds first,
# recomputed directly from the 6 raw .npz files (3 seeds x 2 methods), no bootstrap, point estimate only.
def pooled_scores(method, proto):
    accs = []
    for seed in (0, 1, 2):
        prefix = "deberta" if method == "deberta" else "ours_fair"
        dd = np.load(PID + f"\\results\\v3\\scores\\{prefix}_{proto}_seed{seed}.npz", allow_pickle=True)
        accs.append(dd["score"].astype(float))
    return np.mean(np.vstack(accs), axis=0), dd["y"].astype(int)

s_d, y_ref = pooled_scores("deberta", "LOBO_BIPIA")
s_o, _ = pooled_scores("ours", "LOBO_BIPIA")
my_diff = roc_auc_score(y_ref, s_d) - roc_auc_score(y_ref, s_o)
itemd = json.load(open(PID + r"\results\v3\compare\item_D_paired_bootstrap.json"))
proj_diff = itemd["LOBO_BIPIA"]["auroc_deberta_minus_ours_point"]
check("paired AUROC diff point estimate, LOBO_BIPIA", proj_diff, my_diff, tol=1e-6)

# 6. PROJECT_REPORT.md's own arithmetic: "3.9 ms per document -- 8,000x faster than PromptArmor (1200 ms)"
ratio = 1200 / 3.9
rows.append(("PROJECT_REPORT.md 'ms-per-doc vs PromptArmor' ratio claim", "8,000x (as stated in the text)",
             f"{ratio:.1f}x (1200/3.9, independently computed)", abs(ratio - 8000) < 1,
             "ARITHMETIC ERROR in the pre-existing report, not touched by this audit"))
print(f"\nPROJECT_REPORT.md claims '8,000x faster than PromptArmor' from 1200ms/3.9ms; "
      f"1200/3.9 = {ratio:.2f}x. This is an error of roughly {8000/ratio:.0f}x in the stated ratio.")

# 7. Latency ratio sanity check (fresh, from item_E_latency.json, not from fix_latency_ratios.py)
lat = json.load(open(PID + r"\results\v3\compare\item_E_latency.json"))
for proto in ("LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo", "R2"):
    row = lat["per_protocol"][proto]
    my_ratio = row["deberta_cpu_single_thread_ms_per_doc"] / row["ours_cpu_single_thread_ms_per_doc"]
    ratios_file = json.load(open(PID + r"\results\v3\compare\item_E_latency_ratios.json"))
    proj_ratio = ratios_file["per_protocol"][proto]["ratio_deberta_over_ours"]
    check(f"latency ratio {proto}", proj_ratio, my_ratio, tol=1e-9)

print("\nDone. Copy this table into AUDIT_PUBLISHABILITY.md Appendix J.")
