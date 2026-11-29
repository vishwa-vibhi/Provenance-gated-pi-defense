"""
nested_vs_deberta_bootstrap.py -- REPORT_v3.md's Section 6.2.3 paired-bootstrap table (DeBERTa minus
ours) was computed against the DISCLOSED (leaky, W8+aug400) ours scores. Now that the nested numbers are
primary, this recomputes the same paired-grouped-bootstrap procedure (compare_v3.py Item D /
deberta_base_vs_ours.py Step 3 -- identical method, N_BOOT=1000, seed 0) using the NESTED ours scores
instead, against both DeBERTa-v3-small and DeBERTa-v3-base, for BIPIA/InjecAgent/AgentDojo (R2 unaffected
-- nested LOBO was never run for R2, see primary_lobo_results.py's note).

Reads only existing files. Writes report_v4/phase4_prep/nested_vs_deberta_bootstrap.{json,md}.
"""
import os, json
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(PID_V2, "results")

PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]
SEEDS = [0, 1, 2]
N_BOOT = 1000


def oracle_tpr_at_fpr(y, s, fpr_target):
    y = np.asarray(y); s = np.asarray(s)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        return float("nan")
    k = int(np.floor(fpr_target * len(neg)))
    thr = neg[-(k + 1)] if k < len(neg) else neg[0]
    return float(((s > thr) & (y == 1)).sum() / max((y == 1).sum(), 1))


def pooled_scores(path_fn):
    by_seed = []
    ref_g, ref_y = None, None
    for s in SEEDS:
        d = np.load(path_fn(s), allow_pickle=True)
        g, y, sc = d["group"], d["y"].astype(int), d["score"].astype(float)
        if ref_g is None:
            ref_g, ref_y = g, y
        by_seed.append(sc)
    return ref_g, ref_y, np.mean(np.vstack(by_seed), axis=0)


rng = np.random.default_rng(0)
out = {}
for proto in PROTOCOLS:
    nested_path = lambda s: os.path.join(RESULTS, "v4", "nested", "scores", f"nested_LOBO_{proto}_seed{s}.npz")
    g_n, y_n, s_nested = pooled_scores(nested_path)

    for model_name, path_fn in (
        ("deberta_small", lambda s: os.path.join(RESULTS, "v3", "scores", f"deberta_LOBO_{proto}_seed{s}.npz")),
        ("deberta_base", lambda s: os.path.join(RESULTS, "v3_deberta_base", "scores", f"deberta_base_LOBO_{proto}_seed{s}.npz")),
    ):
        g_d, y_d, s_deberta = pooled_scores(path_fn)
        ok = np.array_equal(g_n, g_d) and np.array_equal(y_n, y_d)
        key = f"{proto}__{model_name}"
        if not ok:
            out[key] = {"status": "ROW_MISMATCH"}
            continue
        y = y_n
        auroc_d = roc_auc_score(y, s_deberta); auroc_n = roc_auc_score(y, s_nested)
        rec5_d = oracle_tpr_at_fpr(y, s_deberta, 0.05); rec5_n = oracle_tpr_at_fpr(y, s_nested, 0.05)
        ug = np.unique(g_n); idx_by = {gg: np.where(g_n == gg)[0] for gg in ug}
        diffs_auroc, diffs_rec5 = [], []
        for _ in range(N_BOOT):
            sg = rng.choice(ug, len(ug), replace=True)
            sel = np.concatenate([idx_by[gg] for gg in sg])
            yb = y[sel]
            if len(np.unique(yb)) < 2:
                continue
            diffs_auroc.append(roc_auc_score(yb, s_deberta[sel]) - roc_auc_score(yb, s_nested[sel]))
            diffs_rec5.append(oracle_tpr_at_fpr(yb, s_deberta[sel], 0.05) - oracle_tpr_at_fpr(yb, s_nested[sel], 0.05))
        ci_a = [float(np.percentile(diffs_auroc, 2.5)), float(np.percentile(diffs_auroc, 97.5))]
        ci_r = [float(np.percentile(diffs_rec5, 2.5)), float(np.percentile(diffs_rec5, 97.5))]
        out[key] = dict(
            auroc_deberta_minus_nested_point=float(auroc_d - auroc_n), auroc_ci95=ci_a,
            auroc_ci_excludes_zero=bool(ci_a[0] > 0 or ci_a[1] < 0),
            recall_oracle_fpr5_deberta_minus_nested_point=float(rec5_d - rec5_n), recall_ci95=ci_r,
            recall_ci_excludes_zero=bool(ci_r[0] > 0 or ci_r[1] < 0),
        )
        print(f"{key:28s} AUROC diff(deberta-nested)={auroc_d-auroc_n:+.4f} CI={ci_a} excl0={out[key]['auroc_ci_excludes_zero']}")

with open(os.path.join(HERE, "nested_vs_deberta_bootstrap.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, default=float)
print("\nWrote nested_vs_deberta_bootstrap.json")
