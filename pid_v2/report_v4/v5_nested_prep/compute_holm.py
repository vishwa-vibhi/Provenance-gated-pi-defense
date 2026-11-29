"""
compute_holm.py -- Part A.5: Holm correction over the ablation family (12 tests: 4 removed-feature
variants x 3 LOBO folds, AUROC, PRIMARY nested-selected config, 3 seeds pooled per document by averaging
scores -- same pooling convention as compare_v3.py's ITEM D).

Method (genuine paired bootstrap, not the normal-CI-width approximation used in
report_v4/phase4_prep/HOLM_PRIMARY_FAMILY.md -- that approximation was forced there because the original
DeBERTa-vs-ours bootstrap draws were never saved; here the raw per-document scores ARE available, from
this round's own rerun, so the real resample distribution is used directly, which is more rigorous and is
stated as such, not silently inconsistent with the earlier approximation): for each (fold, ablated
variant), resample document GROUPS with replacement (1000 resamples), recompute AUROC for both "full" and
the ablated variant on the SAME resampled rows each time, record the difference (full - ablated); the
point estimate and 95% CI come from the resample distribution directly; the two-sided bootstrap p-value is
p = 2 * min(fraction of resamples with diff <= 0, fraction with diff >= 0), floored at 1/1000 since 1000
resamples cannot resolve a p-value smaller than that. Holm step-down applied over the resulting 12 p-values.

Writes results/v5_nested/holm/holm_ablation_family.json and .md. Reads only results/v5_nested/ablation/
(this round's own output) -- touches nothing else.
"""
import os
import json
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
ABL_DIR = os.path.join(PID_V2, "results", "v5_nested", "ablation")
OUT_DIR = os.path.join(PID_V2, "results", "v5_nested", "holm")
os.makedirs(OUT_DIR, exist_ok=True)

PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]
SEEDS = [0, 1, 2]
VARIANTS = ["-word", "-char", "-delex", "-style"]
N_BOOT = 1000


def pooled_scores(protocol):
    arrs = [np.load(os.path.join(ABL_DIR, f"ablation_scores_{protocol}_seed{s}.npz")) for s in SEEDS]
    g = arrs[0]["group"]
    y = arrs[0]["y"]
    for a in arrs[1:]:
        assert np.array_equal(a["group"], g) and np.array_equal(a["y"], y)
    pooled = {}
    for key in ["full"] + VARIANTS:
        pooled[key] = np.mean(np.vstack([a[key] for a in arrs]), axis=0)
    return y, g, pooled


def paired_bootstrap(y, g, s_full, s_variant, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    idx_by_group = {grp: np.where(g == grp)[0] for grp in ug}
    point_full = roc_auc_score(y, s_full)
    point_variant = roc_auc_score(y, s_variant)
    diffs = []
    for _ in range(n_boot):
        sampled_groups = rng.choice(ug, len(ug), replace=True)
        sel = np.concatenate([idx_by_group[grp] for grp in sampled_groups])
        yb = y[sel]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, s_full[sel]) - roc_auc_score(yb, s_variant[sel]))
    diffs = np.array(diffs)
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    frac_le0 = float(np.mean(diffs <= 0))
    frac_ge0 = float(np.mean(diffs >= 0))
    p = 2 * min(frac_le0, frac_ge0)
    p = max(p, 1.0 / len(diffs))  # 1000 resamples cannot resolve below this
    return dict(point_full=float(point_full), point_variant=float(point_variant),
                diff_full_minus_variant=float(point_full - point_variant),
                ci95=ci, p_approx=float(p), n_boot_valid=int(len(diffs)))


tests = []
for protocol in PROTOCOLS:
    y, g, pooled = pooled_scores(protocol)
    for variant in VARIANTS:
        r = paired_bootstrap(y, g, pooled["full"], pooled[variant])
        r["protocol"] = protocol
        r["variant"] = variant
        tests.append(r)

tests_sorted = sorted(tests, key=lambda t: t["p_approx"])
m = len(tests_sorted)
for i, t in enumerate(tests_sorted):
    rank = i + 1
    holm_alpha = 0.05 / (m - rank + 1)
    t["rank"] = rank
    t["holm_alpha_at_rank"] = holm_alpha
    t["survives_holm"] = t["p_approx"] < holm_alpha

out = dict(
    family="Feature ablation: full vs each of (-word,-char,-delex,-style), x 3 LOBO folds (BIPIA, "
           "InjecAgent, AgentDojo), AUROC only, PRIMARY nested-selected config per fold, 3 seeds pooled "
           "per document (mean score) before bootstrapping.",
    n_tests=m, n_boot=N_BOOT, method="genuine paired bootstrap over document groups (not CI-width approximation)",
    tests=tests_sorted,
)
with open(os.path.join(OUT_DIR, "holm_ablation_family.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, default=float)

lines = [
    "# Holm correction -- ablation family (12 tests, AUROC, PRIMARY nested-selected configs)",
    "",
    f"Family: every (fold x removed-feature) AUROC comparison this round's feature-ablation rerun "
    f"produced -- 3 folds x 4 removed-feature variants = {m} tests, fixed by this definition (not chosen "
    f"after seeing which ones were significant). Method: genuine paired bootstrap (1000 resamples over "
    f"document groups, 3 seeds pooled per document by averaging scores first), NOT the normal-CI-width "
    f"approximation used for the older DeBERTa-vs-ours family in "
    f"`report_v4/phase4_prep/HOLM_PRIMARY_FAMILY.md` (that approximation was forced there by not having "
    f"saved raw resample draws; here the raw draws are generated directly from this round's own scores).",
    "",
    "| Rank | Fold | Removed feature | full AUROC | variant AUROC | diff (full-variant) | 95% CI | approx p | Holm alpha at rank | Survives? |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for t in tests_sorted:
    lines.append(f"| {t['rank']} | {t['protocol']} | {t['variant']} | {t['point_full']:.4f} | "
                 f"{t['point_variant']:.4f} | {t['diff_full_minus_variant']:+.4f} | "
                 f"[{t['ci95'][0]:+.4f},{t['ci95'][1]:+.4f}] | {t['p_approx']:.4f} | "
                 f"{t['holm_alpha_at_rank']:.4f} | {'**yes**' if t['survives_holm'] else 'no'} |")

n_survive = sum(1 for t in tests_sorted if t["survives_holm"])
lines.append("")
lines.append(f"**Result: {n_survive} of {m} comparisons survive Holm correction.**")
with open(os.path.join(OUT_DIR, "holm_ablation_family.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"{n_survive}/{m} survive Holm.")
for t in tests_sorted:
    print(f"  rank={t['rank']:2d} {t['protocol']:11s} {t['variant']:7s} diff={t['diff_full_minus_variant']:+.4f} "
          f"p={t['p_approx']:.4f} holm_alpha={t['holm_alpha_at_rank']:.4f} survives={t['survives_holm']}")
print("wrote", os.path.join(OUT_DIR, "holm_ablation_family.json"))
print("wrote", os.path.join(OUT_DIR, "holm_ablation_family.md"))
