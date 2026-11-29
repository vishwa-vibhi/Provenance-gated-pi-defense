"""
agentdojo_holm_carrier.py -- item 3 follow-up: re-tests the Holm-ablation family's 4 AgentDojo cells
(full vs -word/-char/-delex/-style) with CARRIER grouping (20 unique carriers, more conservative than
the 42 unique attack strings already used on 2026-11-20 for this fold -- see rerun_synonym_t2_fixed.py's
docstring), then re-ranks the full 12-cell family once more with these 4 p-values updated (BIPIA's and
InjecAgent's 8 cells keep their already-correct, already-more-conservative attack-string grouping,
unchanged).

No file under results/ modified. No attack text printed.
"""
import os
import sys
import json
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
sys.path.insert(0, os.path.join(PID_V2, "report_v4", "phase4_prep"))
from nested_lobo_v2 import get_data_for_config

RESULTS = os.path.join(PID_V2, "results")
ABL_DIR = os.path.join(RESULTS, "v5_nested", "ablation")
OUT_DIR = os.path.join(RESULTS, "v5_nested", "adaptive_fixed_rng")
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS = [0, 1, 2]
VARIANTS = ["-word", "-char", "-delex", "-style"]


def carrier_group_keys(test_rows):
    return np.array([f"carrier_{r['group']}" for r in test_rows])


def paired_bootstrap(y, g, s_full, s_variant, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    idx_by_group = {grp: np.where(g == grp)[0] for grp in ug}
    point_full, point_variant = roc_auc_score(y, s_full), roc_auc_score(y, s_variant)
    diffs = []
    for _ in range(n_boot):
        sg = rng.choice(ug, len(ug), replace=True)
        sel = np.concatenate([idx_by_group[x] for x in sg])
        yb = y[sel]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, s_full[sel]) - roc_auc_score(yb, s_variant[sel]))
    diffs = np.array(diffs)
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    p = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    p = max(p, 1.0 / len(diffs))
    return dict(point_full=float(point_full), point_variant=float(point_variant),
                diff=float(point_full - point_variant), ci95=ci, p_approx=float(p))


arrs = [np.load(os.path.join(ABL_DIR, f"ablation_scores_AgentDojo_seed{s}.npz")) for s in SEEDS]
y = arrs[0]["y"]
doc_group = arrs[0]["group"]
for a in arrs[1:]:
    assert np.array_equal(a["y"], y) and np.array_equal(a["group"], doc_group)
pooled = {k: np.mean(np.vstack([a[k] for a in arrs]), axis=0) for k in ["full"] + VARIANTS}

_, test_rows = get_data_for_config("AgentDojo", 0, 1200)
assert np.array_equal(np.array([r["label"] for r in test_rows]), y)
assert np.array_equal(np.array([r["group"] for r in test_rows]), doc_group)
carrier_group = carrier_group_keys(test_rows)
n_unique_carrier = len(np.unique(carrier_group))
print(f"AgentDojo: {n_unique_carrier} unique carriers (effective n for these 4 cells, carrier-grouped)")

new_results = {}
for variant in VARIANTS:
    r = paired_bootstrap(y, carrier_group, pooled["full"], pooled[variant])
    new_results[variant] = r
    print(f"  {variant}: diff={r['diff']:+.4f} p={r['p_approx']:.4f} ci95={r['ci95']}")

# re-rank against the other 8 (already attack-string-grouped) cells from the full re-check
holm = json.load(open(os.path.join(HERE, "all_folds_holm_regrouped_result.json"), encoding="utf-8"))
tests = []
for t in holm["tests"]:
    t = dict(t)
    # BUG FIX 2026-11-21: p_approx is nested under "new_attack_grouped" in this file, not flat.
    t["p_approx"] = t["new_attack_grouped"]["p_approx"]
    if t["protocol"] == "AgentDojo" and t["variant"] in new_results:
        t["p_approx"] = new_results[t["variant"]]["p_approx"]
        t["_carrier_regrouped"] = True
        t["diff"] = new_results[t["variant"]]["diff"]
    tests.append(t)
tests_sorted = sorted(tests, key=lambda t: t["p_approx"])
m = len(tests_sorted)
n_survive = 0
print(f"\n=== Re-ranked family (AgentDojo's 4 cells now carrier-grouped) ===")
for i, t in enumerate(tests_sorted):
    rank = i + 1
    holm_alpha = 0.05 / (m - rank + 1)
    survives = t["p_approx"] < holm_alpha
    n_survive += int(survives)
    tag = " [CARRIER-REGROUPED]" if t.get("_carrier_regrouped") else ""
    print(f"  rank={rank:2d} {t['protocol']:11s} {t['variant']:7s} diff={t['diff']:+.4f} "
          f"p={t['p_approx']:.4f} holm_alpha={holm_alpha:.4f} survives={survives}{tag}")
print(f"\nResult: {n_survive}/{m} survive.")

out = dict(n_unique_carrier=n_unique_carrier, agentdojo_cells=new_results,
           reranked_family=tests_sorted, n_survive=n_survive, n_tests=m)
out_path = os.path.join(OUT_DIR, "holm_agentdojo_carrier_result.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, default=float)
print(f"wrote {out_path}")
