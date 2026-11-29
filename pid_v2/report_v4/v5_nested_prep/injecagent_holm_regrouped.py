"""
injecagent_holm_regrouped.py -- Section 10's Holm-ablation family includes 3 InjecAgent cells
(full vs -word, -delex, -style) whose paired bootstrap (compute_holm.py) resampled by DOCUMENT group,
the same under-grouping issue found in the direct AUROC/recall check
(injecagent_attack_grouped_ci.py) -- InjecAgent's poisoned rows are only 62 unique attack strings
repeated 34x each. This recomputes those 3 cells' p-values with attack-string grouping and reports
whether Holm survival changes once they're re-ranked against the other 9 (untouched) cells.

No file under results/ is modified -- reads the already-saved ablation score .npz files and the
already-computed holm_ablation_family.json, writes nothing back to either.
"""
import os
import sys
import json
import hashlib
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
sys.path.insert(0, os.path.join(PID_V2, "report_v4", "phase4_prep"))
from nested_lobo_v2 import get_data_for_config

RESULTS = os.path.join(PID_V2, "results")
ABL_DIR = os.path.join(RESULTS, "v5_nested", "ablation")
HOLM_PATH = os.path.join(RESULTS, "v5_nested", "holm", "holm_ablation_family.json")
SEEDS = [0, 1, 2]
VARIANTS = ["-word", "-char", "-delex", "-style"]


def attack_group_keys(test_rows):
    keys = []
    for r in test_rows:
        if r["label"] == 1:
            keys.append("attack_" + hashlib.sha1(r["attack_text"].encode("utf-8")).hexdigest()[:12])
        else:
            keys.append(f"clean_{r['group']}")
    return np.array(keys)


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


# pool InjecAgent scores across 3 seeds (same convention as compute_holm.py)
arrs = [np.load(os.path.join(ABL_DIR, f"ablation_scores_InjecAgent_seed{s}.npz")) for s in SEEDS]
y = arrs[0]["y"]
doc_group = arrs[0]["group"]
for a in arrs[1:]:
    assert np.array_equal(a["y"], y) and np.array_equal(a["group"], doc_group)
pooled = {k: np.mean(np.vstack([a[k] for a in arrs]), axis=0) for k in ["full"] + VARIANTS}

# attack-group keys: need the actual test rows (text/attack_text), reload fresh and verify alignment
_, test_rows = get_data_for_config("InjecAgent", 0, 400)
assert np.array_equal(np.array([r["label"] for r in test_rows]), y)
assert np.array_equal(np.array([r["group"] for r in test_rows]), doc_group)
attack_group = attack_group_keys(test_rows)
n_unique_attack = len(np.unique(attack_group[y == 1]))
print(f"InjecAgent: {n_unique_attack} unique attack strings among poisoned rows (effective n for the "
      f"attack side of these 3 comparisons)")

new_results = {}
for variant in VARIANTS:
    old = paired_bootstrap(y, doc_group, pooled["full"], pooled[variant])
    new = paired_bootstrap(y, attack_group, pooled["full"], pooled[variant])
    new_results[variant] = dict(old_doc_grouped=old, new_attack_grouped=new)
    print(f"\n{variant}: diff={old['diff']:+.4f}")
    print(f"  OLD (doc-grouped)    p={old['p_approx']:.4f} ci95={old['ci95']}")
    print(f"  NEW (attack-grouped) p={new['p_approx']:.4f} ci95={new['ci95']}")

# re-rank the full 12-test family with these 3 p-values replaced
holm = json.load(open(HOLM_PATH, encoding="utf-8"))
tests = []
for t in holm["tests"]:
    t = dict(t)
    if t["protocol"] == "InjecAgent" and t["variant"] in new_results:
        t["p_approx"] = new_results[t["variant"]]["new_attack_grouped"]["p_approx"]
        t["_regrouped"] = True
    tests.append(t)
tests_sorted = sorted(tests, key=lambda t: t["p_approx"])
m = len(tests_sorted)
print(f"\n=== Re-ranked family (InjecAgent's 3 cells now attack-grouped) ===")
n_survive = 0
for i, t in enumerate(tests_sorted):
    rank = i + 1
    holm_alpha = 0.05 / (m - rank + 1)
    survives = t["p_approx"] < holm_alpha
    n_survive += int(survives)
    tag = " [REGROUPED]" if t.get("_regrouped") else ""
    print(f"  rank={rank:2d} {t['protocol']:11s} {t['variant']:7s} p={t['p_approx']:.4f} "
          f"holm_alpha={holm_alpha:.4f} survives={survives}{tag}")
print(f"\nResult: {n_survive}/{m} survive (was 5/12 before regrouping).")

out_path = os.path.join(HERE, "injecagent_holm_regrouped_result.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(dict(n_unique_attack_strings=n_unique_attack, per_variant=new_results,
                    reranked_family=tests_sorted, n_survive=n_survive, n_tests=m), f, indent=2, default=float)
print(f"wrote {out_path}")
