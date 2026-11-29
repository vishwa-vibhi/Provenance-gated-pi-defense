"""
all_folds_holm_regrouped.py -- recomputes the FULL 12-cell Holm-ablation family (all 3 folds x 4
removed-feature variants) with attack-string grouping for every cell, not just InjecAgent's 3
(injecagent_holm_regrouped.py did those first; this redoes them identically plus BIPIA's and
AgentDojo's 8 remaining cells) and re-ranks the whole family fresh.

No file under results/ is modified -- reads the already-saved ablation score .npz files, writes only to
this directory.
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
SEEDS = [0, 1, 2]
VARIANTS = ["-word", "-char", "-delex", "-style"]
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]
PRIMARY_AUG = {"BIPIA": 0, "InjecAgent": 400, "AgentDojo": 1200}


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


all_tests = []
for protocol in PROTOCOLS:
    arrs = [np.load(os.path.join(ABL_DIR, f"ablation_scores_{protocol}_seed{s}.npz")) for s in SEEDS]
    y = arrs[0]["y"]
    doc_group = arrs[0]["group"]
    for a in arrs[1:]:
        assert np.array_equal(a["y"], y) and np.array_equal(a["group"], doc_group)
    pooled = {k: np.mean(np.vstack([a[k] for a in arrs]), axis=0) for k in ["full"] + VARIANTS}

    _, test_rows = get_data_for_config(protocol, 0, PRIMARY_AUG[protocol])
    assert np.array_equal(np.array([r["label"] for r in test_rows]), y)
    assert np.array_equal(np.array([r["group"] for r in test_rows]), doc_group)
    attack_group = attack_group_keys(test_rows)
    n_unique_attack = len(np.unique(attack_group[y == 1]))
    print(f"{protocol}: {n_unique_attack} unique attack strings (poisoned side)")

    for variant in VARIANTS:
        old = paired_bootstrap(y, doc_group, pooled["full"], pooled[variant])
        new = paired_bootstrap(y, attack_group, pooled["full"], pooled[variant])
        print(f"  {variant}: diff={old['diff']:+.4f}  OLD(doc) p={old['p_approx']:.4f} ci95={old['ci95']}  "
              f"NEW(attack,n={n_unique_attack}) p={new['p_approx']:.4f} ci95={new['ci95']}")
        all_tests.append(dict(protocol=protocol, variant=variant, diff=old["diff"],
                               old_doc_grouped=old, new_attack_grouped=new,
                               n_unique_attack=n_unique_attack))

tests_sorted = sorted(all_tests, key=lambda t: t["new_attack_grouped"]["p_approx"])
m = len(tests_sorted)
print(f"\n=== Fully attack-string-grouped family ({m} tests) ===")
n_survive = 0
for i, t in enumerate(tests_sorted):
    rank = i + 1
    holm_alpha = 0.05 / (m - rank + 1)
    p = t["new_attack_grouped"]["p_approx"]
    survives = p < holm_alpha
    n_survive += int(survives)
    t["rank"] = rank
    t["holm_alpha_at_rank"] = holm_alpha
    t["survives_holm"] = survives
    print(f"  rank={rank:2d} {t['protocol']:11s} {t['variant']:7s} diff={t['diff']:+.4f} p={p:.4f} "
          f"holm_alpha={holm_alpha:.4f} survives={survives}")
print(f"\nResult: {n_survive}/{m} survive (fully attack-grouped).")

out_path = os.path.join(HERE, "all_folds_holm_regrouped_result.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(dict(tests=tests_sorted, n_survive=n_survive, n_tests=m), f, indent=2, default=float)
print(f"wrote {out_path}")
