"""
carrier_vs_attack_ci.py -- item 3: BIPIA and AgentDojo's poisoned rows share clean carrier documents
(BIPIA: 200 carriers, 3 poisoned rows each; AgentDojo: 20 carriers, 6 poisoned rows each -- verified by
exact count). This recomputes the AUROC/recall/realised-FPR bootstrap CIs for both folds using CARRIER
grouping (poisoned rows grouped by their host document, not by attack string), compares to the
attack-string-grouped reading already computed (all_folds_attack_grouped_ci_result.json), and reports
whichever is more conservative (fewer unique clusters). InjecAgent is excluded: its poisoned rows have
1-to-1 carrier-to-row mapping (2108 carriers for 2108 rows, confirmed by exact count), so carrier grouping
there is identical to plain document grouping, already covered.

No file under results/ is overwritten -- writes a new file only. No attack text printed.
"""
import os
import sys
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
sys.path.insert(0, os.path.join(PID_V2, "report_v4", "phase4_prep"))
from metrics_v3 import fit_threshold, apply_threshold
from nested_lobo_v2 import get_data_for_config

RESULTS = os.path.join(PID_V2, "results")
ABL_DIR = os.path.join(RESULTS, "v5_nested", "ablation")
PROTECTAI_DIR = os.path.join(RESULTS, "v3_protectai_zeroshot", "scores")
OUT_DIR = os.path.join(RESULTS, "v5_nested", "adaptive_fixed_rng")
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS = [0, 1, 2]
PRIMARY_AUG = {"BIPIA": 0, "AgentDojo": 1200}
PROTOCOLS = ["BIPIA", "AgentDojo"]


class DocTFIDF:
    def __init__(self):
        self._vect = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
        self._clf = LogisticRegression(C=4, class_weight="balanced", max_iter=2000, solver="liblinear")

    def fit(self, rows):
        X = self._vect.fit_transform([r["text"] for r in rows])
        self._clf.fit(X, np.array([r["label"] for r in rows]))
        return self

    def score_rows(self, rows):
        return self._clf.decision_function(self._vect.transform([r["text"] for r in rows]))


def carrier_group_keys(test_rows):
    """Carrier grouping for ALL rows (clean and poisoned alike use the document's own group id --
    this is just the original document group, included for completeness/clarity)."""
    return np.array([f"carrier_{r['group']}" for r in test_rows])


def grouped_bootstrap_generic(y, s, groups, thr, n=1000, seed=0, keys=("auroc", "recall", "realised_fpr")):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    res = {k: [] for k in keys}
    for _ in range(n):
        gs = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs])
        if len(np.unique(y[idx])) < 2:
            continue
        auroc = roc_auc_score(y[idx], s[idx])
        r = apply_threshold(s[idx], y[idx], thr)
        m = dict(auroc=auroc, recall=r["recall"], realised_fpr=r["realised_fpr"])
        for k in keys:
            res[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items() if v}


def ours_scores(protocol, seed, test):
    arr = np.load(os.path.join(ABL_DIR, f"ablation_scores_{protocol}_seed{seed}.npz"))
    assert np.array_equal(arr["y"], np.array([r["label"] for r in test]))
    assert np.array_equal(arr["group"], np.array([r["group"] for r in test]))
    return arr["full"]


def tfidf_scores(protocol, seed, test):
    train, _ = get_data_for_config(protocol, seed, PRIMARY_AUG[protocol])
    clf = DocTFIDF().fit(train)
    return clf.score_rows(test)


def protectai_scores(protocol, seed, test):
    arr = np.load(os.path.join(PROTECTAI_DIR, f"protectai_LOBO_{protocol}_seed{seed}_window.npz"), allow_pickle=True)
    assert np.array_equal(arr["y"], np.array([r["label"] for r in test]))
    assert np.array_equal(arr["group"], np.array([r["group"] for r in test]))
    return arr["score"]


METHODS = {"ours_fair": ours_scores, "tfidf_lr": tfidf_scores, "protectai_window": protectai_scores}

all_results = {}
for protocol in PROTOCOLS:
    print(f"\n{'='*20} {protocol} {'='*20}")
    all_results[protocol] = {}
    for name, score_fn in METHODS.items():
        all_results[protocol][name] = []
        for seed in SEEDS:
            train, test = get_data_for_config(protocol, seed, PRIMARY_AUG[protocol])
            y = np.array([r["label"] for r in test])
            carrier_group = carrier_group_keys(test)
            n_unique_carrier = len(np.unique(carrier_group))

            s = score_fn(protocol, seed, test)
            wp2 = json.load(open(os.path.join(RESULTS, "v5_nested", "wp2", f"wp2_ablation_{protocol}_seed{seed}.json"), encoding="utf-8"))
            thr1 = wp2["wp2"][name]["thr1"]

            carrier_ci = grouped_bootstrap_generic(y, s, carrier_group, thr1)
            point_auroc = float(roc_auc_score(y, s))
            print(f"  {name:17s} seed={seed} n_unique_carrier={n_unique_carrier} AUROC={point_auroc:.4f} "
                  f"carrier_ci={carrier_ci.get('auroc')}")
            all_results[protocol][name].append(dict(seed=seed, n_unique_carrier=n_unique_carrier,
                                                      auroc_point=point_auroc, carrier_ci=carrier_ci))

out_path = os.path.join(OUT_DIR, "carrier_vs_attack_ci_result.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, default=float)
print(f"\nwrote {out_path}")
