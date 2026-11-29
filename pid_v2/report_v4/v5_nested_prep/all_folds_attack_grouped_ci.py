"""
all_folds_attack_grouped_ci.py -- generalizes injecagent_attack_grouped_ci.py to all 3 LOBO folds
(BIPIA, InjecAgent, AgentDojo). Verified cluster structure (counted directly, not estimated):
  BIPIA:      600 poisoned rows / 123 unique attack strings (1-11 copies each, median 5)
  InjecAgent: 2108 poisoned rows / 62 unique attack strings (exactly 34 copies each)
  AgentDojo:  120 poisoned rows / 42 unique attack strings (1-6 copies each, median 3)
Regroups every AUROC/recall/realised-FPR bootstrap CI (ours_fair, TF-IDF+LR, ProtectAI-window, 3 seeds
each) by attack-string instead of document, reports old vs new intervals and the effective n for each.

No file under results/ is modified. TF-IDF+LR refit fresh per protocol/seed (not saved raw); ours_fair/
ProtectAI reuse already-saved raw scores. No attack text read into anything printed.
"""
import os
import sys
import json
import hashlib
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
SEEDS = [0, 1, 2]
PRIMARY_AUG = {"BIPIA": 0, "InjecAgent": 400, "AgentDojo": 1200}
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]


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


def attack_group_keys(test_rows):
    keys = []
    for r in test_rows:
        if r["label"] == 1:
            keys.append("attack_" + hashlib.sha1(r["attack_text"].encode("utf-8")).hexdigest()[:12])
        else:
            keys.append(f"clean_{r['group']}")
    return np.array(keys)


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


def run_protocol(protocol):
    print(f"\n{'='*20} {protocol} {'='*20}")
    results = {}
    for name, score_fn in METHODS.items():
        results[name] = []
        print(f"\n  --- {name} ---")
        for seed in SEEDS:
            train, test = get_data_for_config(protocol, seed, PRIMARY_AUG[protocol])
            y = np.array([r["label"] for r in test])
            doc_group = np.array([r["group"] for r in test])
            attack_group = attack_group_keys(test)
            n_unique_doc = len(np.unique(doc_group))
            n_unique_attack_poisoned = len(np.unique(attack_group[y == 1]))

            s = score_fn(protocol, seed, test)
            wp2 = json.load(open(os.path.join(RESULTS, "v5_nested", "wp2", f"wp2_ablation_{protocol}_seed{seed}.json"), encoding="utf-8"))
            thr1 = wp2["wp2"][name]["thr1"]

            old_ci = grouped_bootstrap_generic(y, s, doc_group, thr1)
            new_ci = grouped_bootstrap_generic(y, s, attack_group, thr1)
            point_auroc = float(roc_auc_score(y, s))
            r = apply_threshold(s, y, thr1)
            print(f"    seed={seed}  n_unique_doc={n_unique_doc}  n_unique_attack(poisoned only)={n_unique_attack_poisoned}")
            print(f"      AUROC point={point_auroc:.4f}  OLD={old_ci.get('auroc')}  NEW={new_ci.get('auroc')}")
            print(f"      recall point={r['recall']:.4f}  OLD={old_ci.get('recall')}  NEW={new_ci.get('recall')}")
            print(f"      fpr point={r['realised_fpr']:.4f}  OLD={old_ci.get('realised_fpr')}  NEW={new_ci.get('realised_fpr')}")
            results[name].append(dict(seed=seed, n_unique_doc=n_unique_doc,
                                       n_unique_attack_poisoned=n_unique_attack_poisoned,
                                       auroc_point=point_auroc, recall_point=r["recall"], fpr_point=r["realised_fpr"],
                                       old_ci=old_ci, new_ci=new_ci))
    return results


if __name__ == "__main__":
    all_results = {}
    for protocol in PROTOCOLS:
        all_results[protocol] = run_protocol(protocol)
    out_path = os.path.join(HERE, "all_folds_attack_grouped_ci_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nwrote {out_path}")
