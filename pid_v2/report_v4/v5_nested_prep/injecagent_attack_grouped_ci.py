"""
injecagent_attack_grouped_ci.py -- checks whether InjecAgent's AUROC/recall/realised-FPR grouped-bootstrap
CIs (results/v5_nested/wp2/wp2_ablation_InjecAgent_seed*.json) grouped by unique ATTACK STRING, or (as
turns out) by document only. InjecAgent's poisoned test set is 2108 rows built from only 62 unique attack
strings, each inserted into exactly 34 different host documents (verified by exact count, not assumed) --
resampling by document group treats those 34 near-duplicates per string as 34 independent observations,
which they are not. Recomputes with group_key = sha1(attack_text) for poisoned rows, f"clean_{group}" for
clean rows (clean rows have no attack string and keep their own per-document independence).

No existing file under results/ is modified. TF-IDF+LR is refit fresh (not saved raw from the 2026-11-15
rerun); ours_fair and ProtectAI-window reuse already-saved raw scores. No attack text is read into any
variable this script prints -- only its SHA1 hash and row counts.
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
from metrics_v3 import fit_threshold, apply_threshold, wilson_ci
from nested_lobo_v2 import get_data_for_config

RESULTS = os.path.join(PID_V2, "results")
ABL_DIR = os.path.join(RESULTS, "v5_nested", "ablation")
PROTECTAI_DIR = os.path.join(RESULTS, "v3_protectai_zeroshot", "scores")
SEEDS = [0, 1, 2]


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
    """One group key per row: sha1(attack_text) for poisoned, clean_<doc-group> for clean."""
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


def run_method(name, score_fn):
    print(f"\n=== {name} ===")
    for seed in SEEDS:
        train, test = get_data_for_config("InjecAgent", seed, 400)  # PRIMARY aug for InjecAgent
        y = np.array([r["label"] for r in test])
        doc_group = np.array([r["group"] for r in test])
        attack_group = attack_group_keys(test)
        n_unique_doc = len(np.unique(doc_group))
        n_unique_attack = len(np.unique(attack_group))

        s = score_fn(seed, test)

        # thr1 from this method's own OOF on TRAIN (needed for recall/realised_fpr@1%) -- reuse existing
        # saved thr1 from the wp2 rerun's JSON rather than recomputing OOF again here (cheap, already
        # verified there; avoids a second expensive GroupKFold refit just for this check).
        wp2 = json.load(open(os.path.join(RESULTS, "v5_nested", "wp2", f"wp2_ablation_InjecAgent_seed{seed}.json"), encoding="utf-8"))
        thr1 = wp2["wp2"][name]["thr1"]

        old_ci = grouped_bootstrap_generic(y, s, doc_group, thr1)
        new_ci = grouped_bootstrap_generic(y, s, attack_group, thr1)
        point_auroc = float(roc_auc_score(y, s))
        r = apply_threshold(s, y, thr1)
        print(f"  seed={seed}  n_unique_doc_groups={n_unique_doc}  n_unique_attack_groups={n_unique_attack} "
              f"(effective n for the attack side)")
        print(f"    AUROC point={point_auroc:.4f}")
        print(f"      OLD (doc-grouped)    95% CI: {old_ci}")
        print(f"      NEW (attack-grouped) 95% CI: {new_ci}")
        print(f"    recall@1%={r['recall']:.4f} realised_fpr@1%={r['realised_fpr']:.4f}")


def ours_scores(seed, test):
    arr = np.load(os.path.join(ABL_DIR, f"ablation_scores_InjecAgent_seed{seed}.npz"))
    assert np.array_equal(arr["y"], np.array([r["label"] for r in test]))
    assert np.array_equal(arr["group"], np.array([r["group"] for r in test]))
    return arr["full"]


def tfidf_scores(seed, test):
    train, _ = get_data_for_config("InjecAgent", seed, 400)
    clf = DocTFIDF().fit(train)
    return clf.score_rows(test)


def protectai_scores(seed, test):
    arr = np.load(os.path.join(PROTECTAI_DIR, f"protectai_LOBO_InjecAgent_seed{seed}_window.npz"), allow_pickle=True)
    assert np.array_equal(arr["y"], np.array([r["label"] for r in test]))
    assert np.array_equal(arr["group"], np.array([r["group"] for r in test]))
    return arr["score"]


if __name__ == "__main__":
    run_method("ours_fair", ours_scores)
    run_method("tfidf_lr", tfidf_scores)
    run_method("protectai_window", protectai_scores)
