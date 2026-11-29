"""
agentdojo_paired_bootstrap.py -- REPORT_V4.md revision, item 3: paired-bootstrap CIs for
ours_fair vs TF-IDF+LR and ours_fair vs ProtectAI-window on AgentDojo, PRIMARY config, 3 seeds pooled
per document (mean score), same method as compute_holm.py / compare_v3.py's ITEM D.

TF-IDF+LR has no saved raw score array from the 2026-11-15 rerun (only aggregate metrics were kept) --
refit fresh here (cheap, CPU, ~10-13s/seed per the original rerun's own timing). ours_fair and ProtectAI
reuse already-saved raw scores (results/v5_nested/ablation/*.npz 'full' key; results/v3_protectai_zeroshot/
scores/*.npz respectively) -- no existing file touched, nothing under results/v3*/v4/ re-written.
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
from nested_lobo_v2 import get_data_for_config

RESULTS = os.path.join(PID_V2, "results")
ABL_DIR = os.path.join(RESULTS, "v5_nested", "ablation")
PROTECTAI_DIR = os.path.join(RESULTS, "v3_protectai_zeroshot", "scores")
OUT_DIR = os.path.join(RESULTS, "v5_nested", "holm")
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


def paired_bootstrap(y, g, s_a, s_b, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    idx_by_group = {grp: np.where(g == grp)[0] for grp in ug}
    point_a, point_b = roc_auc_score(y, s_a), roc_auc_score(y, s_b)
    diffs = []
    for _ in range(n_boot):
        sg = rng.choice(ug, len(ug), replace=True)
        sel = np.concatenate([idx_by_group[x] for x in sg])
        yb = y[sel]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, s_a[sel]) - roc_auc_score(yb, s_b[sel]))
    diffs = np.array(diffs)
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    p = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    p = max(p, 1.0 / len(diffs))
    return dict(point_a=float(point_a), point_b=float(point_b), diff_a_minus_b=float(point_a - point_b),
                ci95=ci, p_approx=float(p), excludes_zero=bool(ci[0] > 0 or ci[1] < 0))


# ours_fair: pool across seeds (already-saved 'full' scores)
ours_arrs = [np.load(os.path.join(ABL_DIR, f"ablation_scores_AgentDojo_seed{s}.npz")) for s in SEEDS]
y_ours = ours_arrs[0]["y"]
g_ours = ours_arrs[0]["group"]
for a in ours_arrs[1:]:
    assert np.array_equal(a["y"], y_ours) and np.array_equal(a["group"], g_ours)
s_ours = np.mean(np.vstack([a["full"] for a in ours_arrs]), axis=0)

# ProtectAI-window: pool across seeds (already-cached, verify same y/group as ours)
pz_arrs = [np.load(os.path.join(PROTECTAI_DIR, f"protectai_LOBO_AgentDojo_seed{s}_window.npz"), allow_pickle=True)
           for s in SEEDS]
y_pz = pz_arrs[0]["y"]
g_pz = pz_arrs[0]["group"]
assert np.array_equal(y_pz, y_ours) and np.array_equal(g_pz, g_ours), "ProtectAI test rows do not align with ours"
s_pz = np.mean(np.vstack([a["score"] for a in pz_arrs]), axis=0)  # identical across seeds (frozen model), mean==any one

# TF-IDF+LR: refit fresh per seed (not saved from the rerun), pool
tfidf_scores = []
y_tf = g_tf = None
for s in SEEDS:
    train, test = get_data_for_config("AgentDojo", s, 1200)  # PRIMARY aug for AgentDojo
    clf = DocTFIDF().fit(train)
    sc = clf.score_rows(test)
    yt = np.array([r["label"] for r in test])
    gt = np.array([r["group"] for r in test])
    if y_tf is None:
        y_tf, g_tf = yt, gt
    else:
        assert np.array_equal(yt, y_tf) and np.array_equal(gt, g_tf)
    tfidf_scores.append(sc)
s_tfidf = np.mean(np.vstack(tfidf_scores), axis=0)
assert np.array_equal(y_tf, y_ours) and np.array_equal(g_tf, g_ours)

r_tfidf = paired_bootstrap(y_ours, g_ours, s_ours, s_tfidf)
r_protectai = paired_bootstrap(y_ours, g_ours, s_ours, s_pz)

out = dict(protocol="AgentDojo", n_boot=1000, note="3 seeds pooled per document by averaging scores",
           ours_vs_tfidf=r_tfidf, ours_vs_protectai=r_protectai)
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "agentdojo_ours_vs_baselines_bootstrap.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, default=float)

print("ours vs TF-IDF+LR (AgentDojo):", r_tfidf)
print("ours vs ProtectAI-window (AgentDojo):", r_protectai)
print("wrote", os.path.join(OUT_DIR, "agentdojo_ours_vs_baselines_bootstrap.json"))
