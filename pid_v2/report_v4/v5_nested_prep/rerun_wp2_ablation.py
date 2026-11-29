"""
rerun_wp2_ablation.py -- Part A.2 (WP2 baselines: fixed TF-IDF+LR, ProtectAI window) and Part A.3
(feature ablation: word/char/delex/style) re-run on the PRIMARY nested-selected config per LOBO fold
(BIPIA W=12/stride=6/aug=0; InjecAgent W=12/stride=6/aug=400; AgentDojo W=8/stride=4/aug=1200 --
confirmed from results/v4/nested/runs/LOBO_*_seed0.json), 3 seeds each.

CPU only. Does not touch the GPU, Ollama, or anything under phase5_prep/. DeBERTa is NOT re-run --
its existing scores are not reused by THIS script at all (the consolidated report cites them directly
from their own files instead). ProtectAI is zero-shot (never fine-tuned here): this script reuses its
already-cached test-side window-mode scores (frozen model, scores depend only on the test documents,
which are identical regardless of which config produced the training split) AND its already-cached
train-derived threshold (thr1/thr5) -- that threshold was derived under the DISCLOSED (non-nested, fixed
aug=400) training composition, not the PRIMARY one; re-deriving it under PRIMARY would need a fresh
ProtectAI CPU inference pass over each fold's (much larger, PRIMARY-aug) training pool, which is well
outside a reasonable CPU-only runtime for this task and is explicitly NOT done -- this caveat is carried
into every ProtectAI row this script produces, not hidden.

Writes to results/v5_nested/wp2/ and results/v5_nested/ablation/ only. Never touches results/v3*, results/v4/
nested/, or anything else already on disk.

No attack/payload text is ever printed or written -- only counts, scores, and rates.
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
sys.path.insert(0, os.path.join(PID_V2, "report_v4", "phase4_prep"))

from metrics_v3 import fit_threshold, apply_threshold, wilson_ci, grouped_bootstrap
from detector import WindowInjectionDetector
from nested_lobo_v2 import get_data_for_config, fingerprint
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

RESULTS = os.path.join(PID_V2, "results")
NESTED_RUNS = os.path.join(RESULTS, "v4", "nested", "runs")
PROTECTAI_SCORES = os.path.join(RESULTS, "v3_protectai_zeroshot", "scores")
OUT_WP2 = os.path.join(RESULTS, "v5_nested", "wp2")
OUT_ABL = os.path.join(RESULTS, "v5_nested", "ablation")
os.makedirs(OUT_WP2, exist_ok=True)
os.makedirs(OUT_ABL, exist_ok=True)

PRIMARY_CONFIG = {
    "BIPIA": dict(W=12, stride=6, aug=0),
    "InjecAgent": dict(W=12, stride=6, aug=400),
    "AgentDojo": dict(W=8, stride=4, aug=1200),
}
PROTOCOLS = ["BIPIA", "InjecAgent", "AgentDojo"]
SEEDS = [0, 1, 2]
ALL_FEATS = ("word", "char", "delex", "style")
ABLATIONS = {
    "full": ("word", "char", "delex", "style"),
    "-word": ("char", "delex", "style"),
    "-char": ("word", "delex", "style"),
    "-delex": ("word", "char", "style"),
    "-style": ("word", "char", "delex"),
}


class DocTFIDF:
    """Copied inline, same reason as calibration_runner.py: wp2_baselines.py has unguarded top-level
    code that re-runs its own sweep (and overwrote results/wp2/* once already, see CHANGELOG_v4.md) --
    never import that module. Logic unchanged from the original class."""
    def __init__(self):
        self._vect = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
        self._clf = LogisticRegression(C=4, class_weight="balanced", max_iter=2000, solver="liblinear")

    def fit(self, rows):
        X = self._vect.fit_transform([r["text"] for r in rows])
        self._clf.fit(X, np.array([r["label"] for r in rows]))
        return self

    def score_rows(self, rows):
        return self._clf.decision_function(self._vect.transform([r["text"] for r in rows]))


def mk_detector(protocol, feats):
    c = PRIMARY_CONFIG[protocol]
    return WindowInjectionDetector(W=c["W"], stride=c["stride"], feats=feats)


def oof_scores(train, make_fn):
    g = np.array([r["group"] for r in train])
    o = np.zeros(len(train))
    for a_idx, b_idx in GroupKFold(3).split(train, groups=g):
        o[b_idx] = make_fn().fit([train[i] for i in a_idx]).score_rows([train[i] for i in b_idx])
    return o


def full_metrics(y_test, s_test, g_test, thr1, thr5):
    auroc = float(roc_auc_score(y_test, s_test))
    r1 = apply_threshold(s_test, y_test, thr1)
    r5 = apply_threshold(s_test, y_test, thr5)
    w_lo, w_hi = wilson_ci(r1["fp"], r1["n_clean"])
    ci = grouped_bootstrap(y_test, s_test, g_test, thr1, n=500,
                            keys=("auroc", "recall", "realised_fpr"))
    return dict(
        auroc=auroc, auroc_ci95=list(ci.get("auroc", [None, None])),
        thr1=float(thr1), thr5=float(thr5),
        recall_at_1pct=r1["recall"], recall_at_1pct_ci95=list(ci.get("recall", [None, None])),
        realised_fpr_at_1pct=r1["realised_fpr"], realised_fpr_at_1pct_ci95=list(ci.get("realised_fpr", [None, None])),
        realised_fpr_at_1pct_wilson95=[w_lo, w_hi],
        recall_at_5pct=r5["recall"], realised_fpr_at_5pct=r5["realised_fpr"],
        n=int(len(y_test)), n_pos=int(y_test.sum()), n_clean=int((y_test == 0).sum()),
    )


def run_protocol_seed(protocol, seed):
    t0 = time.time()
    train, test = get_data_for_config(protocol, seed, PRIMARY_CONFIG[protocol]["aug"])
    fp_tr, fp_te = fingerprint(train), fingerprint(test)

    with open(os.path.join(NESTED_RUNS, f"LOBO_{protocol}_seed{seed}.json"), encoding="utf-8") as f:
        run_json = json.load(f)
    assert run_json["train_fingerprint"] == fp_tr, f"train fingerprint mismatch for {protocol} seed{seed}"
    assert run_json["test_fingerprint"] == fp_te, f"test fingerprint mismatch for {protocol} seed{seed}"

    y_test = np.array([r["label"] for r in test])
    g_test = np.array([r["group"] for r in test])

    out = dict(protocol=protocol, seed=seed, config=PRIMARY_CONFIG[protocol],
               train_fingerprint=fp_tr, test_fingerprint=fp_te, n_train=len(train), n_test=len(test))

    # ── WP2 baselines (Part A.2) ──
    wp2 = {}

    # ours (full features) -- recompute fresh (verified against the already-saved AUROC as a cross-check,
    # not just trusted blindly) rather than only reading the cache.
    o_oof = oof_scores(train, lambda: mk_detector(protocol, ALL_FEATS))
    y_tr = np.array([r["label"] for r in train])
    thr1_ours = fit_threshold(o_oof, y_tr, 0.01)
    thr5_ours = fit_threshold(o_oof, y_tr, 0.05)
    det_ours = mk_detector(protocol, ALL_FEATS).fit(train)
    s_ours = det_ours.score_rows(test)
    ours_metrics = full_metrics(y_test, s_ours, g_test, thr1_ours, thr5_ours)
    assert abs(ours_metrics["auroc"] - run_json["auroc"]) < 1e-9, (
        f"ours AUROC recompute mismatch for {protocol} seed{seed}: "
        f"{ours_metrics['auroc']} vs cached {run_json['auroc']}")
    wp2["ours_fair"] = ours_metrics

    # TF-IDF+LR (fixed, untuned)
    t_oof = oof_scores(train, DocTFIDF)
    thr1_t = fit_threshold(t_oof, y_tr, 0.01)
    thr5_t = fit_threshold(t_oof, y_tr, 0.05)
    clf_t = DocTFIDF().fit(train)
    s_t = clf_t.score_rows(test)
    wp2["tfidf_lr"] = full_metrics(y_test, s_t, g_test, thr1_t, thr5_t)

    # ProtectAI (zero-shot, reused -- see module docstring for the disclosed-vs-primary threshold caveat)
    pz = np.load(os.path.join(PROTECTAI_SCORES, f"protectai_LOBO_{protocol}_seed{seed}_window.npz"),
                 allow_pickle=True)
    y_pz, s_pz, g_pz = pz["y"], pz["score"], pz["group"]
    thr1_pz, thr5_pz = float(pz["thr1"]), float(pz["thr5"])
    pz_metrics = full_metrics(y_pz, s_pz, g_pz, thr1_pz, thr5_pz)
    pz_metrics["threshold_caveat"] = ("thr1/thr5 derived under the DISCLOSED (non-nested, fixed aug=400) "
                                       "training composition, NOT the PRIMARY nested-selected one -- not "
                                       "re-derived in this round (CPU-only budget); test-side scores are "
                                       "unaffected since the frozen zero-shot model only depends on the "
                                       "test documents, which are identical either way.")
    wp2["protectai_window"] = pz_metrics

    out["wp2"] = wp2

    # ── Feature ablation (Part A.3) ──
    ablation = {}
    score_arrays = {"full": s_ours}
    for name, feats in ABLATIONS.items():
        if name == "full":
            ablation[name] = ours_metrics  # reuse, don't refit twice
            continue
        a_oof = oof_scores(train, lambda f=feats: mk_detector(protocol, f))
        thr1_a = fit_threshold(a_oof, y_tr, 0.01)
        thr5_a = fit_threshold(a_oof, y_tr, 0.05)
        det_a = mk_detector(protocol, feats).fit(train)
        s_a = det_a.score_rows(test)
        ablation[name] = full_metrics(y_test, s_a, g_test, thr1_a, thr5_a)
        score_arrays[name] = s_a
    out["ablation"] = ablation

    elapsed = time.time() - t0
    print(f"{protocol:11s} seed={seed}  ours_auroc={ours_metrics['auroc']:.4f}  "
          f"tfidf_auroc={wp2['tfidf_lr']['auroc']:.4f}  protectai_auroc={wp2['protectai_window']['auroc']:.4f}  "
          f"({elapsed:.1f}s)", flush=True)
    return out, y_test, g_test, score_arrays


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run even if the output file already exists")
    args = ap.parse_args()

    for protocol in PROTOCOLS:
        for seed in SEEDS:
            out_path = os.path.join(OUT_WP2, f"wp2_ablation_{protocol}_seed{seed}.json")
            if os.path.exists(out_path) and not args.force:
                print(f"SKIP {protocol} seed={seed} -- {out_path} already exists (resume). Use --force to redo.")
                continue
            out, y_test, g_test, score_arrays = run_protocol_seed(protocol, seed)

            # raw ablation score arrays for the exact Holm paired-bootstrap step (A.5), saved once here
            # (never written under results/v3 or results/v4 -- new path only), no re-fitting.
            npz_path = os.path.join(OUT_ABL, f"ablation_scores_{protocol}_seed{seed}.npz")
            np.savez(npz_path, y=y_test, group=g_test, **score_arrays)

            out_path = os.path.join(OUT_WP2, f"wp2_ablation_{protocol}_seed{seed}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, default=float)
            print(f"  wrote {out_path}")
            print(f"  wrote {npz_path}")
