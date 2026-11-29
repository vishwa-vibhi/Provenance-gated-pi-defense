"""
tfidf_lr_tuned_sweep.py -- Phase 3 item 3. PREPARED, NOT YET RUN (CPU-only, estimated well under
the 30-minute threshold, but held back this round per "prepare only" for Phase 3 as a whole).

The existing document-level TF-IDF+LR baseline (`wp2_baselines.py::DocTFIDF`) is a SINGLE fixed
configuration (word 1-2gram, min_df=2, max_features=100000, LogisticRegression C=4) -- verified by
reading that file directly: it is never swept or tuned anywhere in this project. Our own detector's own
headline configuration (`W=8, stride=4, feats=word+char+delex+style, aug=400`) WAS chosen from an
8-config sweep (`results/lobo2_main.json`: {W16, W8, W6} x {no-aug, aug400, aug1200} plus two feature-only
variants). Comparing a once-chosen baseline against an 8-way-searched proposed method is not a comparable-
effort comparison -- this script gives the TF-IDF+LR baseline the same SIZE of sweep (8 configurations),
over the two dimensions that transfer meaningfully from windows to a whole-document bag-of-ngrams model:
feature type (word n-grams / char n-grams / both) and payload-augmentation count (400 / 1200 -- the same
two non-zero values our detector's own sweep used). Uses `eval_lobo2.py`'s own `fold_data()` (same data
construction `lobo2_main.json`'s sweep used -- NOT the newer by_seed protocol, since the comparison point
here is specifically against that sweep, not the DeBERTa comparison) and the same `metrics.py` functions
`eval_lobo2.py` itself uses, so results land in the same units as `lobo2_main.json`.

8 configurations swept (word n-grams for lexical cues, char n-grams for obfuscation-robustness -- the
same stated rationale `detector.py`'s own docstring gives for its own word/char feature groups):
  word(1-2gram)+aug400, word(1-2gram)+aug1200, word(1-3gram)+aug400, word(1-3gram)+aug1200,
  char(2-5gram)+aug400, char(2-5gram)+aug1200, word+char+aug400, word+char+aug1200

Usage (once approved): `python tfidf_lr_tuned_sweep.py` from pid_v2/ (needs eval_lobo2.py, metrics.py,
data/ on the path -- run from pid_v2/ or adjust sys.path as below). Writes to
results/v4/tfidf_lr_tuned_sweep.json -- a NEW file, never overwrites lobo2_main.json or wp2/baselines.json.
"""
import sys, os, json, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))   # pid_v2/report_v4/phase3_prep -> pid_v2
sys.path.insert(0, PID_V2)
from paths import RESULTS
from metrics import roc_auc_score, average_precision_score, grouped_bootstrap, summarize
from eval_lobo2 import fold_data

V4 = RESULTS / "v4"
V4.mkdir(parents=True, exist_ok=True)

HELD_OUTS = ["BIPIA", "InjecAgent", "AgentDojo"]
SEEDS = [0, 1, 2]   # matches ours_fair's 3 seeds; note fold_data() itself is not by_seed (see docstring)
N_BOOT = 300          # matches eval_lobo2.py's own bootstrap count for this class of comparison


class TunedTFIDF:
    """Same LogisticRegression hyperparameters as the existing wp2_baselines.py::DocTFIDF (C=4,
    class_weight='balanced', liblinear) -- only the VECTORIZER's feature type is swept, keeping the
    classifier itself identical to the existing baseline so the sweep isolates one variable at a time,
    the same discipline detector.py's own feature-ablation sweep (lobo2_ablation.json) follows."""
    def __init__(self, analyzer="word", ngram_range=(1, 2)):
        self._vect = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, min_df=2,
                                      sublinear_tf=True, max_features=100000)
        self._clf = LogisticRegression(C=4, class_weight="balanced", max_iter=2000, solver="liblinear")

    def fit(self, rows):
        X = self._vect.fit_transform([r["text"] for r in rows])
        self._clf.fit(X, np.array([r["label"] for r in rows]))
        return self

    def score_rows(self, rows):
        X = self._vect.transform([r["text"] for r in rows])
        return self._clf.decision_function(X)


class WordCharTFIDF:
    """word(1-2gram) + char(2-5gram), concatenated -- the one two-feature-type config in the sweep,
    analogous to our detector's own 'word+char' (etc.) feature-group combinations."""
    def __init__(self):
        from scipy import sparse
        self._wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
        self._cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=100000)
        self._clf = LogisticRegression(C=4, class_weight="balanced", max_iter=2000, solver="liblinear")
        self._sparse = sparse

    def fit(self, rows):
        texts = [r["text"] for r in rows]
        X = self._sparse.hstack([self._wv.fit_transform(texts), self._cv.fit_transform(texts)]).tocsr()
        self._clf.fit(X, np.array([r["label"] for r in rows]))
        return self

    def score_rows(self, rows):
        texts = [r["text"] for r in rows]
        X = self._sparse.hstack([self._wv.transform(texts), self._cv.transform(texts)]).tocsr()
        return self._clf.decision_function(X)


CONFIGS = {
    "word12_aug400":    (lambda: TunedTFIDF("word", (1, 2)), 400),
    "word12_aug1200":   (lambda: TunedTFIDF("word", (1, 2)), 1200),
    "word13_aug400":    (lambda: TunedTFIDF("word", (1, 3)), 400),
    "word13_aug1200":   (lambda: TunedTFIDF("word", (1, 3)), 1200),
    "char25_aug400":    (lambda: TunedTFIDF("char_wb", (2, 5)), 400),
    "char25_aug1200":   (lambda: TunedTFIDF("char_wb", (2, 5)), 1200),
    "word_char_aug400":  (lambda: WordCharTFIDF(), 400),
    "word_char_aug1200": (lambda: WordCharTFIDF(), 1200),
}


def oof(make, rows, k=3):
    g = np.array([r["group"] for r in rows]); o = np.zeros(len(rows))
    for a, b in GroupKFold(k).split(rows, groups=g):
        o[b] = make().fit([rows[i] for i in a]).score_rows([rows[i] for i in b])
    return o


def run_one(cfg_name, make, aug, held, seed):
    import random
    random.seed(seed); np.random.seed(seed)
    train, test = fold_data(held, aug)
    o = oof(make, train)
    clean = np.array([r["label"] == 0 for r in train])
    t1 = float(np.quantile(o[clean], 0.99)); t5 = float(np.quantile(o[clean], 0.95))
    m = make().fit(train)
    s = m.score_rows(test)
    y = np.array([r["label"] for r in test]); g = [r["group"] for r in test]
    m1 = summarize(y, s, t1)
    ci = grouped_bootstrap(y, s, g, t1, n=N_BOOT, keys=("auroc",))
    return dict(config=cfg_name, held_out=held, seed=seed, auroc=m1["auroc"], auroc_ci=ci["auroc"],
                auprc=m1["auprc"], recall_at_thr1=m1["recall"], realised_fpr_at_thr1=m1["fpr"],
                n=int(len(y)), n_pos=int(y.sum()))


# Config FIXED IN ADVANCE, decided 2026-10 before this script was ever run and before any of the 8
# configs' test-fold numbers were seen: "word_char_aug400". Renamed from an earlier draft's "pre-
# registered" label, which overstated what this is: it mirrors our own detector's own final choice
# (combine word + char feature types, aug=400) as closely as a bag-of-ngrams model allows -- but our
# detector's own choice was ITSELF selected after seeing LOBO results (report_v3/REPORT_v3.md Section
# 10's own caveat), so copying it here is "fixed in advance of THIS script's run," not an independent
# or validation-derived choice. It avoids repeating the test-fold-selection leakage this project's LOBO
# config was already flagged for, but it does not escape that config's own, earlier-acknowledged
# optimism -- it inherits it. All 8 configs are reported below regardless, so a reader can judge for
# themselves rather than trust this one label.
CONFIG_FIXED_IN_ADVANCE = "word_char_aug400"

if __name__ == "__main__":
    t0 = time.time()
    results = {}
    for cfg_name, (make, aug) in CONFIGS.items():
        results[cfg_name] = {}
        for held in HELD_OUTS:
            results[cfg_name][held] = {}
            for seed in SEEDS:
                r = run_one(cfg_name, make, aug, held, seed)
                results[cfg_name][held][seed] = r
                print(f"{cfg_name:18s} {held:11s} seed={seed} AUROC={r['auroc']:.3f} "
                      f"recall@t1={r['recall_at_thr1']:.3f} fpr@t1={r['realised_fpr_at_thr1']:.3f}")
    with open(str(V4 / "tfidf_lr_tuned_sweep.json"), "w") as f:
        json.dump({"config_fixed_in_advance": CONFIG_FIXED_IN_ADVANCE,
                   "config_fixed_in_advance_note": "matches our detector's own configuration, which was "
                   "itself chosen after seeing LOBO results; not an independent or validation-derived "
                   "choice",
                   "results": results}, f, indent=2, default=float)
    print(f"\nDone in {(time.time()-t0)/60:.1f} min. Saved results/v4/tfidf_lr_tuned_sweep.json")
    print(f"\nConfig fixed in advance to match our detector's configuration (which was itself chosen "
          f"after seeing LOBO results; not independent): {CONFIG_FIXED_IN_ADVANCE}")
    for held in HELD_OUTS:
        aurocs = [results[CONFIG_FIXED_IN_ADVANCE][held][s]["auroc"] for s in SEEDS]
        print(f"  {held}: mean AUROC {np.mean(aurocs):.3f} +/- {np.std(aurocs):.3f} over seeds {SEEDS}")
    print("\nAll 8 configs' mean AUROC per protocol (kept in full, not just the one above):")
    for held in HELD_OUTS:
        for cfg_name in CONFIGS:
            aurocs = [results[cfg_name][held][s]["auroc"] for s in SEEDS]
            flag = "  <- fixed in advance (matches our detector's config; not independent)" if cfg_name == CONFIG_FIXED_IN_ADVANCE else ""
            print(f"  {held:11s} {cfg_name:18s} mean AUROC {np.mean(aurocs):.3f}{flag}")
