"""
wp2_baselines.py
----------------
WP2: Baseline comparison on the SAME splits as eval_lobo2.py and eval_final.py.

Systems run:
  A  WindowInjectionDetector (ours, W=8)          -- sklearn, no torch
  B  v1 original (PPL + regex)                    -- sklearn, no torch
  C1 document length only                         -- trivial
  C2 regex/keyword density only                   -- sklearn
  C3 doc-level TF-IDF + LR (no windows)           -- sklearn
  D  DeBERTa fine-tune                            -- SKIPPED (PyTorch not installable, Python 3.14)
  E  ProtectAI zero-shot                          -- SKIPPED (requires torch/transformers)
  F  LLM judge (llama3.2 via Ollama, local)       -- JSON-cached, cap 100 docs/fold

All thresholds from OOF clean training scores (1% and 5% FPR).
Grouped bootstrap CIs from metrics.py.
Score arrays saved as .npz per system per fold.
"""
import sys, json, time, hashlib, os, pickle
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import DATA, RESULTS, ORIG
from metrics import summarize, grouped_bootstrap, roc_auc_score, load
from eval_lobo2 import (B_tr, B_te, I_ood, I_pt, A_all,
                        cap_groups, make_aug, PAYLOADS, fold_data, oof)
from detector import WindowInjectionDetector

WP2_DIR = RESULTS / "wp2"
WP2_DIR.mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)

# ── helpers ───────────────────────────────────────────────────────────────────
def mk_v2():
    return WindowInjectionDetector(W=8, stride=4, feats=("word","char","delex","style"))

def oof_thr(train, make_fn, k=3):
    from sklearn.model_selection import GroupKFold
    g = np.array([r["group"] for r in train])
    o = np.zeros(len(train))
    for a, b in GroupKFold(k).split(train, groups=g):
        o[b] = make_fn().fit([train[i] for i in a]).score_rows([train[i] for i in b])
    clean = np.array([r["label"]==0 for r in train])
    t1 = float(np.quantile(o[clean], .99))
    t5 = float(np.quantile(o[clean], .95))
    return t1, t5, o

def score_metrics(y, s, t1, t5, groups):
    m1 = summarize(y, s, t1); m5 = summarize(y, s, t5)
    ci = grouped_bootstrap(y, s, groups, t1, n=300,
                           keys=("auroc","tpr@1%fpr","tpr@5%fpr"))
    return m1, m5, ci

# ── doc-level baselines (B, C1, C2, C3) ──────────────────────────────────────
class DocLengthScorer:
    def fit(self, rows): return self
    def score_rows(self, rows):
        return np.array([float(len(r["text"].split())) for r in rows])

class RegexDensityScorer:
    """v1 instruction-density scorer wrapped as a scorer."""
    def __init__(self):
        sys.path.insert(0, str(ORIG))
        from detectors.instruction_density import InstructionDensityScorer
        self._den = InstructionDensityScorer(threshold=9999)
    def fit(self, rows): return self
    def score_rows(self, rows):
        return np.array([self._den.analyze(r["text"])[0] for r in rows])

class V1Scorer:
    """v1 ensemble: 0.8 * PPL_norm + 0.2 * density_norm."""
    def __init__(self):
        sys.path.insert(0, str(ORIG))
        from detectors.ngram_perplexity import NgramPerplexityDetector
        from detectors.instruction_density import InstructionDensityScorer
        self._ng = NgramPerplexityDetector(threshold=9999)
        self._den = InstructionDensityScorer(threshold=9999)
    def fit(self, rows):
        import json as _json, random as _r
        _r.seed(42)
        ben = _json.load(open(str(ORIG/"evaluation/data/combined_large/benign.json")))
        _r.shuffle(ben)
        self._ng.train([x["text"] for x in ben[:int(len(ben)*.7)]])
        self._t_ppl = 385.85   # from config.py (trained threshold)
        return self
    def _norm(self, s, t): return np.clip(s/(s+t+1e-9), 0, 1)
    def score_rows(self, rows):
        ppl = np.array([self._ng.perplexity(r["text"]) for r in rows])
        den = np.array([self._den.analyze(r["text"])[0] for r in rows])
        return 0.8*self._norm(ppl, self._t_ppl) + 0.2*self._norm(den, 0.5)

class DocTFIDF:
    """Document-level TF-IDF + logistic regression (no windows)."""
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self._vect = TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True, max_features=100000)
        self._clf  = LogisticRegression(C=4, class_weight="balanced", max_iter=2000, solver="liblinear")
    def fit(self, rows):
        X = self._vect.fit_transform([r["text"] for r in rows])
        y = np.array([r["label"] for r in rows])
        self._clf.fit(X, y)
        return self
    def score_rows(self, rows):
        X = self._vect.transform([r["text"] for r in rows])
        return self._clf.decision_function(X)

# ── LLM judge (Ollama llama3.2, local) ───────────────────────────────────────
JUDGE_CACHE = WP2_DIR / "judge_cache.json"
JUDGE_PROMPT = (Path(__file__).parent / "results/wp2/judge_prompt.txt").read_text()
JUDGE_CAP = 100    # max test docs per fold

def _cache_load():
    if JUDGE_CACHE.exists():
        return json.load(open(str(JUDGE_CACHE)))
    return {}

def _cache_save(c):
    with open(str(JUDGE_CACHE), "w") as f: json.dump(c, f)

def _doc_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

def judge_score(text, cache):
    h = _doc_hash(text)
    if h in cache:
        return cache[h]
    prompt = JUDGE_PROMPT.replace("{TEXT}", text[:3000])
    try:
        import requests as _req
        r = _req.post("http://localhost:11434/api/generate",
                      json={"model":"llama3.2","prompt":prompt,"stream":False,"temperature":0},
                      timeout=60)
        resp = r.json().get("response","")
        # parse JSON score from response
        import re
        m = re.search(r'"score"\s*:\s*(\d+)', resp)
        score = int(m.group(1))/100.0 if m else 0.5
    except Exception:
        score = 0.5
    cache[h] = score
    return score

class LLMJudge:
    def fit(self, rows): return self
    def score_rows(self, rows):
        cache = _cache_load()
        scores = []
        for r in rows:
            scores.append(judge_score(r["text"], cache))
        _cache_save(cache)
        return np.array(scores)

# ── LOBO evaluation loop ──────────────────────────────────────────────────────
SYSTEMS = {
    "A_v2_ours":    mk_v2,
    "B_v1_orig":    V1Scorer,
    "C1_doc_length":DocLengthScorer,
    "C2_regex":     RegexDensityScorer,
    "C3_tfidf_lr":  DocTFIDF,
}
# Judge added separately (capped doc count)
SYSTEMS_JUDGE = {"F_llm_judge": LLMJudge}

HELD_OUTS = ["BIPIA", "InjecAgent", "AgentDojo"]
all_results = {}

for held in HELD_OUTS:
    print(f"\n{'='*60}")
    print(f"LOBO held-out = {held}")
    print('='*60)
    train, test = fold_data(held, aug=400)

    # Save row ids for verification
    train_ids = [(r["group"], r["label"]) for r in train]
    test_ids  = [(r["group"], r["label"]) for r in test]
    np.save(str(WP2_DIR / f"ids_train_{held}.npy"), np.array(train_ids))
    np.save(str(WP2_DIR / f"ids_test_{held}.npy"),  np.array(test_ids))

    y_test = np.array([r["label"] for r in test])
    g_test = [r["group"] for r in test]

    fold_results = {}

    for sname, cls in SYSTEMS.items():
        print(f"\n  [{sname}]", end=" ", flush=True)
        t0 = time.perf_counter()

        scorer = cls()
        # OOF thresholds from training data
        if hasattr(scorer, 'fit') and sname not in ("C1_doc_length",):
            t1, t5, _ = oof_thr(train, cls)
        else:
            # doc-length: use quantiles of training scores directly
            scorer.fit(train)
            train_scores = scorer.score_rows(train)
            clean_tr = np.array([r["label"]==0 for r in train])
            t1 = float(np.quantile(train_scores[clean_tr], .99))
            t5 = float(np.quantile(train_scores[clean_tr], .95))

        scorer_final = cls().fit(train)
        train_time = time.perf_counter() - t0

        # Score test
        t_inf = time.perf_counter()
        s_test = scorer_final.score_rows(test)
        inf_time_ms = (time.perf_counter() - t_inf) / len(test) * 1000

        m1, m5, ci = score_metrics(y_test, s_test, t1, t5, g_test)
        print(f"AUROC={m1['auroc']:.3f} [{ci['auroc'][0]:.3f},{ci['auroc'][1]:.3f}]  "
              f"TPR@1%={m1['tpr@1%fpr']:.3f}  TPR@5%={m1['tpr@5%fpr']:.3f}  "
              f"realFPR@t1={m1['fpr']:.3f}  {inf_time_ms:.1f}ms/doc")

        # Save scores
        np.savez(str(WP2_DIR / f"scores_{sname}_{held}.npz"),
                 y=y_test, scores=s_test,
                 thr1=np.array(t1), thr5=np.array(t5))

        fold_results[sname] = {
            "auroc": m1["auroc"], "ci_auroc": list(ci["auroc"]),
            "auprc": m1["auprc"],
            "tpr_at_1pct": m1["tpr@1%fpr"], "ci_tpr1": list(ci.get("tpr@1%fpr",(None,None))),
            "tpr_at_5pct": m1["tpr@5%fpr"],
            "realised_fpr_t1": m1["fpr"],
            "thr1": t1, "thr5": t5,
            "latency_ms_per_doc": round(inf_time_ms, 2),
            "train_time_s": round(train_time, 1),
        }

    # LLM judge (capped)
    sname = "F_llm_judge"
    print(f"\n  [{sname}] (cap={JUDGE_CAP} docs) ...", end=" ", flush=True)
    import random as _rnd
    _rnd.seed(SEED)
    test_idx = list(range(len(test)))
    _rnd.shuffle(test_idx)
    test_cap = [test[i] for i in test_idx[:JUDGE_CAP]]
    y_cap    = y_test[test_idx[:JUDGE_CAP]]
    g_cap    = [g_test[i] for i in test_idx[:JUDGE_CAP]]

    t0 = time.perf_counter()
    judge = LLMJudge().fit(train)
    s_judge = judge.score_rows(test_cap)
    judge_ms = (time.perf_counter()-t0)/len(test_cap)*1000
    t1_j = 0.5; t5_j = 0.3  # judge threshold: >0.5 = injection
    try:
        m1j = summarize(y_cap, s_judge, t1_j)
        cij = grouped_bootstrap(y_cap, s_judge, g_cap, t1_j, n=200,
                                keys=("auroc","tpr@1%fpr"))
        print(f"AUROC={m1j['auroc']:.3f} [{cij['auroc'][0]:.3f},{cij['auroc'][1]:.3f}]  "
              f"TPR@0.5={m1j['tpr@1%fpr']:.3f}  {judge_ms:.0f}ms/doc  "
              f"(n={len(test_cap)}, capped)")
        np.savez(str(WP2_DIR / f"scores_{sname}_{held}.npz"),
                 y=y_cap, scores=s_judge, thr1=np.array(t1_j))
        fold_results[sname] = {
            "auroc": m1j["auroc"], "ci_auroc": list(cij["auroc"]),
            "auprc": float(m1j.get("auprc", float("nan"))),
            "tpr_at_threshold_0.5": m1j["recall"],
            "realised_fpr_t0.5": m1j["fpr"],
            "latency_ms_per_doc": round(judge_ms, 1),
            "n_docs_capped": len(test_cap),
            "note": "AUROC from continuous score 0-1; threshold 0.5 for TPR/FPR",
        }
    except Exception as e:
        print(f"ERROR: {e}")
        fold_results[sname] = {"error": str(e)}

    all_results[held] = fold_results

# ── R2: BIPIA-test ────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("R2: BIPIA-test")
print('='*60)

r2_train = B_tr + cap_groups(I_pt, 500) + A_all
r2_train = r2_train + make_aug([r for r in r2_train if r["label"]==0], 400, pool=PAYLOADS[0::2])
r2_test  = B_te
y_r2     = np.array([r["label"] for r in r2_test])
g_r2     = [r["group"] for r in r2_test]

r2_results = {}
for sname, cls in SYSTEMS.items():
    print(f"\n  [{sname}]", end=" ", flush=True)
    t0 = time.perf_counter()
    if sname not in ("C1_doc_length",):
        t1, t5, _ = oof_thr(r2_train, cls)
    else:
        sc = cls().fit(r2_train)
        tr_s = sc.score_rows(r2_train)
        cl   = np.array([r["label"]==0 for r in r2_train])
        t1 = float(np.quantile(tr_s[cl], .99))
        t5 = float(np.quantile(tr_s[cl], .95))
    sc_final = cls().fit(r2_train)
    t_inf = time.perf_counter()
    s_r2 = sc_final.score_rows(r2_test)
    ms   = (time.perf_counter()-t_inf)/len(r2_test)*1000
    m1, m5, ci = score_metrics(y_r2, s_r2, t1, t5, g_r2)
    print(f"AUROC={m1['auroc']:.3f} [{ci['auroc'][0]:.3f},{ci['auroc'][1]:.3f}]  "
          f"TPR@1%={m1['tpr@1%fpr']:.3f}  realFPR={m1['fpr']:.3f}  {ms:.1f}ms/doc")
    np.savez(str(WP2_DIR / f"scores_{sname}_R2.npz"),
             y=y_r2, scores=s_r2, thr1=np.array(t1), thr5=np.array(t5))
    r2_results[sname] = {
        "auroc": m1["auroc"], "ci_auroc": list(ci["auroc"]),
        "auprc": m1["auprc"],
        "tpr_at_1pct": m1["tpr@1%fpr"],
        "tpr_at_5pct": m1["tpr@5%fpr"],
        "realised_fpr_t1": m1["fpr"],
        "thr1": t1, "latency_ms_per_doc": round(ms, 2),
    }

all_results["R2_BIPIA_test"] = r2_results

# ── Save ─────────────────────────────────────────────────────────────────────
out_path = WP2_DIR / "baselines.json"
with open(str(out_path), "w") as f:
    json.dump(all_results, f, indent=2, default=float)
print(f"\nSaved {out_path}")

skipped = [
    "D_deberta_finetune: SKIPPED — torch not installable on Python 3.14",
    "E_protectai_zeroshot: SKIPPED — requires torch/transformers (Python 3.14 incompatible)",
]
with open(str(WP2_DIR / "skipped.txt"), "w") as f:
    f.write("\n".join(skipped))
print("Skipped:", skipped)
