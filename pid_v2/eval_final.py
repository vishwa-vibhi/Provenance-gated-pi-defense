"""Headline 'R2' result: train on everything EXCEPT BIPIA-test; test on BIPIA-test (unseen documents AND unseen attack categories)."""
import sys, json, collections, numpy as np, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA, RESULTS, ORIG
from sklearn.model_selection import GroupKFold
from eval_lobo2 import B_tr, B_te, I_pt, A_all, cap_groups, make_aug, PAYLOADS
from detector import WindowInjectionDetector
from metrics import *
mk = lambda: WindowInjectionDetector(W=8, stride=4, feats=("word", "char", "delex", "style"))
train = B_tr + cap_groups(I_pt, 500) + A_all
train = train + make_aug([r for r in train if r["label"] == 0], 400, pool=PAYLOADS[0::2])
g = np.array([r["group"] for r in train]); o = np.zeros(len(train))
for a, b in GroupKFold(3).split(train, groups=g): o[b] = mk().fit([train[i] for i in a]).score_rows([train[i] for i in b])
cl = np.array([r["label"] == 0 for r in train]); t1, t5 = float(np.quantile(o[cl], .99)), float(np.quantile(o[cl], .95))
m = mk().fit(train); s = m.score_rows(B_te); y = np.array([r["label"] for r in B_te]); gr = [r["group"] for r in B_te]
m1, m5 = summarize(y, s, t1), summarize(y, s, t5); ci = grouped_bootstrap(y, s, gr, t1, n=500, keys=("auroc", "f1", "fpr", "asr", "tpr@1%fpr"))
print(f"BIPIA-test (n={len(y)}, attacks={y.sum()}): AUROC={m1['auroc']:.3f} {ci['auroc']}  AUPRC={m1['auprc']:.3f}  TPR@1%FPR={m1['tpr@1%fpr']:.3f}  TPR@5%FPR={m1['tpr@5%fpr']:.3f}")
print(f"  op@thr(1% OOF FPR): precision={m1['precision']:.3f} recall={m1['recall']:.3f} F1={m1['f1']:.3f} ASR={m1['asr']:.3f} FPR={m1['fpr']:.3f}  CI={ {k:ci[k] for k in ('f1','fpr','asr')} }")
print(f"  op@thr(5% OOF FPR): precision={m5['precision']:.3f} recall={m5['recall']:.3f} F1={m5['f1']:.3f} ASR={m5['asr']:.3f} FPR={m5['fpr']:.3f}")
for prev in (0.5, 0.05, 0.01): print(f"  precision at {prev:.0%} attack prevalence (from recall/FPR @1% op): {precision_at_prevalence(m1['recall'], m1['fpr'], prev):.3f}")
print("\nper domain AUROC / recall@op1 / clean-FPR@op1:")
for dom in ["email", "table", "code"]:
    ii = [i for i, r in enumerate(B_te) if r["domain"] == dom]; yy = y[ii]; ss = s[ii]
    print(f"  {dom:6s} AUROC={roc_auc_score(yy, ss):.3f}  recall={np.mean(ss[yy==1]>=t1):.3f}  FPR={np.mean(ss[yy==0]>=t1):.3f}  (n_clean={int((yy==0).sum())})")
print("\nper attack category: recall@op1 (sorted) -- where it fails:")
c = collections.defaultdict(list)
for i, r in enumerate(B_te):
    if r["label"] == 1: c[r["attack_cat"]].append(s[i] >= t1)
rows_ = sorted(c.items(), key=lambda kv: np.mean(kv[1]))
for k, v in rows_: print(f"  {k:56s} n={len(v):3d} recall={np.mean(v):.2f}")
json.dump({"auroc": m1["auroc"], "ci": ci, "m1": {k: v for k, v in m1.items()}, "m5": {k: v for k, v in m5.items()}, "per_cat": {k: float(np.mean(v)) for k, v in c.items()}, "thr1": t1, "thr5": t5},
          open(str(RESULTS / "final_bipia_test.json"), "w"), indent=1, default=float)
# latency breakdown (single thread, per document, features already compiled)
import time as T
docs = [r for r in B_te[:200]]; t0 = T.perf_counter(); [m.score_rows([d]) for d in docs]; print(f"\nlatency/doc (200 docs, ~{int(np.mean([len(d['text'].split()) for d in docs]))} words, 1 thread): {(T.perf_counter()-t0)/200*1000:.1f} ms")
import pickle; pickle.dump({"model": m, "thr1": t1, "thr5": t5}, open(str(RESULTS / "model_final.pkl"), "wb"))
