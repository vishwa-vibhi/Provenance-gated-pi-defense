"""
R1 -- in-family generalisation with BOTH axes held out:
   * documents: a test document (clean or its poisoned variants) never appears in training
   * attack strings: a test attack string never appears in training (any document)
5-fold over (document-fold, attack-fold); thresholds from nested out-of-fold clean scores (never from test).
Pools BIPIA + InjecAgent + AgentDojo + JB-in-the-wild.
"""
import sys, json, hashlib, time, numpy as np, collections
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA, RESULTS, ORIG
from sklearn.model_selection import GroupKFold
from metrics import *
from detector import WindowInjectionDetector
from eval_lobo2 import B_tr, B_te, I_ood as I_all, A_all, cap_groups, make_aug

K = 5
h = lambda s: int(hashlib.md5(str(s).encode()).hexdigest(), 16)
rows = []
for name, R in [("BIPIA", B_tr + B_te), ("InjecAgent", cap_groups(I_all, 700)), ("AgentDojo", A_all)]:
    for r in R: r = dict(r); r["bench"] = name; rows.append(r)
for r in rows:
    r["dfold"] = h(("doc", r["bench"], r["group"])) % K
    r["afold"] = h(("atk", r["attack_text"] or r["text"])) % K if r["label"] == 1 else -1

def make(): return WindowInjectionDetector(W=8, stride=4, feats=("word", "char", "delex", "style"))
AUG = 400

def oof(rows_, k=3):
    g = np.array([r["group"] for r in rows_]); o = np.zeros(len(rows_))
    for a, b in GroupKFold(k).split(rows_, groups=g):
        o[b] = make().fit([rows_[i] for i in a]).score_rows([rows_[i] for i in b])
    return o

allres = []
for k in range(K):
    t0 = time.time()
    train = [r for r in rows if r["dfold"] != k and (r["label"] == 0 or r["afold"] != k)]
    test = [r for r in rows if r["dfold"] == k and (r["label"] == 0 or r["afold"] == k)]
    # strict check: no document and no attack string shared
    assert not (set((r["bench"], r["group"]) for r in train) & set((r["bench"], r["group"]) for r in test))
    assert not (set(r["attack_text"] or r["text"] for r in train if r["label"]) & set(r["attack_text"] or r["text"] for r in test if r["label"]))
    train = train + make_aug([r for r in train if r["label"] == 0], AUG, seed=k)
    o = oof(train); cl = np.array([r["label"] == 0 for r in train]); t1, t5 = np.quantile(o[cl], .99), np.quantile(o[cl], .95)
    m = make().fit(train); s = m.score_rows(test)
    for r, sc in zip(test, s): allres.append((r["bench"], r["domain"], r["label"], r["group"], float(sc), float(t1), float(t5), k, r["attack_cat"]))
    print(f"fold {k}: train={len(train)} test={len(test)} (pos={sum(r['label'] for r in test)}) {time.time()-t0:.0f}s", flush=True)
json.dump(allres, open(str(RESULTS / "r1_scores.json"), "w"))

# --- pooled & per-benchmark metrics.  Threshold differs per fold; recompute decisions with each row's fold threshold.
arr = allres
def block(sel, title):
    y = np.array([a[2] for a in sel]); s = np.array([a[4] for a in sel]); g = [f"{a[0]}-{a[3]}" for a in sel]
    p1 = np.array([a[4] >= a[5] for a in sel]).astype(int); p5 = np.array([a[4] >= a[6] for a in sel]).astype(int)
    if len(set(y)) < 2: return
    au = roc_auc_score(y, s); ap = average_precision_score(y, s)
    # fold-wise TPR@FPR is not pooled across folds (scores not comparable) -> report at the calibrated operating points
    def op(p): tp, fp, tn, fn = confusion(y, p); return tp / max(tp + fn, 1), fp / max(fp + tn, 1)
    r1, f1_ = op(p1); r5, f5 = op(p5)
    # bootstrap by group on AUROC
    rng = np.random.default_rng(0); ug = sorted(set(g)); idx = collections.defaultdict(list)
    for i, gg in enumerate(g): idx[gg].append(i)
    bs = []
    for _ in range(200):
        ii = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]);
        if len(set(y[ii])) == 2: bs.append(roc_auc_score(y[ii], s[ii]))
    print(f"{title:28s} n={len(y):5d} pos={y.sum():4d} AUROC={au:.3f}[{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}] AUPRC={ap:.3f} | op@1%FPR-calib: recall={r1:.3f} FPR={f1_:.3f} | op@5%: recall={r5:.3f} FPR={f5:.3f}")
block(arr, "POOLED")
for b in ["BIPIA", "InjecAgent", "AgentDojo"]: block([a for a in arr if a[0] == b], b)


# ---- baselines on the same test rows (original v1 detector, regex-only, doc-length) ----
sys.path.insert(0, str(ORIG))
import random
from detectors.ngram_perplexity import NgramPerplexityDetector
from detectors.instruction_density import InstructionDensityScorer
random.seed(42); ben = json.load(open(str(ORIG / "evaluation/data/combined_large/benign.json"))); random.shuffle(ben)
ng = NgramPerplexityDetector(threshold=9999); ng.train([x["text"] for x in ben[:int(len(ben) * .7)]]); den = InstructionDensityScorer(threshold=9999)
key = {(r["bench"], r["group"], r["label"], round(float(0), 1)): r for r in rows}
testkeys = [(a[0], a[3], a[2], a[8]) for a in allres]
# rebuild test rows in the same order as allres (bench, group, label, attack_cat)
idx = collections.defaultdict(list)
for r in rows: idx[(r["bench"], r["group"], r["label"], r["attack_cat"])].append(r)
trows = [idx[k].pop() if len(idx[k]) else idx[k] for k in testkeys]
norm = lambda s_, t: np.clip(s_ / (s_ + t + 1e-9), 0, 1)
ppl = np.array([ng.perplexity(r["text"]) for r in trows]); d = np.array([den.analyze(r["text"])[0] for r in trows]); L = np.array([len(r["text"]) for r in trows])
y = np.array([a[2] for a in allres])
print("\nBASELINES on the same pooled R1 test rows (AUROC):")
for nm, sc in [("ORIGINAL v1 ensemble (PPL.8+Dens.2)", 0.8 * norm(ppl, 385.85) + 0.2 * norm(d, 0.5)), ("v1 bigram PPL only", ppl), ("v1 regex density only", d), ("document length only", L.astype(float))]:
    print(f"  {nm:40s} AUROC={roc_auc_score(y, sc):.3f}")
for b in ["BIPIA", "InjecAgent", "AgentDojo"]:
    m = np.array([a[0] == b for a in allres]); print(f"  [{b}] v1 ensemble AUROC={roc_auc_score(y[m], (0.8*norm(ppl,385.85)+0.2*norm(d,0.5))[m]):.3f}  regex={roc_auc_score(y[m], d[m]):.3f}")
