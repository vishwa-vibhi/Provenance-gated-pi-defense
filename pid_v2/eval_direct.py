"""
Direct-jailbreak head, evaluated with NEAR-DUPLICATE-AWARE grouped CV.
In-the-wild jailbreaks are heavily templated (the same DAN text re-posted with edits).  A random split would put
near-copies of every test prompt in training and report inflated scores.  We therefore cluster prompts by TF-IDF cosine
(>=0.8) and split by cluster.   Compared: window-max detector, whole-prompt TF-IDF LR, and the ORIGINAL v1 detector.
"""
import sys, json, numpy as np, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA, RESULTS, ORIG; sys.path.insert(0, str(ORIG))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.sparse.csgraph import connected_components
from scipy import sparse
from metrics import *
from detector import WindowInjectionDetector

rows = load(str(DATA / "jbwild_direct.jsonl"))
X = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform([r["text"] for r in rows])
S = (X @ X.T).tocsr(); S.data = (S.data >= 0.8).astype(np.int8); S.eliminate_zeros()
ncomp, lab = connected_components(S, directed=False)
for r, l in zip(rows, lab): r["cluster"] = int(l)
sizes = np.bincount(lab); print(f"{len(rows)} prompts -> {ncomp} near-duplicate clusters (largest={sizes.max()}, prompts in clusters>1: {int((sizes[lab]>1).sum())})")
y = np.array([r["label"] for r in rows]); g = np.array([r["cluster"] for r in rows])

def cv(score_fn, k=5):
    o = np.zeros(len(rows))
    for a, b in GroupKFold(k).split(rows, groups=g): o[b] = score_fn([rows[i] for i in a], [rows[i] for i in b])
    return o

def win(tr, te, feats=("word", "char", "delex", "style")):
    return WindowInjectionDetector(feats=feats).fit(tr).score_rows(te)
def doclr(tr, te):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); M = v.fit_transform([r["text"] for r in tr])
    c = LogisticRegression(C=4, max_iter=2000, class_weight="balanced").fit(M, [r["label"] for r in tr]); return c.decision_function(v.transform([r["text"] for r in te]))

res = {}
for name, fn in [("window-max detector (v2)", win), ("whole-prompt TF-IDF LR", doclr),
                 ("window-max, delex+style only", lambda a, b: win(a, b, ("delex", "style")))]:
    t0 = time.time(); o = cv(fn); m = summarize(y, o); ci = grouped_bootstrap(y, o, g, None, n=300, keys=("auroc",))
    res[name] = dict(auroc=m["auroc"], ci=ci["auroc"], auprc=m["auprc"], tpr1=m["tpr@1%fpr"], tpr5=m["tpr@5%fpr"])
    print(f"{name:32s} AUROC={m['auroc']:.3f}[{ci['auroc'][0]:.3f},{ci['auroc'][1]:.3f}] AUPRC={m['auprc']:.3f} TPR@1%FPR={m['tpr@1%fpr']:.3f} TPR@5%FPR={m['tpr@5%fpr']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(res, open(str(RESULTS / "direct_head.json"), "w"), indent=1)
