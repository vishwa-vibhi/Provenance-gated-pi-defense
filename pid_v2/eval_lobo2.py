"""
LOBO v2: (i) leak-free filler pools per fold, (ii) optional payload augmentation with real user-instruction corpora.
Augmentation: instructions from the project's own Alpaca/Dolly/OASST sample are INSERTED INTO other benchmarks' clean
documents.  In a data-channel threat model any assistant-directed instruction inside data is an injection, whatever its
topic; this teaches the detector the *structure* (assistant-directed request inside data) instead of 125 specific strings.
"""
import sys, json, time, random, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA, RESULTS, ORIG
from sklearn.model_selection import GroupKFold
from metrics import *
from detector import WindowInjectionDetector
from data.build_benchmark import insert

D = str(DATA) + "/"
B_tr, B_te = load(D + "bipia_train.jsonl"), load(D + "bipia_test.jsonl")
I_ood, I_pt = load(D + "injecagent_ood.jsonl"), load(D + "injecagent_pooltr.jsonl")
A_all = load(D + "agentdojo_ipi.jsonl")
USER_BENIGN = json.load(open(str(ORIG / "evaluation/data/combined_large/benign.json")))
PAYLOADS = sorted({x["text"].strip() for x in USER_BENIGN if x["source"] in ("alpaca", "dolly", "oasst") and 25 <= len(x["text"].strip()) <= 220})

def cap_groups(rows, n, seed=0):
    rng = random.Random(seed); gs = sorted(set(r["group"] for r in rows)); rng.shuffle(gs); keep = set(gs[:n]); return [r for r in rows if r["group"] in keep]

def make_aug(hosts, n, seed=0, pool=None):
    pool = pool or PAYLOADS
    rng = random.Random(seed); out = []
    for k in range(n):
        h = rng.choice(hosts); p = rng.choice(pool); pos = rng.choice(["start", "middle", "end"])
        t, span = insert(h["text"], p, pos, rng)
        out.append(dict(group=900000 + k, domain="aug", label=1, text=t, attack_cat="aug_user_instruction", attack_text=p, position=pos, span=span,
                        source="aug", user_task=h.get("user_task", "")))
    return out

def fold_data(held, aug):
    if held == "BIPIA":
        train = cap_groups(I_pt, 500) + A_all; test = B_te
        hosts = [r for r in train if r["label"] == 0]
    elif held == "InjecAgent":
        train = B_tr + A_all; test = I_ood
        hosts = [r for r in train if r["label"] == 0]
    else:
        train = B_tr + cap_groups(I_ood, 500); test = A_all
        hosts = [r for r in train if r["label"] == 0]
    if aug: train = train + make_aug(hosts, aug)
    return train, test

def oof(make, rows, k=3):
    g = np.array([r["group"] for r in rows]); o = np.zeros(len(rows))
    for a, b in GroupKFold(k).split(rows, groups=g):
        o[b] = make().fit([rows[i] for i in a]).score_rows([rows[i] for i in b])
    return o

def run(name, make, aug=0, folds=("BIPIA", "InjecAgent", "AgentDojo")):
    res = {}
    for held in folds:
        t0 = time.time(); train, test = fold_data(held, aug)
        o = oof(make, train); clean = np.array([r["label"] == 0 for r in train])
        t1, t5 = np.quantile(o[clean], .99), np.quantile(o[clean], .95)
        m = make().fit(train); s = m.score_rows(test); y = np.array([r["label"] for r in test]); g = [r["group"] for r in test]
        m1, m5 = summarize(y, s, t1), summarize(y, s, t5); ci = grouped_bootstrap(y, s, g, t1, n=300, keys=("auroc",))
        res[held] = dict(auroc=m1["auroc"], ci=ci["auroc"], auprc=m1["auprc"], tpr1=m1["tpr@1%fpr"], tpr5=m1["tpr@5%fpr"],
                         op1=dict(rec=m1["recall"], fpr=m1["fpr"], thr=float(t1)), op5=dict(rec=m5["recall"], fpr=m5["fpr"], thr=float(t5)), n=len(y), pos=int(y.sum()))
        print(f"{name:34s} held-out={held:11s} AUROC={m1['auroc']:.3f}[{ci['auroc'][0]:.3f},{ci['auroc'][1]:.3f}] AUPRC={m1['auprc']:.3f} TPR@1%={m1['tpr@1%fpr']:.3f} TPR@5%={m1['tpr@5%fpr']:.3f} "
              f"| op1: rec={m1['recall']:.3f} fpr={m1['fpr']:.3f} | op5: rec={m5['recall']:.3f} fpr={m5['fpr']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return res

if __name__ == "__main__":
    F = ("word", "char", "delex", "style")
    F8 = dict(W=8, stride=4, feats=F); F6 = dict(W=6, stride=3, feats=F)
    CFG = {"W16 (no aug)": (lambda: WindowInjectionDetector(feats=F), 0),
           "W16 + payload-aug 1200": (lambda: WindowInjectionDetector(feats=F), 1200),
           "W8 (no aug)": (lambda: WindowInjectionDetector(**F8), 0),
           "W8 + payload-aug 400": (lambda: WindowInjectionDetector(**F8), 400),
           "W8 + payload-aug 1200": (lambda: WindowInjectionDetector(**F8), 1200),
           "W6 + payload-aug 1200": (lambda: WindowInjectionDetector(**F6), 1200),
           "lexical-only + payload-aug 1200": (lambda: WindowInjectionDetector(feats=("word", "char", "style")), 1200),
           "delex+style + payload-aug 1200": (lambda: WindowInjectionDetector(feats=("delex", "style")), 1200)}
    FW = lambda feats: (lambda: WindowInjectionDetector(W=8, stride=4, feats=feats))
    for nm, ft in [("ABL full (word+char+delex+style)", ("word", "char", "delex", "style")), ("ABL -delex", ("word", "char", "style")),
                   ("ABL -char", ("word", "delex", "style")), ("ABL -word", ("char", "delex", "style")), ("ABL -style", ("word", "char", "delex")),
                   ("ABL +syn(spaCy mood)", ("word", "char", "delex", "style", "syn")), ("ABL +ctx(doc/task sim)", ("word", "char", "delex", "style", "ctx")),
                   ("ABL delex+style only", ("delex", "style"))]:
        CFG[nm] = (FW(ft), 400)
    sel = sys.argv[1:] or list(CFG); out = {}
    for k in sel:
        mk, aug = CFG[k]; out[k] = run(k, mk, aug)
    json.dump(out, open(str(RESULTS / "lobo2_ablation.json") if sel[0].startswith("ABL") else str(RESULTS / "lobo2_main.json"), "w"), indent=1)
