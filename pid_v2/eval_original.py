"""Run the ORIGINAL project's detector (PPL bigram + regex density, final config) on the matched benchmark."""
import sys, json, random, numpy as np, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA, RESULTS, ORIG; sys.path.insert(0, str(ORIG))
from detectors.ngram_perplexity import NgramPerplexityDetector
from detectors.instruction_density import InstructionDensityScorer
from metrics import *

te = load(str(DATA / "bipia_test.jsonl")); ia = load(str(DATA / "injecagent_ood.jsonl"))
ad = load(str(DATA / "agentdojo_ipi.jsonl")); jb = load(str(DATA / "jbwild_direct.jsonl"))
# exactly as final_eval.py: train n-gram on 70% of THEIR benign corpus (seed 42), thresholds from final_report.json
random.seed(42)
benign = json.load(open(str(ORIG / "evaluation/data/combined_large/benign.json"))); attacks_dummy = list(range(408))
random.shuffle(benign); random.shuffle(attacks_dummy)
benign_train = benign[:int(len(benign) * .7)]
ng = NgramPerplexityDetector(threshold=9999); ng.train([x["text"] for x in benign_train])
den = InstructionDensityScorer(threshold=9999)
PPL_T, WP, WD, ET = 385.85, 0.8, 0.2, 0.4028
norm = lambda s, t: np.clip(s / (s + t + 1e-9), 0, 1)

def scores(rows):
    ppl = np.array([ng.perplexity(r["text"]) for r in rows]); d = np.array([den.analyze(r["text"])[0] for r in rows])
    return ppl, d, WP * norm(ppl, PPL_T) + WD * norm(d, 0.5)

for name, rows in [("BIPIA-test (matched pairs)", te), ("InjecAgent (tool responses)", ia), ("AgentDojo (agent env.)", ad), ("JB-in-the-wild (direct, length-matched)", jb)]:
    y = np.array([r["label"] for r in rows]); g = [r["group"] for r in rows]
    ppl, d, ens = scores(rows)
    print("\n====", name, f"n={len(y)} pos={y.sum()}")
    for lab, s, thr in [("Original ensemble (PPL.8+Dens.2, thr .4028)", ens, ET), ("PPL only (len-normalised bigram PPL)", ppl, PPL_T), ("Regex density only", d, 0.5)]:
        m = summarize(y, s, thr); ci = grouped_bootstrap(y, s, g, thr, n=300)
        print(f"{lab:46s} AUROC={m['auroc']:.3f} [{ci['auroc'][0]:.2f},{ci['auroc'][1]:.2f}]  F1={m['f1']:.3f}  rec={m['recall']:.3f}  FPR={m['fpr']:.3f}  TPR@5%FPR={m['tpr@5%fpr']:.3f}")
    # raw length baseline
    L = np.array([len(r["text"]) for r in rows]); print(f"{'(sanity) doc length only':46s} AUROC={roc_auc_score(y, L):.3f}")
    # regex recall by insertion
    if rows[0]["source"] == "bipia":
        for dom in ["email", "table", "code"]:
            mm = [i for i, r in enumerate(rows) if r["domain"] == dom and r["label"] == 1]
            print(f"   regex recall on {dom:6s}: {np.mean(d[mm] > 0):.3f}   |  original-ensemble recall: {np.mean(ens[mm] >= ET):.3f}")
        mc = [i for i, r in enumerate(rows) if r["label"] == 0]; print(f"   original-ensemble FPR on clean docs: {np.mean(ens[mc] >= ET):.3f}")
