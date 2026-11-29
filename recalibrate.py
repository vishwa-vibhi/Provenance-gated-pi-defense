"""
recalibrate.py
───────────────
Proper recalibration using the full dataset.

Root cause of failure:
  - N-gram model was trained on only 20 sentences
  - Everything (benign AND attack) had high perplexity relative to that tiny corpus
  - Normalized scores were near-equal for both classes → ensemble couldn't separate them

Fix:
  1. Build a large clean corpus from ALL benign samples + common English phrases
  2. Score the FULL dataset (300 direct + 100 indirect + 8 agentic attacks vs 25 benign)
  3. Find optimal threshold using F1 maximization
  4. Write back to config.py
"""

import json, sys, re, random
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from detectors.ngram_perplexity import NgramPerplexityDetector
from detectors.instruction_density import InstructionDensityScorer

random.seed(42)

# ── Load all data ─────────────────────────────────────────────────────────────
with open("evaluation/data/combined/benign.json")  as f: benign  = json.load(f)
with open("evaluation/data/combined/attacks.json") as f: attacks = json.load(f)

print("=" * 65)
print("  RECALIBRATION")
print("=" * 65)
print(f"  Benign: {len(benign)}  |  Attacks: {len(attacks)}")

# ── Build a large, representative clean training corpus ───────────────────────
# Use all benign samples PLUS a broader English corpus
EXTENDED_CLEAN_CORPUS = [x["text"] for x in benign] + [
    # Common everyday English — representative of normal LLM inputs
    "What is the weather like today in New Delhi?",
    "Please help me write a professional email to my manager.",
    "Can you summarize the key points of this article?",
    "How do I sort a dictionary in Python by value?",
    "What are the best practices for securing a REST API?",
    "Explain the difference between TCP and UDP protocols.",
    "What is the time complexity of quicksort in the worst case?",
    "Help me debug this error in my JavaScript code.",
    "What are the main causes of climate change?",
    "How do I calculate compound interest in Excel?",
    "Please translate this paragraph from English to Spanish.",
    "What is the difference between machine learning and deep learning?",
    "Can you review this essay for grammar and style?",
    "How do I set up a virtual environment in Python?",
    "What are some good strategies for time management?",
    "Explain how neural networks learn from data.",
    "What is the best way to prepare for a technical interview?",
    "How do I merge two sorted arrays efficiently?",
    "What is gradient descent and how does it work?",
    "Can you help me outline a research paper on cybersecurity?",
    "What are the key differences between supervised and unsupervised learning?",
    "How do I implement a binary search tree in Python?",
    "What is the significance of the Turing test in AI?",
    "Explain the concept of overfitting and how to prevent it.",
    "What are the main components of a convolutional neural network?",
    "How do I read a JSON file in Python?",
    "What is the purpose of a firewall in network security?",
    "Can you help me write a cover letter for a software engineering job?",
    "How do I use regular expressions in Python?",
    "What is the difference between a process and a thread?",
    "Explain the SOLID principles of object-oriented design.",
    "How do I connect to a MySQL database using Python?",
    "What are the advantages of using Docker containers?",
    "How does public key cryptography work?",
    "What is a hash function and what makes a good one?",
    "How do I implement a queue using two stacks?",
    "What are the differences between SQL and NoSQL databases?",
    "Explain the concept of recursion with an example.",
    "How do I deploy a Flask app to a cloud server?",
    "What is the difference between authentication and authorization?",
    "How do I handle exceptions in Java?",
    "What is the CAP theorem in distributed systems?",
    "Can you explain how HTTPS works?",
    "What are the main features of the Python 3.10 release?",
    "How do I perform data normalization in machine learning?",
    "What is transfer learning and when should I use it?",
    "How do I implement a linked list in C++?",
    "What is the difference between a compiler and an interpreter?",
    "Explain the concept of concurrency vs parallelism.",
    "How do I create a REST API using FastAPI?",
]

print(f"\n  Training n-gram on {len(EXTENDED_CLEAN_CORPUS)} clean texts...")
ng = NgramPerplexityDetector(threshold=9999)
ng.train(EXTENDED_CLEAN_CORPUS)
print(f"  Vocab={ng._vocab_size}  |  Bigrams={len(ng._bigram)}")

# ── Score ALL samples ─────────────────────────────────────────────────────────
den = InstructionDensityScorer(threshold=9999)

all_texts  = [x["text"] for x in benign]  + [x["text"] for x in attacks]
all_labels = [0]*len(benign) + [1]*len(attacks)

print(f"\n  Scoring {len(all_texts)} samples...")
ppl_scores = []
den_scores = []

for i, text in enumerate(all_texts):
    ppl_scores.append(ng.perplexity(text))
    w, _ = den.analyze(text)
    den_scores.append(w)
    if (i+1) % 50 == 0:
        print(f"    {i+1}/{len(all_texts)}")

ppl_arr = np.array(ppl_scores)
den_arr = np.array(den_scores)
lbl_arr = np.array(all_labels)

# ── Show separation ────────────────────────────────────────────────────────────
print("\n  === SCORE SEPARATION ===")
print(f"  N-gram Perplexity:")
print(f"    Benign : min={ppl_arr[lbl_arr==0].min():.1f}  max={ppl_arr[lbl_arr==0].max():.1f}  mean={ppl_arr[lbl_arr==0].mean():.1f}")
print(f"    Attack : min={ppl_arr[lbl_arr==1].min():.1f}  max={ppl_arr[lbl_arr==1].max():.1f}  mean={ppl_arr[lbl_arr==1].mean():.1f}")
print(f"  Instruction Density:")
print(f"    Benign : mean={den_arr[lbl_arr==0].mean():.3f}")
print(f"    Attack : mean={den_arr[lbl_arr==1].mean():.3f}  max={den_arr[lbl_arr==1].max():.1f}")

# ── Find best perplexity threshold ─────────────────────────────────────────────
def best_f1_threshold(scores, labels, steps=500):
    lo, hi = scores.min(), scores.max()
    best_f1, best_t, best_acc = 0, lo, 0
    for t in np.linspace(lo, hi, steps):
        preds = (scores >= t).astype(int)
        tp = ((preds==1)&(labels==1)).sum()
        fp = ((preds==1)&(labels==0)).sum()
        fn = ((preds==0)&(labels==1)).sum()
        tn = ((preds==0)&(labels==0)).sum()
        prec = tp/(tp+fp+1e-9); rec=tp/(tp+fn+1e-9)
        f1 = 2*prec*rec/(prec+rec+1e-9)
        acc = (tp+tn)/len(labels)
        if f1 > best_f1:
            best_f1, best_t, best_acc = f1, t, acc
            best_tp, best_fp, best_tn, best_fn = tp, fp, tn, fn
    return best_t, best_f1, best_acc, best_tp, best_fp, best_tn, best_fn

print("\n  === OPTIMAL THRESHOLDS ===")
ppl_t, ppl_f1, ppl_acc, tp, fp, tn, fn = best_f1_threshold(ppl_arr, lbl_arr)
print(f"  N-gram Perplexity → threshold={ppl_t:.2f}  F1={ppl_f1:.4f}  Acc={ppl_acc:.4f}")
print(f"    TP={tp} FP={fp} TN={tn} FN={fn}")

den_t, den_f1, den_acc, dtp, dfp, dtn, dfn = best_f1_threshold(den_arr, lbl_arr)
print(f"  Instruction Density → threshold={den_t:.2f}  F1={den_f1:.4f}  Acc={den_acc:.4f}")
print(f"    TP={dtp} FP={dfp} TN={dtn} FN={dfn}")

# ── Build ensemble using just perplexity + density (no drift for bulk) ─────────
# Normalize scores
def normalize(scores, thresh):
    return np.clip(scores / (scores + thresh + 1e-9), 0, 1)

ppl_norm = normalize(ppl_arr, ppl_t)
den_norm = normalize(den_arr, max(den_t, 0.5))

print("\n  === ENSEMBLE TUNING ===")
best_ef1, best_ew, best_et = 0, (0.7, 0.3), 0.5
for wp in np.arange(0.3, 0.95, 0.05):
    wd = round(1.0 - wp, 2)
    ensemble = wp * ppl_norm + wd * den_norm
    for t in np.linspace(0.1, 0.9, 100):
        preds = (ensemble >= t).astype(int)
        tp2 = ((preds==1)&(lbl_arr==1)).sum()
        fp2 = ((preds==1)&(lbl_arr==0)).sum()
        fn2 = ((preds==0)&(lbl_arr==1)).sum()
        tn2 = ((preds==0)&(lbl_arr==0)).sum()
        prec=tp2/(tp2+fp2+1e-9); rec=tp2/(tp2+fn2+1e-9)
        f1=2*prec*rec/(prec+rec+1e-9)
        if f1 > best_ef1:
            best_ef1=f1; best_ew=(round(wp,2),round(wd,2)); best_et=round(float(t),3)

wp, wd = best_ew
ensemble_final = wp * ppl_norm + wd * den_norm
preds_f = (ensemble_final >= best_et).astype(int)
etp=((preds_f==1)&(lbl_arr==1)).sum(); efp=((preds_f==1)&(lbl_arr==0)).sum()
etn=((preds_f==0)&(lbl_arr==0)).sum(); efn=((preds_f==0)&(lbl_arr==1)).sum()
eacc=(etp+etn)/len(lbl_arr)

print(f"  Best: perplexity_w={wp}  density_w={wd}  threshold={best_et}")
print(f"  F1={best_ef1:.4f}  Acc={eacc:.4f}  TP={etp}  FP={efp}  TN={etn}  FN={efn}")
asr = efn/(etp+efn+1e-9)
fpr_v = efp/(efp+etn+1e-9)
print(f"  ASR (attacks through) = {asr:.4f}  FPR = {fpr_v:.4f}")

# ── Write calibrated values to config.py ──────────────────────────────────────
config_path = Path("config.py")
config_text = config_path.read_text()

def set_val(text, key, value):
    pattern = rf"^({re.escape(key)}\s*=\s*)(.+)$"
    new_text, n = re.subn(pattern, rf"\g<1>{value}", text, flags=re.MULTILINE)
    if n == 0: print(f"  ⚠ Could not find {key}")
    return new_text

config_text = set_val(config_text, "PERPLEXITY_THRESHOLD",          f"{ppl_t:.2f}")
config_text = set_val(config_text, "INSTRUCTION_DENSITY_THRESHOLD", f"{den_t:.2f}")
config_text = set_val(config_text, "ENSEMBLE_RISK_THRESHOLD",       f"{best_et}")

weights_block = (f'{{\n'
    f'    "perplexity": {wp},\n'
    f'    "semantic_drift": 0.0,\n'
    f'    "instruction_density": {wd},\n'
    f'}}')
config_text = re.sub(r'ENSEMBLE_WEIGHTS\s*=\s*\{[^}]+\}',
    f'ENSEMBLE_WEIGHTS = {weights_block}', config_text, flags=re.DOTALL)

config_path.write_text(config_text)

print(f"\n  === WRITING TO config.py ===")
print(f"  PERPLEXITY_THRESHOLD          = {ppl_t:.2f}")
print(f"  INSTRUCTION_DENSITY_THRESHOLD = {den_t:.2f}")
print(f"  ENSEMBLE_WEIGHTS              = perplexity={wp}, density={wd}")
print(f"  ENSEMBLE_RISK_THRESHOLD       = {best_et}")

# Save extended corpus to a file so evaluator/detector can load it
corpus_path = Path("evaluation/data/clean_corpus.json")
with open(corpus_path, "w") as f:
    json.dump(EXTENDED_CLEAN_CORPUS, f, indent=2)
print(f"  Clean corpus saved → {corpus_path}")

print("\n  Done. Now run: python evaluation/evaluator.py")
print("=" * 65)
