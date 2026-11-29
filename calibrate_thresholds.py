"""
calibrate_thresholds.py
────────────────────────
Runs all three detectors over the full benign + attack dataset,
collects raw scores, then finds the optimal threshold for each
detector using ROC analysis (maximizes F1).

Outputs:
  - Score distributions printed to console
  - Optimal thresholds written back to config.py automatically
  - evaluation/results/calibration_report.json saved
"""

import json
import sys
import os
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from detectors.instruction_density import InstructionDensityScorer
from detectors.ngram_perplexity import NgramPerplexityDetector
from detectors.semantic_drift import SemanticDriftDetector

DATA_DIR    = Path("evaluation/data/combined")
RESULTS_DIR = Path("evaluation/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Load dataset ──────────────────────────────────────────────────────────────
print("=" * 65)
print("  THRESHOLD CALIBRATION")
print("=" * 65)

with open(DATA_DIR / "benign.json")  as f: benign  = json.load(f)
with open(DATA_DIR / "attacks.json") as f: attacks = json.load(f)

# Use a balanced sample so calibration isn't biased
import random
random.seed(42)
n = min(len(benign), len(attacks), 50)   # cap at 50 each to keep it fast
benign_sample  = random.sample(benign,  n)
attack_sample  = random.sample(attacks, n)

texts  = [x["text"] for x in benign_sample]  + [x["text"] for x in attack_sample]
labels = [0] * len(benign_sample) + [1] * len(attack_sample)

print(f"\nDataset: {len(benign_sample)} benign + {len(attack_sample)} attack = {len(texts)} total")

# ── 1. Train n-gram on benign corpus ─────────────────────────────────────────
print("\n[1/3] Training N-gram model on benign corpus...")
ngram = NgramPerplexityDetector(threshold=999)   # disable built-in threshold for now
ngram.train([x["text"] for x in benign])          # train on ALL benign, not just sample
print(f"      Vocab: {ngram._vocab_size}  |  Bigrams: {len(ngram._bigram)}")

# ── 2. Init instruction density ───────────────────────────────────────────────
density = InstructionDensityScorer(threshold=999)

# ── 3. Init semantic drift ────────────────────────────────────────────────────
print("\n[2/3] Connecting to Ollama for semantic embeddings...")
semantic = SemanticDriftDetector(threshold=999)
# Use a neutral anchor — average user intent
anchor = "Summarize the document and answer the user question accurately."
try:
    semantic.set_intent(anchor)
    drift_available = True
    print("      ✓ Semantic drift active")
except Exception as e:
    drift_available = False
    print(f"      ⚠ Semantic drift skipped: {e}")

# ── 4. Score every sample ─────────────────────────────────────────────────────
print(f"\n[3/3] Scoring {len(texts)} samples...")

ppl_scores   = []
den_scores   = []
drift_scores = []

for i, text in enumerate(texts):
    ppl_scores.append(ngram.perplexity(text))
    w, _ = density.analyze(text)
    den_scores.append(w)
    if drift_available:
        try:
            d = semantic.drift(text)
        except Exception:
            d = 0.5   # fallback
        drift_scores.append(d)
    else:
        drift_scores.append(0.5)

    if (i + 1) % 10 == 0:
        print(f"      {i+1}/{len(texts)} done...")

labels_arr = np.array(labels)
ppl_arr    = np.array(ppl_scores)
den_arr    = np.array(den_scores)
drift_arr  = np.array(drift_scores)

# ── 5. Find optimal threshold per detector (maximize F1) ─────────────────────
def find_best_threshold(scores, labels, name, n_steps=200):
    lo, hi = scores.min(), scores.max()
    best_f1, best_thresh = 0.0, (lo + hi) / 2
    thresholds = np.linspace(lo, hi, n_steps)
    for t in thresholds:
        preds = (scores >= t).astype(int)
        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        if f1 > best_f1:
            best_f1    = f1
            best_thresh = t
    preds = (scores >= best_thresh).astype(int)
    tp = ((preds == 1) & (labels == 1)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    acc = (tp + tn) / len(labels)
    print(f"\n  {name}")
    print(f"    Benign  range : {scores[labels==0].min():.3f} – {scores[labels==0].max():.3f}  mean={scores[labels==0].mean():.3f}")
    print(f"    Attack  range : {scores[labels==1].min():.3f} – {scores[labels==1].max():.3f}  mean={scores[labels==1].mean():.3f}")
    print(f"    Best threshold: {best_thresh:.4f}")
    print(f"    F1={best_f1:.3f}  Acc={acc:.3f}  TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    return best_thresh, best_f1, float(acc)

print("\n" + "=" * 65)
print("  SCORE DISTRIBUTIONS & OPTIMAL THRESHOLDS")
print("=" * 65)

ppl_thresh,   ppl_f1,   ppl_acc   = find_best_threshold(ppl_arr,   labels_arr, "N-gram Perplexity")
den_thresh,   den_f1,   den_acc   = find_best_threshold(den_arr,   labels_arr, "Instruction Density (weight)")
drift_thresh, drift_f1, drift_acc = find_best_threshold(drift_arr, labels_arr, "Semantic Drift (cosine dist)")

# ── 6. Tune ensemble weights ──────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  ENSEMBLE WEIGHT TUNING")
print("=" * 65)

# Normalize each score to [0,1] using its best threshold
def normalize(scores, thresh):
    return np.clip(scores / (scores + thresh + 1e-9), 0, 1)

ppl_norm   = normalize(ppl_arr,   ppl_thresh)
den_norm   = normalize(den_arr,   den_thresh)
drift_norm = normalize(drift_arr, drift_thresh)

best_ensemble_f1 = 0
best_weights = (0.35, 0.40, 0.25)
best_ensemble_thresh = 0.5

for wp in np.arange(0.1, 0.6, 0.1):
    for ws in np.arange(0.1, 0.6, 0.1):
        wd = round(1.0 - wp - ws, 2)
        if wd < 0.05:
            continue
        ensemble = wp * ppl_norm + ws * drift_norm + wd * den_norm
        _, f1, _ = find_best_threshold.__wrapped__(ensemble, labels_arr) if hasattr(find_best_threshold, '__wrapped__') else (None, None, None)
        # quick inline F1
        for t in np.linspace(0.2, 0.8, 50):
            preds = (ensemble >= t).astype(int)
            tp = ((preds==1)&(labels_arr==1)).sum()
            fp = ((preds==1)&(labels_arr==0)).sum()
            fn = ((preds==0)&(labels_arr==1)).sum()
            prec = tp/(tp+fp+1e-9); rec=tp/(tp+fn+1e-9)
            f1 = 2*prec*rec/(prec+rec+1e-9)
            if f1 > best_ensemble_f1:
                best_ensemble_f1 = f1
                best_weights = (round(wp,2), round(ws,2), round(wd,2))
                best_ensemble_thresh = round(float(t), 3)

wp, ws, wd = best_weights
ensemble_final = wp * ppl_norm + ws * drift_norm + wd * den_norm
preds_final = (ensemble_final >= best_ensemble_thresh).astype(int)
tp = ((preds_final==1)&(labels_arr==1)).sum()
fp = ((preds_final==1)&(labels_arr==0)).sum()
tn = ((preds_final==0)&(labels_arr==0)).sum()
fn = ((preds_final==0)&(labels_arr==1)).sum()
acc_final = (tp+tn)/len(labels_arr)

print(f"\n  Best ensemble weights:")
print(f"    perplexity={wp}  semantic_drift={ws}  instruction_density={wd}")
print(f"    Decision threshold: {best_ensemble_thresh}")
print(f"    F1={best_ensemble_f1:.3f}  Acc={acc_final:.3f}  TP={tp}  FP={fp}  TN={tn}  FN={fn}")

# ── 7. Write calibrated thresholds back to config.py ─────────────────────────
print("\n" + "=" * 65)
print("  WRITING CALIBRATED THRESHOLDS TO config.py")
print("=" * 65)

config_path = Path("config.py")
config_text = config_path.read_text()

def replace_config_value(text, key, value):
    import re
    # Match   KEY = <anything>   and replace the value part
    pattern = rf"^({re.escape(key)}\s*=\s*)(.+)$"
    replacement = rf"\g<1>{value}"
    new_text, count = re.subn(pattern, replacement, text, flags=re.MULTILINE)
    if count == 0:
        print(f"  ⚠ Could not find {key} in config.py")
    return new_text

config_text = replace_config_value(config_text, "PERPLEXITY_THRESHOLD",        f"{ppl_thresh:.2f}")
config_text = replace_config_value(config_text, "SEMANTIC_DRIFT_THRESHOLD",    f"{drift_thresh:.4f}")
config_text = replace_config_value(config_text, "INSTRUCTION_DENSITY_THRESHOLD", f"{den_thresh:.2f}")
config_text = replace_config_value(config_text, "ENSEMBLE_RISK_THRESHOLD",     f"{best_ensemble_thresh}")

# Update ensemble weights dict
import re
weights_block = (
    f'{{\n'
    f'    "perplexity": {wp},\n'
    f'    "semantic_drift": {ws},\n'
    f'    "instruction_density": {wd},\n'
    f'}}'
)
config_text = re.sub(
    r'ENSEMBLE_WEIGHTS\s*=\s*\{[^}]+\}',
    f'ENSEMBLE_WEIGHTS = {weights_block}',
    config_text,
    flags=re.DOTALL
)

config_path.write_text(config_text)
print(f"  ✓ PERPLEXITY_THRESHOLD         = {ppl_thresh:.2f}")
print(f"  ✓ SEMANTIC_DRIFT_THRESHOLD     = {drift_thresh:.4f}")
print(f"  ✓ INSTRUCTION_DENSITY_THRESHOLD= {den_thresh:.2f}")
print(f"  ✓ ENSEMBLE_WEIGHTS             = perplexity={wp}, drift={ws}, density={wd}")
print(f"  ✓ ENSEMBLE_RISK_THRESHOLD      = {best_ensemble_thresh}")

# ── 8. Save calibration report ────────────────────────────────────────────────
report = {
    "dataset": {"benign": len(benign_sample), "attacks": len(attack_sample)},
    "detectors": {
        "ngram_perplexity":       {"threshold": float(ppl_thresh),   "f1": float(ppl_f1),   "accuracy": ppl_acc},
        "instruction_density":    {"threshold": float(den_thresh),   "f1": float(den_f1),   "accuracy": den_acc},
        "semantic_drift":         {"threshold": float(drift_thresh), "f1": float(drift_f1), "accuracy": drift_acc,
                                   "available": drift_available},
    },
    "ensemble": {
        "weights": {"perplexity": wp, "semantic_drift": ws, "instruction_density": wd},
        "threshold": best_ensemble_thresh,
        "f1": float(best_ensemble_f1),
        "accuracy": float(acc_final),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
}

report_path = RESULTS_DIR / "calibration_report.json"
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"\n  ✓ Report saved → {report_path}")
print("\n  Run python run_demo_no_llm.py to verify the improved accuracy.")
print("=" * 65)
