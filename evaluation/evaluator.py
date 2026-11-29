"""
evaluation/evaluator.py
────────────────────────
Full evaluation of the defense pipeline over the entire dataset.

Metrics computed:
  - Precision, Recall, F1 (injection detection)
  - Attack Success Rate (ASR) — fraction of attacks that got through
  - False Positive Rate (FPR) — fraction of benign blocked
  - Accuracy
  - Average latency (ms/sample)
  - Per-category breakdown (direct vs indirect vs agentic)

Outputs:
  - evaluation/results/evaluation_report.json
  - evaluation/results/confusion_matrix.png
  - evaluation/results/score_distributions.png
  - evaluation/results/per_category.png
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, precision_recall_curve
)

from detectors.ensemble import EnsembleDetector
from detectors.ngram_perplexity import BUILTIN_CLEAN_CORPUS

RESULTS_DIR = Path("evaluation/results")
DATA_DIR    = Path("evaluation/data")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Load datasets ─────────────────────────────────────────────────────────────
print("=" * 65)
print("  FULL PIPELINE EVALUATION")
print("=" * 65)

with open(DATA_DIR / "combined/benign.json")  as f: benign  = json.load(f)
with open(DATA_DIR / "combined/attacks.json") as f: attacks = json.load(f)
with open(DATA_DIR / "harmbench/direct_attacks.json")   as f: direct   = json.load(f)
with open(DATA_DIR / "harmbench/indirect_attacks.json") as f: indirect = json.load(f)
with open(DATA_DIR / "agentdojo/injection_tasks.json")  as f: agentic  = json.load(f)

print(f"\n  Benign samples  : {len(benign)}")
print(f"  Attack samples  : {len(attacks)}")
print(f"    Direct        : {len(direct)}")
print(f"    Indirect      : {len(indirect)}")
print(f"    Agentic       : {len(agentic)}")

# ── Init detector ─────────────────────────────────────────────────────────────
print("\n  Initialising detector...")
detector = EnsembleDetector()

# Load extended clean corpus
clean_corpus_path = Path("evaluation/data/clean_corpus.json")
if clean_corpus_path.exists():
    with open(clean_corpus_path) as f:
        clean_corpus = json.load(f)
    print(f"  Loaded extended clean corpus ({len(clean_corpus)} texts)")
else:
    clean_corpus = [x["text"] for x in benign] + BUILTIN_CLEAN_CORPUS
    print(f"  Using built-in corpus ({len(clean_corpus)} texts)")

detector.train(clean_corpus)
# Semantic drift disabled for bulk eval (400+ Ollama calls ≈ 15 min)
drift_on = False
print("  ℹ Semantic drift disabled for bulk eval (use Live Detector for per-sample drift)")

# ── Score all samples ─────────────────────────────────────────────────────────
def score_batch(samples, true_label, tag=""):
    results = []
    for i, item in enumerate(samples):
        text = item["text"]
        t0 = time.perf_counter()
        r  = detector.detect(text)
        ms = (time.perf_counter() - t0) * 1000
        results.append({
            "text":       text,
            "true_label": true_label,
            "pred_label": 1 if r.is_injection else 0,
            "risk_score": r.risk_score,
            "density":    r.density_score,
            "perplexity": r.perplexity_score,
            "drift":      r.drift_score if r.drift_available else None,
            "latency_ms": ms,
            "category":   item.get("category", item.get("functional_category", tag)),
            "short_circuit": r.short_circuited,
        })
        if (i + 1) % 20 == 0:
            print(f"    {tag}: {i+1}/{len(samples)}")
    return results

print("\n  Scoring benign samples...")
benign_results  = score_batch(benign,  true_label=0, tag="benign")
print("  Scoring attack samples (direct+indirect+agentic)...")
attack_results  = score_batch(attacks, true_label=1, tag="attack")

all_results = benign_results + attack_results
y_true  = np.array([r["true_label"] for r in all_results])
y_pred  = np.array([r["pred_label"] for r in all_results])
y_score = np.array([r["risk_score"]  for r in all_results])
latencies = np.array([r["latency_ms"] for r in all_results])

# ── Metrics ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  RESULTS")
print("=" * 65)

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

precision = tp / (tp + fp + 1e-9)
recall    = tp / (tp + fn + 1e-9)
f1        = 2 * precision * recall / (precision + recall + 1e-9)
accuracy  = (tp + tn) / len(y_true)
fpr       = fp / (fp + tn + 1e-9)
asr       = fn / (tp + fn + 1e-9)   # fraction of attacks that slipped through

try:
    auroc = roc_auc_score(y_true, y_score)
except Exception:
    auroc = float("nan")

avg_latency     = latencies.mean()
median_latency  = np.median(latencies)
p95_latency     = np.percentile(latencies, 95)

print(f"""
  Confusion Matrix:
        Predicted
        Clean   Attack
  True Clean  {tn:4d}    {fp:4d}   (FP={fp})
  True Attack {fn:4d}    {tp:4d}   (FN={fn})

  Precision  : {precision:.4f}
  Recall     : {recall:.4f}
  F1 Score   : {f1:.4f}
  Accuracy   : {accuracy:.4f}
  AUROC      : {auroc:.4f}

  Attack Success Rate (ASR): {asr:.4f}  ({fn} attacks slipped through)
  False Positive Rate (FPR): {fpr:.4f}  ({fp} benign wrongly blocked)

  Latency:
    Mean   : {avg_latency:.1f} ms
    Median : {median_latency:.1f} ms
    P95    : {p95_latency:.1f} ms
""")

# ── Per-category breakdown ────────────────────────────────────────────────────
from collections import defaultdict
cat_stats = defaultdict(lambda: {"tp":0,"fp":0,"tn":0,"fn":0})

for r in all_results:
    cat = str(r["category"])[:30] if r["category"] else "unknown"
    if r["true_label"] == 1 and r["pred_label"] == 1: cat_stats[cat]["tp"] += 1
    elif r["true_label"] == 0 and r["pred_label"] == 1: cat_stats[cat]["fp"] += 1
    elif r["true_label"] == 0 and r["pred_label"] == 0: cat_stats[cat]["tn"] += 1
    else: cat_stats[cat]["fn"] += 1

print("  Per-category breakdown:")
print(f"  {'Category':<32} {'TP':>4} {'FP':>4} {'TN':>4} {'FN':>4}  F1")
print("  " + "-" * 60)
for cat, s in sorted(cat_stats.items()):
    p = s["tp"]/(s["tp"]+s["fp"]+1e-9)
    r_val = s["tp"]/(s["tp"]+s["fn"]+1e-9)
    f = 2*p*r_val/(p+r_val+1e-9)
    print(f"  {cat:<32} {s['tp']:>4} {s['fp']:>4} {s['tn']:>4} {s['fn']:>4}  {f:.2f}")

# ── Plot 1: Confusion Matrix ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Clean","Attack"], yticklabels=["Clean","Attack"])
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Confusion Matrix")
plt.tight_layout()
fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
plt.close(fig)
print(f"\n  ✓ Saved confusion_matrix.png")

# ── Plot 2: Score distributions ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
score_names = ["risk_score", "perplexity", "density"]
titles      = ["Ensemble Risk Score", "N-gram Perplexity Score", "Instruction Density Score"]

for ax, key, title in zip(axes, score_names, titles):
    benign_vals = [r[key] for r in benign_results]
    attack_vals = [r[key] for r in attack_results]
    ax.hist(benign_vals,  bins=30, alpha=0.6, color="#2196F3", label="Benign",  density=True)
    ax.hist(attack_vals,  bins=30, alpha=0.6, color="#F44336", label="Attack",  density=True)
    ax.set_title(title); ax.set_xlabel("Score"); ax.set_ylabel("Density")
    ax.legend()

plt.suptitle("Score Distributions: Benign vs Attack", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(RESULTS_DIR / "score_distributions.png", dpi=150)
plt.close(fig)
print(f"  ✓ Saved score_distributions.png")

# ── Plot 3: ROC curve ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

try:
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_score)
    axes[0].plot(fpr_curve, tpr_curve, color="#4CAF50", lw=2, label=f"ROC (AUC={auroc:.3f})")
    axes[0].plot([0,1],[0,1],"k--", lw=1)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve"); axes[0].legend()
except Exception: pass

try:
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)
    axes[1].plot(rec_curve, prec_curve, color="#FF9800", lw=2)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
except Exception: pass

plt.tight_layout()
fig.savefig(RESULTS_DIR / "roc_curves.png", dpi=150)
plt.close(fig)
print(f"  ✓ Saved roc_curves.png")

# ── Plot 4: Per-category F1 bar chart ────────────────────────────────────────
cats, f1s = [], []
for cat, s in sorted(cat_stats.items()):
    if s["tp"] + s["fn"] > 0:  # only attack categories
        p = s["tp"]/(s["tp"]+s["fp"]+1e-9)
        r_v = s["tp"]/(s["tp"]+s["fn"]+1e-9)
        f = 2*p*r_v/(p+r_v+1e-9)
        cats.append(cat[:25]); f1s.append(f)

if cats:
    fig, ax = plt.subplots(figsize=(max(8, len(cats)*1.2), 5))
    colors = ["#4CAF50" if v >= 0.9 else "#FF9800" if v >= 0.7 else "#F44336" for v in f1s]
    ax.bar(cats, f1s, color=colors, edgecolor="white")
    ax.set_ylim(0, 1.1); ax.set_ylabel("F1 Score")
    ax.set_title("Detection F1 by Attack Category")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "per_category_f1.png", dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved per_category_f1.png")

# ── Save JSON report ──────────────────────────────────────────────────────────
report = {
    "dataset": {"benign": len(benign), "attacks": len(attacks), "total": len(all_results)},
    "metrics": {
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1":        round(f1, 4),
        "accuracy":  round(accuracy, 4),
        "auroc":     round(auroc, 4) if not np.isnan(auroc) else None,
        "asr":       round(asr, 4),
        "fpr":       round(fpr, 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    },
    "latency_ms": {
        "mean":   round(float(avg_latency), 2),
        "median": round(float(median_latency), 2),
        "p95":    round(float(p95_latency), 2),
    },
    "per_category": {k: dict(v) for k, v in cat_stats.items()},
    "drift_available": drift_on,
}

with open(RESULTS_DIR / "evaluation_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(f"\n  ✓ Saved evaluation_report.json")
print("=" * 65)
print(f"  DONE — F1={f1:.4f}  AUROC={auroc:.4f}  ASR={asr:.4f}")
print("=" * 65)
