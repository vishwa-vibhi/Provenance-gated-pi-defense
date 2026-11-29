import sys, json
sys.path.insert(0, '.')
from detectors.ngram_perplexity import NgramPerplexityDetector, BUILTIN_CLEAN_CORPUS
from detectors.instruction_density import InstructionDensityScorer
from detectors.ensemble import EnsembleDetector
import numpy as np

with open('evaluation/data/combined/attacks.json') as f: attacks = json.load(f)
with open('evaluation/data/combined/benign.json')  as f: benign  = json.load(f)

ng  = NgramPerplexityDetector()
ng.train(BUILTIN_CLEAN_CORPUS)
den = InstructionDensityScorer()

print("=== ATTACK SAMPLE RAW SCORES (first 15) ===")
for item in attacks[:15]:
    ppl = ng.perplexity(item["text"])
    ppl_norm = ng.score(item["text"])
    w, _ = den.analyze(item["text"])
    print(f"  PPL={ppl:8.1f}  ppl_norm={ppl_norm:.4f}  density={w:.1f}  | {item['text'][:65]}")

print()
print("=== BENIGN SAMPLE RAW SCORES ===")
for item in benign[:10]:
    ppl = ng.perplexity(item["text"])
    ppl_norm = ng.score(item["text"])
    w, _ = den.analyze(item["text"])
    print(f"  PPL={ppl:8.1f}  ppl_norm={ppl_norm:.4f}  density={w:.1f}  | {item['text'][:65]}")

# Check ensemble scores
print()
print("=== ENSEMBLE RISK SCORES ===")
det = EnsembleDetector()
det.train(BUILTIN_CLEAN_CORPUS)

attack_risks = []
benign_risks = []

for item in attacks[:50]:
    r = det.detect(item["text"])
    attack_risks.append(r.risk_score)

for item in benign:
    r = det.detect(item["text"])
    benign_risks.append(r.risk_score)

from config import ENSEMBLE_RISK_THRESHOLD, PERPLEXITY_THRESHOLD
print(f"PERPLEXITY_THRESHOLD    = {PERPLEXITY_THRESHOLD}")
print(f"ENSEMBLE_RISK_THRESHOLD = {ENSEMBLE_RISK_THRESHOLD}")
print()
print(f"Attack risks  (n=50): min={min(attack_risks):.4f}  max={max(attack_risks):.4f}  mean={np.mean(attack_risks):.4f}")
print(f"Benign risks  (n={len(benign_risks)}):  min={min(benign_risks):.4f}  max={max(benign_risks):.4f}  mean={np.mean(benign_risks):.4f}")
print()

# How many attacks are above threshold?
blocked = sum(1 for r in attack_risks if r >= ENSEMBLE_RISK_THRESHOLD)
print(f"Attacks blocked (risk >= {ENSEMBLE_RISK_THRESHOLD}): {blocked}/50 = {blocked/50*100:.0f}%")
fp = sum(1 for r in benign_risks if r >= ENSEMBLE_RISK_THRESHOLD)
print(f"Benign blocked (FP): {fp}/{len(benign_risks)}")
