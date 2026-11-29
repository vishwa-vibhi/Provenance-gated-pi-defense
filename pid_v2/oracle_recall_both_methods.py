"""
oracle_recall_both_methods.py -- Part 1, fix 2.

metrics_v3.oracle_tpr_at_fpr's EXACT definition (read from source, quoted here verbatim):

    def oracle_tpr_at_fpr(y, s, fpr_target):
        y = np.asarray(y); s = np.asarray(s)
        neg = np.sort(s[y == 0])
        if len(neg) == 0: return float("nan")
        k = int(np.floor(fpr_target * len(neg)))
        thr = neg[-(k + 1)] if k < len(neg) else neg[0]
        return float(((s > thr) & (y == 1)).sum() / max((y == 1).sum(), 1))

- k = floor(fpr_target * n_neg)  -- FLOOR, not round or ceil.
- thr = the (k+1)-th highest clean (negative) score, i.e. exactly k negatives are strictly greater than thr.
- Comparison is STRICT ">" for both the realised negatives count (implicitly, via the choice of thr) and
  for counting positives above thr.
- No interpolation: thr is always one of the observed clean scores (or neg[0] if k>=n_neg). No tie-breaking
  rule beyond "the k+1-th value in the sorted array" -- if several clean scores are equal to neg[-(k+1)],
  the realised FPR can be below k/n_neg (because ties do not count as "strictly greater").
- Consequence: realised FPR is always a multiple of 1/n_neg, rounded DOWN from fpr_target. For AgentDojo
  (n_neg=190) at fpr_target=0.01: k=floor(1.9)=1, so exactly 1 of 190 clean docs (0.53% realised FPR, not
  1%) is above threshold, regardless of how close a 2nd clean score is to the 1st.

This script adds a SECOND, linearly-interpolated definition for comparison:

    thr_interp = numpy.quantile(neg, 1 - fpr_target, method="linear")   # may fall BETWEEN two observed scores
    recall_interp = mean(s[y==1] >= thr_interp)
    realised_fpr_interp = mean(neg >= thr_interp)

This is the common "quantile of the negative-score distribution" oracle definition. It usually lands
strictly between two particular clean scores (BIPIA/AgentDojo/R2 have few clean test docs at 1% FPR), so a
one-document change anywhere below the 99th percentile can shift thr_interp and hence recall_interp a lot.

Both are computed for every (protocol, method, seed, fpr_target) and marked FRAGILE when the expected
number of clean documents defining the operating point (n_clean * fpr_target) is below 10.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS
from metrics_v3 import oracle_tpr_at_fpr

V3 = RESULTS / "v3"
SCORES = V3 / "scores"
OUT = V3 / "compare"

PROTOCOLS = ["LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo", "R2"]
SEEDS = [0, 1, 2]
FPR_TARGETS = [0.01, 0.05]
FRAGILE_THRESHOLD_N_NEG = 10  # expected number of clean docs defining the operating point


def oracle_tpr_at_fpr_interp(y, s, fpr_target):
    y = np.asarray(y); s = np.asarray(s)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        return float("nan"), float("nan"), float("nan")
    thr = float(np.quantile(neg, 1.0 - fpr_target, method="linear"))
    recall = float((s[y == 1] >= thr).mean()) if (y == 1).any() else float("nan")
    realised_fpr = float((neg >= thr).mean())
    return recall, realised_fpr, thr


def load_npz(method, protocol, seed):
    prefix = "deberta" if method == "deberta" else "ours_fair"
    p = SCORES / f"{prefix}_{protocol}_seed{seed}.npz"
    d = np.load(str(p), allow_pickle=True)
    return d["y"].astype(int), d["score"].astype(float)


results = {}
print(f"{'protocol':16s} {'method':8s} {'fpr':5s} n_neg  n_neg*fpr  fragile?  "
      f"floor-method(mean+-sd)   interp-method(mean+-sd)   per-seed-floor         per-seed-interp")
for proto in PROTOCOLS:
    results[proto] = {}
    for method in ("deberta", "ours"):
        results[proto][method] = {}
        for fpr_target in FPR_TARGETS:
            floor_vals, interp_vals, n_negs = [], [], []
            for seed in SEEDS:
                y, s = load_npz(method, proto, seed)
                n_neg = int((y == 0).sum())
                n_negs.append(n_neg)
                r_floor = oracle_tpr_at_fpr(y, s, fpr_target)
                r_interp, fpr_interp, thr_interp = oracle_tpr_at_fpr_interp(y, s, fpr_target)
                floor_vals.append(r_floor)
                interp_vals.append(r_interp)
            n_neg = n_negs[0]
            expected_n_defining = n_neg * fpr_target
            fragile = expected_n_defining < FRAGILE_THRESHOLD_N_NEG
            key = f"fpr{int(fpr_target*100)}"
            results[proto][method][key] = dict(
                fpr_target=fpr_target, n_clean=n_neg,
                expected_n_clean_defining_threshold=expected_n_defining,
                fragile=bool(fragile),
                floor_method_recall_mean=float(np.mean(floor_vals)),
                floor_method_recall_sd=float(np.std(floor_vals)),
                floor_method_recall_per_seed=[float(x) for x in floor_vals],
                interp_method_recall_mean=float(np.mean(interp_vals)),
                interp_method_recall_sd=float(np.std(interp_vals)),
                interp_method_recall_per_seed=[float(x) for x in interp_vals],
            )
            print(f"{proto:16s} {method:8s} {fpr_target:<5.2f} {n_neg:<6d} {expected_n_defining:<9.2f} "
                  f"{'FRAGILE' if fragile else '-':8s}  "
                  f"{np.mean(floor_vals):.3f}+-{np.std(floor_vals):.3f}         "
                  f"{np.mean(interp_vals):.3f}+-{np.std(interp_vals):.3f}         "
                  f"{[round(x,3) for x in floor_vals]}  {[round(x,3) for x in interp_vals]}")

with open(str(OUT / "item_B_oracle_matched_fpr_interpolated.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved results/v3/compare/item_B_oracle_matched_fpr_interpolated.json")
print(f"\nFragile cells (expected n_clean defining threshold < {FRAGILE_THRESHOLD_N_NEG}):")
for proto in PROTOCOLS:
    for method in ("deberta", "ours"):
        for key, v in results[proto][method].items():
            if v["fragile"]:
                print(f"  {proto} {method} {key}: n_clean={v['n_clean']} "
                      f"expected_defining={v['expected_n_clean_defining_threshold']:.2f}  "
                      f"floor_recall={v['floor_method_recall_mean']:.3f}  "
                      f"interp_recall={v['interp_method_recall_mean']:.3f}")
