"""
injecagent_distribution_test.py -- Part 1, fix 3: test, rather than assert, the "smoother score
distribution" explanation for why DeBERTa's deployable recall@thr1 on LOBO_InjecAgent swings from
0.000 (seed 1) to 0.720 (seed 2) while ours stays in [0.457, 0.525].

For each method x seed, computes directly from the saved score arrays (no attack text involved):
  (a) thr1 (train-derived; already stored in each .npz)
  (b) thr1's percentile within the TEST clean-score distribution
  (c) number of TEST positives strictly above thr1 (i.e. tp at thr1)
  (d) the gap between the 99th and 99.9th percentile of TEST clean scores (a direct, symmetric measure
      of how "spread out" or "clustered" the clean scores are in the region thr1 has to land in to avoid
      a large recall swing)
  (e) for 'ours' only (DeBERTa's raw out-of-fold TRAINING scores were never saved by the notebook --
      only the resulting thr1/thr5 quantiles were written to runs/*.json; recomputing them for DeBERTa
      would require re-training, which this task's ground rules do not require, so (e) is reported only
      for 'ours', and this limitation is stated explicitly rather than silently skipped): the two
      out-of-fold clean TRAINING scores that numpy's linear quantile interpolates between to produce
      thr1, and how many training documents fall within the same gap.
"""
import os, sys, json, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS
from build_ours_v3fair import get_data, mk
from sklearn.model_selection import GroupKFold

V3 = RESULTS / "v3"
SCORES = V3 / "scores"
OUT = V3 / "compare"
PROTO = "LOBO_InjecAgent"
SEEDS = [0, 1, 2]


def load_npz(method, seed):
    prefix = "deberta" if method == "deberta" else "ours_fair"
    d = np.load(str(SCORES / f"{prefix}_{PROTO}_seed{seed}.npz"), allow_pickle=True)
    return d["y"].astype(int), d["score"].astype(float), float(d["thr1"])


def oof_clean_scores(seed):
    """Recompute our detector's out-of-fold TRAINING scores for LOBO_InjecAgent, seed (by_seed data)."""
    train, _ = get_data(PROTO, seed)
    g = np.array([r["group"] for r in train])
    y = np.array([r["label"] for r in train])
    o = np.zeros(len(train))
    for a, b in GroupKFold(3).split(train, groups=g):
        o[b] = mk().fit([train[i] for i in a]).score_rows([train[i] for i in b])
    return np.sort(o[y == 0])


results = {"protocol": PROTO, "per_method_seed": {}}
print(f"=== {PROTO}: (a)-(d) for both methods, (e) for ours only ===\n")
for method in ("deberta", "ours"):
    results["per_method_seed"][method] = {}
    for seed in SEEDS:
        y, s, thr1 = load_npz(method, seed)
        clean = np.sort(s[y == 0])
        n_clean = len(clean)
        pct_thr1 = float(np.searchsorted(clean, thr1) / n_clean)
        n_pos_above = int((s[y == 1] > thr1).sum())
        n_pos_total = int((y == 1).sum())
        p99 = float(np.quantile(clean, 0.99))
        p999 = float(np.quantile(clean, 0.999))
        gap_99_999 = p999 - p99
        pos_scores = s[y == 1]
        n_pos_above_p99 = int((pos_scores > p99).sum())
        n_pos_above_p999 = int((pos_scores > p999).sum())
        n_pos_in_band_p99_p999 = n_pos_above_p99 - n_pos_above_p999
        row = dict(thr1=thr1, pct_thr1_in_test_clean=pct_thr1,
                   n_test_pos_above_thr1=n_pos_above, n_test_pos_total=n_pos_total,
                   recall_at_thr1=n_pos_above / max(n_pos_total, 1),
                   test_clean_p99=p99, test_clean_p999=p999,
                   test_clean_gap_p99_to_p999=gap_99_999, n_clean_test=n_clean,
                   frac_pos_above_p99=n_pos_above_p99 / max(n_pos_total, 1),
                   frac_pos_above_p999=n_pos_above_p999 / max(n_pos_total, 1),
                   frac_pos_in_band_p99_to_p999=n_pos_in_band_p99_p999 / max(n_pos_total, 1))
        print(f"{method:8s} seed={seed}  thr1={thr1:8.3f}  pct_in_test_clean={pct_thr1:.3%}  "
              f"pos_above={n_pos_above}/{n_pos_total} (recall={row['recall_at_thr1']:.3f})  "
              f"test_clean[p99,p99.9]=[{p99:.3f},{p999:.3f}] gap={gap_99_999:.3f}  "
              f"frac_pos_above_p99={row['frac_pos_above_p99']:.3f}  "
              f"frac_pos_in_(p99,p99.9]={row['frac_pos_in_band_p99_to_p999']:.3f}")
        if method == "ours":
            oof_clean = oof_clean_scores(seed)
            n_clean_train = len(oof_clean)
            # replicate numpy's linear-interpolation quantile neighbours at q=0.99
            q = 0.99
            pos = q * (n_clean_train - 1)
            lo_idx, hi_idx = int(np.floor(pos)), int(np.ceil(pos))
            lo_val, hi_val = float(oof_clean[lo_idx]), float(oof_clean[hi_idx])
            frac = pos - lo_idx
            thr1_check = lo_val + frac * (hi_val - lo_val)
            # how many training clean docs fall within [lo_val, hi_val] (the interpolation gap)
            n_in_gap = int(((oof_clean >= lo_val) & (oof_clean <= hi_val)).sum())
            row.update(n_clean_train_oof=n_clean_train,
                       interp_neighbour_lo=lo_val, interp_neighbour_hi=hi_val,
                       interp_neighbour_gap=hi_val - lo_val,
                       thr1_recomputed_check=thr1_check,
                       n_train_clean_docs_in_interp_gap=n_in_gap)
            print(f"           OOF train clean n={n_clean_train}  interp neighbours=[{lo_val:.3f},{hi_val:.3f}] "
                  f"gap={hi_val-lo_val:.4f}  thr1 recomputed={thr1_check:.3f} (stored={thr1:.3f})  "
                  f"n_train_clean_docs_in_that_gap={n_in_gap}")
        else:
            row.update(n_clean_train_oof=None,
                       note="DeBERTa's raw OOF training scores were not saved by the notebook "
                             "(only thr1/thr5 were recorded); item (e) cannot be computed for DeBERTa "
                             "without re-training, which was not done for this check.")
        results["per_method_seed"][method][seed] = row
    print()

with open(str(OUT / "injecagent_distribution_test.json"), "w") as f:
    json.dump(results, f, indent=2, default=float)
print("Saved results/v3/compare/injecagent_distribution_test.json")
