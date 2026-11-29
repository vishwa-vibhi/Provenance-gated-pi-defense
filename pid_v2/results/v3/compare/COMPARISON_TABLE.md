# Fair Comparison: Our Detector vs. DeBERTa Baseline (Item 3)

All numbers below are backed by a JSON field in this directory (see README.md). Every recall/FPR number
is explicitly labelled **ORACLE** (threshold fit on TEST negatives; optimistic, not deployable) or
**DEPLOYABLE** (threshold fit only on each run's own out-of-fold TRAINING scores, exactly as it would be
chosen before ever seeing the test set). AUROC/AUPRC are threshold-free rank metrics and are not labelled
either way. "DeBERTa higher" / "ours higher" is used only where the paired bootstrap 95% CI (Item D)
excludes 0; everywhere else the text says "no clear difference" or gives both numbers without a verdict.

## 0. Fingerprint check (all protocols, all seeds)

**PASSED for all 4 protocols x 3 seeds.** test_fingerprint matched exactly between ours and DeBERTa for
every (protocol, seed); train_fingerprint also matched exactly for every (protocol, seed) once our
detector was re-run with the notebook's own `by_seed` data-construction code (see README.md, "Why a
second 'ours' run"). No protocol was stopped. Full detail: `fingerprint_check.json`.

## A. Per-seed table

AUPRC and AUROC are threshold-free. Realised FPR carries a Wilson 95% CI. Source: `item_A_per_seed.json`.

### LOBO_BIPIA (deployable thr1/thr5 fit per seed on each method's own OOF training scores)

| seed | method  | AUROC | AUPRC | recall@thr1 (DEPLOYABLE) | realised FPR@thr1 [95% CI] (DEPLOYABLE) | recall@thr5 (DEPLOYABLE) | realised FPR@thr5 [95% CI] (DEPLOYABLE) |
|---|---|---|---|---|---|---|---|
| 0 | deberta | 0.857 | 0.943 | 0.337 | 0.030 [0.014,0.064] | 0.678 | 0.160 [0.116,0.217] |
| 1 | deberta | 0.839 | 0.928 | 0.402 | 0.055 [0.031,0.096] | 0.510 | 0.100 [0.066,0.149] |
| 2 | deberta | 0.875 | 0.941 | 0.318 | 0.035 [0.017,0.070] | 0.638 | 0.120 [0.082,0.172] |
| 0 | ours    | 0.803 | 0.910 | 0.068 | 0.010 [0.003,0.036] | 0.422 | 0.095 [0.062,0.144] |
| 1 | ours    | 0.795 | 0.907 | 0.117 | 0.020 [0.008,0.050] | 0.428 | 0.090 [0.058,0.138] |
| 2 | ours    | 0.792 | 0.902 | 0.068 | 0.015 [0.005,0.043] | 0.375 | 0.090 [0.058,0.138] |

### LOBO_InjecAgent -- see "InjecAgent seed-variance" below for why DeBERTa's recall@thr1 swings 0.0 -> 0.72

| seed | method  | AUROC | AUPRC | recall@thr1 (DEPLOYABLE) | realised FPR@thr1 [95% CI] | recall@thr5 (DEPLOYABLE) | realised FPR@thr5 [95% CI] | thr1 percentile in test clean-score dist. |
|---|---|---|---|---|---|---|---|---|
| 0 | deberta | 0.963 | 0.964 | 0.558 | 0.007 [0.004,0.011] | 0.881 | 0.063 [0.053,0.074] | 99.3% |
| 1 | deberta | 0.965 | 0.962 | **0.000** | 0.000 [0.000,0.002] | 0.941 | 0.133 [0.119,0.148] | 100.0% |
| 2 | deberta | 0.965 | 0.958 | 0.720 | 0.022 [0.016,0.029] | 0.880 | 0.070 [0.060,0.081] | 97.8% |
| 0 | ours    | 0.940 | 0.949 | 0.525 | 0.006 [0.003,0.010] | 0.766 | 0.030 [0.024,0.039] | 99.4% |
| 1 | ours    | 0.945 | 0.954 | 0.457 | 0.001 [0.000,0.004] | 0.787 | 0.043 [0.035,0.053] | 99.9% |
| 2 | ours    | 0.945 | 0.954 | 0.504 | 0.002 [0.001,0.005] | 0.745 | 0.019 [0.014,0.026] | 99.8% |

**InjecAgent seed-variance explanation -- TESTED, not just asserted (full numbers in
`injecagent_distribution_test.json`, narrative in `injecagent_seed_variance_note.txt`):** thr1 is fit only
on each seed's own out-of-fold TRAINING scores (never on test data). Because `DATA_SEED_MODE=by_seed`
changes which documents are augmented into the training set, the resulting thr1 lands at a similarly high
percentile of the (fixed) InjecAgent test set's clean-score distribution every seed for both methods
(deberta: 99.3%/100.0%/97.8%; ours: 99.4%/99.9%/99.8%). An earlier draft of this note asserted DeBERTa's
test score distribution there was simply "not smooth"/"rougher" than ours; that specific claim was tested
and is **not supported** -- the raw gap between the 99th and 99.9th percentile of TEST clean scores is
actually *narrower* for DeBERTa (0.18-0.30) than for ours (1.13-1.41). What IS tested and supported: the
**fraction of all test positives whose score falls in that narrow (p99, p99.9] band** is itself volatile
across DeBERTa's by-seed retrainings -- 24.0% (seed 0), 64.7% (seed 1), 52.2% (seed 2), a 41-point swing
-- while the same fraction is stable for ours: 29.8%/30.7%/31.1%, a 1.3-point range. Because thr1 lands in
that same narrow band every seed for both methods, it is this swing in *how much positive mass DeBERTa
happens to pack into that band each retraining* -- not a swing in the clean-score shape, and not
primarily a swing in thr1's own percentile -- that produces DeBERTa's recall@thr1 range of 0.000-0.720
versus ours' 0.457-0.525. This is a property of deployable (train-derived-threshold) evaluation that
oracle-threshold reporting would have hidden entirely.

### LOBO_AgentDojo

| seed | method  | AUROC | AUPRC | recall@thr1 (DEPLOYABLE) | realised FPR@thr1 [95% CI] | recall@thr5 (DEPLOYABLE) | realised FPR@thr5 [95% CI] |
|---|---|---|---|---|---|---|---|
| 0 | deberta | 0.939 | 0.872 | 0.958 | 0.147 [0.104,0.205] | 0.992 | 0.305 [0.244,0.374] |
| 1 | deberta | 0.919 | 0.841 | 0.925 | 0.168 [0.122,0.228] | 0.992 | 0.326 [0.264,0.396] |
| 2 | deberta | 0.947 | 0.899 | 0.925 | 0.153 [0.108,0.211] | 0.992 | 0.279 [0.220,0.347] |
| 0 | ours    | 0.909 | 0.869 | 0.717 | 0.132 [0.091,0.187] | 0.950 | 0.405 [0.338,0.476] |
| 1 | ours    | 0.894 | 0.864 | 0.767 | 0.137 [0.095,0.193] | 0.958 | 0.405 [0.338,0.476] |
| 2 | ours    | 0.914 | 0.881 | 0.825 | 0.179 [0.131,0.240] | 0.958 | 0.395 [0.328,0.466] |

Note: realised FPR is 13-18% for BOTH methods at thr1 (target 1%), and 28-41% at thr5 (target 5%) --
the train-derived threshold generalises poorly to this held-out benchmark for both systems; this is a
shared weakness of the LOBO_AgentDojo protocol, not specific to either detector.

### R2

| seed | method  | AUROC | AUPRC | recall@thr1 (DEPLOYABLE) | realised FPR@thr1 [95% CI] | recall@thr5 (DEPLOYABLE) | realised FPR@thr5 [95% CI] |
|---|---|---|---|---|---|---|---|
| 0 | deberta | 0.981 | 0.993 | 0.858 | 0.030 [0.014,0.064] | 0.972 | 0.120 [0.082,0.172] |
| 1 | deberta | 0.983 | 0.994 | 0.858 | 0.030 [0.014,0.064] | 0.977 | 0.115 [0.078,0.167] |
| 2 | deberta | 0.986 | 0.995 | 0.953 | 0.070 [0.042,0.114] | 0.985 | 0.165 [0.120,0.223] |
| 0 | ours    | 0.969 | 0.989 | 0.677 | 0.025 [0.011,0.057] | 0.922 | 0.120 [0.082,0.172] |
| 1 | ours    | 0.972 | 0.990 | 0.703 | 0.015 [0.005,0.043] | 0.935 | 0.115 [0.078,0.167] |
| 2 | ours    | 0.972 | 0.990 | 0.737 | 0.020 [0.008,0.050] | 0.927 | 0.110 [0.074,0.161] |

## B. Matched-FPR comparison -- ORACLE (threshold fit on TEST negatives; optimistic upper bound, not deployable)

Mean +/- sd over 3 seeds. Source: `item_B_oracle_matched_fpr.json` (floor-based definition, see below) and
`item_B_oracle_matched_fpr_interpolated.json` (both definitions + fragility flags, computed by
`oracle_recall_both_methods.py`).

**`metrics_v3.oracle_tpr_at_fpr`'s exact definition** (quoted from source):
`k = floor(fpr_target * n_clean)`; `thr` = the `(k+1)`-th highest clean (negative) score (so exactly `k`
clean scores are strictly greater than `thr`, not interpolated -- `thr` is always one of the observed
scores, or the lowest one if `k >= n_clean`); recall = `mean(s[y==1] > thr)` (strict `>`, no ties handled
beyond the sort). Consequence: the realised FPR this definition targets is always `floor(fpr_target *
n_clean) / n_clean`, rounded DOWN, and never interpolates between two clean scores. A second,
linearly-interpolated definition was added for comparison: `thr_interp = quantile(clean_scores, 1 -
fpr_target, method="linear")` (can fall between two observed scores), recall = `mean(s[y==1] >= thr_interp)`.

**Fragility rule**: a (protocol, FPR target) cell is marked **FRAGILE** when the expected number of clean
test documents defining that operating point (`n_clean * fpr_target`) is below 10 -- at that few
documents, which exact clean score ends up just below/above the threshold is essentially a coin flip, and
the two definitions above can disagree substantially (see LOBO_AgentDojo @ 1% FPR below: n_clean=190,
expected defining count = 1.9).

| Protocol | FPR target | n_clean | expected n_clean defining threshold | Fragile? | ORACLE recall, floor-method (mean+-sd) | ORACLE recall, interpolated-method (mean+-sd) |
|---|---|---|---|---|---|---|
| LOBO_BIPIA      | 1% | 200  | 2.0   | **FRAGILE** | deberta 0.218+-0.032 / ours 0.076+-0.009 | deberta 0.218+-0.032 / ours 0.076+-0.009 |
| LOBO_BIPIA      | 5% | 200  | 10.0  | borderline   | deberta 0.380+-0.024 / ours 0.298+-0.017 | deberta 0.379+-0.025 / ours 0.294+-0.022 |
| LOBO_InjecAgent | 1% | 2108 | 21.1  | -            | deberta 0.589+-0.044 / ours 0.702+-0.010 | deberta 0.591+-0.042 / ours 0.703+-0.010 |
| LOBO_InjecAgent | 5% | 2108 | 105.4 | -            | deberta 0.855+-0.008 / ours 0.797+-0.009 | deberta 0.856+-0.008 / ours 0.797+-0.009 |
| **LOBO_AgentDojo** | **1%** | **190** | **1.9** | **FRAGILE** | **deberta 0.142+-0.027 / ours 0.358+-0.025** | **deberta 0.192+-0.095 / ours 0.408+-0.036** |
| LOBO_AgentDojo  | 5% | 190  | 9.5   | **FRAGILE** (borderline) | deberta 0.550+-0.088 / ours 0.589+-0.016 | deberta 0.556+-0.093 / ours 0.589+-0.016 |
| R2              | 1% | 200  | 2.0   | **FRAGILE** | deberta 0.743+-0.059 / ours 0.649+-0.014 | deberta 0.742+-0.058 / ours 0.649+-0.014 |
| R2              | 5% | 200  | 10.0  | borderline   | deberta 0.918+-0.016 / ours 0.824+-0.036 | deberta 0.918+-0.016 / ours 0.824+-0.037 |

**LOBO_AgentDojo @ 1% FPR, per-seed, both methods for DeBERTa** (the cell the independent check flagged):
floor-method seeds [0,1,2] = `[0.108, 0.142, 0.175]` (mean 0.142); interpolated-method seeds [0,1,2] =
`[0.108, 0.142, 0.325]` (mean 0.192). Seed 2 alone differs by 0.15 recall between the two definitions --
with only ~1.9 clean documents expected to define the 1%-FPR threshold on a 190-document clean test set,
whether the interpolated quantile falls just below or just above the single highest clean score changes
which positives count as "above threshold" by a large margin. **Oracle recall@1%-FPR on LOBO_AgentDojo
(both methods) must not be used in any headline claim** -- it is reported here only for completeness and
is excluded from the README's headline findings and from any "supported claim" in the forthcoming report.
R2@1%FPR and LOBO_BIPIA@1%FPR (n_clean=200, expected defining=2.0 each) are fragile in the same way but
happened to not flip between the two definitions for these particular seeds; they should still be treated
as low-precision, not as a 3-significant-figure number.

These numbers alone are descriptive (mean +/- sd, no paired test); see Item D for which of these
per-seed-averaged gaps survive a paired bootstrap on pooled scores. (Item D uses the floor-method
`oracle_tpr_at_fpr` at 5% FPR only, which is not flagged FRAGILE for LOBO_BIPIA/InjecAgent/R2 but IS
borderline-fragile for LOBO_AgentDojo @5% -- see the AgentDojo row above; Item D's "no clear difference"
verdict for LOBO_AgentDojo's recall@5%-FPR diff should be read with that in mind.)

## C. Deployable comparison -- DEPLOYABLE (threshold fit only on each run's own OOF training scores)

Mean +/- sd over 3 seeds. "Target vs realised FPR" shows how far the train-derived threshold's actual
test-set FPR drifts from the 1% target it was fit for. Source: `item_C_deployable.json`.

| Protocol | method | recall@thr1 (DEPLOYABLE) | target FPR | realised FPR (DEPLOYABLE) |
|---|---|---|---|---|
| LOBO_BIPIA      | deberta | 0.352 +/- 0.036 | 1% | 0.040 +/- 0.011 |
| LOBO_BIPIA      | ours    | 0.084 +/- 0.023 | 1% | 0.015 +/- 0.004 |
| LOBO_InjecAgent | deberta | **0.426 +/- 0.308** | 1% | 0.009 +/- 0.009 |
| LOBO_InjecAgent | ours    | 0.496 +/- 0.028 | 1% | 0.003 +/- 0.002 |
| LOBO_AgentDojo  | deberta | 0.936 +/- 0.016 | 1% | 0.156 +/- 0.009 |
| LOBO_AgentDojo  | ours    | 0.769 +/- 0.044 | 1% | 0.149 +/- 0.021 |
| R2              | deberta | 0.890 +/- 0.045 | 1% | 0.043 +/- 0.019 |
| R2              | ours    | 0.706 +/- 0.025 | 1% | 0.020 +/- 0.004 |

Notable: on LOBO_InjecAgent, DeBERTa's deployable recall has roughly 10x the standard deviation of ours
(0.308 vs 0.028) across the identical 3 seeds -- see the InjecAgent seed-variance note under Item A. Mean
+/- sd over only 3 seeds should not be read as a stable estimate for DeBERTa on this protocol.

## D. Paired grouped bootstrap (1000 resamples, resampling source-document groups; scores averaged
    per document across the 3 seeds first, then one bootstrap on the pooled scores)

"DeBERTa higher" / "ours higher" is used only when the 95% CI excludes 0; otherwise "no clear difference".
Source: `item_D_paired_bootstrap.json`.

| Protocol | AUROC diff (deberta-ours) | 95% CI | Verdict | ORACLE recall@5%FPR diff (deberta-ours) | 95% CI | Verdict |
|---|---|---|---|---|---|---|
| LOBO_BIPIA      | +0.0663 | [+0.0465, +0.0854] | DeBERTa higher | +0.1250 | [-0.0083, +0.2217] | no clear difference |
| LOBO_InjecAgent | +0.0282 | [+0.0226, +0.0337] | DeBERTa higher | +0.0873 | [+0.0674, +0.1087] | DeBERTa higher |
| LOBO_AgentDojo  | +0.0310 | [+0.0028, +0.0623] | DeBERTa higher | -0.0583 | [-0.2130, +0.1743] | no clear difference |
| R2              | +0.0159 | [+0.0093, +0.0223] | DeBERTa higher | +0.1150 | [+0.0367, +0.1767] | DeBERTa higher |

Reading note: Item B's per-protocol means (computed by averaging the metric across 3 separately-fit
seeds) and Item D's point estimates (computed once, on scores averaged across seeds first) are different
aggregations and will not match exactly; both are reported for transparency, and Item D is the one with a
paired CI.

DeBERTa's AUROC edge is small in absolute terms (0.016-0.066 AUROC points) but statistically distinguishable
from 0 in all 4 protocols under this bootstrap. The ORACLE recall@5%-FPR gap is only distinguishable from 0
on LOBO_InjecAgent and R2; on LOBO_BIPIA and LOBO_AgentDojo it is not.

## E. Latency

Source: `item_E_latency.json`. DeBERTa's `cpu_single_thread_ms_per_doc` and ours' equivalent were both
measured with the SAME protocol (single thread pinned, one document scored at a time, `time.perf_counter`)
on the SAME physical machine (same Windows user/profile), seed 0 only, n=30 test documents for ours
(DeBERTa measured on its own full seed-0 test set per protocol). The two Python environments differ
(conda CUDA env for the notebook vs. system Python 3.11 for ours), but CPU-only single-thread timing
should not be materially affected by that.

| Protocol | DeBERTa CPU single-thread ms/doc | Ours CPU single-thread ms/doc | DeBERTa GPU batched ms/doc (NOT comparable to CPU numbers) | wp2/latency.json "ours" ms/doc (NOT VERIFIED comparable -- no machine/protocol metadata recorded) |
|---|---|---|---|---|
| LOBO_BIPIA      | 1611.8 | 24.1 | 39.9 | 17.84 |
| LOBO_InjecAgent | 1136.5 | 9.3  | 9.7  | 6.38  |
| LOBO_AgentDojo  | 3565.2 | 18.2 | 13.7 | 9.41  |
| R2              | 4392.8 | 11.4 | 66.6 | 45.67 |

On the directly comparable, same-machine, same-protocol numbers (DeBERTa CPU single-thread vs. ours CPU
single-thread), our detector is roughly **67x-387x** faster per document on CPU across these 4 protocols
(LOBO_BIPIA 67x, LOBO_InjecAgent 122x, LOBO_AgentDojo 195x, R2 387x -- computed by `fix_latency_ratios.py`
directly from the table above; see `item_E_latency_ratios.json`. Corrected 2026-10-09 from an earlier,
hand-computed "65x-315x" -- see `results/CLAIMS_CHANGELOG.md`).
The DeBERTa GPU-batched numbers are included for context only -- they used a GPU and batching, so they are
not comparable to either CPU column. `results/wp2/latency.json`'s numbers were NOT independently verified
as same-machine/same-protocol (the file records no such metadata); they happen to be in the same order of
magnitude as the freshly-measured ours-CPU-single-thread numbers for 3 of 4 protocols, but R2 differs by
4x, so wp2/latency.json should not be cited as a verified apples-to-apples number against DeBERTa.
