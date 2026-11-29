# DeBERTa-v3-base vs. ours_fair -- full 12-fold comparison

All numbers below are **VERIFIED**: computed directly from `results/v3_deberta_base/runs/*.json`,
`results/v3_deberta_base/scores/*.npz`, `results/v3/item3_baselines.json`, `results/v3/ours_fair_baselines.json`,
`results/v3_protectai_zeroshot/item1_protectai.json`, and `results/v4/tfidf_lr_tuned_sweep.json` by
`report_v4/phase3_prep/deberta_base_vs_ours.py`. No number here was hand-typed or carried over from a prior
estimate.

## Step 1 -- verification (before trusting any of the 12 base-model result files)

All 12 folds (4 protocols x 3 seeds) passed both checks:
- `model` field inside the JSON equals `microsoft/deberta-v3-base` exactly (not inferred from filename).
- Stored `train_fingerprint`/`test_fingerprint` match the canonical reference in
  `results/v3/compare/fingerprint_check.json` (the same train/test splits deberta-v3-small and ours_fair
  were evaluated on, confirming a fair comparison).

Full row-by-row detail: `report_v4/phase3_prep/deberta_base_verification.json`.

## Step 2 -- AUROC, mean +/- sd over 3 seeds

| Protocol | TF-IDF+LR (fixed) | ProtectAI (window) | ProtectAI (doc) | DeBERTa-v3-small | DeBERTa-v3-base | Ours (ours_fair) |
|---|---|---|---|---|---|---|
| BIPIA | 0.666+/-0.000 | 0.562+/-0.000 | 0.400+/-0.000 | 0.857+/-0.015 | 0.875+/-0.008 | 0.797+/-0.004 |
| InjecAgent | 0.839+/-0.000 | 0.724+/-0.000 | 0.807+/-0.000 | 0.964+/-0.001 | 0.972+/-0.012 | 0.943+/-0.003 |
| AgentDojo | 0.920+/-0.000 | 0.949+/-0.000 | 0.914+/-0.000 | 0.935+/-0.012 | 0.946+/-0.008 | 0.906+/-0.008 |
| R2 | n/a | 0.562+/-0.000 | 0.400+/-0.000 | 0.983+/-0.002 | 0.992+/-0.005 | 0.971+/-0.001 |

Deployable recall@thr1 and realised FPR@thr1 (mean +/- sd over 3 seeds) for every method/protocol are in
`deberta_base_vs_ours.json` (not duplicated here to keep this table readable).

## Step 3+4 -- paired grouped bootstrap (deberta-v3-base minus ours_fair), Holm-corrected across 8 tests

Same procedure as `compare_v3.py`'s Item D / `make_phase1_tables.py`'s Holm correction (pool each row's
score across the 3 seeds by averaging, 1000 group-resamples, Holm step-down over all 4 protocols x 2
metrics = 8 tests; p-values approximated from bootstrap-CI width via a normal approximation, same stated
limitation as `HOLM_CORRECTION.md`: raw resample draws were not saved).

| Protocol | AUROC diff (base - ours) | 95% CI | Uncorrected verdict | Holm-corrected verdict |
|---|---|---|---|---|
| BIPIA | +0.0857 | [+0.0634, +0.1071] | DeBERTa-base higher | **DeBERTa-base higher** |
| InjecAgent | +0.0381 | [+0.0323, +0.0439] | DeBERTa-base higher | **DeBERTa-base higher** |
| AgentDojo | +0.0404 | [+0.0102, +0.0722] | DeBERTa-base higher | **DeBERTa-base higher** |
| R2 | +0.0232 | [+0.0154, +0.0311] | DeBERTa-base higher | **DeBERTa-base higher** |

Full 8-test Holm table (both AUROC and oracle-recall@5%-FPR diffs): `results/v4/holm_corrected_deberta_base_vs_ours.json`.

### Does moving to the base model change the AUROC conclusion on any protocol?

**Yes, on one protocol: AgentDojo.** With deberta-v3-small, `HOLM_CORRECTION.md` found the AgentDojo
AUROC advantage (point +0.031) did **not** survive the Holm correction (approx. p=0.041 > Holm alpha
0.025 at its rank) -- the one exception flagged in that note. With deberta-v3-base, the AgentDojo AUROC
advantage is larger (point +0.040) and **does** survive Holm correction (approx. p=0.011 < Holm alpha
0.017 at its rank). BIPIA, InjecAgent, and R2 were already significant with the small model and remain
significant with the base model -- no change in conclusion for those three.

**Net effect**: with deberta-v3-base, "DeBERTa is above our detector in AUROC" now holds, after Holm
correction, on **all 4 protocols** (previously 3 of 4 with deberta-v3-small).

## Step 5 -- realised FPR @ the 1%-target threshold, deberta-v3-base

| Protocol | Realised FPR @ thr1 (mean +/- sd, 3 seeds) | Target | Verdict |
|---|---|---|---|
| AgentDojo | 0.107 +/- 0.014 | 0.010 | **far above target** (~10.7x) |
| BIPIA | 0.040 +/- 0.004 | 0.010 | **far above target** (~4.0x) |

This confirms the same pattern already reported for deberta-v3-small (realised FPR well above the 1%
nominal target on these two protocols when the threshold is fit on each seed's own train-derived OOF
clean scores, not on the test set): moving to the larger model does not fix this miscalibration, though
it is not uniformly worse either. AgentDojo's realised FPR @ thr1 is *lower* (better, but still far above
target) with the base model than with deberta-v3-small (0.107+/-0.014 vs. 0.156+/-0.009). BIPIA is
essentially unchanged (0.040+/-0.004 vs. deberta-v3-small's 0.040+/-0.011).
