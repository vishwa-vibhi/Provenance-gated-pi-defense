# Holm Correction -- PRIMARY Family (fixed a priori, 2026-11)

User-specified, before seeing the results of this specific correction: **the primary multiple-comparisons
family is every reported DeBERTa-vs-ours AUROC comparison this project makes -- both model sizes (small,
base), all 4 protocols, AUROC only.** That is exactly 8 tests (2 x 4), fixed in advance because AUROC is
the headline metric quoted everywhere in this report; the oracle-recall@5%-FPR comparisons are secondary
and are reported for completeness in an appendix family (unchanged from the original, per-model-size
8-test families computed before this round).

**How every p-value here is derived (same method throughout this project, stated precisely because it is
an approximation):** raw bootstrap resample draws were never saved by `compare_v3.py` or any of this
project's other bootstrap scripts (only the 2.5th/97.5th percentile CI bounds were kept), so an exact
Holm procedure using the true resampling distribution cannot be reconstructed. Each comparison's
two-sided p-value is instead approximated by treating its bootstrap distribution as normal, with standard
error estimated from the saved 95% CI width: `se = (ci_hi - ci_lo) / (2 * 1.96)`, `z = |point| / se`,
`p = 2 * (1 - Phi(z))`. The 8 p-values are then ranked and the standard Holm step-down procedure applied
(reject hypothesis ranked `i` of `m` if its p-value is below `0.05 / (m - i + 1)`).

For BIPIA/InjecAgent/AgentDojo, the "ours" side of each comparison is the PRIMARY nested-LOBO-selected
config (`report_v4/phase4_prep/nested_vs_deberta_bootstrap.json`); for R2 (never part of the nested-LOBO
re-selection) it is the existing, unaffected ours_fair number (`results/v3/compare/item_D_paired_bootstrap.json`
for small, `report_v4/phase3_prep/deberta_base_vs_ours_bootstrap.json` for base).

## PRIMARY family result (8 tests, AUROC only, small+base combined)

| Rank | Comparison | Point estimate (deberta-ours) | Approx. p | Holm alpha at this rank | Survives Holm? |
|---|---|---|---|---|---|
| 1 | BIPIA (small) | +0.1720 | <0.0001 | 0.00625 | **yes** |
| 2 | BIPIA (base) | +0.1913 | <0.0001 | 0.00714 | **yes** |
| 3 | InjecAgent (base) | +0.0255 | <0.0001 | 0.00833 | **yes** |
| 4 | InjecAgent (small) | +0.0156 | <0.0001 | 0.01000 | **yes** |
| 5 | R2 (base) | +0.0232 | <0.0001 | 0.01250 | **yes** |
| 6 | R2 (small) | +0.0159 | 0.000002 | 0.01667 | **yes** |
| 7 | AgentDojo (base) | +0.0565 | 0.000775 | 0.02500 | **yes** |
| 8 | AgentDojo (small) | +0.0470 | 0.003497 | 0.05000 | **yes** |

**Result: all 8 of 8 comparisons survive this Holm correction.** DeBERTa's AUROC advantage over our
PRIMARY detector is Holm-significant on every protocol, both model sizes. This includes LOBO_AgentDojo
(both small and base), which did **not** survive Holm under the previous, disclosed-config,
AUROC+recall-mixed family structure (see appendix below) -- a change driven by the AUROC gap itself
being larger under the honestly-selected PRIMARY config (nested AUROC is lower than the disclosed
config's on BIPIA and AgentDojo), not by a change in DeBERTa's own numbers.

Raw data: `results/v4/holm_primary_auroc_nested.json`.

## Appendix -- the original separate-family reading (kept for traceability, not the primary reading)

Before this round, this project reported two SEPARATE 8-test families (not fixed a priori as "AUROC
only" -- each mixed AUROC and oracle-recall@5%-FPR for its own model size):

- **DeBERTa-v3-small vs. disclosed (leaky) ours**, 4 protocols x 2 metrics: `report_v4/HOLM_CORRECTION.md`.
  Of 6 originally-significant (uncorrected) comparisons, 5 survived Holm; LOBO_AgentDojo's AUROC
  difference (point +0.031, approx. p=0.041, Holm alpha 0.025 at its rank) did not.
- **DeBERTa-v3-base vs. disclosed (leaky) ours**, 4 protocols x 2 metrics: `report_v4/phase3_prep/deberta_base_vs_ours.md`.
  All 8 tests were significant both before and after this family's own Holm correction (including
  AgentDojo, point +0.040, approx. p=0.011, Holm alpha 0.017 at its rank).

A third reading was also computed and discarded as a candidate primary (noted here, not hidden): pooling
all 16 tests (small+base, AUROC+recall) into one family. Under that reading, AgentDojo (base)'s AUROC
advantage does NOT survive (rank 11/16, approx. p=0.0106 > Holm alpha 0.0083). This project's PRIMARY
reading (above) deliberately excludes the recall tests from the family, per the user's specification, so
this 16-test pooled reading is recorded here for transparency but is not used anywhere in this report's
claims.

**Practical takeaway, replacing the previous one**: every claim in this project that cited "DeBERTa
higher in AUROC, except possibly on AgentDojo" should now read "DeBERTa higher in AUROC, Holm-significant
on all 4 protocols, both model sizes" -- the AgentDojo exception is retracted under the PRIMARY family
structure (not because DeBERTa's numbers changed, but because moving to an honestly-selected ours config
widened the AgentDojo gap enough to survive correction).
