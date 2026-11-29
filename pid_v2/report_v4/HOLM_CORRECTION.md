# Multiple-Comparisons Note: Holm-Corrected Reading of the Paired Bootstrap

`results/v3/compare/item_D_paired_bootstrap.json` reports 8 separate 95% confidence intervals (4
protocols x 2 metrics: AUROC difference and ORACLE recall-at-5%-FPR difference, DeBERTa minus ours) with
no correction for testing 8 hypotheses at once. At an uncorrected 5% level, the chance of at least one
false "excludes zero" among 8 independent tests, even if every true effect were exactly zero, is
`1 - 0.95^8 ≈ 34%`. This note adds a Holm-Bonferroni-corrected reading, computed from the **existing**
bootstrap output (no new 1000-resample bootstrap was run) in `report_v4/make_phase1_tables.py`, output in
`results/v4/holm_corrected_paired_bootstrap.csv`.

**Method, stated precisely because it is an approximation**: the raw per-resample bootstrap draws were
not saved by `compare_v3.py` (only the 2.5th/97.5th percentiles were kept), so an exact Holm procedure
using the true resampling distribution cannot be reconstructed from the saved files. This note instead
approximates each comparison's two-sided p-value by treating its bootstrap distribution as normal, with
standard error estimated from the saved 95% CI width (`se = (ci_hi - ci_lo) / (2*1.96)`), then ranks all 8
p-values and applies the standard Holm step-down procedure (reject hypothesis ranked `i` of `m` if its
p-value is below `0.05 / (m - i + 1)`). This is stated as an approximation, not a re-run of the exact
test; it can disagree in edge cases with the original CI-inclusion test for comparisons whose bootstrap
distribution is visibly skewed (one such case is noted below).

| Rank | Comparison | Point estimate | Approx. p (normal approx.) | Holm alpha at this rank | Original CI excludes 0? | Survives Holm? |
|---|---|---|---|---|---|---|
| 1 | LOBO_InjecAgent AUROC diff | +0.0282 | <0.0001 | 0.00625 | yes | **yes** |
| 2 | LOBO_InjecAgent recall@5%FPR diff | +0.0873 | <0.0001 | 0.00714 | yes | **yes** |
| 3 | LOBO_BIPIA AUROC diff | +0.0663 | <0.0001 | 0.00833 | yes | **yes** |
| 4 | R2 AUROC diff | +0.0159 | 0.00128 | 0.01 | yes | **yes** |
| 5 | R2 recall@5%FPR diff | +0.1150 | 0.00128 | 0.0125 | yes | **yes** |
| 6 | LOBO_BIPIA recall@5%FPR diff | +0.1250 | 0.0331 | 0.01667 | **no** (CI included 0) | no |
| 7 | LOBO_AgentDojo AUROC diff | +0.0310 | 0.0412 | 0.025 | yes | **NO** |
| 8 | LOBO_AgentDojo recall@5%FPR diff | −0.0583 | 0.5549 | 0.05 | no | no |

**Reading**: of the 6 comparisons that were "excludes zero" (statistically distinguishable from 0) under
the original, uncorrected 95% CI, **5 survive** a Holm correction for testing all 8 at once. One does
not: the **LOBO_AgentDojo AUROC difference** (point estimate +0.031, approximate p=0.041, Holm threshold
at its rank 0.025) should be read as **not clearly distinguishable from zero after adjusting for
multiple comparisons**, even though it was reported as significant under the uncorrected single-test
reading everywhere else in this project. The two comparisons that were already "no clear difference"
under the original CI test (rank 6 and rank 8 above) remain non-significant under Holm; rank 6's
approximate p-value (0.033) is below the uncorrected 0.05 threshold despite its CI including zero — this
is the one case flagged above where the normal approximation disagrees with the exact CI-inclusion test,
consistent with that comparison's bootstrap distribution being visibly asymmetric around its point
estimate (CI [-0.0083, +0.2217] is not centred on the point estimate +0.125); it does not change this
comparison's Holm verdict either way (it fails Holm under both readings).

**Practical takeaway**: every claim in `report_v3/REPORT_v3.md` that cites "DeBERTa higher" for
LOBO_AgentDojo's AUROC specifically (Section 6.2.3, the claims table) should be read with this
qualification — under a correction for the 8 simultaneous comparisons this project ran, that one
specific result is not distinguishable from noise. The InjecAgent, BIPIA, and R2 AUROC results, and the
InjecAgent/R2 recall results, are unaffected and survive the correction.
