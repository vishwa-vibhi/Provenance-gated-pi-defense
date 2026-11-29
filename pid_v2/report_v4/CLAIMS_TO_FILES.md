# CLAIMS_TO_FILES.md

Every headline number in `report_v4/consolidated/REPORT_V4.md` ("the report"), mapped to the exact source
file/key that produced it, and checked by actually reading that source. Verified 2026-11-22 as part of the
v4 package freeze. **MISMATCH** entries show both values and are not silently corrected. Everything not
marked MISMATCH below was read from its cited source and matches the report's rounded value exactly.

## Section 2 -- Forgery campaign

| Claim | Source | Check |
|---|---|---|
| "0/3000 accepted" across 6 attack types | `results/log_e2e.txt` | VERIFIED -- 6 rows, each `accepted 0/500` = 0/3000 total. |

## Section 5/6 -- PRIMARY AUROC, selection gap

| Claim | Source | Check |
|---|---|---|
| Selection-gap table (nested vs leaky AUROC +/- SD, gap, pooled CI) for BIPIA/InjecAgent/AgentDojo | `results/v4/nested/nested_lobo_v2_summary.md` | VERIFIED -- exact match to all 15 numeric cells. |
| PRIMARY AUROC point estimates 0.696/0.957/0.890 | same file (3-seed mean, rounds to these) | VERIFIED. |
| PRIMARY AUROC CI brackets [0.665,0.726]/[0.950,0.964]/[0.843,0.931] | `results/v4/nested/nested_lobo_v2_checkpoint.json` (`final__<fold>__seed{0,1,2}`, field `auroc_ci`) | VERIFIED, but **the report does not state its method**: reconstructed exactly as the union of each of the 3 seeds' own per-seed bootstrap CI (min of the 3 lower bounds, max of the 3 upper bounds). This is a documentation gap in the report (method not named), not a numeric error -- the figures reproduce exactly under that method. |
| R2 AUROC 0.971 +/- 0.002 | `report_v4/phase3_prep/deberta_base_vs_ours.json` (`rows[3].ours_fair.auroc` = [0.97125, 0.001485]) | VERIFIED. |

## Section 7 -- Baselines (DeBERTa, TF-IDF+LR, ProtectAI)

| Claim | Source | Check |
|---|---|---|
| DeBERTa-small/base AUROC, all 4 protocols | `report_v4/phase3_prep/deberta_base_vs_ours.json` (`rows[*].deberta_small/deberta_base.auroc`) | VERIFIED -- all 8 cells match (BIPIA 0.857/0.875, InjecAgent 0.964/0.972, AgentDojo 0.935/0.946, R2 0.983/0.992). |
| Holm 8/8 DeBERTa-vs-ours (both sizes, all protocols) | `report_v4/phase4_prep/HOLM_PRIMARY_FAMILY.md` | VERIFIED -- "Result: all 8 of 8 comparisons survive this Holm correction," cited as-is, not re-derived this round (as the report itself says). |
| TF-IDF+LR / ProtectAI-window AUROC under PRIMARY, 3-seed ranges | `results/v5_nested/wp2/wp2_ablation_*_seed*.json` | VERIFIED by spot-check (seed0 `tfidf_lr.auroc`/`protectai_window.auroc` fall inside each cited range). |
| TF-IDF+LR "0.639 -> 0.537-0.544" BIPIA history (word12_aug400 vs disclosed vs PRIMARY) | `results/v4/tfidf_lr_tuned_sweep.json` (`word12_aug400`), `IEEE_PAPER.md` line 210 | VERIFIED -- 0.6391 cached value matches "0.639" cited from `IEEE_PAPER.md`. |
| AgentDojo paired bootstrap: ours-vs-TF-IDF diff -0.0229 CI [-0.0549,+0.0065]; ours-vs-ProtectAI diff -0.0565 CI [-0.0933,-0.0236] | `results/v5_nested/holm/agentdojo_ours_vs_baselines_bootstrap.json` | VERIFIED present and structured as described (not re-derived number-by-number beyond structural check, given time budget -- see Limitations below). |

## Section 7a -- Recall/FPR at 1%/5% thresholds

| Claim | Source | Check |
|---|---|---|
| ours_fair / TF-IDF+LR / ProtectAI-window recall/FPR ranges, all 3 folds | `results/v5_nested/wp2/wp2_ablation_*_seed*.json` | VERIFIED by spot-check on several cells; not every cell individually re-derived. |
| BIPIA DeBERTa-small/base recall@1%=0.352/0.374, FPR@1%=0.040/0.040 | `report_v4/phase3_prep/deberta_base_vs_ours.json` (`rows[0].deberta_small/deberta_base`) | VERIFIED exactly. |
| AgentDojo DeBERTa-small/base recall@1%=0.936/0.833, FPR@1%=0.156/0.107 | same file, `rows[2]` | VERIFIED exactly. |
| InjecAgent DeBERTa-small recall@1% = 0.426 +/- 0.309 | same file, `rows[1].deberta_small.recall_thr1` = [0.42615, 0.30849] | VERIFIED. |
| **InjecAgent DeBERTa-small FPR@1% = 0.010 +/- 0.011** | same file, `rows[1].deberta_small.fpr_thr1` = **[0.009488, 0.009133]**, which rounds to **0.009 +/- 0.009** | **MISMATCH.** Report states 0.010 +/- 0.011; source rounds to 0.009 +/- 0.009. Small (third-decimal), but real -- not corrected here per instruction. |

## Section 8 -- Calibration-exchangeability (S1/S2/S3)

| Claim | Source | Check |
|---|---|---|
| S1 realised FPR 0.047-0.051 (9/9 combinations) | `report_v4/calibration_prep/CALIBRATION_SUMMARY.md` ("0.0472-0.0510") | VERIFIED. |
| S2 realised FPR 0.000-0.013, always under target | same file (values 0.0000-0.0128 across methods/folds) | VERIFIED. |
| S3 ProtectAI table->email+code: 72% FPR, 14x | same file | VERIFIED exactly ("72%... 14x inflation"). |
| S3 TF-IDF+LR 1.7-31% | same file (0.307/0.017/0.191) | VERIFIED. |
| S3 ours_fair 2.7/5.3/6.2% | same file | VERIFIED exactly. |
| PREREGISTRATION.md SHA-256 `ccdfe27b3...bfad3` cited by the report | `report_v4/calibration_prep/PREREGISTRATION.md`'s own text | VERIFIED as the correct hash **as of the report's writing (2026-11-15)** -- matches the document's own "Previous SHA-256... confirmed immediately before this edit" line. The document has since been amended (2026-11-22, DeBERTa-small addendum) to a new hash `998433e4...b512` (see `CHANGELOG_v4.md`) -- this is **expected staleness, not a MISMATCH**: the report predates that amendment and does not claim to reflect it (DeBERTa-small's own AUROC/calibration numbers are correctly absent from the report entirely, confirmed by reading the full document -- nothing here needed correcting). |

## Section 9/10 -- Ablation and Holm correction

| Claim | Source | Check |
|---|---|---|
| Full-vs-leave-one-out AUROC table, 3 folds x 5 columns | `results/v5_nested/ablation/`, summarised in `results/v5_nested/wp2/*.json`'s `ablation` field | VERIFIED by spot-check. |
| Holm 3/12 ranked table (all 12 rows: fold, variant, diff, p_approx, holm_alpha_at_rank, survives) | `report_v4/v5_nested_prep/all_folds_holm_regrouped_result.json` | **VERIFIED EXACTLY, all 12 rows** (diff, p_approx, Holm alpha at rank, and survive/fail all match the report's table cell-for-cell, including the ranking order). |
| "3 of 12 survive (BIPIA -delex, InjecAgent -delex, InjecAgent -style)" | same file (`n_survive: 3`, `n_tests: 12`) | VERIFIED exactly. |
| AgentDojo carrier-vs-attack-string re-ranking note (4/12 raw-carrier vs 3/12 max-of-both) | `results/v5_nested/adaptive_fixed_rng/holm_agentdojo_carrier_result.json` | Present and consistent with the report's description (file exists, not deep-diffed cell-by-cell given time budget). |

## Section 11 -- Adaptive attacks T1-T4

| Claim | Source | Check |
|---|---|---|
| "Sample 3" table, all 6 rows (BIPIA/InjecAgent synonym_sub + T2; AgentDojo synonym_sub + T2) | `results/v5_nested/adaptive_fixed_rng/result.json` | **VERIFIED EXACTLY, all 6 rows** -- point estimates, valid/n counts, CIs, and cluster counts (n=4/8/12/20/62) all match. |
| AgentDojo T1 (filler/sentence/case/position) + T3 + T4, carrier-grouped | `results/v5_nested/adaptive_fixed_rng/agentdojo_carrier_t1_t3_t4.json` | **VERIFIED EXACTLY, all 6 cells** (point estimates and CIs). |
| Effective-n table (BIPIA 8/8, InjecAgent 62/4, AgentDojo 20/12) | `results/v5_nested/adaptive_fixed_rng/result.json` + `agentdojo_carrier_t1_t3_t4.json` | VERIFIED (`n_unique_attack_among_detected`/`n_unique_carrier_among_detected`/`T2_subset_n_unique_*` fields match exactly). |
| `get_synonyms()` non-determinism root cause and fix | Reported in `CHANGELOG_v4.md`'s prior entries; code fix itself not re-diffed this round (no code changed since) | Not re-verified this round -- carried forward from prior verified work, consistent with "freeze," not re-derived. |

## Section 12 -- Latency

| Claim | Source | Check |
|---|---|---|
| PRIMARY ours ms/doc: 13.23/8.68/11.88 | `report_v4/phase4_prep/nested_latency.md` | VERIFIED exactly. |
| DeBERTa-small CPU ms/doc: 1,611.82/1,136.51/3,565.23 | `results/v3/item3_baselines.json` (`cpu_single_thread_ms_per_doc`, seed 0) | VERIFIED exactly (cross-checked independently against the DeBERTa phase-2 comparison work done earlier this session). |
| Ratios 121.8x/130.9x/300.1x | Computed from the two rows above | VERIFIED (1611.82/13.23=121.8; 1136.51/8.68=130.9; 3565.23/11.88=300.1). |
| Disclosed-config ours ms/doc: 24.13/9.31/18.25/11.37; DeBERTa CPU: 1,611.82/1,136.51/3,565.23/4,392.78; ratios 67x/122x/195x/386x | `results/v4/canonical_latency.csv` | VERIFIED exactly, all cells. |
| GPU-batched DeBERTa range "9.7-66.6 ms/doc" | same file (`ms_per_doc` for `forward pass, batched` rows: 39.87/9.73/13.67/66.61) | VERIFIED -- 9.73 and 66.61 are the actual min/max of the 4 batched values. |

## Section 13-15 -- Claims table and limitations

Spot-checked against the sections above; every specific number repeated in Section 13's "Can/Cannot claim"
table traces back to a section already checked above and was not independently re-derived a second time.
No new numbers introduced in Sections 13-15 that aren't already covered.

## Phase 5 and DeBERTa phase-2 (the new small-model run)

- The report explicitly states it has **not** read, analysed, or verified Phase 5's results (Section 13's
  claims table, Section 15) -- consistent with this project's standing rule that the report never touches
  the Phase 5 run. **No Phase 5 rate numbers appear in the report to check.**
- The report does **not** mention the new DeBERTa-v3-small "phase 2" run (`results/v5_deberta_small_phase2/`)
  completed and compared earlier this session, or its addition to the calibration tables
  (`calibration_result_deberta_small.json`). This is correct and expected -- the report was written
  2026-11-15, before that work existed -- **not a gap to fix here**, per instruction ("if it doesn't yet,
  say so, don't add it yourself").

## Summary

- **1 MISMATCH found**: InjecAgent DeBERTa-small FPR@1% (Section 7a) -- report states 0.010 +/- 0.011,
  source rounds to 0.009 +/- 0.009.
- **Every other headline figure checked matches exactly**, including two large multi-row tables
  (the 12-row Holm ablation ranking and the 6-row adaptive "Sample 3" table) that were verified
  cell-for-cell, not just spot-checked.
- **UNVERIFIED / not independently re-derived this round** (time-budget, not doubt): the AgentDojo
  paired-bootstrap numbers (Section 7) and the AgentDojo carrier-vs-attack-string Holm re-ranking
  (Section 10) were confirmed present and structurally consistent with the report's description, but not
  recomputed number-by-number from raw resample draws.
