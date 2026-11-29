# Figure Captions

All numbers in figures come from saved result files in pid_v2/results/.

## fig10_forgery_campaign
- Protocol: 500 attempts per attack type, 6 attack types = 3000 total.
- All 3000 rejected. Source: e2e_summary.json (transcribed from log_e2e.txt).

## fig1_v1_vs_v2_auroc
- Protocol: LOBO (leave-one-benchmark-out).
- Source: log_lobo2.txt (v2), original_system_on_matched_benchmarks.txt (v1).
- Config W8+aug400 was selected after seeing LOBO results -> slightly optimistic.

## fig2_roc_curves
- Protocol: R2 (BIPIA-test) for the full curve; LOBO operating points if .npz exists.
- Source: r2_scores.npz (if run save_scores.py), lobo2_main.json.

## fig3_tpr_across_protocols
- TPR@1%FPR and TPR@5%FPR for R2 and LOBO.
- Thresholds calibrated on out-of-fold training scores.
- Source: r2_detailed.json, lobo2_main.json.

## fig4_feature_ablation
- Protocol: LOBO. Each bar = one held-out benchmark.
- Config W8+aug400. Source: lobo2_ablation.json (or log_ablation.txt).

## fig5_window_size_ablation
- Protocol: LOBO. W32 not evaluated.
- Source: lobo2_main.json / log_lobo2.txt.

## fig6_per_category_recall
- Protocol: R2 (BIPIA-test), op point at 1% OOF-FPR threshold.
- Orange bars: attacks phrased as ordinary polite requests (3-21% recall).
- Source: r2_detailed.json / log_final.txt.

## fig7_score_distributions
- Protocol: R2 BIPIA-test.
- Source: r2_scores.npz (requires save_scores.py), r2_detailed.json.

## fig8_baselines_comparison
- CAUTION: different protocols per column. v1 = matched pairs (AUROC on those benchmarks).
- v2 LOBO = leave-one-benchmark-out. v2 R2 = BIPIA-test.
- doc-LR = whole-document TF-IDF LR on near-duplicate-aware CV (direct jailbreaks only).
- Source: original_system_on_matched_benchmarks.txt, lobo2_main.json, r2_detailed.json, log_direct.txt.

## fig9_adaptive_attacks
- Protocol: BIPIA-test poisoned documents with analyst-designed transformations.
- NOT a full adaptive evaluation. Source: adaptive_attacks.json.

