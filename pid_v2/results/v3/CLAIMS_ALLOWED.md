# CLAIMS_ALLOWED.md — v3

Each claim cites the exact JSON field that supports it.

## Claims now supported

- AUROC on BIPIA: 0.803±0.0000 [source: item5_seeds.json > LOBO_BIPIA > auroc]
- Deployable recall at train-derived 1%-FPR threshold on BIPIA: 0.068±0.0000 [source: item5_seeds.json > LOBO_BIPIA > recall_at_t1]
- AUROC on InjecAgent: 0.940±0.0000 [source: item5_seeds.json > LOBO_InjecAgent > auroc]
- Deployable recall at train-derived 1%-FPR threshold on InjecAgent: 0.525±0.0000 [source: item5_seeds.json > LOBO_InjecAgent > recall_at_t1]
- AUROC on AgentDojo: 0.909±0.0000 [source: item5_seeds.json > LOBO_AgentDojo > auroc]
- Deployable recall at train-derived 1%-FPR threshold on AgentDojo: 0.717±0.0000 [source: item5_seeds.json > LOBO_AgentDojo > recall_at_t1]
- AUROC on R2: 0.971±0.0011 [source: item5_seeds.json > R2 > auroc]
- Deployable recall at train-derived 1%-FPR threshold on R2: 0.683±0.0162 [source: item5_seeds.json > R2 > recall_at_t1]

- Hard-negative FPR: 0.000 [source: item2_hardneg.json > hn_fpr_at_t1]
- 0/3000 forgeries [source: results/e2e_summary.json]

## Claims NO LONGER supported (corrected)

- 'TPR@1%FPR = 0.655' without qualification — this is an ORACLE number; deployable recall differs [see item1_operating_points.json]
- 'T4 dilution 0% evasion' unconditionally — was confounded by imperative filler; retest with neutral filler [see item4_adaptive.json > T1 > dilution_*]
- '42.3% of user instructions blocked' as a general FPR claim — this was on the payload pool, not a hard-negative test set [see item2_hardneg.json for proper per-category measurement]
