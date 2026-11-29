# Holm correction -- ablation family (12 tests, AUROC, PRIMARY nested-selected configs)

Family: every (fold x removed-feature) AUROC comparison this round's feature-ablation rerun produced -- 3 folds x 4 removed-feature variants = 12 tests, fixed by this definition (not chosen after seeing which ones were significant). Method: genuine paired bootstrap (1000 resamples over document groups, 3 seeds pooled per document by averaging scores first), NOT the normal-CI-width approximation used for the older DeBERTa-vs-ours family in `report_v4/phase4_prep/HOLM_PRIMARY_FAMILY.md` (that approximation was forced there by not having saved raw resample draws; here the raw draws are generated directly from this round's own scores).

| Rank | Fold | Removed feature | full AUROC | variant AUROC | diff (full-variant) | 95% CI | approx p | Holm alpha at rank | Survives? |
|---|---|---|---|---|---|---|---|---|---|
| 1 | BIPIA | -delex | 0.6963 | 0.6626 | +0.0337 | [+0.0228,+0.0442] | 0.0010 | 0.0042 | **yes** |
| 2 | InjecAgent | -word | 0.9578 | 0.9540 | +0.0037 | [+0.0022,+0.0052] | 0.0010 | 0.0045 | **yes** |
| 3 | InjecAgent | -delex | 0.9578 | 0.9454 | +0.0123 | [+0.0099,+0.0150] | 0.0010 | 0.0050 | **yes** |
| 4 | InjecAgent | -style | 0.9578 | 0.9531 | +0.0046 | [+0.0039,+0.0054] | 0.0010 | 0.0056 | **yes** |
| 5 | AgentDojo | -word | 0.8928 | 0.8763 | +0.0165 | [+0.0081,+0.0259] | 0.0010 | 0.0063 | **yes** |
| 6 | InjecAgent | -char | 0.9578 | 0.9600 | -0.0022 | [-0.0039,-0.0005] | 0.0080 | 0.0071 | no |
| 7 | BIPIA | -char | 0.6963 | 0.7043 | -0.0080 | [-0.0172,-0.0003] | 0.0420 | 0.0083 | no |
| 8 | AgentDojo | -delex | 0.8928 | 0.9070 | -0.0142 | [-0.0314,+0.0034] | 0.0920 | 0.0100 | no |
| 9 | BIPIA | -word | 0.6963 | 0.6983 | -0.0020 | [-0.0100,+0.0063] | 0.6700 | 0.0125 | no |
| 10 | AgentDojo | -char | 0.8928 | 0.8910 | +0.0018 | [-0.0086,+0.0128] | 0.7920 | 0.0167 | no |
| 11 | AgentDojo | -style | 0.8928 | 0.8931 | -0.0003 | [-0.0053,+0.0046] | 0.9420 | 0.0250 | no |
| 12 | BIPIA | -style | 0.6963 | 0.6963 | -0.0000 | [-0.0044,+0.0044] | 0.9900 | 0.0500 | no |

**Result: 5 of 12 comparisons survive Holm correction.**
