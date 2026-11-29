# Item 1: Deployable Operating Points

All thresholds derived from OOF clean TRAINING scores. Never from test data.

## Old (oracle) vs New (deployable) — seed mean over 5 seeds

| Protocol | AUROC (mean) | Oracle TPR@1%FPR | Deployable recall@t1 | Realised FPR | n_clean |
|---|---|---|---|---|---|
| BIPIA | 0.803±0.000 (old=0.803) | 0.108 | 0.068±0.000 | 0.010±0.000 | 200 |
| InjecAgent | 0.940±0.000 (old=0.942) | 0.688 | 0.525±0.000 | 0.006±0.000 | 2108 |
| AgentDojo | 0.909±0.000 (old=0.897) | 0.35 | 0.717±0.000 | 0.132±0.000 | 190 |
| R2 | 0.971±0.001 (old=0.9691583333333335) | 0.6333333333333333 | 0.683±0.016 | 0.017±0.007 | 200 |

_Old oracle TPR = from log_final.txt / lobo2_main.json._
_Deployable recall = recall at threshold fixed from OOF training._
_Realised FPR may differ from target 1% because test distribution differs from train._
