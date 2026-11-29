# Primary LOBO results for our detector (nested-selected, where applicable)

| Protocol | Primary config | Primary AUROC (95% CI) | Primary recall@thr1 (95% CI) | Primary FPR@thr1 (95% CI) | Disclosed W8+aug400 AUROC (95% CI) |
|---|---|---|---|---|---|
| BIPIA | W=12,aug=0 | 0.696 [0.665,0.726] | 0.035 [0.015,0.067] | 0.008 [0.001,0.036] | 0.797 [0.766,0.828] |
| InjecAgent | W=12,aug=400 | 0.957 [0.950,0.964] | 0.654 [0.620,0.699] | 0.003 [0.000,0.009] | 0.943 [0.933,0.952] |
| AgentDojo | W=8,aug=1200 | 0.890 [0.843,0.931] | 0.753 [0.611,0.876] | 0.161 [0.091,0.245] | 0.906 [0.851,0.943] |
| R2 | W=8,aug=400 | 0.971 [0.959,0.982] | 0.706 [0.637,0.773] | 0.020 [0.005,0.057] | (same as primary -- see note) |

Notes:
- **BIPIA**: primary source = nested_lobo_v2 (honest, config never saw this protocol's test set).
- **InjecAgent**: primary source = nested_lobo_v2 (honest, config never saw this protocol's test set).
- **AgentDojo**: primary source = nested_lobo_v2 (honest, config never saw this protocol's test set).
- **R2**: primary source = ours_fair (W8+aug400; R2 was never part of the 3-protocol config-selection sweep that chose this config, so R2's own test results played no role in choosing it -- this number is already honest with respect to R2).
