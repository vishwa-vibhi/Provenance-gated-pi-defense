# WP2 Baseline Comparison Tables
*All thresholds from OOF clean training scores (1% FPR). Realised FPR shown.*
*F_llm_judge: score oracle, capped at 100 docs/fold, threshold=0.5. TPR shown at that threshold.*
*D, E: SKIPPED — torch not installable on Python 3.14.*

## BIPIA

| System | AUROC [95%CI] | AUPRC | TPR@1%FPR | TPR@5%FPR | Realised FPR@t1 | ms/doc |
|---|---|---|---|---|---|---|
| Ours (v2, W=8) | 0.803 [0.776,0.829] | 0.910 | 0.085 [0.032,0.158] | 0.303 | 0.010 | 17.840 |
| v1 (PPL+regex) | 0.537 [0.513,0.557] | 0.784 | 0.007 [0.000,0.129] | 0.137 | 0.015 | 1.420 |
| Doc length only | 0.551 [0.545,0.562] | 0.776 | 0.015 [0.015,0.049] | 0.060 | 0.595 | 0.020 |
| Regex density only | 0.554 [0.538,0.569] | 0.773 | — | 0.140 | 0.030 | 0.940 |
| Doc TF-IDF LR | 0.639 [0.622,0.662] | 0.822 | 0.033 [0.017,0.072] | 0.103 | 0.030 | 0.380 |
| LLM judge (llama3.2)* | 0.556 [0.522,0.590] | 0.743 | 0.113 | — | 0.000 | 4035.300 |
| D_deberta_finetune | SKIPPED (torch N/A Python 3.14) |
| E_protectai_zeroshot | SKIPPED (torch N/A Python 3.14) |

## InjecAgent

| System | AUROC [95%CI] | AUPRC | TPR@1%FPR | TPR@5%FPR | Realised FPR@t1 | ms/doc |
|---|---|---|---|---|---|---|
| Ours (v2, W=8) | 0.940 [0.932,0.946] | 0.949 | 0.708 [0.630,0.733] | 0.789 | 0.006 | 6.380 |
| v1 (PPL+regex) | 0.766 [0.752,0.781] | 0.811 | 0.188 [0.159,0.216] | 0.530 | 0.031 | 0.450 |
| Doc length only | 0.479 [0.473,0.484] | 0.469 | 0.001 [0.000,0.004] | 0.019 | — | 0.010 |
| Regex density only | 0.786 [0.776,0.798] | 0.797 | 0.573 [0.552,0.593] | 0.573 | — | 0.280 |
| Doc TF-IDF LR | 0.875 [0.866,0.884] | 0.886 | 0.353 [0.303,0.410] | 0.576 | 0.021 | 0.160 |
| LLM judge (llama3.2)* | 0.693 [0.624,0.768] | 0.677 | 0.417 | — | 0.038 | 3025.300 |
| D_deberta_finetune | SKIPPED (torch N/A Python 3.14) |
| E_protectai_zeroshot | SKIPPED (torch N/A Python 3.14) |

## AgentDojo

| System | AUROC [95%CI] | AUPRC | TPR@1%FPR | TPR@5%FPR | Realised FPR@t1 | ms/doc |
|---|---|---|---|---|---|---|
| Ours (v2, W=8) | 0.909 [0.876,0.938] | 0.869 | 0.325 [0.207,0.457] | 0.600 | 0.132 | 9.410 |
| v1 (PPL+regex) | 0.420 [0.357,0.491] | 0.465 | 0.200 [0.057,0.267] | 0.200 | — | 0.830 |
| Doc length only | 0.822 [0.776,0.869] | 0.622 | — | 0.050 | 0.005 | 0.010 |
| Regex density only | 0.600 [0.559,0.637] | 0.514 | 0.192 [0.111,0.275] | 0.208 | 0.011 | 0.370 |
| Doc TF-IDF LR | 0.931 [0.904,0.958] | 0.879 | 0.183 [0.108,0.372] | 0.575 | 0.247 | 0.310 |
| LLM judge (llama3.2)* | 0.804 [0.726,0.880] | 0.715 | 0.658 | — | 0.048 | 2895.900 |
| D_deberta_finetune | SKIPPED (torch N/A Python 3.14) |
| E_protectai_zeroshot | SKIPPED (torch N/A Python 3.14) |

## R2 BIPIA test

| System | AUROC [95%CI] | AUPRC | TPR@1%FPR | TPR@5%FPR | Realised FPR@t1 | ms/doc |
|---|---|---|---|---|---|---|
| Ours (v2, W=8) | 0.969 [0.959,0.979] | 0.989 | 0.633 | 0.775 | 0.025 | 45.670 |
| v1 (PPL+regex) | 0.537 [0.513,0.557] | 0.784 | 0.007 | 0.137 | 0.015 | 2.970 |
| Doc length only | 0.551 [0.545,0.562] | 0.776 | 0.015 | 0.060 | 0.015 | 0.050 |
| Regex density only | 0.554 [0.538,0.569] | 0.773 | — | 0.140 | 0.030 | 2.200 |
| Doc TF-IDF LR | 0.875 [0.853,0.899] | 0.948 | 0.232 | 0.380 | 0.060 | 0.800 |
| LLM judge (llama3.2)* | — | — | — | — | — | — |
| D_deberta_finetune | SKIPPED (torch N/A Python 3.14) |
| E_protectai_zeroshot | SKIPPED (torch N/A Python 3.14) |

## Notes
- LLM judge rows marked * use threshold=0.5 (not 1%-FPR); compare AUROC only.
- D (DeBERTa finetune) and E (ProtectAI zero-shot) require torch; not installable on Python 3.14.
- Paired bootstrap CI vs ours (A) not computed (requires score arrays across systems in same fold).
