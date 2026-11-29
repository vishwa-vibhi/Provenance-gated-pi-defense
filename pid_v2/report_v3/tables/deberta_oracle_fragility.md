| protocol | method | fpr_target | n_clean | expected_n_defining | fragile | floor_recall_mean | floor_recall_sd | interp_recall_mean | interp_recall_sd |
|---|---|---|---|---|---|---|---|---|---|
| LOBO_BIPIA | deberta | 0.01 | 200 | 2.00 | True | 0.2183 | 0.0319 | 0.2183 | 0.0319 |
| LOBO_BIPIA | deberta | 0.05 | 200 | 10.00 | False | 0.3800 | 0.0236 | 0.3789 | 0.0251 |
| LOBO_BIPIA | ours | 0.01 | 200 | 2.00 | True | 0.0756 | 0.0091 | 0.0756 | 0.0091 |
| LOBO_BIPIA | ours | 0.05 | 200 | 10.00 | False | 0.2983 | 0.0174 | 0.2939 | 0.0225 |
| LOBO_InjecAgent | deberta | 0.01 | 2108 | 21.08 | False | 0.5893 | 0.0444 | 0.5914 | 0.0423 |
| LOBO_InjecAgent | deberta | 0.05 | 2108 | 105.40 | False | 0.8552 | 0.0080 | 0.8561 | 0.0085 |
| LOBO_InjecAgent | ours | 0.01 | 2108 | 21.08 | False | 0.7022 | 0.0099 | 0.7026 | 0.0101 |
| LOBO_InjecAgent | ours | 0.05 | 2108 | 105.40 | False | 0.7974 | 0.0087 | 0.7974 | 0.0087 |
| LOBO_AgentDojo | deberta | 0.01 | 190 | 1.90 | True | 0.1417 | 0.0272 | 0.1917 | 0.0953 |
| LOBO_AgentDojo | deberta | 0.05 | 190 | 9.50 | True | 0.5500 | 0.0885 | 0.5556 | 0.0929 |
| LOBO_AgentDojo | ours | 0.01 | 190 | 1.90 | True | 0.3583 | 0.0245 | 0.4083 | 0.0360 |
| LOBO_AgentDojo | ours | 0.05 | 190 | 9.50 | True | 0.5889 | 0.0157 | 0.5889 | 0.0157 |
| R2 | deberta | 0.01 | 200 | 2.00 | True | 0.7428 | 0.0587 | 0.7417 | 0.0578 |
| R2 | deberta | 0.05 | 200 | 10.00 | False | 0.9183 | 0.0157 | 0.9183 | 0.0157 |
| R2 | ours | 0.01 | 200 | 2.00 | True | 0.6494 | 0.0144 | 0.6494 | 0.0144 |
| R2 | ours | 0.05 | 200 | 10.00 | False | 0.8244 | 0.0358 | 0.8239 | 0.0365 |
