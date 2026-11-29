# Train-derived comparator (fit_threshold), for reference alongside the S1/S2/S3 draws

| Method | Protocol | Seed | alpha | threshold | realised FPR | n_eval_clean |
|---|---|---|---|---|---|---|
| ours_fair | BIPIA | 0 | 0.05 | 0.0447 | 0.0150 | 200 |
| ours_fair | BIPIA | 0 | 0.01 | 0.7197 | 0.0100 | 200 |
| ours_fair | BIPIA | 1 | 0.05 | 0.0359 | 0.0150 | 200 |
| ours_fair | BIPIA | 1 | 0.01 | 0.6582 | 0.0050 | 200 |
| ours_fair | BIPIA | 2 | 0.05 | 0.0071 | 0.0150 | 200 |
| ours_fair | BIPIA | 2 | 0.01 | 0.4421 | 0.0100 | 200 |
| ours_fair | InjecAgent | 0 | 0.05 | 2.1961 | 0.0323 | 2108 |
| ours_fair | InjecAgent | 0 | 0.01 | 3.5333 | 0.0033 | 2108 |
| ours_fair | InjecAgent | 1 | 0.05 | 2.1988 | 0.0384 | 2108 |
| ours_fair | InjecAgent | 1 | 0.01 | 3.6713 | 0.0047 | 2108 |
| ours_fair | InjecAgent | 2 | 0.05 | 2.0529 | 0.0394 | 2108 |
| ours_fair | InjecAgent | 2 | 0.01 | 3.8893 | 0.0014 | 2108 |
| ours_fair | AgentDojo | 0 | 0.05 | 2.0694 | 0.4211 | 190 |
| ours_fair | AgentDojo | 0 | 0.01 | 4.4158 | 0.1684 | 190 |
| ours_fair | AgentDojo | 1 | 0.05 | 1.8113 | 0.5000 | 190 |
| ours_fair | AgentDojo | 1 | 0.01 | 4.7714 | 0.1316 | 190 |
| ours_fair | AgentDojo | 2 | 0.05 | 1.8844 | 0.3947 | 190 |
| ours_fair | AgentDojo | 2 | 0.01 | 4.4092 | 0.1842 | 190 |
| TF-IDF+LR | BIPIA | 0 | 0.05 | -1.2481 | 0.0050 | 200 |
| TF-IDF+LR | BIPIA | 0 | 0.01 | -0.7912 | 0.0000 | 200 |
| TF-IDF+LR | BIPIA | 1 | 0.05 | -1.2620 | 0.0050 | 200 |
| TF-IDF+LR | BIPIA | 1 | 0.01 | -0.7412 | 0.0000 | 200 |
| TF-IDF+LR | BIPIA | 2 | 0.05 | -1.2807 | 0.0050 | 200 |
| TF-IDF+LR | BIPIA | 2 | 0.01 | -0.7585 | 0.0000 | 200 |
| TF-IDF+LR | InjecAgent | 0 | 0.05 | 1.3306 | 0.0816 | 2108 |
| TF-IDF+LR | InjecAgent | 0 | 0.01 | 1.9564 | 0.0209 | 2108 |
| TF-IDF+LR | InjecAgent | 1 | 0.05 | 1.2599 | 0.0849 | 2108 |
| TF-IDF+LR | InjecAgent | 1 | 0.01 | 2.0305 | 0.0166 | 2108 |
| TF-IDF+LR | InjecAgent | 2 | 0.05 | 1.2166 | 0.0892 | 2108 |
| TF-IDF+LR | InjecAgent | 2 | 0.01 | 2.0558 | 0.0171 | 2108 |
| TF-IDF+LR | AgentDojo | 0 | 0.05 | 1.3160 | 0.4000 | 190 |
| TF-IDF+LR | AgentDojo | 0 | 0.01 | 2.2814 | 0.2316 | 190 |
| TF-IDF+LR | AgentDojo | 1 | 0.05 | 1.4114 | 0.3842 | 190 |
| TF-IDF+LR | AgentDojo | 1 | 0.01 | 2.1718 | 0.2211 | 190 |
| TF-IDF+LR | AgentDojo | 2 | 0.05 | 1.2969 | 0.4053 | 190 |
| TF-IDF+LR | AgentDojo | 2 | 0.01 | 2.1535 | 0.2263 | 190 |
| ProtectAI | BIPIA | 0 | 0.01 | 15.1008 | 0.0150 | 200 |
| ProtectAI | InjecAgent | 0 | 0.01 | 15.0164 | 0.0242 | 2108 |
| ProtectAI | AgentDojo | 0 | 0.01 | 15.1075 | 0.0053 | 190 |
