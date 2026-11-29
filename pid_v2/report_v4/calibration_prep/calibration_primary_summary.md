# Primary summary (alpha=0.05 target), averaged over seeds where applicable

S1 headline uses k=100 (k=200 would leave ~1 evaluation document for BIPIA/AgentDojo's S1, since S1's calibration pool IS that benchmark's own clean pool minus the draw -- degenerate, not a meaningful comparison; see calibration_full_table.csv for every k). S2/S3 headline uses k=200 (their calibration pools are disjoint from evaluation, so no such degeneracy).

| Method | Protocol | Source | k (used/capped) | n_eval_clean | mean realised FPR | draw 95% CI | Wilson 95% CI |
|---|---|---|---|---|---|---|---|
| ours_fair | BIPIA | S1 | 100 x3seeds | 100 | 0.0505 | [0.0000,0.1201] | [0.0215,0.1118] |
| ours_fair | BIPIA | S2 | 200 x3seeds | 200 | 0.0000 | [0.0000,0.0000] | [0.0000,0.0188] |
| ours_fair | BIPIA | S3_email | 50(capped) x3seeds | 150 | 0.0267 | [0.0267,0.0267] | [0.0105,0.0665] |
| ours_fair | BIPIA | S3_table | 100(capped) x3seeds | 100 | 0.0533 | [0.0533,0.0533] | [0.0241,0.1156] |
| ours_fair | BIPIA | S3_code | 50(capped) x3seeds | 150 | 0.0622 | [0.0622,0.0622] | [0.0335,0.1128] |
| ours_fair | InjecAgent | S1 | 100 x3seeds | 2008 | 0.0489 | [0.0149,0.0998] | [0.0402,0.0591] |
| ours_fair | InjecAgent | S2 | 200 x3seeds | 2108 | 0.0000 | [0.0000,0.0000] | [0.0000,0.0018] |
| ours_fair | AgentDojo | S1 | 100 x3seeds | 90 | 0.0490 | [0.0000,0.1186] | [0.0196,0.1137] |
| ours_fair | AgentDojo | S2 | 200 x3seeds | 190 | 0.0038 | [0.0000,0.0105] | [0.0006,0.0261] |
| TF-IDF+LR | BIPIA | S1 | 100 x3seeds | 100 | 0.0502 | [0.0000,0.1201] | [0.0215,0.1118] |
| TF-IDF+LR | BIPIA | S2 | 200 x3seeds | 200 | 0.0001 | [0.0000,0.0017] | [0.0000,0.0188] |
| TF-IDF+LR | BIPIA | S3_email | 50(capped) x3seeds | 150 | 0.3067 | [0.3067,0.3067] | [0.2386,0.3844] |
| TF-IDF+LR | BIPIA | S3_table | 100(capped) x3seeds | 100 | 0.0167 | [0.0167,0.0167] | [0.0043,0.0648] |
| TF-IDF+LR | BIPIA | S3_code | 50(capped) x3seeds | 150 | 0.1911 | [0.1911,0.1911] | [0.1366,0.2610] |
| TF-IDF+LR | InjecAgent | S1 | 100 x3seeds | 2008 | 0.0495 | [0.0156,0.1001] | [0.0408,0.0598] |
| TF-IDF+LR | InjecAgent | S2 | 200 x3seeds | 2108 | 0.0000 | [0.0000,0.0000] | [0.0000,0.0018] |
| TF-IDF+LR | AgentDojo | S1 | 100 x3seeds | 90 | 0.0510 | [0.0000,0.1261] | [0.0240,0.1235] |
| TF-IDF+LR | AgentDojo | S2 | 200 x3seeds | 190 | 0.0019 | [0.0000,0.0035] | [0.0003,0.0229] |
| ProtectAI | BIPIA | S1 | 100 | 100 | 0.0486 | [0.0000,0.1200] | [0.0215,0.1118] |
| ProtectAI | BIPIA | S2 | 200 | 200 | 0.0113 | [0.0000,0.0150] | [0.0027,0.0357] |
| ProtectAI | BIPIA | S3_email | 50(capped) | 150 | 0.0067 | [0.0067,0.0067] | [0.0012,0.0368] |
| ProtectAI | BIPIA | S3_table | 100(capped) | 100 | 0.7200 | [0.7200,0.7200] | [0.6251,0.7986] |
| ProtectAI | BIPIA | S3_code | 50(capped) | 150 | 0.0200 | [0.0200,0.0200] | [0.0068,0.0571] |
| ProtectAI | InjecAgent | S1 | 100 | 2008 | 0.0486 | [0.0164,0.0951] | [0.0402,0.0591] |
| ProtectAI | InjecAgent | S2 | 200 | 2108 | 0.0128 | [0.0038,0.0257] | [0.0088,0.0186] |
| ProtectAI | AgentDojo | S1 | 100 | 90 | 0.0472 | [0.0000,0.1222] | [0.0174,0.1088] |
| ProtectAI | AgentDojo | S2 | 200 | 190 | 0.0057 | [0.0053,0.0105] | [0.0009,0.0292] |
