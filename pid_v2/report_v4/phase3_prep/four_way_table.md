| Protocol | TF-IDF+LR (fixed-in-advance) | ProtectAI zero-shot (window) | ProtectAI zero-shot (doc) | DeBERTa-v3-small (fine-tuned) | Ours (ours_fair) |
|---|---|---|---|---|---|
| BIPIA | 0.666 | 0.562 | 0.400 | 0.857 | 0.797 |
| InjecAgent | 0.839 | 0.724 | 0.807 | 0.964 | 0.943 |
| AgentDojo | 0.920 | 0.949 | 0.914 | 0.935 | 0.906 |
| R2 | n/a | 0.562 | 0.400 | 0.983 | 0.971 |

All AUROC values are means over 3 seeds. TF-IDF and DeBERTa-small/ours use the by_seed-vs-non-by_seed protocols noted elsewhere (TF-IDF: not by_seed, identical across seeds; DeBERTa-small/ours/ProtectAI's own threshold-fitting train split: by_seed, genuinely varies -- ProtectAI's AUROC itself is seed-invariant regardless, since it is zero-shot and AUROC depends only on the fixed test fold, not on which training seed was used to fit the deployable threshold). TF-IDF has no R2 result (its sweep's HELD_OUTS = [BIPIA, InjecAgent, AgentDojo] only) -- marked n/a, not estimated.
