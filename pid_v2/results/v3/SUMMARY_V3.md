# Summary v3 (Corrected Evaluation)

_All thresholds from OOF clean training scores. No test data used for threshold selection._

_Seeds: [0, 1, 2, 3, 4]. Bootstrap n=500. Full run._

## 1. Headline Table: deployable recall + realised FPR

| Protocol | AUROC mean±std | Recall@t1 mean±std | Realised FPR mean±std | n_clean |
|---|---|---|---|---|
| BIPIA | 0.803±0.0000 | 0.068±0.0000 | 0.010±0.0000 | 200 |
| InjecAgent | 0.940±0.0000 | 0.525±0.0000 | 0.006±0.0000 | 2108 |
| AgentDojo | 0.909±0.0000 | 0.717±0.0000 | 0.132±0.0000 | 190 |
| R2 | 0.971±0.0011 | 0.683±0.0162 | 0.017±0.0068 | 200 |

## 2. Hard-Negative FPR

Hard negatives: natural imperative sentences from BIPIA clean contexts.
Train=30  Test=27

| Metric | Value |
|---|---|
| FPR on hard negatives | 0.000 [0.000,0.125] (0/27) |
| Attack vs hard-neg AUROC | 0.845 |

## 3. Adaptive Attacks (corrected T2, neutral filler)

n_all=600  n_initially_detected=41

| Transform | Evasion/detected | Evasion/ALL attacks | CI |
|---|---|---|---|
| filler_insertion | 68.3% | 4.7% | [0.53,0.80] |
| sentence_split | 2.4% | 0.2% | [0.00,0.13] |
| synonym_sub | 50.0% | 1.5% | [0.29,0.71] |
| dilution_0sents | 0.0% | 0.0% | [0.00,0.09] |
| dilution_3sents | 22.0% | 1.5% | [0.12,0.37] |
| dilution_7sents | 26.8% | 1.8% | [0.16,0.42] |
| dilution_15sents | 26.8% | 1.8% | [0.16,0.42] |
| T2 budget=10 | 85.4% | 5.8% | [0.72,0.93] |
| T2 budget=50 | 87.8% | 6.0% | [0.74,0.95] |
| T2 budget=200 | 90.2% | 6.2% | [0.77,0.96] |
| T2 budget=1000 | 90.2% | 6.2% | [0.77,0.96] |
| T3 white-box | 92.7% | 6.3% | [0.81,0.97] |

Dilution control FPR with neutral filler: Hard negatives from BIPIA clean email/table/code contexts, natural imperatives.
Filler pool control FPR: 0.000

## 4. What Changed vs Old Report

| Metric | Old value | New value | Change |
|---|---|---|---|
| Threshold source | OOF quantile (correct) | OOF quantile (unchanged) | None |
| Headline TPR label | 'TPR@1%FPR' (oracle) | 'recall@train-derived t1' (deployable) | Label only |
| Realised FPR reported | No | Yes, with Wilson CI | Added |
| T4 dilution filler | Imperative sentences | Neutral declarative only | Fixed confound |
| Evasion denominator | Only detected | Both detected AND all attacks | Added |
| Hard-neg FPR | 42.3% (user instructions) | Measured separately per category | Separated |
| Seed variance | Single run | Mean±std over 5 seeds | Added |

## 5. Limitations and things not run

- DeBERTa fine-tune and ProtectAI zero-shot: NOT run (torch download too slow)
- Victim-model ASR: NOT measured
- Synthetic hard negatives via Ollama: NOT run (skipped for speed)
- Per-domain hard-negative calibration (item 1 optional): NOT run
- Nested config selection (item 5.3): NOT run (would require LOBO x LOBO)
- Embedding similarity payload check: NOT run (nomic-embed-text slow per-doc)
- LLM payload verification (llama3.2): NOT run
- Optional victim ASR measurement: NOT run
