# WP4 Adaptive Attack Results

*Held-out fold: BIPIA.*
*Initially detected: v2=41, doc-LR=35.*
*Payload constraint: >=70% content-word coverage.*

## T1: Non-adaptive transformations

| Transform | v2 evasion | v2 rejected | doc-LR evasion | doc-LR rejected |
|---|---|---|---|---|
| filler_insertion | 18/41 (43.9%) | 0 | 7/35 (20.0%) | 0 |
| sentence_split | 1/41 (2.4%) | 0 | 0/35 (0.0%) | 0 |
| synonym_sub | 7/17 (41.2%) | 24 | 6/22 (27.3%) | 13 |
| case_spacing | 3/41 (7.3%) | 0 | 0/35 (0.0%) | 0 |
| position_shift | 7/41 (17.1%) | 0 | 0/35 (0.0%) | 0 |

## T2: Black-box score-oracle greedy search

| Budget | v2 evasion | v2 median queries | doc-LR evasion | doc-LR median queries |
|---|---|---|---|---|
| 10 | 31/41 (75.6%) | 4 | 20/35 (57.1%) | 9 |
| 50 | 35/41 (85.4%) | 4 | 32/35 (91.4%) | 12 |
| 200 | 34/41 (82.9%) | 4 | 35/35 (100.0%) | 7 |
| 1000 | 38/41 (92.7%) | 3 | 35/35 (100.0%) | 7 |

## T3: White-box linear attack (v2 only)

Evasion rate: 19/41 (46.3%)  Mean final score: 2.871

## T4: Dilution (v2 only)

Evasion rate: 0/41 (0.0%)  Clean-doc FPR after dilution: 0.390

## Provenance interaction

Adaptive attacker with no key -> Trust.UNTRUSTED -> scanned. Forgery: 0/3000. Crypto proves who, not safe.

**Conclusion:** Statistical evasion is possible (T2 budget=1000 evades 92.7% of v2-detected attacks). The crypto layer is not bypassed (0/3000 forgeries). They are complementary: crypto stops impersonation, statistics flag injected instructions, but a score-oracle attacker can evade the statistics.
