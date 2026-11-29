# Claims depending on Item 5 (our detector's 5-seed variance) that need correcting

Found by grepping `PROJECT_REPORT.md`, `results/SUMMARY.md`, `results/CLAIMS_CHANGELOG.md`, `PHASE_LOG.md`, and every `results/**/*.md` and `results/**/*.json` for `seed`/`std`/`mean`-type statements about OUR detector's seed-to-seed variance. `PROJECT_REPORT.md` and `results/SUMMARY.md` contain NO mention of "seed" at all (checked, case-insensitive) and are not affected. The only pre-existing files making a seed-variance claim for our detector are the three listed below, all produced by the (now-fixed) buggy `run_v3.py` reading `item5_seeds.json` (seeds 0-4, of which LOBO_BIPIA/InjecAgent/AgentDojo never actually varied -- see `results/v3/ITEM5_SEED_AUDIT.json` -- and R2 varied only partially/non-matchingly). **These files are NOT edited by this task** (ground rule: never overwrite an existing result file); this file only lists what needs fixing and what the corrected numbers are, computed from the valid 3-seed `by_seed` `ours_fair_*` results.

## Hits

| # | File | Line(s) | Quoted text | Why it depends on invalid Item 5 seed variance |
|---|---|---|---|---|
| 1 | `results/v3/SUMMARY_V3.md` | 5, 9-14 | "Seeds: [0, 1, 2, 3, 4]. Bootstrap n=500. Full run." and the headline table rows `BIPIA 0.803±0.0000`, `InjecAgent 0.940±0.0000`, `AgentDojo 0.909±0.0000`, `R2 0.971±0.0011` | The ±0.0000 values for BIPIA/InjecAgent/AgentDojo are not a real (tiny) measured std -- they are exactly zero because those 5 "seeds" used byte-identical training data (confirmed: `ITEM5_SEED_AUDIT.json`). R2's ±0.0011/±0.016/±0.007 used a different, partial seeding bug (make_aug seeded, cap_groups not) that does not match the `by_seed` protocol either. |
| 2 | `results/v3/SUMMARY_V3.md` | 58 | "Seed variance | Single run | Mean±std over 5 seeds | Added" | Claims seed variance was measured; for 3 of 4 protocols it was not (sd=0 because the data never varied). |
| 3 | `results/v3/CLAIMS_ALLOWED.md` | 7-14 | "AUROC on BIPIA: 0.803±0.0000 ... AUROC on InjecAgent: 0.940±0.0000 ... AUROC on AgentDojo: 0.909±0.0000 ... AUROC on R2: 0.971±0.0011" (and the matching recall@t1 lines) | Same root cause as hit 1; this file explicitly labels these as "claims now supported", citing `item5_seeds.json`, which is the invalid file. |
| 4 | `results/v3/ITEM1_TABLE.md` | 5, 9-13 | "seed mean over 5 seeds" and the table rows `BIPIA 0.803±0.000 ... InjecAgent 0.940±0.000 ... AgentDojo 0.909±0.000 ... R2 0.971±0.001" | Same root cause as hit 1. |

Checked and found to make NO seed-variance claim (no hits): `PROJECT_REPORT.md`, `results/SUMMARY.md`, `results/CLAIMS_CHANGELOG.md` (prior to this task's own additions, which correctly cite `ours_fair`/3-seed numbers), `PHASE_LOG.md` (pid_v2 root), `results/v3/PHASE_LOG.md` (run-log only, no std claims), `results/v3/ENV.md`, `results/v3/COLAB_INSTRUCTIONS.md`, `item1_operating_points.json`, `item5_seeds.json` itself (data, not a claim in prose).

## Proposed replacement numbers (valid, 3 by_seed seeds, computed by this script)

Source: `results/v3/compare/item_A_per_seed.json` (`ours`, seeds 0/1/2, AUROC) and `results/v3/compare/item_C_deployable.json` (`ours`, recall/realised FPR at the train-derived 1%-FPR threshold thr1). These are the SAME valid numbers already used throughout `results/v3/compare/`.

| Protocol | AUROC mean±sd (3 seeds) | Recall@t1 mean±sd (DEPLOYABLE) | Realised FPR@t1 mean±sd (DEPLOYABLE) |
|---|---|---|---|
| BIPIA | 0.797±0.0044 | 0.084±0.0228 | 0.015±0.0041 |
| InjecAgent | 0.943±0.0026 | 0.496±0.0284 | 0.003±0.0019 |
| AgentDojo | 0.906±0.0084 | 0.769±0.0443 | 0.149±0.0212 |
| R2 | 0.971±0.0015 | 0.706±0.0245 | 0.020±0.0041 |

Note the qualitative difference from the invalid numbers: these sd values are non-zero and meaningfully sized for all 4 protocols (not just R2), because all 3 seeds here actually used different by-seed-augmented training data (verified: `results/v3/ITEM5_SEED_AUDIT.json` and this task's earlier fingerprint check, which showed train_fingerprint differing across all 3 seeds for every protocol). Suggested replacement wording for `SUMMARY_V3.md`/`CLAIMS_ALLOWED.md`/`ITEM1_TABLE.md`'s claims (to be applied if/when those files are next regenerated; NOT edited by this task): "Seeds: [0, 1, 2] (by_seed data construction). Mean±sd over 3 seeds: see table above."
