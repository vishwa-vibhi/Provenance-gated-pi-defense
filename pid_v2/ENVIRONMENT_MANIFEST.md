# Environment and Seed Manifest

**New 2026-10 (Phase 1).** This project used three different, individually-documented-but-never-before-
unified Python environments across its history. This file is the single place that lists all three and
states which result files each one produced. It does not change any result file; it only collects
version strings that were already recorded separately in `report_v3/tables/env_versions_*.md` and the
DeBERTa notebook's own cell 1 output.

## Environment A — produces the CURRENT numbers (`report_v3/`, `report_v4/`, `results/v3/compare/`,
## `results/v4/`, `results/v3/scores/ours_fair_*.npz`)

| Package | Version |
|---|---|
| Python | 3.11.9 |
| Platform | Windows-10-10.0.26200-SP0 |
| numpy | 1.26.4 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| pandas | 3.0.6 |
| matplotlib | 3.11.2 |
| nltk | 3.10.3 |
| pyyaml | 6.0.3 |
| torch / transformers | not installed in this environment |

This is the environment `pid_v2/requirements.txt` is now pinned to, because it is the one that produced
every number this project currently treats as authoritative (Section 5/6 of `report_v3/REPORT_v3.md`,
every file under `results/v4/`).

## Environment B — produced `results/v3/item1_operating_points.json` through `item5_seeds.json`,
## `results/v3/SUMMARY_V3.md`, `CLAIMS_ALLOWED.md`, `ITEM1_TABLE.md` (the original `run_v3.py` run)

| Package | Version |
|---|---|
| Python | 3.14.6 (Anaconda) |
| Platform | Windows-11-10.0.26200-SP0 |
| scikit-learn | 1.9.0 |
| numpy | 2.4.6 |
| scipy | 1.18.0 |
| matplotlib | 3.11.0 |
| torch / transformers | not installed |

**This environment's seed-variance output is invalid** — see `results/v3/scores/
README_INVALID_SEEDS.md` and `results/v3/ITEM5_SEED_AUDIT.json`: a bug meant the "seed" never reached
the data-sampling code for 3 of 4 protocols, so the saved standard deviations are artefacts of that bug,
not real measurements. `results/v3/ITEM5_AFFECTED_CLAIMS.md` lists every pre-existing file this affected
and the replacement numbers (from Environment A's `ours_fair_*` files) to use instead.

## Environment C — produced the DeBERTa baseline (`results/v3_deberta/`, `results/v3/scores/
## deberta_*.npz`, `results/v3/runs/*.json`)

| Package | Version |
|---|---|
| Python | 3.12.15 |
| torch | 2.14.1+cu130 |
| transformers | 5.18.0 |
| scikit-learn | 1.9.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8.0 GiB |
| conda env name | `pid` |

Source: `deberta_local_rtx4060.ipynb` cell 1's own printed output, and `results/v3/runs/*.json`'s
`model`/`lr`/`epochs`/`batch`/`max_len`/`max_train_windows` fields.

## Seeds, centrally, by script

| Script | Seeds used | Notes |
|---|---|---|
| `build_ours_v3fair.py` | `[0, 1, 2]` | `by_seed` data-construction mode; matches the DeBERTa notebook's protocol exactly (fingerprint-verified, `results/v3/compare/fingerprint_check.json`) |
| `deberta_local_rtx4060.ipynb` | `[0, 1, 2]` | `DATA_SEED_MODE = 'by_seed'` |
| `run_v3.py` (fixed version) | `[0, 1, 2, 3, 4]` by default (`--smoke` uses `[0]`) | now threads the seed into data sampling correctly (see `pid_v2/CHANGELOG_v4.md`); has not been re-run over its full seed range since the fix, only spot-checked (`tests/test_seed_fingerprint.py`) |
| `eval_r1.py` | 5-fold (`K = 5`), not a random seed in the same sense | deterministic `hashlib.md5`-based fold assignment, not re-seeded per run |
| `wp4_adaptive.py` | not centrally recorded | not verified in this manifest; check the script directly before relying on a specific adaptive-attack run being reproducible bit-for-bit |

## Why this file exists

Before this file, each of the three environments above was individually documented in a different place
(`report_v3/tables/env_versions_report_v3.md`, `results/v3/ENV.md`, the DeBERTa notebook's own cell 1),
with no single document saying which result files came from which environment. That made it easy to
compare a number from one environment against a number from another without realising they were produced
by different library versions — this file exists so that comparison is at least visible, not to claim
the differences materially changed any result (they were not re-audited for that in this phase).
