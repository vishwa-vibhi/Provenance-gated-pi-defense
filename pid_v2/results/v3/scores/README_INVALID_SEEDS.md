# `ours_LOBO_*_seed{0..4}.npz` and `ours_R2_seed{0..4}.npz` must not be used for any seed-variance claim

These files (produced by the original `run_v3.py`, "Item 5") are **left in place, unmoved and unedited**.
This note exists only to warn against using them for anything involving seed-to-seed variance. For a valid
seed-variance comparison, use `ours_fair_{PROTOCOL}_seed{0,1,2}.npz` (produced by `build_ours_v3fair.py`,
same `by_seed` data-construction protocol as the DeBERTa notebook, with `train_fingerprint`/
`test_fingerprint` fields) and `results/v3/ours_fair_baselines.json` / `results/v3/compare/`.

## What is wrong, verified by script

`results/v3/ITEM5_SEED_AUDIT.json` (script: `item5_seed_audit.py`) checked every protocol:

- **`ours_LOBO_BIPIA_seed{0..4}.npz`, `ours_LOBO_InjecAgent_seed{0..4}.npz`,
  `ours_LOBO_AgentDojo_seed{0..4}.npz`**: the `score` and `group` arrays are **byte-identical across all
  5 "seeds"**. `run_v3.py`'s `run_lobo_fold()` calls `eval_lobo2.fold_data(held, aug)` with no seed
  argument, so `cap_groups()`/`make_aug()` inside it always use their default `seed=0` regardless of the
  outer seed loop. Our detector is deterministic given its training data (no random component in
  `WindowInjectionDetector.fit`/`score_rows`), so identical training data produces identical scores on a
  fixed test set -- confirmed directly, not inferred. **Any "mean +/- sd over 5 seeds" computed from
  these 3 files for our detector is reporting zero real variance it never measured; it is not a
  conservative estimate, it is a wrong one (sd=0 regardless of what the true seed-to-seed sd is).**
- **`ours_R2_seed{0..4}.npz`**: scores DO differ across seeds (checked: all 800 test scores differ by
  seed 0 vs seed 1, AUROC 0.9692 vs 0.9713), because `run_v3.run_r2()` happens to pass `seed=seed` into
  `make_aug(...)` for R2 specifically (unlike the LOBO folds). However `cap_groups(I_pt, 500)` in the same
  function is still called with no seed (always `seed=0`), so this is only a **partial** and
  **non-matching** seed variation -- it does not reproduce the notebook's `by_seed` protocol (which seeds
  `cap_groups` too) and must not be read as "the same kind of seed variance DeBERTa has." It should also
  not be used for a seed-variance claim.
- **None of these 10 files carry `train_fingerprint`/`test_fingerprint` fields** (checked:
  `ITEM5_SEED_AUDIT.json`'s `seed0_fields` lists only `attack_cat, doc_id, domain, group, score, thr1,
  thr5, y` for every protocol), so there is no way to verify after the fact which exact training data
  produced any of these files beyond the comparison above.

## What to use instead

| Need | Use |
|---|---|
| Our detector's per-protocol AUROC/recall/FPR with real `by_seed` seed variance (3 valid seeds) | `results/v3/ours_fair_baselines.json`, `results/v3/runs_ours_fair/*.json`, `results/v3/compare/item_A_per_seed.json` |
| Raw per-document scores, with fingerprints, matching the DeBERTa notebook's protocol exactly | `results/v3/scores/ours_fair_{PROTOCOL}_seed{0,1,2}.npz` |
| A fixed version of `run_v3.py` that threads the seed correctly and would not reproduce this bug if re-run | `run_v3.py` (fixed in place, see its own changelog comment at the top of the file; NOT re-run over these paths -- see `results/v3/ITEM5_AFFECTED_CLAIMS.md` for every existing claim that depended on the old, invalid numbers and its proposed replacement) |

This file is a sibling note, per the project's ground rules ("never delete or overwrite an existing
result file; where something must be marked invalid, add a sibling note file; do not edit the data").
The 10 `ours_*_seed{0..4}.npz` files themselves are unmodified.
