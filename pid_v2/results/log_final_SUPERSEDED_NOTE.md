# `log_final.txt` is superseded — do not cite its R2 numbers

`log_final.txt` (unedited, kept as-is) is a captured stdout log from an earlier run of
`eval_final.py` than the one that produced the currently-saved `results/final_bipia_test.json` and
`results/r2_detailed.json`. The two runs' R2 numbers disagree:

| Metric | `log_final.txt` (stale) | `final_bipia_test.json` / `r2_detailed.json` (current) | Independently re-confirmed from a third, separately-generated raw-score file |
|---|---|---|---|
| Recall at the 1%-OOF threshold | 0.655 | **0.6767** | 0.6767 (`results/v3/scores/ours_fair_R2_seed0.npz`, produced by `build_ours_v3fair.py`, a different script/session/environment) |
| Realised FPR at that threshold | 0.010 | **0.025** | 0.025 (same file) |
| Oracle TPR @ 1% FPR | 0.655 | **0.6333** | not independently re-confirmed (this is a test-negative-calibrated oracle metric, not reproduced by the by-seed build script above, which uses the same train-derived threshold convention as `op_1pct_oof`, not the oracle one) |
| Per-category recall (e.g. Research Assistance, n=31) | 0.03 | **0.0645** | matches current, via the same consistency check above (same `n`, different `recall`) |

**Why the two runs differ**: this repository does not record a reason. `eval_final.py`'s own code sets
no additional random seed beyond `make_aug()`'s and `cap_groups()`'s defaults (both `seed=0`), so two runs
of identical code against identical input files should reproduce identical numbers; the leading
hypothesis — not confirmed — is that `pid_v2/data/bipia_train.jsonl`/`bipia_test.jsonl` were rebuilt
(re-running `data/build_benchmark.py` or `fetch_and_build.py`) at some point between the run that
produced `log_final.txt` and the run that produced `final_bipia_test.json`/`r2_detailed.json`, which
would change the exact attack insertions and hence every downstream number without any code change.

**What to use instead**: `results/r2_detailed.json` and `results/final_bipia_test.json` (mutually
consistent with each other, and independently re-confirmed above) are current. `log_final.txt` is left
on disk unedited, per this project's rule against editing existing result files; this note is the sibling
file marking it superseded. See `pid_v2/report_v4/LATENCY_CANONICAL.md` for the equivalent treatment of
latency numbers, and `pid_v2/results/v4/r2_headline_old_vs_new.csv` for the full recomputation.
