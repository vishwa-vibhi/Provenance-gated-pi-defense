# Phase 3 Time Estimates — Nothing Below Has Been Run

All three items are prepared only, per the task's rule ("anything on a GPU or taking over about 30
minutes: write the script and the exact command, estimate the time, and ask before running").

## Item 2 — `deberta-v3-base` (GPU, RTX 4060 Laptop, 8 GB)

**UPDATE 2026-10-31, after the `--smoke` run: the architecture-heuristic estimate below (6-9 hours) is
superseded. The smoke run (LOBO_BIPIA, seed 0) is now measured, not estimated:**
- **fold_total_s = 1958.8 s = 32.6 min** (this one fold: 3 OOF folds' training + final full-data
  training + test scoring; excludes the one-time sanity-check cost of 166 s = 2.8 min, which happens
  once regardless of how many folds run).
- **Peak GPU memory: 5180 MB** (`torch.cuda.max_memory_allocated()`, reset at process start), comfortably
  under the RTX 4060 Laptop's 8187 MB. `BATCH=32` at `max_len=40` fits without needing to drop to 16.
- **NaN guard: did not trigger.** Every training epoch (3 OOF folds x 2 epochs + 1 final-train x 2
  epochs = 8 epochs total) reported `bad_batches=0`; no `TrainingFailure` was raised; the run exited 0.
- **Fingerprints match the small-model run exactly**: train `f3f400287e5124c9`, test `747e792c24983645`
  — identical to `results/v3/item3_baselines.json`'s own `LOBO_BIPIA` seed-0 fingerprints.
- **Updated full-run estimate**: scaling factor = measured base-model fold time / measured small-model
  fold time for the SAME fold (LOBO_BIPIA seed 0) = 1958.8 / 546.5 = **3.58x** (well above the 1.5-2.5x
  architecture heuristic below — reported as the real number, not reconciled against the heuristic).
  Applying this single ratio to each of the 12 individual `deberta-v3-small` `fold_total_s` values in
  `results/v3/item3_baselines.json` (not just multiplying the small-model's 3.84h total by 3.58, since
  per-protocol fold sizes differ substantially -- InjecAgent's test set alone is 4216 docs vs.
  AgentDojo's 310) and summing: **≈ 826 minutes ≈ 13.8 hours** for the full 12-fold run. This is an
  extrapolation from one measured fold (INFERRED for the other 11, not separately measured) assuming the
  ratio is roughly constant across protocols, which is plausible (batch size and `max_len` are fixed
  constants, so the per-step compute ratio should not depend much on protocol) but not verified.

**Superseded estimate, not measured (kept for the record): roughly 6-9 hours for the full run (4
protocols x 3 seeds = 12 folds), built from the actually-recorded `deberta-v3-small` times, scaled by an
architecture-based factor.**

Basis: `results/v3_deberta/runs/*.json`'s own `fold_total_s` fields (each fold's actual wall-clock time
on this exact machine, this exact GPU) sum to **13,832 s ≈ 230.5 minutes ≈ 3.84 hours** for all 12
`deberta-v3-small` folds. `deberta-v3-base` has roughly double the transformer layers of
`deberta-v3-small` at the same hidden width (6 vs. 12 layers is the commonly-cited DeBERTaV3 small/base
split), so forward+backward compute per training step is expected to be roughly 1.5-2.5x higher at the
same batch size and sequence length — this is a scaling heuristic, not a measurement, stated as such.
Applying a 2x midpoint: **≈ 461 minutes ≈ 7.7 hours**, with the explicit caveat that the true multiplier
could reasonably be anywhere in the 1.5-2.5x range (≈ 5.8-9.6 hours), and that if `BATCH=32` at
`max_len=40` does not fit in 8 GB for the larger model (plausible but unconfirmed — not tested), the
script would need `BATCH=16`, which would roughly double the estimate again on top of the above.

**Recommendation, not yet acted on**: run `python run_deberta_v3_base.py --smoke` first (one protocol,
one seed; estimated ≈ 25-45 minutes by the same scaling logic applied to the small model's own
`LOBO_BIPIA` seed-0 time of 546 s/9.1 min) to get a real, machine-measured per-fold time before
committing to the full ~6-9 hour run.

**Exact command** (once approved):
```
conda activate pid
cd pid_v2/report_v4/phase3_prep
python run_deberta_v3_base.py --smoke     # recommended first step, ~25-45 min estimated
python run_deberta_v3_base.py             # full run, ~6-9 hours estimated
```

## Item 1 — ProtectAI zero-shot (GPU for a batched forward pass only, no training)

Not a training run — only inference (scoring) over the existing test sets. The original notebook's own
optional cell 8 scaffolding (`RUN_ZEROSHOT`) scores in two modes (`window`, `doc`) over each protocol's
clean-training and test rows. Rough estimate, by analogy to `deberta-v3-small`'s own GPU-batched
inference numbers (`results/v3/compare/item_E_latency.json`'s `deberta_gpu_batched_ms_per_doc`: 9.7-66.6
ms/doc) and this baseline being a similarly-sized `deberta-v3-base` architecture: **likely under 10
minutes total for all 4 protocols' test sets in `doc` mode** (no training, no epochs, no backward
pass) — this is a loose estimate since inference-only cost is small either way, but it is still a GPU
step that was not run without asking, per the task's rule. **No code changes are needed** to run
this — `RUN_ZEROSHOT = True` in `deberta_local_rtx4060.ipynb` cell 2 and re-running cell 8 is sufficient,
confirmed correct against the live model card/config in `PROTECTAI_VERIFICATION.md`.

## Item 3 — TF-IDF + LR tuned baseline (CPU only)

Prepared in `tfidf_lr_tuned_sweep.py` (same directory). CPU-only; estimated **under 15 minutes total**
for the full 8-config x 3-seed x 4-protocol sweep (96 fits), based on the existing `wp2/baselines.json`
`C3_tfidf_lr` row's own recorded `latency_ms_per_doc` figures (0.16-0.80 ms/doc) implying each fit+score
pass over a few hundred to a few thousand documents is itself fast; TF-IDF fitting is the dominant one-
time cost per config and is still small relative to any of the transformer runs above. **Not run**, per
this round's "prepare only" instruction, even though it is CPU-only and well under the 30-minute
threshold that would otherwise make running it unobjectionable on its own — held back specifically
because this message said "prepare only" for Phase 3 as a whole.
