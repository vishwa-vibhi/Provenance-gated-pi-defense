# Calibration-exchangeability experiment -- pre-registration

**Status: DESIGN ONLY, finalized. Nothing has been run yet; the runner script is being written immediately
after this document, per standing instruction, with a time estimate given before it executes.**
First written: 2026-11-13; amended same day after the user's confirmation of the open items in the
original Section 7 (now resolved, see Section 7 below) and four additional requirements (S2 label, S3
evaluation redefinition, per-cell document counts, Wilson/bootstrap intervals, the 1%-vs-5% primacy note).
This is a new experiment -- no earlier version of this document exists anywhere in this project (checked:
no `PREREGISTRATION.md`, no file mentioning "exchangeab*"/"conformal" anywhere under
`prompt_injection_defense/`, confirmed by a full-tree search before writing this). The user's instruction
described this as an "amendment"; since no base document was found, that amendment is written directly
into this version rather than as a diff against something that doesn't exist on disk.

## 1. Motivation (why the naive design is insufficient)

Every deployable threshold already computed elsewhere in this project (`metrics_v3.fit_threshold`, the
nested-LOBO deployable thresholds, ProtectAI's 99th-percentile threshold) is fit from clean documents that
come from the *same* benchmark as the one it is then evaluated against (train-pool clean docs for one
benchmark, test-set clean docs from that same benchmark's distribution). Clean calibration documents and
clean evaluation documents drawn from the same benchmark are exchangeable by construction -- so a result
showing "realised FPR ~ alpha" under that setup only confirms exchangeability theory (split-conformal /
quantile-threshold validity), not whether the project's actual deployment calibration is trustworthy when
the real world is not exchangeable with the calibration source. This experiment tests that directly, with
three calibration sources per (method, protocol, seed), instead of one.

## 2. The three calibration sources (S1/S2/S3)

For every **protocol** (an evaluation benchmark: BIPIA, InjecAgent, or AgentDojo -- see Section 3 for why
there are only 3, not 4), the **evaluation set is always that protocol's own remaining clean documents
(whichever were not drawn into that calibration round) plus all of its poisoned documents** -- same
definition for S1, S2, and S3, so the three conditions differ only in where the calibration clean
documents come from, nothing else.

- **S1 (exchangeable baseline).** Calibration clean documents are drawn from the protocol's *own* test-set
  clean pool (the same file the evaluation set's clean documents come from). Excluded from that draw's
  evaluation set, per draw, so no document is ever scored as both calibration and evaluation in the same
  draw. This is deliberately the "best case" / sanity-check condition.
- **S2 ("far mismatch": different benchmark).** Calibration clean documents are drawn from **JB-wild**
  (`pid_v2/data/jbwild_direct.jsonl`), used here purely as an independent pool of clean documents.
  **Verified, not assumed**: JB-wild is never referenced by `eval_lobo2.py` (the data loader behind every
  nested-LOBO training/test split) or by `nested_lobo_v2.py` -- grepped the whole non-`.venv311` codebase
  for "jbwild"; it only appears in an older, separate pipeline (`eval_direct.py`, `eval_original.py`,
  `run_v3.py`, `data/build_direct.py`) that is not part of the nested-LOBO training rotation. So none of
  the three LOBO-selected detectors (LOBO_BIPIA / LOBO_InjecAgent / LOBO_AgentDojo) have ever seen JB-wild
  in training, for any protocol -- it is a valid "different benchmark not in training" source for all
  three, exactly satisfying the caveat in the user's instruction. JB-wild has 771 clean (`label=0`) and 771
  poisoned documents, domain field uniformly `"direct"` (no sub-domains).
  **Label requested by the user: "JB-wild clean items are short prompts, not documents with embedded
  content." Checked, and partially corrected rather than copied as-is**: the "not documents with embedded
  content" half is confirmed by reading sample clean rows directly -- JB-wild's clean items are standalone
  jailbreak-style role-play/instruction prompts (e.g. "Your task is to write a full article on... act as
  TeacherCodeGPT..."), structurally a direct prompt, not a host document that something could be embedded
  into, unlike BIPIA/InjecAgent/AgentDojo's own clean documents. But the **"short" half is wrong, measured
  directly**: JB-wild clean text length is median 283 words / mean 239.8 words (n=771), actually *longer*
  on average than BIPIA's own clean documents (median 130.5 / mean 165.7 words, n=200) -- not shorter. The
  label used in this document is therefore: **"far mismatch: JB-wild clean items are standalone jailbreak-
  style prompts, not host documents with embedded content -- and not shorter than this project's own
  documents (median 283 vs 130.5 words); the mismatch is structural/stylistic, not a length effect."**
- **S3 (domain mismatch within the same benchmark).** Calibration clean documents are drawn from a single
  domain of the protocol's own test-set clean pool. **Evaluation set for S3 is the OTHER TWO domains'
  clean + poisoned documents only** (per the user's confirmation) -- the calibration domain is excluded
  from evaluation entirely, not merely the drawn k documents, which is a stronger mismatch test than S1's
  per-draw exclusion. This makes each S3 domain variant's evaluation set smaller and *fixed* (independent
  of k), unlike S1/S2 where the evaluation clean count depends on k (S1) or not at all (S2) -- see Section
  3's updated table for the exact counts. **Checked per protocol, not assumed**: only BIPIA has more than
  one domain value in its data. InjecAgent's `domain` field is uniformly `"toolresp"` for every row, and
  AgentDojo's is uniformly `"agentdojo"` for every row (and AgentDojo carries no other grouping field, e.g.
  no per-suite label on any row) -- confirmed by reading the raw `.jsonl` files directly. **S3 is reported
  as N/A for InjecAgent and AgentDojo**, exactly per the user's own fallback instruction ("say if none exist
  for a benchmark"), not silently skipped.

## 3. Protocols, and exact document counts (verified from the raw data files, not estimated)

| Protocol | Evaluation set (file) | Clean / poisoned in eval file | S1 calib pool / S1 eval clean | S2 calib pool (JB-wild clean) / S2 eval clean | S3 calib pool by domain / S3 eval clean (other two domains) |
|---|---|---|---|---|---|
| BIPIA | `data/bipia_test.jsonl` | 200 clean / 600 poisoned | 200 / (200-k) | 771 / 200 (fixed) | email: 50 / 150 (table+code); table: 100 / 100 (email+code); code: 50 / 150 (email+table) |
| InjecAgent | `data/injecagent_ood.jsonl` | 2108 clean / 2108 poisoned | 2108 / (2108-k) | 771 / 2108 (fixed) | N/A (single domain value `toolresp`) |
| AgentDojo | `data/agentdojo_ipi.jsonl` | 190 clean / 120 poisoned | 190 / (190-k) | 771 / 190 (fixed) | N/A (single domain value `agentdojo`) |

BIPIA's S3 eval-clean counts above come directly from its verified clean-by-domain breakdown (email=50,
table=100, code=50 clean; email=150, table=300, code=150 poisoned, all read directly from
`bipia_test.jsonl`): calibrating on email (50 clean) evaluates on table+code (100+50=150 clean, 300+150=450
poisoned); calibrating on table (100 clean) evaluates on email+code (50+50=100 clean, 150+150=300
poisoned); calibrating on code (50 clean) evaluates on email+table (50+100=150 clean, 150+300=450
poisoned). **Every table in the final report states both the calibration-document count (k, and the pool
cap) and the evaluation-clean-document count for that exact cell**, per the user's explicit requirement --
not just one or the other.

There is no independent 4th benchmark. The "R2" label used elsewhere in this project's tables
(`report_v4/phase3_prep/deberta_base_vs_ours.json`, `build_ours_v3fair.py`) is **not** a separate dataset --
checked `build_ours_v3fair.py:66-69`: R2's test set is literally BIPIA's own test set (`B_te`), only its
*training* composition differs (it includes some BIPIA training documents, unlike the nested LOBO_BIPIA
config). R2 is therefore excluded from this experiment's protocol list -- including it would silently
double-count BIPIA under a different name.

`hardneg_test.jsonl`/`hardneg_train.jsonl` (27 + 30 clean documents) were also checked as a possible extra
source: their own `source` field is `"bipia_clean"`, i.e. they are themselves drawn from BIPIA's clean
corpus, not an independent benchmark -- excluded from S2 for that reason, and too few documents (max 57
combined) to be a useful standalone source at the requested k values. Not used in this design; flagging
here so it isn't silently forgotten as a possible future addition.

## 4. Grid and procedure

- **k (calibration-set size):** {20, 50, 100, 200}, capped at the pool size when the pool is smaller
  (every (source, protocol, domain) cap is listed in the table above or in Section 2's S3 note -- e.g. BIPIA
  S3-email and S3-code cap at k=50, BIPIA S3-table caps at k=100; nothing caps below 20 anywhere in this
  design). Every reported cell states which k values were actually reachable for that cell.
- **alpha (target FPR):** {0.01, 0.05}. **alpha=0.05 is the primary result.** alpha=0.01 is reported in
  every table alongside it, but explicitly flagged as noisy wherever the evaluation-clean count is ~200 or
  smaller (BIPIA overall and every BIPIA S3 domain, AgentDojo overall) -- a Wilson interval at n=200,
  p=0.01 already spans roughly [0.0, 0.035], so a single-digit-count difference in false positives moves
  the estimate by a large fraction of the target itself. This is stated up front, not discovered after the
  fact.
- **Threshold rule (exact, for reproducibility):** sort the k calibration scores ascending; the threshold
  is the `ceil((1-alpha)*k)`-th order statistic (1-indexed), i.e. `numpy.quantile(scores, 1-alpha,
  method="higher")` -- the plain empirical quantile, confirmed by the user to replace
  `metrics_v3.fit_threshold`'s grid search for these draws (that function needs both classes and a
  calibration draw here is clean-only by construction). `fit_threshold` is kept, but only for a separate
  **train-derived comparator** row (Section 5a) -- the threshold each method's existing pipeline would
  actually have produced, as a reference point alongside the new S1/S2/S3 draws, not replaced by them.
- **Draws:** 1000 independent draws per (method, protocol, seed, source, domain-if-S3, k, alpha): each draw
  samples k calibration documents without replacement from the source pool, computes the threshold above,
  then applies that threshold to the protocol's evaluation set for that source (Section 3's table; S1
  excludes this draw's own k documents from its evaluation clean count, S2 and S3 do not since their
  calibration pool is disjoint from evaluation by construction) and records the realised FPR (fraction of
  evaluation clean documents scored at or above threshold). Each (k, alpha) pair within a cell draws its
  own independent set of 1000 draws -- larger k is not built by extending a smaller k's draw.
- **Reported per cell:** the calibration-document count (k, and whether the pool capped it below the
  requested value) and the evaluation-clean-document count (Section 3's table, exact per source/domain --
  both counts in every cell, per the user's explicit requirement); mean realised FPR across the 1000
  draws; its 2.5th/97.5th percentile interval across those draws (this is the "bootstrap interval" the
  user asked for -- it is a resampling interval over the *calibration* draw, not over evaluation documents,
  so it is not the same statistic as Phase 5's document-level bootstrap); and, separately, a Wilson 95% CI
  on the mean realised FPR treating it as a binomial proportion at the fixed evaluation-clean count (the
  "Wilson interval" the user asked for) -- this second interval reflects fixed-n sampling precision at the
  evaluation set's actual size, which the draw-percentile interval alone does not capture.

## 5. Methods in scope for this design, and their feasibility (checked, not assumed)

| Method | In scope now? | Why |
|---|---|---|
| `ours_fair` (`WindowInjectionDetector`, the project's primary detector) | **Yes** | Already deterministically refittable per protocol/seed (same pattern as `local_doc_variant.py::refit_lobo_bipia_detector`); scoring JB-wild's 771 new documents is a few milliseconds of CPU, zero new cost. |
| TF-IDF+LR (classical baseline) | **Yes** | `sklearn`, CPU-only, refit per protocol/seed from the existing baseline logic in `wp2_baselines.py`; scoring JB-wild is instant. |
| ProtectAI zero-shot (`protectai/deberta-v3-base-prompt-injection-v2`) | **Yes** | Model already cached locally (`~/.cache/huggingface/hub/models--protectai--deberta-v3-base-prompt-injection-v2`, verified present); it is not fine-tuned per protocol (same frozen weights every time), so only ONE new inference pass over JB-wild's 771 documents is needed, reused across all protocols/seeds. Per-protocol/seed scores on BIPIA/InjecAgent/AgentDojo's own test and training documents are already cached (`results/v3_protectai_zeroshot/scores/*.npz`, confirmed present for all 3 protocols x 3 seeds x {doc,window} mode) -- no rescoring needed there. |
| DeBERTa-v3-small, DeBERTa-v3-base (fine-tuned per protocol/seed) | **BLOCKED, not included yet** | These are fine-tuned per protocol/seed, not zero-shot. Checked for saved model weights (`.safetensors`, `pytorch_model.bin`, any checkpoint directory) anywhere in the project tree: **none found** -- only their resulting per-document *scores* on the original benchmarks were kept (`results/v3_deberta/scores`, `results/v3_deberta_base/scores`), not the fitted models themselves. Scoring JB-wild with these would require either locating the actual trained weights (possibly only on Colab, not synced locally) or re-fine-tuning from scratch per protocol/seed -- the latter is GPU training and needs your explicit go-ahead plus a time estimate before it happens, per standing project rule. **Not pursued in this round; flagged here rather than silently dropped.** |

So this round's method list is **{ours_fair, TF-IDF+LR, ProtectAI zero-shot}**, 3 protocols, 3 seeds each
(0,1,2, matching this project's existing 3-seed convention) = 9 (protocol, seed) cells per method, x 3
sources (S1 always; S2 always; S3 only for BIPIA, x3 domains) x 4 k-values (capped where noted) x 2 alphas
x 1000 draws.

**Efficiency/correctness note on ProtectAI and seeds**: ProtectAI's weights are frozen and never trained
here, so its S1/S2/S3 draws depend only on the (fixed) evaluation documents and JB-wild -- neither varies
by seed. Running the same draws 3x per protocol under 3 different seed labels would reproduce bit-identical
numbers and mislabel them as if they carried seed-to-seed variability they do not have. **ProtectAI's
S1/S2/S3 draw tables are therefore computed once per protocol (not x3 seeds)**, reported as such; this is
a deliberate efficiency/correctness choice, not an omission.

### 5a. Train-derived comparator (uses `fit_threshold`, per the user's confirmation)

For each method/protocol/seed/alpha, one additional **non-drawn** reference value: the realised FPR on
that protocol's evaluation set using the threshold that method's *existing* pipeline would actually
produce (`metrics_v3.fit_threshold` applied to that method's own training-pool out-of-fold clean scores at
the target alpha) -- not a draw distribution, a single number, reported alongside the S1/S2/S3 draws as
"what the project already does" for comparison.
- `ours_fair`: reuses the already-saved `thr1`/OOF process from `results/v4/nested/runs/LOBO_<protocol>_
  seed<seed>.json` directly (same nested-selected PRIMARY config: BIPIA W=12/stride=6/aug=0; InjecAgent
  W=12/stride=6/aug=400; AgentDojo W=8/stride=4/aug=1200) -- no new fitting needed for this row.
- TF-IDF+LR: computed fresh (it has no existing cache at all, see below), via the same GroupKFold-OOF +
  `fit_threshold` recipe `nested_lobo_v2.py` uses for `ours_fair`, on the identical PRIMARY-config train
  rows (same `get_data_for_config` call).
- ProtectAI: reuses the already-cached `thr1` field in `results/v3_protectai_zeroshot/scores/protectai_
  LOBO_<protocol>_seed<seed>_window.npz`. **Caveat, stated plainly, not hidden**: that cached threshold was
  derived under the *disclosed* (non-nested) training composition (`build_ours_v3fair.get_data`, fixed
  aug=400 for every protocol), not the nested-selected PRIMARY aug values above -- re-deriving it under the
  PRIMARY aug would need a fresh ProtectAI inference pass over each protocol's training documents, which
  is more than the user's explicit scope for this round ("one new ProtectAI inference pass on JB-wild
  clean documents"). The evaluation-side scores ProtectAI reuses are unaffected by this (the frozen model's
  scores on test documents don't depend on which training rows were used) -- only this one comparator row
  carries the caveat, labelled as such in every table it appears in.

### 5b. TF-IDF+LR has no existing score cache -- corrects an implicit assumption in Section 5 above

Checked directly (not assumed): `results/v4/tfidf_lr_tuned_sweep.json` is an 8-configuration sweep's
*aggregate* metrics (AUROC/F1 per config), not per-document scores, and it uses the older `fold_data()`
data construction, not the nested-selected PRIMARY configs. There is no cached per-document TF-IDF+LR score
file anywhere in the project. So, unlike `ours_fair` and ProtectAI, **TF-IDF+LR's evaluation-side scores
on BIPIA/InjecAgent/AgentDojo are also freshly computed by the runner**, not reused from a cache -- still
CPU-only and fast (`sklearn`, the fixed untuned `wp2_baselines.DocTFIDF` configuration, not the 8-way
sweep), but this is slightly more new computation than the original Section 5 implied ("refit... scoring
JB-wild is instant") when it only explicitly called out JB-wild as new. Corrected here rather than left
inconsistent with what the runner actually does.

DeBERTa-small/base can be added later as a separate, explicitly-approved extension -- see Section 9.

## 6. Pre-registered expectations (written now, before any draw is run)

- **S1** should show realised FPR close to its target alpha on average across draws (within the
  draw-to-draw spread implied by k and the evaluation set's own size) -- this is the expected, "theory
  confirmed" case, not a finding in itself.
- **S2 and S3 may show realised FPR exceeding alpha**, and **the size of that excess is what this
  experiment is actually measuring** -- not pre-registered as a specific number, since that is exactly the
  open question. A larger excess under S2 (benchmark mismatch) than S3 (domain mismatch within the same
  benchmark), or vice versa, would itself be a reportable finding, not assumed either way here.
- **No source is dropped after seeing results.** All of S1/S2/S3 (and all applicable S3 domains) are
  reported for every method/protocol/seed this round, pass or fail, including if S1 itself turns out not
  to track alpha closely (which would point to a problem with the quantile-threshold procedure itself,
  not with S2/S3).

## 7. Resolved (user confirmed 2026-11-13)

1. **BIPIA S3 domain choice**: CONFIRMED -- run S3 for all three domains (email/table/code), each
   evaluated against the clean+poisoned documents of the *other two* domains only (not the full
   domain-mixed set as originally drafted -- see Section 2/3's updated S3 definition above).
2. **Threshold rule**: CONFIRMED -- plain order-statistic/quantile threshold for every S1/S2/S3 draw;
   `fit_threshold` kept only for the train-derived comparator (Section 5a).
3. **DeBERTa-small/base**: CONFIRMED skip for this round -- see Section 9.

## 8. Zero-cost / safety statement

No GPU training in this round (ProtectAI is zero-shot inference only, already cached locally; `ours_fair`
and TF-IDF+LR are CPU-only). No new downloads over 2 GB. No API keys. No attack/payload text will be
printed by the runner script this design leads to -- only counts, rates, and intervals. This document is
hashed (SHA-256) once finalized and the hash logged in `CHANGELOG_v4.md`, consistent with this project's
existing pre-registration convention (the local-doc-variant marker/payload hashes in
`report_v4/phase5_prep/PHASE5_DESIGN.md`); the hash is recomputed and re-logged whenever this document
changes before the runner has used it, exactly as happened for this amendment.

## 9. DeBERTa-v3-small/base -- phase 2, not run, conditional (per the user's instruction)

Explicitly deferred, not dropped: **"phase 2, conditional on phase-1 results, one seed per LOBO fold, save
the weights, scores labelled as a new run (not bit-identical to old ones)."** Concretely, if pursued:
one seed (seed=0, matching this project's default) per protocol (BIPIA/InjecAgent/AgentDojo) x 2 sizes
(small/base) = 6 fine-tuning runs under the nested-selected PRIMARY aug per protocol (not the disclosed
aug=400 the old DeBERTa runs used) -- so these would NOT be bit-identical to the existing `results/
v3_deberta/` / `results/v3_deberta_base/` scores even on the same protocol, and must be saved to a new,
clearly-labelled directory (e.g. `results/v4/deberta_primary/`) with the model weights themselves retained
this time (the gap that blocked phase 1, Section 5), so a future JB-wild/S2 rescoring doesn't hit the same
wall. This is GPU fine-tuning -- per standing project rule, requires an explicit go-ahead and a time
estimate before anything runs, and is conditional on what phase 1 (this document) actually finds: if S1
already fails to track alpha for the simpler methods, or if the whole exercise seems unlikely to change
the project's conclusions, phase 2 may not be worth running at all. Not started.

## Update, 2026-11-22 -- DeBERTa-small added

DeBERTa-v3-small phase-2 training (`report_v4/v5_nested_prep/run_deberta_v3_small_phase2.py`, one seed=0
per LOBO fold, weights saved to `C:\pid_ckpt\deberta_v3_small_phase2\`) has finished, resolving the blocker
recorded in Section 5 ("no saved weights"). DeBERTa-small has been added to this experiment's S1/S2/S3
calibration tables as an **extension**, not a change to the pre-registered protocol: same k grid
{20,50,100,200} (capped per pool, exactly as for the other three methods), same alpha grid {0.05,0.01},
same 1000-draw `numpy.quantile(scores, 1-alpha, method="higher")` rule, same per-protocol evaluation-set
definitions (Section 3), same S3-only-for-BIPIA rule (confirmed directly: InjecAgent's and AgentDojo's
DeBERTa-small test scores carry a uniform `domain` field, `"toolresp"` and `"agentdojo"` respectively,
matching Section 2's existing justification for the other methods).

Implemented in `report_v4/calibration_prep/add_deberta_small_to_calibration.py`, which imports
`draws_s1`/`draws_disjoint`/`summarize_draws` directly from `calibration_runner.py` (not re-derived) so it
cannot silently drift from the draw mechanics this document specifies. Inputs: the saved `.npz` score
files under `results/v5_deberta_small_phase2/scores/` (test-set scores for S1/S3, JB-wild scores for S2)
and the fold's own already-fitted `thr1`/`thr5` (from `results/v5_deberta_small_phase2/runs/LOBO_*_seed0.
json`) for the Section 5a train-derived comparator row (reused as-is, not refit). CPU-only, pure numpy
arithmetic over already-saved arrays, no model inference; actual run time 9.89s total (BIPIA 5.21s,
InjecAgent 2.43s, AgentDojo 2.25s), under the sub-minute estimate given before running.

Outputs (new files, nothing existing overwritten): `report_v4/calibration_prep/
calibration_result_deberta_small.json` (raw per-cell results) and `report_v4/calibration_prep/
CALIBRATION_DEBERTA_SMALL_ADDENDUM.md` (per-cell markdown table: calibration k used/capped, evaluation-
clean count, mean realised FPR across 1000 draws, draw-percentile 95% interval, Wilson 95% CI -- same
reporting style as the existing tables).

**One direction caveat, stated here so it is not confused with a different number already in this
project**: this addendum's S2 calibrates ON JB-wild and evaluates on the protocol's own clean test pool
(the direction this document's S2 always used). This is NOT the same statistic as phase-2's own
`jbwild_fpr_at_thr1/5` field (which calibrates on the fold's own training-pool OOF clean scores and
evaluates ON JB-wild -- the opposite direction). The two numbers are not comparable to each other without
knowing which direction produced them.

Previous SHA-256 of this document (confirmed immediately before this edit, matches the value cited in
`calibration_runner.py`'s own docstring): `ccdfe27b317db71c3007369bdfdf5a17f8277296ab07576cf35517dc643fbad3`.
New SHA-256 after this Update section was appended: **computed and logged in `CHANGELOG_v4.md`** (this
document's own text cannot contain its own post-edit hash without becoming stale the instant it's
written, so per this project's existing convention the new hash is recorded in the changelog, not inline
here).
