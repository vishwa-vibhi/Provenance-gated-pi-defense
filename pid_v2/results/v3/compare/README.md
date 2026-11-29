# Fair comparison: our detector vs. the DeBERTa baseline (Item 3)

Analysis only. No existing result file, detector code, or claim was changed. Source scripts:
`pid_v2/build_ours_v3fair.py` (generates our detector's per-document scores) and
`pid_v2/compare_v3.py` (all analysis below). No attack text is printed anywhere in this comparison.

## Files in this directory

| File | Contents |
|---|---|
| `fingerprint_check.json` | Per (protocol, seed): deberta vs. ours train_fingerprint and test_fingerprint, and whether each matched. |
| `item_A_per_seed.json` | Per (protocol, method, seed): AUROC, AUPRC, recall/realised-FPR (+ Wilson CI) at each method's own train-derived thr1 and thr5. |
| `injecagent_seed_variance_note.txt` | Explanation of why DeBERTa's deployable recall on LOBO_InjecAgent swings from 0.0 to 0.72 across seeds. Updated 2026-10-09: the original "smoother distribution" explanation was untested; it has now been tested (see next row) and partially retracted/refined. |
| `injecagent_distribution_test.json` | The actual test of the above: thr1, its test-clean percentile, positive counts above it, the p99-p99.9 clean-score gap, and the fraction of positives in that band, per method per seed; plus the OOF-training-score quantile neighbours for ours. Computed by `injecagent_distribution_test.py`. |
| `item_B_oracle_matched_fpr.json` | ORACLE recall at test FPR=1% and 5% (floor-based `metrics_v3.oracle_tpr_at_fpr` definition), mean +/- sd over 3 seeds. |
| `item_B_oracle_matched_fpr_interpolated.json` | Same cells recomputed with BOTH the floor-based and a linearly-interpolated threshold definition, plus a FRAGILE flag per cell (expected n_clean defining the threshold < 10). Computed by `oracle_recall_both_methods.py`. **LOBO_AgentDojo @ 1% FPR is FRAGILE and must not appear in headline claims** -- see COMPARISON_TABLE.md Item B. |
| `item_C_deployable.json` | DEPLOYABLE recall and realised FPR at each method's train-derived threshold, mean +/- sd over 3 seeds, with target-vs-realised FPR. |
| `item_D_paired_bootstrap.json` | Paired grouped bootstrap (1000 resamples over source-document groups) of (AUROC_deberta - AUROC_ours) and (ORACLE recall@5%FPR_deberta - ours), computed on scores averaged across the 3 seeds per document. |
| `item_E_latency.json` | Single-thread CPU ms/doc for both methods, same machine/protocol where stated, plus the un-verified `results/wp2/latency.json` numbers for reference. |
| `item_E_latency_ratios.json` | Per-protocol `deberta/ours` single-thread CPU latency ratio, computed by `fix_latency_ratios.py` directly from `item_E_latency.json` (corrects an earlier hand-computed "65x-315x" range to 67x-387x). |
| `COMPARISON_TABLE.md` | Human-readable tables for all of the above, with every recall/FPR number labelled ORACLE or DEPLOYABLE. |

Upstream inputs (copied, never overwritten, from the local DeBERTa run):
`results/v3/item3_baselines.json`, `results/v3/runs/*.json`, `results/v3/scores/deberta_*.npz`.
Our detector's fresh per-document scores: `results/v3/scores/ours_fair_*.npz`, with run metadata in
`results/v3/runs_ours_fair/*.json` and the aggregate in `results/v3/ours_fair_baselines.json`.

## Why a second "ours" run (`ours_fair_*`, not the existing `ours_*` from Item 5)

The task requires the same data for both methods, including `by_seed` data seeding, as the DeBERTa
notebook (`deberta_local_rtx4060.ipynb`) actually used (`DATA_SEED_MODE='by_seed'`: the seed changes which
documents `cap_groups`/`make_aug` sample for training, not just which fold split is drawn).

The existing `results/v3/scores/ours_*.npz` files (from `run_v3.py`, Item 5) do not satisfy this: they
call `eval_lobo2.fold_data(held, aug)` with no seed argument, so `cap_groups()`/`make_aug()` always use
their default `seed=0` regardless of the outer "seed" loop variable. This was verified empirically before
writing any new code: `ours_LOBO_BIPIA_seed0.npz` and `ours_LOBO_BIPIA_seed1.npz` have byte-identical
`score` and `group` arrays -- across those "seeds," neither the data nor the (deterministic) detector
changes at all. Those files also carry no `train_fingerprint`/`test_fingerprint` fields, so fingerprint
verification against DeBERTa is not possible from them. They were therefore **not reused**, and are
**not overwritten** (per the task's "do not change existing result files" instruction) -- they remain on
disk under their original names (`ours_LOBO_*_seed{0..4}.npz`, `ours_R2_seed{0..4}.npz`), unchanged.

Instead, `build_ours_v3fair.py` reproduces the notebook's own data-construction code verbatim
(`get_data(key, seed)`, `fingerprint(rows)`, both copied from `deberta_local_rtx4060.ipynb` cell 3),
calling `eval_lobo2.py`'s `cap_groups`/`make_aug`/`PAYLOADS`/`B_tr`/`B_te`/`I_ood`/`I_pt`/`A_all` (verified
side-by-side to have identical bodies/signatures and to load from the same files as the notebook's own
reimplementation of those same functions), with `ds = seed` threaded into `cap_groups` and `make_aug`
exactly as the notebook does. It fits `WindowInjectionDetector(W=8, stride=4,
feats=("word","char","delex","style"))` -- the same configuration used throughout this project's existing
LOBO/R2 results -- using 3-fold `GroupKFold` out-of-fold scoring for the train-derived threshold (the same
method `eval_lobo2.py`/`run_v3.py` always used), then fits on all of `train` and scores `test`. Output
files are written as `ours_fair_{PROTOCOL}_seed{S}.npz` (new name, so nothing existing is touched),
containing the same fields as the DeBERTa `.npz` files: `y, score, group, doc_id, domain, attack_cat,
thr1, thr5, train_fingerprint, test_fingerprint`.

## Check 1+2 result (run before any comparison): PASSED, no protocol stopped

For every one of the 4 protocols x 3 seeds = 12 (protocol, seed) pairs, `test_fingerprint` for `ours_fair`
equals `test_fingerprint` for `deberta` EXACTLY (byte-for-byte hex string match), and `train_fingerprint`
also matches exactly for every pair. See `fingerprint_check.json`. DeBERTa's own `train_fingerprint`
differs across seeds within a protocol (confirmed from `results/v3/item3_baselines.json`, e.g.
LOBO_AgentDojo seed0/1/2 = `0a1a66cf6470a831`/`9466406b4f9b65e9`/`dca3bdb10678c464`), exactly as expected
from `DATA_SEED_MODE='by_seed'`; `test_fingerprint` is constant across seeds within a protocol for both
methods, also as expected (test construction never depends on the seed). No protocol needed to be
stopped.

## Definitions

- **ORACLE**: the decision threshold is chosen using the TEST set's own negative (clean) scores
  (`metrics_v3.oracle_tpr_at_fpr`). This is an optimistic upper bound and is never a number a real deployment
  could compute in advance; it is reported only for Items B and D where explicitly asked for, and is
  always labelled ORACLE.
- **DEPLOYABLE**: the decision threshold (`thr1`, `thr5`) is the `(1 - target_fpr)`-quantile of each
  method's own out-of-fold clean TRAINING scores (`metrics_v3.fit_threshold`), computed before the test
  set is ever touched -- exactly as it would be chosen in a real deployment. Used in Items A and C.
- **AUROC/AUPRC**: threshold-free rank metrics, not labelled ORACLE/DEPLOYABLE.
- **Wilson 95% CI**: used for every realised-FPR number (a binomial proportion on a (usually) small clean
  test set).
- **"DeBERTa higher" / "ours higher"**: used ONLY where the Item-D paired bootstrap 95% CI excludes 0.
  Everywhere else (including every number in Items A-C taken alone) the text says "no clear difference"
  or simply reports both numbers without a verdict, per the task's reporting rule.

## Headline findings (see COMPARISON_TABLE.md for full numbers)

- **AUROC**: DeBERTa has a small but, under the paired bootstrap (Item D, scores pooled across seeds),
  statistically distinguishable-from-zero AUROC edge on all 4 protocols: LOBO_BIPIA +0.066
  [+0.047,+0.085], LOBO_InjecAgent +0.028 [+0.023,+0.034], LOBO_AgentDojo +0.031 [+0.003,+0.062], R2
  +0.016 [+0.009,+0.022]. The AgentDojo CI lower bound is close to 0.
- **ORACLE recall@5%FPR**: DeBERTa is higher on LOBO_InjecAgent (+0.087 [+0.067,+0.109]) and R2 (+0.115
  [+0.037,+0.177]); on LOBO_BIPIA and LOBO_AgentDojo there is no clear difference (CI includes 0). Note:
  LOBO_AgentDojo @5%FPR is borderline-FRAGILE (only ~9.5 clean docs expected to define the threshold) and
  LOBO_AgentDojo @1%FPR is FRAGILE (only ~1.9 clean docs) -- the @1%FPR oracle numbers for AgentDojo are
  NOT used anywhere in these headline findings; see COMPARISON_TABLE.md Item B and
  `item_B_oracle_matched_fpr_interpolated.json` for the fragility check (DeBERTa's AgentDojo@1%FPR recall
  is 0.142+-0.027 under the floor-based definition but 0.192+-0.095 under a linearly-interpolated
  threshold -- a 0.05 mean shift and a 3.5x larger sd from changing only how the threshold is
  interpolated between two of only ~2 relevant clean scores).
- **DEPLOYABLE (train-derived threshold) behaviour is where the two systems diverge most sharply**:
  - On LOBO_InjecAgent, DeBERTa's deployable recall@thr1 has roughly 10x the seed-to-seed standard
    deviation of ours (0.308 vs. 0.028 over the same 3 seeds) and is 0.000 for seed 1. This was tested,
    not just asserted (`injecagent_distribution_test.py` / `.json`): the thr1 percentile within each
    seed's own test clean-score distribution is similarly high for both methods every seed (deberta
    97.8-100.0%, ours 99.4-99.8%), and the raw clean-score gap right below that point is actually
    *narrower* for DeBERTa than for ours (0.18-0.30 vs. 1.13-1.41 score units) -- so "DeBERTa's test-score
    distribution is rougher" does not hold as a univariate claim and has been retracted from this note.
    What the data DO show: the fraction of all test positives sitting in that narrow top-clean-score band
    is itself unstable for DeBERTa across the 3 by-seed retrainings (24.0%/64.7%/52.2%) but stable for
    ours (29.8%/30.7%/31.1%). See `injecagent_seed_variance_note.txt` for the full tested mechanism.
  - On LOBO_AgentDojo, the train-derived threshold badly overshoots its 1% FPR target for BOTH methods
    (realised FPR 13-18%) -- a shared weakness of this protocol, not specific to either detector.
  - On LOBO_BIPIA and R2, DeBERTa's deployable recall is higher than ours at a comparable (DeBERTa
    slightly higher) realised FPR.
- **Latency**: on directly comparable, same-machine, same-protocol single-thread CPU numbers, our
  detector is roughly **67x-387x** faster per document than DeBERTa (9-24 ms/doc vs. 1137-4393 ms/doc
  across the 4 protocols: LOBO_BIPIA 67x, LOBO_InjecAgent 122x, LOBO_AgentDojo 195x, R2 387x). [Corrected
  2026-10-09: an earlier draft of this README stated "65x-315x", computed by hand; the per-protocol
  ratios are now computed by `fix_latency_ratios.py` directly from `item_E_latency.json`, see
  `item_E_latency_ratios.json`.] `results/wp2/latency.json`'s "ours" numbers were not independently
  verifiable as measured with the same protocol/machine and should not be cited against DeBERTa; the
  freshly-measured, directly-comparable numbers are in `item_E_latency.json`.

## Limitations

- **Single model.** Only `microsoft/deberta-v3-small` was fine-tuned; no other transformer baseline
  (e.g. DeBERTa-base, a different encoder) was run, so these numbers characterise one specific model
  choice, not "transformer baselines" in general.
- **Hyperparameters fixed in advance, not tuned.** The notebook fixes `lr=2e-5` (chosen by a sanity-check
  cascade over 3 candidates, not by validation search), `epochs=2`, `batch=32`, `max_len=40` before seeing
  any LOBO/R2 result; none of these were tuned against held-out performance. Our detector's config
  (`W=8, stride=4, feats=word+char+delex+style`) was selected in earlier work (see
  `SUMMARY.md`'s note that "the final configuration ... was selected after seeing these leave-one-out
  results, so they are slightly optimistic") and is reused unchanged here, not retuned for this
  comparison either.
- **20,000-window training cap.** `MAX_TRAIN_WINDOWS=20000` subsamples DeBERTa's training windows
  (keeping all positives up to half, then subsampling negatives); its effect on DeBERTa's ceiling
  performance was not separately measured.
- **2 epochs.** DeBERTa was fine-tuned for only 2 epochs per fold per seed; more epochs might change
  the AUROC gap in either direction and were not tried (cost).
- **3 seeds only.** Mean +/- sd over 3 seeds is a weak estimate of variance, especially visible in
  DeBERTa's LOBO_InjecAgent recall (sd=0.308 over n=3). The paired bootstrap (Item D) is the more reliable
  statement of which differences are distinguishable from 0, and even that pools only 3 seeds' worth of
  score variation per document before resampling.
- **Oracle numbers (Items B, D's recall@5%FPR) are optimistic by construction** and cannot be realised by
  an actual deployment; they are reported because the task asks for them, always labelled ORACLE.
- **Latency measured once, n=30 docs, seed 0 only**, single-thread, on a laptop CPU; not a production
  load test and does not include I/O, batching, or model-loading time for either method.
- **No test-time data leakage was reintroduced**: thresholds for every DEPLOYABLE number came only from
  each run's own out-of-fold training scores; this was not altered from the existing codebase's
  methodology (`metrics_v3.fit_threshold`/`apply_threshold`).
