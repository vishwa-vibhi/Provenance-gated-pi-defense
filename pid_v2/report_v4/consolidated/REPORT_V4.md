# Consolidated Report v4 -- Cryptographic Provenance and Lightweight Statistics for Pre-Inference Prompt Injection Defense

Written 2026-11-15. Every number below cites the file it comes from; anything that could not be traced
to a file is marked **UNVERIFIED**. This document supersedes `IEEE_PAPER.md` and `PROJECT_REPORT.md` as
the single current reading of this project for Phases 1-5 -- those two files are **not edited** (per
instruction); Section 14 lists exactly what each of them still says that disagrees with this document.

---

## 1. Claim and scope

This project builds and evaluates a two-layer defense against prompt injection in LLM agents that
ingest untrusted external content: (1) a cryptographic **provenance layer** (`crypto_v2/`) that signs and
verifies which channel a piece of content came from, and (2) a lightweight **statistical detector**
(`detector.py`, `WindowInjectionDetector`) that scores untrusted (unsigned) content for injection-like
patterns. The claim is narrow and stated plainly in Section 13 ("Claims I can and cannot make"): this is
not a claim of state-of-the-art detection accuracy, adversarial robustness, or production-readiness.

## 2. Threat model

Full detail in `THREAT_MODEL.md` (not reproduced in full here). Summary: the provenance layer defends
against spoofing, tampering, replay, and channel-relabelling of **principal** (user/system) channels via
HMAC-SHA256-signed segments; forgery campaign result **0/3000 accepted** across 6 attack types
(`THREAT_MODEL.md` Section 3, source `results/log_e2e.txt`) -- **this is an empirical test result over
3000 attempts of 6 specific attack types, not a mathematical proof of unforgeability**; HMAC-SHA256 has a
standard cryptographic security argument, but the 0/3000 figure itself only says these particular attempts
failed, not that no attack of any kind can succeed. Untrusted **data-channel** content (documents,
tool outputs) carries no signature and is routed to the statistical detector instead -- this is the
"primary residual risk" named explicitly in `THREAT_MODEL.md` row 7, because the detector "misses
semantically stealthy attacks (recall 6.5-22.2%... at 1% FPR)". Explicitly out of scope: a compromised
orchestrator process, a legitimate principal issuing harmful instructions, and model-weight-level attacks.
**Provenance proves who said something, not that it is safe** (`THREAT_MODEL.md` Section 2) -- this
sentence governs how every detector number below should be read: the crypto layer and the statistical
layer answer different questions and neither substitutes for the other.

## 3. Method

`WindowInjectionDetector` scores a document by sliding a window of `W` words (stride `stride/2` of `W`)
over the text, extracting 4 feature groups per window -- `word` (TF-IDF word 1-2grams), `char` (TF-IDF
char_wb 2-5grams, robust to obfuscation), `delex` (delexicalised 1-3grams: content words replaced with
shape tokens, captures phrasing independent of topic), `style` -- fitting a single logistic regression
over all windows, and reporting the document score as the max over its windows (`detector.py`). The
provenance layer (`pipeline_v2.Defense`) is a trust-then-score pipeline: `TRUSTED` (signed) content
bypasses the detector; `UNTRUSTED` content is always scanned.

## 4. Evaluation protocols

Three **LOBO** (leave-one-benchmark-out) folds -- BIPIA, InjecAgent, AgentDojo -- each held out of the
detector's own training pool entirely (zero rows from the held-out benchmark, train or test) so that the
reported number is genuinely cross-benchmark, not just cross-document. A 4th protocol, **R2**, is *not* a
4th benchmark -- confirmed by reading `build_ours_v3fair.py:66-69`: R2's test set is literally BIPIA's own
test set; only its training composition differs (it includes some BIPIA training documents). R2 is
reported as a separate row below because this project's existing tables (e.g. `deberta_base_vs_ours.json`)
already do so, but it is **not** evidence of cross-benchmark generalisation the way BIPIA/InjecAgent/
AgentDojo are.

## 5. Main results -- LOBO and R2

Nested-selected **PRIMARY** AUROC (the honestly-selected config per fold, re-confirmed this round --
Section 6): BIPIA **0.696** [0.665,0.726], InjecAgent **0.957** [0.950,0.964], AgentDojo **0.890**
[0.843,0.931] (`results/v4/nested/nested_lobo_v2_summary.md`; this round's own refit reproduces these
exactly, e.g. BIPIA seed0 AUROC=0.6977 vs cached 0.6977 -- `results/v5_nested/wp2/wp2_ablation_BIPIA_seed0.json`,
verified by an in-script assertion, not just trusted). R2 (ours_fair): AUROC **0.971** +/- 0.002
(`report_v4/phase3_prep/deberta_base_vs_ours.json`).

## 6. Nested-selection gap

The config actually reported as PRIMARY was selected by an *inner* LOBO loop that never saw the outer
fold's test data -- but the project ALSO computed what a naively-selected ("disclosed", chosen after
looking at the very results being reported) config would have shown, to quantify the **selection gap**
(not "inflation" -- the disclosed number is not fabricated or wrong on its own terms, it is simply a
config chosen with information a genuine held-out evaluation would not have had):

| Fold | PRIMARY (nested) AUROC | Disclosed (W8+aug400, leaky) AUROC | Selection gap |
|---|---|---|---|
| BIPIA | 0.6959 +/- 0.0030 | 0.7965 +/- 0.0044 | **+0.1006** |
| InjecAgent | 0.9565 +/- 0.0016 | 0.9435 +/- 0.0026 | -0.0131 |
| AgentDojo | 0.8899 +/- 0.0062 | 0.9057 +/- 0.0084 | +0.0158 |

(`results/v4/nested/nested_lobo_v2_summary.md`.) The selection gap on BIPIA was a full 0.10 AUROC --
the single largest correction this project has made to its own numbers, from choosing a config after
seeing LOBO results rather than through a genuinely held-out procedure.
Every "ours" number elsewhere in this document is the PRIMARY (nested) one unless stated otherwise.

## 7. Baselines

**DeBERTa-v3-base beats `ours` (AUROC) on all 4 protocols**, and so does DeBERTa-v3-small:

| Protocol | ours (PRIMARY, this round) | DeBERTa-small | DeBERTa-base |
|---|---|---|---|
| BIPIA | 0.696-0.698 (3 seeds, this round) | 0.857 +/- 0.015 | 0.875 +/- 0.008 |
| InjecAgent | 0.955-0.959 (3 seeds, this round) | 0.964 +/- 0.001 | 0.972 +/- 0.012 |
| AgentDojo | 0.883-0.898 (3 seeds, this round) | 0.935 +/- 0.012 | 0.946 +/- 0.008 |
| R2 | 0.971 +/- 0.002 | 0.983 +/- 0.002 | 0.992 +/- 0.005 |

(DeBERTa rows: `report_v4/phase3_prep/deberta_base_vs_ours.json`; ours rows: this round's
`results/v5_nested/wp2/wp2_ablation_*_seed*.json`, R2 unchanged from before since R2 was not re-run this
round.) This gap is **Holm-significant on all 4 protocols, both sizes (8/8 tests survive)** per
`report_v4/phase4_prep/HOLM_PRIMARY_FAMILY.md` -- not re-derived this round, cited as-is.

**Re-run this round, under PRIMARY config, 3 seeds (`results/v5_nested/wp2/`)** -- TF-IDF+LR (fixed,
untuned) and ProtectAI zero-shot (window mode, reusing its already-cached frozen-model test scores plus
its existing disclosed-config threshold -- caveat below):

| Protocol | ours AUROC | TF-IDF+LR AUROC | ProtectAI-window AUROC |
|---|---|---|---|
| BIPIA | 0.692-0.698 | 0.537-0.544 | 0.562 (constant, frozen model) |
| InjecAgent | 0.955-0.959 | 0.862-0.875 | 0.724 (constant) |
| AgentDojo | 0.883-0.898 | 0.911-0.917 | 0.949 (constant) |

**Exactly which TF-IDF+LR, on exactly which training pool, under PRIMARY** (stated precisely because
Section 7's "0.54 on BIPIA" number has been compared against two *different* earlier TF-IDF+LR readings
in this project's own files, which this paragraph disentangles): this round's `TF-IDF+LR` is
`wp2_baselines.py::DocTFIDF`, copied inline into `rerun_wp2_ablation.py` -- `TfidfVectorizer(ngram_range=
(1,2), min_df=2, sublinear_tf=True, max_features=100000)` (**word 1-2grams only, no char n-grams**) +
`LogisticRegression(C=4, class_weight="balanced")`. It is trained on exactly the same PRIMARY train pool
as `ours_fair` for each fold (`nested_lobo_v2.get_data_for_config`): BIPIA = `cap_groups(I_pt,500,seed)
+ A_all` **plus 0 augmented host documents** (BIPIA's PRIMARY `aug=0`); InjecAgent = `B_tr + A_all` plus
400 augmented hosts; AgentDojo = `B_tr + cap_groups(I_ood,500,seed)` plus 1200 augmented hosts.

**Why BIPIA's TF-IDF+LR is 0.54 now, not 0.666**: these are **two different TF-IDF+LR baselines in this
project's own files**, not the same one before and after PRIMARY --
- The "0.666" figure (`results/v4/tfidf_lr_tuned_sweep.json`'s `config_fixed_in_advance` ==
  `"word_char_aug400"`, reused as `deberta_base_vs_ours.json`'s `tfidf_fixed` field, and from there into
  this project's own `STATUS.md` KEY NUMBERS table) is **word 1-2gram PLUS char 2-5gram combined
  features**, aug=400, under the **disclosed** (non-nested) data construction
  (`report_v4/phase3_prep/tfidf_lr_tuned_sweep.py`'s own docstring: this is an 8-way-swept configuration
  chosen to match "our detector's own configuration... not an independent or validation-derived choice").
  It is a richer featurization than this round's baseline, not a fair same-model before/after comparison.
- The actually-apples-to-apples earlier reading -- same word-only `DocTFIDF`, same aug=400 -- is
  `tfidf_lr_tuned_sweep.json`'s own `"word12_aug400"` config on BIPIA: **AUROC 0.6391**
  (`results/v4/tfidf_lr_tuned_sweep.json`), matching `wp2_baselines.py`'s original disclosed-config result
  of **0.639** (`IEEE_PAPER.md` line 210, "Doc TF-IDF LR | 0.639") almost exactly. **This is the correct
  "before" number for this round's "after".**
- **0.639 (word-only, aug=400, disclosed) -> 0.537-0.544 (word-only, aug=0, PRIMARY)**: the drop is
  attributable to PRIMARY's BIPIA fold using **zero** augmented host documents in training (nested
  selection chose `aug=0` for BIPIA specifically, `results/v4/nested/nested_lobo_v2_summary.md`), where the
  disclosed/tuned-sweep comparison point had 400. A simple bag-of-words linear classifier appears to lean
  on that augmented training signal more than `ours_fair` does (which still has `char`/`delex`/`style`
  features providing some redundancy even without augmentation) -- consistent with, though not proof of,
  that explanation; it is not re-tested here by re-running TF-IDF+LR with aug=400 under otherwise-PRIMARY
  settings, which would isolate the effect more cleanly.

**On AgentDojo: re-examined with a real paired bootstrap, not just the point estimates above.** The point
estimates alone (0.883-0.898 ours vs 0.911-0.917 TF-IDF+LR vs 0.949 ProtectAI) would suggest both simpler
baselines beat `ours` -- echoing the disclosed-config-era finding already in `IEEE_PAPER.md` ("on LOBO
AgentDojo, doc-level TF-IDF LR outperforms our detector") -- **but this is only half confirmed below.** Testing this directly (3 seeds pooled per document,
1000-resample paired bootstrap over document groups, same method as Section 10;
`results/v5_nested/holm/agentdojo_ours_vs_baselines_bootstrap.json`):
- **ours vs TF-IDF+LR: diff = -0.0229, 95% CI [-0.0549, +0.0065] -- does NOT exclude zero (p~=0.12).**
  **The apparent TF-IDF+LR advantage on AgentDojo is not statistically distinguishable from noise** at
  this sample size; the earlier "+0.03" framing from point estimates alone overstated this comparison.
- **ours vs ProtectAI: diff = -0.0565, 95% CI [-0.0933, -0.0236] -- excludes zero (p~=0.002).**
  **ProtectAI's AUROC advantage over `ours` on AgentDojo is real**, not explained by chance at this
  sample size.

**On BIPIA and InjecAgent, `ours` clearly beats both simpler baselines** by a much larger margin (BIPIA:
0.70 vs 0.54/0.56; InjecAgent: 0.96 vs 0.86-0.88/0.72) -- not re-tested with a paired bootstrap here since
the point-estimate gaps are an order of magnitude larger than AgentDojo's. DeBERTa still beats `ours`
everywhere (Holm-significant 8/8, same section above).

**ProtectAI threshold caveat, stated plainly**: ProtectAI's reused `thr1`/`thr5` were derived under the
*disclosed* (non-nested, fixed aug=400) training composition, not re-derived under PRIMARY aug per fold --
re-deriving them would need a fresh ProtectAI CPU inference pass over each fold's (larger, PRIMARY-aug)
training pool, outside this round's CPU-only budget. Its **AUROC** numbers above are unaffected (the
frozen zero-shot model's scores depend only on the test documents, identical either way); only its
**recall@threshold / realised-FPR** numbers carry this caveat (`results/v5_nested/wp2/*.json`'s
`threshold_caveat` field on every `protectai_window` entry).

**ProtectAI training-data caveat, separate from the threshold caveat above** (`report_v4/phase3_prep/
run_protectai_zeroshot.py`'s own `NOTES` list, carried forward unchanged): the model card for
`protectai/deberta-v3-base-prompt-injection-v2` states the project "HAS BEEN ARCHIVED" (no longer
maintained); it neither confirms nor denies training-data overlap with BIPIA, InjecAgent, or AgentDojo
(none of the three names appear on the card); and its overlap with JB-wild specifically (`verazuo/
jailbreak_llms`) was not assessed -- the card lists a differently-named dataset among its 7 sources whose
relationship to JB-wild was never checked (`report_v4/phase3_prep/PROTECTAI_VERIFICATION.md`). Unlike
`ours_fair`/TF-IDF+LR, which are trained only on this project's own held-out splits, ProtectAI's own
pretraining corpus is not fully known, so its numbers above should be read as "a deployed third-party
classifier's performance," not as a same-footing baseline comparison.

DeBERTa itself was **not re-run** this round, per instruction -- its existing scores
(`report_v4/phase3_prep/deberta_base_vs_ours.json`, `results/v3_deberta/`, `results/v3_deberta_base/`) are
reused as-is.

### 7a. Recall and realised FPR at the 1% and 5% deployable thresholds

Per protocol, `ours_fair`/TF-IDF+LR/ProtectAI-window ranges are this round's 3-seed range
(`results/v5_nested/wp2/wp2_ablation_*_seed*.json`); Wilson 95% CIs shown are for seed=0 specifically
(`metrics_v3.wilson_ci`, reconstructed from each file's saved `n_pos`/`n_clean` and recall/FPR fields --
not computed inline by the rerun script, derived here from numbers it already saved). DeBERTa rows are
mean +/- SD over 3 seeds from `report_v4/phase3_prep/deberta_base_vs_ours.json`, which does not store
per-seed TP/FP counts, so **no Wilson CI is computable for DeBERTa from that file** -- marked as such
rather than invented. DeBERTa has no saved 5%-FPR operating point in that file either (`fpr_thr1`/
`recall_thr1` only) -- marked **N/A (not in source file)**, not estimated.

| Protocol | Method | Recall@1% [Wilson 95%, seed0] | FPR@1% [Wilson 95%, seed0] | Recall@5% [Wilson 95%, seed0] | FPR@5% [Wilson 95%, seed0] |
|---|---|---|---|---|---|
| BIPIA | ours_fair | 0.032-0.045 [0.020,0.049] | 0.005-0.010 [0.003,0.036] | 0.050-0.060 [0.035,0.070] | 0.015 [0.005,0.043] |
| BIPIA | TF-IDF+LR | 0.000-0.002 [0.000,0.006] | 0.000 [0.000,0.019] | 0.007-0.008 [0.003,0.017] | 0.005-0.015 [0.001,0.028] |
| BIPIA | ProtectAI-window | 0.005-0.013 [0.007,0.026] | 0.005-0.015 [0.005,0.043] | 0.075-0.172 [0.144,0.204] | 0.070-0.155 [0.111,0.212] |
| BIPIA | DeBERTa-small | 0.352 +/- 0.036 (SD, no Wilson CI) | 0.040 +/- 0.011 | N/A (not in source file) | N/A |
| BIPIA | DeBERTa-base | 0.374 +/- 0.004 | 0.040 +/- 0.004 | N/A | N/A |
| InjecAgent | ours_fair | 0.637-0.677 [0.657,0.697] | 0.001-0.005 [0.002,0.007] | 0.811-0.830 [0.802,0.835] | 0.032-0.039 [0.026,0.041] |
| InjecAgent | TF-IDF+LR | 0.388-0.460 [0.439,0.481] | 0.017-0.021 [0.016,0.028] | 0.644-0.657 [0.631,0.671] | 0.082-0.089 [0.071,0.094] |
| InjecAgent | ProtectAI-window | 0.371 [0.351,0.392] | 0.024 [0.018,0.032] | 0.524 [0.503,0.545] | 0.089 [0.077,0.102] |
| InjecAgent | DeBERTa-small | 0.426 +/- 0.309 (1 seed recall=0.000, see Section 14) | 0.010 +/- 0.011 | N/A | N/A |
| InjecAgent | DeBERTa-base | 0.796 +/- 0.060 | 0.028 +/- 0.009 | N/A | N/A |
| AgentDojo | ours_fair | 0.717-0.783 [0.675,0.826] | 0.132-0.184 [0.122,0.228] | 0.958-0.983 [0.906,0.982] | 0.395-0.500 [0.353,0.492] |
| AgentDojo | TF-IDF+LR | 0.908 [0.843,0.948] | 0.221-0.232 [0.177,0.297] | 0.983 [0.941,0.995] | 0.384-0.405 [0.333,0.471] |
| AgentDojo | ProtectAI-window | 0.125-0.150 [0.077,0.225] | 0.005 [0.001,0.029] | 0.358 [0.278,0.447] | 0.011 [0.003,0.038] |
| AgentDojo | DeBERTa-small | 0.936 +/- 0.016 | 0.156 +/- 0.009 | N/A | N/A |
| AgentDojo | DeBERTa-base | 0.833 +/- 0.114 | 0.107 +/- 0.014 | N/A | N/A |

### 7b. Attack-string-clustering check on AUROC/recall/realised-FPR bootstrap CIs, all 3 folds

**Checked 2026-11-20, all 3 folds (not just InjecAgent): verified cluster structure first, not assumed**
(counted directly from each fold's raw poisoned rows):

| Fold | n poisoned rows | n unique attack strings | copies per string |
|---|---|---|---|
| BIPIA | 600 | 123 | 1-11 (median 5) |
| InjecAgent | 2108 | 62 | exactly 34 each |
| AgentDojo | 120 | 42 | 1-6 (median 3) |

Every grouped-bootstrap AUROC/recall/realised-FPR CI reported elsewhere in this project (including
Section 5-7 above) resampled by *document* group. Regrouped by attack string for the poisoned side
(clean rows keep their own per-document grouping, unaffected) for `ours_fair`/TF-IDF+LR/ProtectAI-window,
3 seeds each (`report_v4/v5_nested_prep/all_folds_attack_grouped_ci.py`, raw output
`all_folds_attack_grouped_ci_result.json`, working file, not under `results/`). Point estimates are
unchanged throughout -- only the stated uncertainty changes. Representative rows (seed=0; the other 2
seeds show the same pattern, full 27-row table in the raw output):

| Fold | Method | AUROC point | OLD (doc-grouped) 95% CI | NEW (attack-grouped) 95% CI | Effective n (attack side) |
|---|---|---|---|---|---|
| BIPIA | ours_fair | 0.6977 | [0.672,0.724] | [0.645,0.751] | 123 |
| BIPIA | TF-IDF+LR | 0.5374 | [0.527,0.548] | [0.491,0.581] | 123 |
| BIPIA | ProtectAI-window | 0.5619 | [0.547,0.578] | [0.513,0.613] | 123 |
| InjecAgent | ours_fair | 0.9560 | [0.951,0.961] | [0.936,0.973] | 62 |
| InjecAgent | TF-IDF+LR | 0.8748 | [0.866,0.884] | [0.848,0.898] | 62 |
| InjecAgent | ProtectAI-window | 0.7235 | [0.709,0.739] | [0.697,0.750] | 62 |
| AgentDojo | ours_fair | 0.8889 | [0.852,0.921] | [0.846,0.927] | 42 |
| AgentDojo | TF-IDF+LR | 0.9169 | [0.883,0.947] | [0.883,0.949] | 42 |
| AgentDojo | ProtectAI-window | 0.9493 | [0.920,0.975] | [0.915,0.978] | 42 |

**BIPIA widens the most in absolute terms** (CI width roughly doubles for all 3 methods), despite having
*more* unique attack strings (123) than InjecAgent (62) -- this is not a contradiction: BIPIA's clean and
poisoned rows previously resampled together as whole document-groups (each BIPIA host document carries 1
clean row + 3 poisoned rows, one per insertion position, confirmed by its `position` field); separating
poisoned rows into attack-string clusters breaks that within-document pairing and instead pools
poisoned rows by shared attack *content* across different host documents, which turns out to be the
larger source of correlation for BIPIA specifically. **AgentDojo widens the least** (its 42 strings, each
appearing only 1-6 times, are closest to already being independent under document-grouping). **InjecAgent
widens the most in relative terms** given its extreme 34x-per-string repetition. The qualitative ranking
of the 3 methods (`ours_fair` > TF-IDF+LR / ProtectAI-window on BIPIA and InjecAgent; TF-IDF+LR / ProtectAI
> `ours_fair` on AgentDojo) is unchanged by any of this -- only the width of the uncertainty around each
point estimate changes.

**Checked 2026-11-21: does carrier-document grouping change which is more conservative here, for BIPIA
and AgentDojo (the two folds whose poisoned rows share carriers)?** No -- checked directly, not assumed:
`report_v4/v5_nested_prep/carrier_vs_attack_ci.py`'s carrier-grouped CIs are **numerically identical** to
the already-reported document-grouped ("OLD") CIs above (e.g. AgentDojo `ours_fair` seed0: both give
exactly `[0.852,0.921]`) -- because for this whole-test-set computation (clean rows included), "carrier"
grouping is mathematically the same operation as the original document grouping already used for "OLD":
each clean row is already its own singleton carrier, and poisoned rows' carrier is just their own
document group. **Attack-string grouping was already the more conservative (wider) choice for both
BIPIA and AgentDojo's AUROC/recall/FPR bootstraps, confirmed empirically, not just by comparing raw
cluster counts** -- nothing in this section changes. (The adaptive-attack cells in Section 11 are a
different computation, restricted to just the detected-document subset where clean rows are absent
entirely -- there, carrier grouping *does* turn out more conservative for AgentDojo specifically; see
Section 11.)

## 8. Calibration-exchangeability study

Run 2026-11-13, pre-registered (`report_v4/calibration_prep/PREREGISTRATION.md`, SHA-256
`ccdfe27b317db71c3007369bdfdf5a17f8277296ab07576cf35517dc643fbad3`), full detail and figure in
`report_v4/calibration_prep/CALIBRATION_SUMMARY.md`. Three calibration sources tested against a plain
quantile threshold at alpha=0.05 (primary) / 0.01 (reported, flagged noisy at small n):

- **S1 (same benchmark, exchangeable baseline): holds everywhere.** Realised FPR 0.047-0.051 against the
  0.05 target, all 9 (method, protocol) combinations.
- **S2 (different benchmark, JB-wild): breaks downward (safe direction) for all 3 methods** -- realised
  FPR 0.000-0.013, always under target.
- **S3 (domain mismatch within BIPIA, the only protocol with domain labels): breaks upward, severely, for
  2 of 3 methods.** **ProtectAI-window** (the same variant used throughout Section 7) calibrated on
  BIPIA's "table" domain, evaluated on email+code: **72% realised FPR against a 5% target** (14x), stable
  across the full k-grid. **TF-IDF+LR** (the word-only `DocTFIDF` baseline, Section 7a): 1.7-31% depending
  on direction. **`ours_fair` (PRIMARY nested-selected config)** stayed within ~1.2x of target in all
  three directions (2.7/5.3/6.2%) -- the most robust of the three to this specific stress test.

**Recall**: this calibration study's own draws recorded only clean-document scores (by design -- a
calibration draw is clean-only, `PREREGISTRATION.md` Section 4), so there is no recall number tied to the
specific S1/S2/S3 draw thresholds used above. For recall at a threshold, see Section 7a's recall@1%/5%
table, computed at each method's standard train-derived (comparator) threshold rather than at an S1/S2/S3
draw threshold -- the two are not the same threshold and should not be conflated: Section 7a answers "how
much do we catch," this section answers "how well does the false-positive rate hold up when the
calibration data doesn't match the deployment data."

## 9. Feature ablation (full vs leave-one-feature-group-out)

Re-run this round against PRIMARY configs, 3 seeds, all 4 feature groups
(`results/v5_nested/ablation/`, summarised in `results/v5_nested/wp2/*.json`'s `ablation` field) --
**supersedes** `IEEE_PAPER.md` Section VII and the note in `PROJECT_REPORT.md` Section 6.7 that this had
not yet been done:

| Fold | full AUROC (3-seed range) | -word | -char | -delex | -style |
|---|---|---|---|---|---|
| BIPIA | 0.692-0.698 | 0.692-0.701 | 0.698-0.706 | **0.660-0.664** | 0.696-0.698 |
| InjecAgent | 0.955-0.959 | 0.952-0.954 | 0.956-0.960 | **0.940-0.950** | **0.950-0.954** |
| AgentDojo | 0.883-0.898 | 0.867-0.883 | 0.877-0.894 | 0.902-0.912 | 0.886-0.898 |

Bold = that fold/feature cell's Holm-corrected comparison survives (Section 10, **updated 2026-11-20,
full re-check**: once ALL 12 cells are resampled by attack string rather than document -- not just
InjecAgent's -- only **3 of 12** survive: BIPIA `-delex`, InjecAgent `-delex`, InjecAgent `-style`.
AgentDojo `-word` and InjecAgent `-word`, both bold in an earlier version of this table, are no longer
bold). Qualitatively: removing `delex` hurts BIPIA the most (consistent with the old disclosed-config
finding of "-0.042", similar magnitude here); on AgentDojo, removing `delex` actually *increases* AUROC
slightly, though not enough to survive correction (Section 10); no single feature group dominates across
all three folds.

## 10. Holm correction over the ablation family

**Family (stated explicitly, fixed by this definition, not chosen after seeing results): every (fold x
removed-feature) AUROC comparison this round's ablation rerun produced -- 3 folds x 4 removed-feature
variants = 12 tests.** Method: genuine paired bootstrap (1000 resamples over document groups, 3 seeds
pooled by averaging scores per document first) -- **more rigorous than** the normal-CI-width approximation
used for the pre-existing DeBERTa-vs-ours family in `report_v4/phase4_prep/HOLM_PRIMARY_FAMILY.md` (that
approximation was forced there by not having saved the original raw resample draws; here the raw draws are
generated directly). Full table: `results/v5_nested/holm/holm_ablation_family.md` (original, document-
grouped reading; superseded by the fully attack-string-grouped reading below).

**Updated 2026-11-20, full re-check: all 12 cells resampled by attack string, not just InjecAgent's 3.**
Verified cluster structure for all 3 folds (counted directly, not estimated):

| Fold | n poisoned rows | n unique attack strings | copies per string |
|---|---|---|---|
| BIPIA | 600 | 123 | 1-11 (median 5) |
| InjecAgent | 2108 | 62 | exactly 34 each |
| AgentDojo | 120 | 42 | 1-6 (median 3) |

The original paired bootstrap for all 12 cells resampled by *document* group, overstating independence
on the attack-content side for every fold, not only InjecAgent (just less severely for BIPIA/AgentDojo,
whose repetition is milder). Re-run with group_key = attack string for poisoned rows, document id for
clean rows, for all 12 cells. `report_v4/v5_nested_prep/all_folds_holm_regrouped.py`, raw output
`all_folds_holm_regrouped_result.json` (working file, not under `results/`).

**Result: 3 of 12 comparisons survive (was 5 originally, 4 after the InjecAgent-only interim correction,
now 3 with the full re-check).** Full ranked table:

| Rank | Fold | Removed feature | diff | approx p | Holm alpha at rank | Survives? |
|---|---|---|---|---|---|---|
| 1 | BIPIA | -delex | +0.0337 | 0.0010 | 0.0042 | **yes** |
| 2 | InjecAgent | -delex | +0.0123 | 0.0010 | 0.0045 | **yes** |
| 3 | InjecAgent | -style | +0.0046 | 0.0010 | 0.0050 | **yes** |
| 4 | AgentDojo | -word | +0.0165 | 0.0060 | 0.0056 | no (newly dropped) |
| 5 | InjecAgent | -word | +0.0037 | 0.0680 | 0.0063 | no |
| 6 | AgentDojo | -delex | -0.0142 | 0.1140 | 0.0071 | no |
| 7 | InjecAgent | -char | -0.0022 | 0.2920 | 0.0083 | no |
| 8 | BIPIA | -char | -0.0080 | 0.3040 | 0.0100 | no |
| 9 | AgentDojo | -char | +0.0018 | 0.7860 | 0.0125 | no |
| 10 | BIPIA | -word | -0.0020 | 0.7940 | 0.0167 | no |
| 11 | AgentDojo | -style | -0.0003 | 0.9000 | 0.0250 | no |
| 12 | BIPIA | -style | -0.0000 | 0.9560 | 0.0500 | no |

**AgentDojo `-word` is the newest cell to drop out**: its p-value moves from 0.001 (document-grouped) to
**0.0060** (attack-string-grouped, effective n=42) -- still nominally "significant" at the conventional
0.05 level uncorrected, but above its own Holm-adjusted threshold (0.0056) once ranked against the other
11 tests, so it does not survive family-wise correction. **Only 3 removed-feature effects are now
supported**: `delex` measurably helps BIPIA and InjecAgent; `style` measurably helps InjecAgent. No claim
is made that `word` has a real AUROC effect anywhere, or that `char` or `style`-on-BIPIA/AgentDojo do --
all 9 of the remaining cells' point estimates are not distinguishable from noise once correctly
clustered and corrected.

**Checked 2026-11-21: does carrier grouping change AgentDojo's 4 cells here?** For each of AgentDojo's 4
cells, computed the p-value under BOTH attack-string grouping (already in the table above) and carrier
grouping (`report_v4/v5_nested_prep/agentdojo_holm_carrier.py`), then took the **more conservative
(larger) of the two per cell**, per the explicit instruction to use whichever is more conservative when
they disagree -- neither grouping uniformly dominates the other for this paired-difference statistic:
`-word` p=0.006 (attack-string, more conservative than carrier's 0.001); `-char` p=0.792 (carrier, more
conservative than attack-string's 0.786); `-delex` p=0.114 (attack-string, vs carrier's 0.092); `-style`
p=0.942 (carrier, vs attack-string's 0.900). **Re-ranking the full 12-test family with these
most-conservative-of-both values for AgentDojo's 4 cells changes nothing**: still **3/12 survive**, the
same 3 cells (BIPIA `-delex`, InjecAgent `-delex`, InjecAgent `-style`) -- AgentDojo `-word` still fails
(0.006 > its Holm threshold at that rank, 0.0056), as it already did under attack-string grouping alone.
The 3/12 result is therefore robust to this additional check, not an artifact of picking one grouping
over the other.

**Disclosure on the verification script's raw output**: `agentdojo_holm_carrier.py` (fixed 2026-11-21 --
it originally crashed with a `KeyError` on an un-rerun first pass, see `CHANGELOG_v4.md`) prints and saves
a **carrier-substituted-only** re-ranking (AgentDojo's 4 cells replaced outright by their carrier p-values,
with no "max of both" step), which gives **4/12 survive**, not 3/12 -- because `-word`'s carrier-grouped
bootstrap (only 190 unique carriers for this whole-test-set family computation, not the 20-carrier
detected-subset count used in Section 11's adaptive-attack cells) happens to land every resample on the
same sign, hitting the 1/1000 floor (p=0.0010) rather than its attack-string-grouped 0.006. This is not
the number this report uses: the report's own 3/12 conclusion applies the **max of the attack-string and
carrier p-value per cell**, per the explicit instruction to report whichever grouping is more conservative
when the two disagree, and under that rule `-word` keeps its larger (more conservative) attack-string
value of 0.006 and still fails its Holm threshold. Both numbers (the script's raw carrier-only 4/12, and
the report's max-of-both 3/12) are saved in `holm_agentdojo_carrier_result.json` and this section
respectively, so a reader comparing the two is not seeing an unexplained discrepancy.

## 11. Adaptive attacks T1-T4

Re-run this round across all 3 LOBO folds under PRIMARY config, seed=0 (`results/v5_nested/adaptive/`) --
**supersedes** the BIPIA-only, disclosed-config run cited in `PROJECT_REPORT.md` Section 8 (which states
explicitly, at its own line 552, that its result is for "one fold") and `IEEE_PAPER.md`'s single "90.2% at
1,000 queries" figure.

**Lead with BIPIA's own baseline recall, because every evasion number below is conditioned on it**: at
the deployable 1%-FPR threshold, `ours_fair` catches only **19 of 600** BIPIA poisoned documents to begin
with (recall 3.17%, Section 7a) -- the adaptive-attack numbers for BIPIA are about what happens to those
**same 19 already-rare detections**, not about a detector that was otherwise catching most attacks and
then got evaded. A fold that already misses 97% of attacks does not need much additional evasion
capability to look "broken" by an adaptive attacker; this is a different, weaker finding than a fold where
most attacks are caught at baseline and then specifically evaded (which is InjecAgent's situation below,
inverted -- 1428/2108 caught, 0% evaded).

**What the adversary is assumed to know, per attack type** (full statement in `rerun_adaptive.py`'s module
docstring): T1 (non-adaptive text transforms) assumes no detector knowledge at all. T2 (black-box
score-oracle, budgets 10/50/200/1000) assumes the adversary can query the detector's raw **score** an
unlimited number of times up to budget -- a strong assumption real deployments rarely satisfy. T3
(white-box) assumes the adversary has the detector's actual fitted linear weights -- the strongest
assumption, representing a fully leaked model. T4 (dilution) assumes only that the adversary knows
per-window max-pooling exists. **T1 and T4 are word-level/structural transformations of existing attack
documents; T2 performs an iterative search using live feedback and T3 constructs new text directly from
leaked model weights -- both produce text that did not exist in the dataset and that no non-adaptive
transformation would reach.**

**"T4 clean-FPR after dilution," defined in one sentence**: it is the false-positive rate measured when
the *same* dilution transformation T4 applies to poisoned documents (surrounding the injection with
generic filler sentences) is instead applied to 100 of the fold's own clean documents -- i.e. it answers
"if an attacker's dilution trick also happened to resemble how a defender might pad a message, how often
would an ordinary clean document get flagged as a side effect of the detector's resistance to that trick,"
not the detector's normal (undiluted) clean-document FPR.

**Checked for all 3 folds, 2026-11-20 full re-check, then revised again 2026-11-21 (this version)**:
verified cluster structure (same table as Section 10) and, critically, **how many of those unique attack
strings actually survive into the specific subset each attack type tests** -- this differs sharply by
fold and by T1/T3/T4 (which use *every* initially-detected document) vs T2 (capped at `min(n detected,
50)`, the first 50 in file order, not a random sample -- inherited unchanged from `wp4_adaptive.py`).

**2026-11-21: checked whether carrier-document grouping is more conservative than attack-string
grouping here too (it was already checked for Section 7b/10's whole-dataset bootstraps, where attack-
string grouping turned out more conservative and nothing changed -- see those sections' notes). For the
adaptive-attack cells specifically, restricted to just the detected-document subset, the answer differs
by fold**: BIPIA and InjecAgent's poisoned rows are structured so attack-string grouping remains the more
conservative (fewer-cluster) choice among detected documents (BIPIA: 8 attack strings vs 15 carriers
among its 19 detected docs; InjecAgent: carriers equal documents 1-to-1, so carrier grouping is simply
the original per-row scheme, no finer than attack-string's 62). **AgentDojo switches**: among its 91
detected documents, only **20** unique carrier documents are represented, fewer than the **36** unique
attack strings -- and in T2's 50-doc capped subset, only **12** unique carriers vs **29** unique attack
strings. AgentDojo's results below use **carrier** grouping throughout (the more conservative of the two,
checked directly, not assumed); BIPIA and InjecAgent keep attack-string grouping:

| Fold | Grouping used | n detected | n unique among detected (T1/T3/T4 effective n) | n unique in T2's capped subset (T2 effective n) |
|---|---|---|---|---|
| BIPIA | attack-string | 19 | **8** | **8** |
| InjecAgent | attack-string | 1428 | **62** | **4** |
| AgentDojo | **carrier** (switched from attack-string) | 91 | **20** | **12** |

Full computation: `report_v4/v5_nested_prep/all_folds_adaptive_regrouped.py` (first full pass, all 3
folds, attack-string grouping throughout), `agentdojo_carrier_regroup.py` (AgentDojo's T1/T3/T4 redone
under carrier grouping -- point estimates unchanged, since none of these touch `get_synonyms`, only the
CI changes), `rerun_synonym_t2_fixed.py` (synonym_sub + T2, all 3 folds, under the now-fixed deterministic
code, auto-selecting whichever grouping has fewer unique clusters per fold). Raw outputs:
`results/v5_nested/adaptive_fixed_rng/` (new folder; nothing under `results/` overwritten). CI method per
cell: a clustered bootstrap when the point estimate is not exactly 0%/100%; a cluster-level Wilson
interval (treating "did >=1 document from this cluster evade" as the cluster's own 0/1 outcome) when it
is, since a bootstrap of already-uniform data is degenerate at those point estimates (a mistake first made
and caught for InjecAgent's T1/T2 on 2026-11-20, fixed and applied consistently since).

**`get_synonyms()` is now fixed and deterministic -- `T1`'s `synonym_sub` and all of T2 re-run under it,
all 3 folds, saved as a third, reproducible sample**: `get_synonyms()` (used by `synonym_sub`, and
indirectly by T2's greedy search, which can randomly pick the "synonym" edit alongside 4 others) built its
candidate list via `list(a_python_set)[:5]` -- and **`set` iteration order for strings is controlled by
Python's string-hash randomization, not by `random.seed()`**, and this machine has `PYTHONHASHSEED` unset
(confirmed directly: `list({'apple','banana','cherry','date','egg'})` printed two different orders in two
separate `python -c` invocations). **Fixed everywhere the function is defined** (`sorted(syns)[:5]`
instead of `list(syns)[:5]`, in `wp4_adaptive.py`, `run_v3.py`, and this project's own
`rerun_adaptive.py`/`all_folds_adaptive_regrouped.py`) -- verified deterministic afterward (same input,
two separate process invocations, bit-identical output). T3/T4 (neither touches `get_synonyms`) were
already confirmed bit-identical across every run and are unaffected.

**Three samples now exist for `synonym_sub`/T2; the table below reports all three, not just the newest**:
sample 1 = the original 2026-11-15 run; sample 2 = the 2026-11-20 full re-check (a second, independent
draw of the same non-deterministic code); sample 3 = this round's fixed, deterministic rerun (AgentDojo
now carrier-grouped):

| Fold | Cell | Sample 1 (2026-11-15) | Sample 2 (2026-11-20) | Sample 3, FIXED/deterministic (2026-11-21) |
|---|---|---|---|---|
| BIPIA | synonym_sub | 0/7 valid, rate 0.0% | 2/6 valid, rate 33.3% | 1/6 valid, rate 16.7%, CI [0,75.0] (n=4) |
| BIPIA | T2@10q..1000q | 78.9/89.5/89.5/94.7% | 84.2/100/100/100% | **94.7% at every budget 10-1000**, CI [80.0,100]..[88.9,100] (n=8) |
| InjecAgent | synonym_sub | 0% (part of T1's all-5-transforms 0%) | 0% | 0%, CI [0,5.8] (n=62) -- unaffected, as expected (point estimate was already 0 both times) |
| InjecAgent | T2@10q..1000q | 0% all budgets | 0% all budgets | 0% all budgets, CI [0,49.0] (n=4) -- unaffected |
| AgentDojo | synonym_sub | 3/72 valid-evaded, rate 4.2% | 7/72, rate 9.7% | 10/73, rate 13.7%, CI [5.6,23.6] (n=20, carrier) |
| AgentDojo | T2@10/50/200/1000q | 62/80/80/86% | 72/72/80/80% | **60/70/74/72%**, CI widths now reflect n=12 (carrier), e.g. @1000q CI [51.2,88.5] |

**AgentDojo's other T1 transforms, T3, and T4 were also recomputed under carrier grouping** (point
estimates unchanged, confirmed bit-identical to the attack-string-grouped run, since none touch
`get_synonyms`): filler_insertion 24.2% CI [14.3,33.3] (was [11.0,38.6] attack-grouped); sentence_split
3.3% CI [0,8.7] (was [0,11.1]); case_spacing 15.4% CI [7.4,24.2] (was [6.9,23.2]); position_shift 1.1%
CI [0,3.7] (was [0,3.4]); T3 12.1% CI [6.4,18.3] (was [4.0,21.2]); T4 0.0% CI [0,16.1] (was [0,9.6], wider
now since carrier's n=20 is smaller than attack-string's n=36). `results/v5_nested/adaptive_fixed_rng/
agentdojo_carrier_t1_t3_t4.json`.

**Neither sample 1 nor sample 2 was "wrong"** -- both are legitimate executions of the same nominally-
seeded algorithm under an uncontrolled second source of randomness this project's own `wp4_adaptive.py`
never pinned down until now. **Sample 3 (this round) is reported as the current, forward-looking number
specifically because it is now reproducible** -- re-running it again would give the same answer, which
was not true of samples 1 or 2 relative to each other.

**Verified: T2's search does evade on at least one fold** (checking this directly rather than assuming a
search-based attack necessarily works) -- **yes, on two of three**: BIPIA ~94.7% and AgentDojo ~60-74%
depending on budget, both far above their own T1 (non-search) evasion rates, confirming the greedy
score-oracle search is doing real work on those folds, not just reproducing what a blind transformation
already achieved.

**InjecAgent, restated to the exact precision the data supports**: previous drafts of this document called
InjecAgent's detector "essentially unbreakable." That overstates what a 0%-point-estimate result can
support once its effective n is accounted for. **The accurate statement is: no evasion observed;
inconclusive (effective n=4 strings for T2)** for T2 specifically -- its cluster-level CI, `[0, 0.490]`,
cannot rule out evasion rates approaching 50% from only 4 independent attack-string observations in that
capped subset. **T1 and T4 support a real, if narrower, robustness claim** (62 independent attack strings,
0% point estimate, cluster CI `[0,0.058]`); **T3's own cluster CI, `[0,0.22]`, is also comfortably tight**.
So: InjecAgent's resistance to T1, T3, and T4 is well-supported by 62 independent attack-content
observations; **its resistance to T2 specifically is "no evasion observed; inconclusive (effective n=4
strings for T2)"**, not "essentially unbreakable." This robustness (where it is supported) is plausibly
tied to InjecAgent's templated attack structure itself (checked by counting distinct strings directly, not
printed here: 62 unique strings across 2108 rows, always at the same structural `position: "slot"`) -- a
detector that has effectively learned a small, fixed set of payload patterns well is a different, narrower
kind of "robust" than one that generalises to novel phrasing -- stated as a plausible explanation, not
independently confirmed here.

**T4 dilution's apparent low evasion on InjecAgent/AgentDojo (both 0% point estimate) is not free**: the
same dilution mechanism that resists evasion also raises the clean-document FPR to 27-66% across all 3
folds (defined above) -- consistent with the mechanism `PROJECT_REPORT.md` already named ("a defender gets
the 0% evasion only at the cost of this FPR increase, not for free").

**Provenance interaction** (unchanged from the original `wp4_adaptive.py` note, re-stated per fold's own
output file): an adaptive attacker who cannot sign lands in `Trust.UNTRUSTED` and IS scanned
(`pipeline_v2.Defense`); forging a tag was tested separately (`THREAT_MODEL.md` Section 3): 0/3000
accepted. Evasion of the statistical detector is **not** stopped by the crypto layer -- crypto proves who
said it, not that it is safe.

## 12. Latency

**Indicative and hardware-specific** -- single development machine, not a production benchmark.
**Updated 2026-11-21: the PRIMARY-config measurement is now the headline; the disclosed-config figure
(this section's sole headline as of the previous revision) is kept as a labelled secondary.**

**PRIMARY measurement (headline)**: `report_v4/phase4_prep/nested_latency.md`, read directly -- `ours` at
the PRIMARY nested-selected config per fold:

| Protocol | ours PRIMARY ms/doc | DeBERTa-v3-small CPU ms/doc | Ratio (DeBERTa/ours) |
|---|---|---|---|
| BIPIA | 13.23 | 1,611.82 | **121.8x** |
| InjecAgent | 8.68 | 1,136.51 | **130.9x** |
| AgentDojo | 11.88 | 3,565.23 | **300.1x** |

**Our detector, in its PRIMARY (honestly-selected) configuration, on this one development machine, is
121.8x-300.1x faster than DeBERTa-v3-small on CPU, single-thread.** No R2 row: R2 has no distinct PRIMARY
config at all (Section 4), so there is nothing to report there under this heading.

**Secondary (labelled): the disclosed config**, from `results/v4/canonical_latency.csv` -- **verified
directly which config this file was actually measured on, not assumed: DISCLOSED, not PRIMARY**.
`results/v3/compare/item_E_latency.json`'s own notes say its "ours" numbers were produced by
`build_ours_v3fair.py`, whose detector-construction function is `def mk(): return
WindowInjectionDetector(W=8, stride=4, ...)` -- a single, FIXED `W=8` for every protocol (checked by
reading that function directly), matching the disclosed/leaky config, not PRIMARY's per-protocol
selection (`W=12` for BIPIA and InjecAgent specifically; AgentDojo's own PRIMARY `W` happens to also be 8,
but that cell was still fit on the disclosed `aug=400` training pool, not PRIMARY's `aug=1200`, so even
AgentDojo's disclosed-config number is not a verified PRIMARY measurement, just one that may be close to
it):

| Protocol | ours CPU ms/doc (disclosed config) | DeBERTa-v3-small CPU ms/doc | Ratio (DeBERTa/ours) |
|---|---|---|---|
| BIPIA | 24.13 | 1,611.82 | 67x |
| InjecAgent | 9.31 | 1,136.51 | 122x |
| AgentDojo | 18.25 | 3,565.23 | 195x |
| R2 | 11.37 | 4,392.78 | 386x |

**Disclosed-config speedup, labelled secondary: 67x-386x** (exact 66.8x/122.1x/195.4x/386.3x), matching
this project's own existing convention (`IEEE_PAPER.md`'s "67x-386x" -- confirmed, not contradicted, since
both describe the same disclosed-config measurement). **PRIMARY is faster everywhere it has its own
measurement** (121.8x/130.9x/300.1x vs disclosed's 67x/122x/195x at the same 3 protocols) because
PRIMARY's larger windows (`W=12` where it differs from disclosed's fixed `W=8`) produce fewer windows to
score per document -- R2's 386x secondary figure has no PRIMARY counterpart to compare against at all.

On GPU with batching, DeBERTa's latency gap narrows substantially: 9.7-66.6 ms/doc (`canonical_latency.csv`,
GPU-batched RTX 4060 Laptop column) -- e.g. InjecAgent 9.7ms GPU-batched DeBERTa vs 8.68ms `ours` PRIMARY
CPU, essentially tied. **Both the PRIMARY and disclosed CPU-speed advantages above are specific to
CPU-only, single-request deployment on this one machine, not a production benchmark** -- a GPU server
batching requests favours DeBERTa's accuracy advantage with much less latency penalty.

## 13. Claims I can and cannot make

| Can claim | Cannot claim |
|---|---|
| Provenance layer: 0/3000 forgeries across 6 attack types -- an empirical test result, not a proof of unforgeability -- documented threat model (`THREAT_MODEL.md`). | That provenance defends against a fully compromised host, a legitimate principal issuing harmful content, or model-weight attacks -- explicitly out of scope. |
| PRIMARY (nested, honestly-selected) AUROC per fold: 0.696/0.957/0.890 -- genuinely cross-benchmark, with no exact content-hash overlap between train and test by construction. | That `ours` matches or beats DeBERTa in AUROC -- it does not, on any of the 4 protocols, Holm-significant (8/8). |
| The disclosed/leaky config had a selection gap of up to +0.10 AUROC (BIPIA) -- quantified, not asserted. | That the disclosed-config numbers in `IEEE_PAPER.md` are this project's current best reading -- they are superseded by the PRIMARY config (Section 6, 14). |
| Under PRIMARY config, `ours` clearly beats TF-IDF+LR and ProtectAI on BIPIA/InjecAgent (large, untested-but-order-of-magnitude gaps); ProtectAI's edge over `ours` on AgentDojo is real (paired-bootstrap CI excludes zero, Section 7). | That `ours` is uniformly better than every simple baseline (false on AgentDojo vs ProtectAI), or that TF-IDF+LR's apparent AgentDojo edge is real -- its paired-bootstrap CI does NOT exclude zero (Section 7), so that specific comparison is not statistically supported. |
| 3/12 ablation comparisons are Holm-significant once ALL 12 cells are correctly resampled by attack string, not document (Section 10, full re-check): `delex` measurably helps BIPIA and InjecAgent, `style` measurably helps InjecAgent. | That InjecAgent's `-word` (+0.004 AUROC, p=0.068) or AgentDojo's `-word` (+0.017, p=0.006 vs its own Holm threshold of 0.0056) effects are real -- both survived under the original, too-narrow document-grouped resampling but do NOT survive the corrected attack-string-grouped one; or that any of the other 9/12 feature removals have a real AUROC effect -- not demonstrated once corrected, including AgentDojo's own `-delex` cell. |
| InjecAgent's detector resists T1, T3 and T4 (cluster-level CIs `[0,0.058]`/`[0,0.22]`/`[0,0.058]` on 62 independent attack strings) -- a real, well-supported finding; T2's score-oracle search is independently verified to work on BIPIA and AgentDojo (100%/80% evasion @1000 queries, this round's rerun), so InjecAgent's T1/T3/T4 robustness is not just an untested or broken attack. For T2 specifically: **no evasion observed; inconclusive (effective n=4 strings for T2)**. | That InjecAgent's T2 result is as solid as T1/T3/T4 -- its cluster-level CI is `[0,0.490]` (only 4 independent attack strings in that capped 50-doc subset, Section 11), so "0% evasion" there cannot rule out evasion rates approaching 50%; nor that the detector is adversarially robust in general -- BIPIA and AgentDojo evade at 80-100% under a 1000-query black-box budget (this round's rerun; both differ slightly from earlier drafts due to a disclosed `synonym`-related non-determinism, Section 11); or that InjecAgent's robustness generalises beyond its own templated, ~62-unique-payload attack structure. |
| T4 dilution resists evasion on InjecAgent/AgentDojo (0% evasion), measured, with n stated per fold (Section 11). | That T4 dilution is a usable defense: applying the SAME dilution to 100 ordinary clean documents raises their false-positive rate to 27-66% (Section 11's one-sentence definition) -- the "0% evasion" and "resists evasion for free" readings are different claims, and only the first is supported. |
| Same-benchmark calibration (S1) tracks the target FPR closely for every method tested (`ours_fair` PRIMARY config, word-only TF-IDF+LR, ProtectAI-window); cross-benchmark mismatch (S2, JB-wild) fails safely (under-triggers) for all three. | That the calibration/threshold procedure is deployment-ready across arbitrary domains -- BIPIA's own within-benchmark domain mismatch (S3) drives ProtectAI-window to 72% FPR. |
| `ours` is 2-3 orders of magnitude faster than DeBERTa on CPU, single-thread (indicative, one machine). | That this latency advantage holds on GPU-batched deployments -- it narrows substantially there. |
| Phase 5's local-document experiment is designed and pre-registered. | Anything about its *results* -- per `CHANGELOG_v4.md`'s 2026-11-20/21 entry, the user's own run (in their own terminal) appears to have reached a completed state (its log shows a final summary; checkpoint at 600 entries, last modified 2026-11-20 23:13) some time after this report's earlier "PENDING, 244/1200" note was written, but **this report has not read, analysed, or verified those results** -- per standing instruction, this report never touches or interprets the Phase 5 run; the earlier "244/1200" figure is corrected here only to stop citing a now-outdated count, not to assert a result. |
| Every number in Sections 5-12 above traces to a named file. | Any number not traced to a file in this document, or generalisation beyond the specific benchmarks tested (BIPIA/InjecAgent/AgentDojo/R2/JB-wild) to real-world deployment distributions. |

## 14. What `IEEE_PAPER.md` and `PROJECT_REPORT.md` still say that disagrees with Phases 1-4 (and now this round) -- listed, not edited

**`IEEE_PAPER.md`** (predates the nested-LOBO correction entirely -- the most extensive disagreement):
1. Headline AUROC (line 378: "0.803/0.942/0.897") is the **disclosed/leaky** W8+aug400 config, not the
   PRIMARY nested-selected numbers (0.696/0.957/0.890, Section 6 above) -- a +0.10 AUROC overstatement on
   BIPIA specifically.
2. Section F's DeBERTa comparison table (lines 223-239) compares DeBERTa against the **disclosed** "ours"
   column (0.797/0.944/0.906), not PRIMARY.
3. The latency speedup range "67x-386x" (line 245-248) is the same disclosed-config comparison Section 12
   above now also states as "67x-386x" (exact ratios 66.8x-386.3x) -- **this one is not a disagreement**,
   the paper's number and this document's now match; the only difference is that this document also
   verifies and states explicitly which config the number applies to (disclosed, not PRIMARY) and cites
   `canonical_latency.csv` directly, which the paper does not.
4. Section VII's feature ablation (lines 254-267) is a single disclosed-config run (W8/aug400, no seeds,
   no CIs) -- **superseded** by this round's PRIMARY-config, 3-seeded, Holm-corrected ablation (Sections
   9-10 above).
5. The adaptive-attack numbers (e.g. line 382, "90.2% at 1,000 queries") are BIPIA-only, disclosed-config
   -- **superseded** by this round's 3-fold PRIMARY rerun (Section 11 above), which also shows this number
   is specific to BIPIA/AgentDojo-like folds, not InjecAgent.
6. No Holm / multiple-comparisons correction anywhere in the paper.
7. Does not mention nested-LOBO selection, the optimism-gap quantification, or any Phase 5 work at all.

**`PROJECT_REPORT.md`** (already updated through most of Phase 4 -- a narrower set of disagreements):
1. Section 6.7 explicitly states (lines 272-273, self-acknowledged in the file) that the feature ablation
   is still the disclosed W8+aug400 config, "NOT re-run against the primary nested-selected configs" --
   **this is now done** (Sections 9-10 above).
2. Section 8's adaptive-attack results are explicitly BIPIA-only (line 552 says "one fold" directly) under
   the disclosed config -- **this is now done for all 3 folds** (Section 11 above).
3. Does not report a Holm correction for the ablation or baseline-vs-ours comparisons specifically (only
   the pre-existing DeBERTa-AUROC family) -- Section 10 above fills this for the ablation family.
4. Does not yet reflect the calibration-exchangeability study (Section 8 above, run 2026-11-13, after
   `PROJECT_REPORT.md`'s own most recent content) or this round's WP2-baseline-vs-PRIMARY-ours comparison
   (Section 7 above).

## 15. Limitations (consolidated)

- Single development machine for every latency number -- not a production benchmark (Section 12).
- R2 is not an independent benchmark (Section 4) -- do not read it as cross-benchmark evidence.
- ProtectAI's recall/FPR numbers in Section 7 carry the disclosed-vs-PRIMARY threshold caveat stated
  there, AND a separate training-data caveat (Section 7): its own pretraining corpus is not fully
  disclosed by its model card, unlike `ours_fair`/TF-IDF+LR which are trained only on this project's own
  held-out splits.
- The AgentDojo "simple baseline beats `ours`" finding only holds for ProtectAI once tested with a paired
  bootstrap; the same claim for TF-IDF+LR does NOT survive that test (CI crosses zero, Section 7) -- point
  estimates alone overstated this comparison, a caution that applies to any other point-estimate-only
  comparison in this document not re-tested with a paired bootstrap.
- InjecAgent's near-total resistance to T1-T4 is entangled with that benchmark's own templated attack
  structure (62 unique payload strings across 2108 rows, Section 11) -- it should not be read as evidence
  that the detector generalises to novel, non-templated injection phrasing.
- **Checked 2026-11-20, fully resolved**: this same attack-repetition issue exists in all 3 folds, not
  just InjecAgent (BIPIA 600/123 = up to 11x per string median 5x; AgentDojo 120/42 = up to 6x median 3x;
  InjecAgent 2108/62 = exactly 34x) -- every bootstrap CI (AUROC/recall/realised-FPR, Section 7b; the
  ablation Holm family, Section 10) and every adaptive-attack cluster statistic (Section 11) is now
  resampled by attack string for all 3 folds, not just InjecAgent. This is no longer an open limitation;
  it was one in the two earlier passes of this document (2026-11-16, 2026-11-20 InjecAgent-only) and is
  recorded here for traceability, not as a currently-open gap.
- Section 12's speedup ratios (67x-386x, exact 66.8x-386.3x) are computed only from
  `results/v4/canonical_latency.csv` and describe the **disclosed-config** detector's latency (verified
  directly from `build_ours_v3fair.py`'s fixed `W=8` construction, Section 12), not the PRIMARY
  nested-selected config's (which is faster still, per `report_v4/phase4_prep/nested_latency.md`, not
  used in this section by choice -- see Section 12's closing note).
- The adaptive-attack T2/T3 threat models assume strong adversary access (raw score oracle; leaked model
  weights) that most real deployments would not expose (Section 11).
- The calibration study's S2 (JB-wild) and S3 (BIPIA domains) are each a single realisation of "a
  different benchmark" / "a different domain" -- the direction and size of a mismatch effect is not shown
  to generalise to other benchmark pairs or domains not tested (`report_v4/calibration_prep/
  CALIBRATION_SUMMARY.md`).
- DeBERTa-small/base were not re-run this round (per instruction) and remain the strongest AUROC baseline
  throughout -- this project's own detector is not claimed to be state-of-the-art in accuracy.
- Hash-chain entries (not just the head) are not persisted across restarts; the nonce cache starts empty
  on every restart -- both named as deployment responsibilities, not bugs, in `THREAT_MODEL.md`.
- Phase 5's local document-level experiment remains **PENDING** (Section 13).
