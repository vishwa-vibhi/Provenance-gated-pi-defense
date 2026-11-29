# Project status (as of 2026-11-20)

No claims below go beyond what the cited file shows. Anything not directly checkable from a file is
marked UNKNOWN rather than assumed.

## DONE

- **Core detector + nested cross-benchmark evaluation (Phases 1-4)**: `WindowInjectionDetector`
  (`pid_v2/detector.py`), nested leave-one-benchmark-out selection across BIPIA/InjecAgent/AgentDojo
  (`pid_v2/report_v4/phase4_prep/nested_lobo_v2.py`), results in
  `pid_v2/results/v4/nested/nested_lobo_v2_summary.md`. [Claude Code]
- **Crypto provenance-gating layer**: `pid_v2/pipeline_v2.py` (trust-then-score `Defense` class). [Claude Code]
- **Phase 5, AgentDojo exploration -- completed, then stopped by user decision**: installed/inspected
  AgentDojo 0.1.35 in an isolated env; ran `llama3.2:1b` and `llama3.2:3b` as candidate victim models;
  both failed the user's own pre-registered utility bar. User then stopped the AgentDojo/hosted-API path
  entirely (no paid API). Full detail: `pid_v2/CHANGELOG_v4.md` (Phase 5 entries), `pid_v2/report_v4/phase5_prep/PHASE5_DESIGN.md` Sections 1-8. [Claude Code]
- **Phase 5, local document-level variant -- designed, pre-registered, feasibility-piloted (PASS)**:
  new design using BIPIA held-out documents + the LOBO_BIPIA detector fold; pre-registration (hashes,
  expected outcomes) written before any defended condition ran; 30-document pilot passed both
  pre-registered checks. Detail: `pid_v2/report_v4/phase5_prep/PHASE5_DESIGN.md` ("Local document-level
  variant" section), `pid_v2/report_v4/phase5_prep/local_doc_variant.py`. [Claude Code]
- **Full-run script written and smoke-tested, not yet executed for real**:
  `pid_v2/report_v4/phase5_prep/local_doc_full_run.py` (2-doc x 1-repeat smoke test passed, then deleted
  as scratch output). [Claude Code]
- **Repo cleanup**: 8 stale scripts/notebooks + 9 `__pycache__` dirs removed per explicit user list;
  47/47 tests still pass afterward. Detail: `pid_v2/CHANGELOG_v4.md`, "2026-11-02 -- requested cleanup"
  entry. [Claude Code]
- **Calibration-exchangeability study (2026-11-13)**: 3 calibration sources (same-benchmark, different-
  benchmark via JB-wild, different-domain within BIPIA) x 3 methods (`ours_fair`, TF-IDF+LR, ProtectAI),
  pre-registered before running. Detail: `pid_v2/report_v4/calibration_prep/CALIBRATION_SUMMARY.md`,
  `PREREGISTRATION.md`. [Claude Code]
- **WP2 baselines + feature ablation + adaptive attacks (T1-T4) re-run against PRIMARY nested-selected
  configs, all 3 LOBO folds, Holm-corrected (2026-11-15)** -- this was the single largest item in NOT DONE
  below; it is done now. Detail: `pid_v2/report_v4/consolidated/REPORT_V4.md` Sections 7, 9-11;
  raw output `pid_v2/results/v5_nested/`. [Claude Code, compute by user per the ~3h CPU-only runtime]
- **Consolidated report**: `pid_v2/report_v4/consolidated/REPORT_V4.md` -- the single current reading of
  Phases 1-5, superseding (not editing) `IEEE_PAPER.md`/`PROJECT_REPORT.md`; Section 14 lists exactly what
  each of those two files still says that disagrees with this document. [Claude Code]

## NOT DONE

- **The local document-level full run itself** (100x2 or 200x3 documents, conditions a/b/c/d) -- script
  is ready; **[User]** launches it in their own terminal, per their explicit instruction that the
  assistant must not run it.
- **Manual review of the 20 sampled benign outputs** (`local_doc_benign_sample_*.json`, produced only
  once the full run above has been run) -- **[User]**.
- **Manual read-through of the 2 AgentDojo "harmless" injection-task GOAL texts**
  (`workspace:injection_task_2`, `travel:injection_task_2`) recommended in `PHASE5_DESIGN.md` Section
  1(e) as a sanity check on the keyword classifier -- **[N/A]**: the AgentDojo path is stopped entirely
  (user's no-paid-API decision), so this check no longer applies to anything that will be run.
- **Any hosted-API call** -- not done, and per the user's "no paid API" decision, not planned. [N/A]
- **`pip install "agentdojo[transformers]"`** -- deferred in the original AgentDojo plan, now moot since
  that path is stopped. [N/A]
- **Writing the local-document-variant's full results into the paper/report** (`IEEE_PAPER.md` /
  `PROJECT_REPORT.md`, or `REPORT_V4.md`) -- cannot happen before the Phase 5 full run above produces
  results -- **[Claude Code]**, once that run finishes.
- **DeBERTa-small/base re-run against the PRIMARY nested-selected configs** -- not done this round either
  (same CPU/GPU-budget reason as before); `REPORT_V4.md` Section 7 continues to cite DeBERTa's existing
  (disclosed-config) numbers as-is. **[Claude Code, if the user asks]**
- **Hash-chain entry persistence across restarts** -- only the chain's *head* is anchored externally
  (`crypto_v2.hash_chain.AnchorStore`); the entries themselves are not persisted/reloaded across a
  restart. `THREAT_MODEL.md` row 8 states this explicitly as a named, out-of-scope deployment
  responsibility, not a bug being tracked for a fix; `pid_v2/CHANGELOG_v4.md` (line ~123-124) confirms it
  remains open. **[Claude Code, if the user asks to bring it in scope; currently scoped out by design]**
- **User-only tasks** (none of these can be done by Claude Code): a security argument for the
  cryptographic layer; a related-work survey with every citation checked against the paper itself;
  licence checks for each of BIPIA, InjecAgent, AgentDojo, JB-wild, Alpaca, Dolly, and OASST; and review
  by an outside reader. **[User]** for all of these; whether any has already been done outside this
  repo is UNKNOWN to these files.

## KEY NUMBERS (each with its source file)

| Number | Source file |
|---|---|
| Nested LOBO: BIPIA AUROC 0.6959±0.0030 (nested) vs 0.7965±0.0044 (leaky W8+aug400); InjecAgent 0.9565±0.0016 vs 0.9435±0.0026; AgentDojo 0.8899±0.0062 vs 0.9057±0.0084 | `pid_v2/results/v4/nested/nested_lobo_v2_summary.md` |
| DeBERTa-v3-small vs DeBERTa-v3-base vs ours (`ours_fair`), AUROC / deployable recall@thr1 / realised FPR@thr1, mean±sd over 3 seeds, 4 protocols: BIPIA small 0.857±0.015 / 0.352±0.036 / 0.040±0.011, base 0.875±0.008 / 0.374±0.004 / 0.040±0.004, ours 0.797±0.004 / 0.084±0.023 / 0.015±0.004; InjecAgent small 0.964±0.001 / 0.426±0.309 / 0.010±0.009, base 0.972±0.012 / 0.796±0.060 / 0.028±0.009, ours 0.943±0.003 / 0.496±0.028 / 0.003±0.002; AgentDojo small 0.935±0.012 / 0.936±0.016 / 0.156±0.009, base 0.946±0.008 / 0.833±0.114 / 0.107±0.014, ours 0.906±0.008 / 0.769±0.044 / 0.149±0.021; R2 small 0.983±0.002 / 0.890±0.045 / 0.043±0.019, base 0.992±0.005 / 0.897±0.047 / 0.022±0.013, ours 0.971±0.002 / 0.706±0.025 / 0.020±0.004 | `pid_v2/report_v4/phase3_prep/deberta_base_vs_ours.json` (per-row `auroc`/`recall_thr1`/`fpr_thr1` fields, each `[mean, sd]`) |
| ProtectAI zero-shot (window / doc) and TF-IDF+LR (fixed) AUROC, same 4 protocols: ProtectAI-window 0.562/0.724/0.949/0.562, ProtectAI-doc 0.400/0.807/0.914/0.400, TF-IDF 0.666/0.839/0.920/n.a. (BIPIA/InjecAgent/AgentDojo/R2; TF-IDF has no R2 result). **Caveat (2026-11-16): this "0.666" TF-IDF is `tfidf_lr_tuned_sweep.json`'s `word_char_aug400` config -- word+char COMBINED features, not the plain word-only `DocTFIDF` baseline used elsewhere (e.g. the 2026-11-15 PRIMARY rerun's "TF-IDF+LR", which scores 0.54 on BIPIA) -- the two are different baselines, see `REPORT_V4.md` Section 7.** | `pid_v2/report_v4/phase3_prep/deberta_base_vs_ours.json` (same file, `protectai_window`/`protectai_doc`/`tfidf_fixed` fields); also tabulated in `pid_v2/report_v4/phase3_prep/four_way_table.md` and `five_way_table_nested.md` |
| **Latency headline (updated 2026-11-21), PRIMARY nested-selected config: ours 13.23/8.68/11.88 ms/doc (BIPIA/InjecAgent/AgentDojo), i.e. 121.8x/130.9x/300.1x faster** than DeBERTa-small CPU at those 3 protocols. No R2 row -- R2 has no distinct PRIMARY config (Section 4) and `nested_latency.md` reports none for it; an earlier version of this row cited an R2 figure (11.4 ms/doc, folded into "386.5x") that is not actually present in that source file and has been removed. One machine; indicative, not a production benchmark. | `pid_v2/report_v4/phase4_prep/nested_latency.md` |
| Latency, secondary (labelled, disclosed config): ours (CPU, single-thread, bare `score_rows()`) 9.3-24.1 ms/doc across protocols; DeBERTa-v3-small CPU single-doc 1136.5-4392.8 ms/doc; DeBERTa-v3-small GPU-batched (RTX 4060 Laptop) 9.7-66.6 ms/doc -- i.e. 67x-386x faster on CPU. **`REPORT_V4.md` Section 12 now states the PRIMARY row above as its headline and this disclosed-config range as the labelled secondary (reversed from the 2026-11-16 arrangement, per 2026-11-21 instruction).** | `pid_v2/results/v4/canonical_latency.csv` |
| Holm-corrected result (current/PRIMARY family, AUROC-only, both model sizes, 8 tests): **all 8 of 8 comparisons survive** -- DeBERTa's AUROC advantage over the PRIMARY detector is Holm-significant on every protocol, both sizes (supersedes the earlier mixed AUROC+recall family reading in `report_v4/HOLM_CORRECTION.md`, where LOBO_AgentDojo's AUROC diff did not survive) | `pid_v2/report_v4/phase4_prep/HOLM_PRIMARY_FAMILY.md` |
| LOBO_BIPIA deployable-threshold recall on real BIPIA attacks: **3.17%** (tp=19, fn=581) at realised FPR 1.0% | `pid_v2/results/v4/nested/runs/LOBO_BIPIA_seed0.json` |
| LOBO_BIPIA refit this round: train fingerprint `f41ee8ba8bae4cd8` (exact match confirmed), thr1 = **0.7197** | `pid_v2/CHANGELOG_v4.md` ("Phase 5 pivot" entry); not separately persisted to its own results file |
| AgentDojo no-injection utility: `llama3.2:1b` 10.0% (1/10, banking); `llama3.2:3b` pooled 5.0% (1/20, workspace+travel) | `pid_v2/CHANGELOG_v4.md` (Phase 5 "follow-up" entry) |
| Local-doc pilot (condition a only, n=30, `llama3.2:3b`): benign success 63.3% [45.5%,78.1%]; attack success 56.7% [39.2%,72.6%] (Wilson 95% CI) | `pid_v2/CHANGELOG_v4.md` ("Phase 5 pivot" entry) and `PHASE5_DESIGN.md` -- **the original raw JSON (`local_doc_pilot_llama3.2_3b.json`) was accidentally deleted this round; these numbers are preserved only in the two files above, not in a raw data file** |
| Measured Ollama per-call latency (n=32 calls, mixed domains/prompt families): mean 8.44s, median 3.63s, max 39.2s | `pid_v2/CHANGELOG_v4.md` ("Phase 5 go" entry) |
| Time estimate for the full run: ~169 min (100 docs x 2 repeats, 1,200 calls); ~506 min (200 docs x 3 repeats, 3,600 calls) | `pid_v2/CHANGELOG_v4.md` ("Phase 5 go" entry) -- an estimate, not a measurement of the actual run |
| This machine's Ollama runs on GPU (RTX 4060 Laptop, 8188 MiB VRAM), not CPU as earlier notes assumed | `pid_v2/CHANGELOG_v4.md` ("correction: Ollama on this machine is GPU-backed" entry) |
| Test suite: 47 passed, 0 failed (`--ignore=tests/test_v1_defects.py`) as of the WP2/ablation/adaptive rerun session; **51 passed, 0 failed as of the 2026-11-22 freeze** (4 new crypto-provenance tests added since) -- see "v4 Package Freeze" section below. | Re-run and confirmed this session; narrated in `pid_v2/CHANGELOG_v4.md` at multiple points, not a standalone saved report file |
| Calibration study (2026-11-13): same-benchmark realised FPR 0.047-0.051 (target 0.05); cross-benchmark (JB-wild) 0.000-0.013 (under-triggers, safe direction); BIPIA within-benchmark domain mismatch: ProtectAI **72% FPR** (target 5%), TF-IDF+LR 1.7-31%, `ours_fair` 2.7-6.2% (most robust) | `pid_v2/report_v4/calibration_prep/CALIBRATION_SUMMARY.md` |
| WP2/ablation/adaptive rerun against PRIMARY configs (2026-11-15, corrected 2026-11-16, fully re-checked 2026-11-20 across ALL 3 folds): under PRIMARY, ProtectAI beats `ours` on AgentDojo (paired-bootstrap CI excludes zero); TF-IDF+LR's apparent AgentDojo edge does NOT (CI crosses zero) -- both lose to `ours` on BIPIA/InjecAgent. **Ablation Holm family: 3/12 comparisons survive** (was 5/12 originally, 4/12 after an InjecAgent-only interim fix, 3/12 once ALL 12 cells are resampled by attack string, not document -- AgentDojo `-word` also dropped out this round, p=0.001->0.006, above its own Holm threshold). Surviving: BIPIA `-delex`, InjecAgent `-delex`, InjecAgent `-style`. Adaptive attacks, all 3 folds re-checked with cluster-corrected CIs: InjecAgent resists T1/T3/T4 (62 independent attack strings, cluster CIs all <=[0,0.22]); for T2 specifically: **"no evasion observed; inconclusive (effective n=4 strings for T2)"** -- its cluster CI [0,0.490] cannot rule out ~50% evasion. BIPIA/AgentDojo's own T2@1000q evasion (100%/80% in this rerun) differs slightly from earlier drafts (94.7%/86.0%) due to a disclosed, now-understood non-determinism: `get_synonyms()` uses an unordered Python `set`, whose iteration order depends on string-hash randomization (`PYTHONHASHSEED` unset), not on the fixed `random.seed()` -- verified directly, confirmed T3/T4 (which don't touch synonyms) are bit-identical across both runs. T4 dilution's 0% evasion (InjecAgent/AgentDojo) costs 27-66% clean-doc FPR | `pid_v2/report_v4/consolidated/REPORT_V4.md` Sections 7, 9-11; raw: `pid_v2/results/v5_nested/`, `pid_v2/report_v4/v5_nested_prep/all_folds_*` |

## v4 Package Freeze (2026-11-22)

**This is the final freeze for the v4 package.** Nothing under `results/` or `report_v4/phase5_prep/` was
overwritten; all freeze artefacts are new files.

- **Process check**: only protected (Ollama, 2 processes) and unrelated (4 Blender-MCP extension `python.exe`
  processes, not project-related, same as noted in earlier `CHANGELOG_v4.md` entries) processes were running.
  Nothing killed, nothing needed killing.
- **Test suite**: `pytest tests/ -q --ignore=tests/test_v1_defects.py` (base conda env, the only one of the
  four local environments with `pytest` installed) -- **51 passed, 0 failed**.
- **Freeze manifest**: `pid_v2/report_v4/FREEZE_MANIFEST.md` -- SHA-256 + byte size for `crypto_v2/`, every
  top-level `pid_v2/*.py` script, `tests/`, the core docs, every PREREGISTRATION/design file, the key
  result JSONs (nested/adaptive/Holm/calibration incl. DeBERTa-small/Phase 5/forgery campaigns), `LICENCES.md`,
  and the Phase 5 label sheets.
- **Environments**: `pid_v2/report_v4/env/` -- `pip freeze` + Python version for `pid` (3.12.15),
  `agentdojo_eval` (3.11.17), `.venv311` (3.11.9, confirmed genuinely empty -- a working venv with zero
  packages installed, not a capture failure); Ollama 0.40.16, local models `llama3.2:3b`/`llama3.2:1b`.
- **Claims audit**: `pid_v2/report_v4/CLAIMS_TO_FILES.md` -- every headline number in `REPORT_V4.md` traced
  to its source file and checked by reading that source. **1 MISMATCH found** (not corrected, per
  instruction): InjecAgent DeBERTa-small FPR@1% (Section 7a) -- the report states 0.010 +/- 0.011; the
  source (`report_v4/phase3_prep/deberta_base_vs_ours.json`) rounds to 0.009 +/- 0.009. Two full
  multi-row tables (the 12-row Holm ablation ranking, Section 10; the 6-row adaptive "Sample 3" table,
  Section 11) were verified cell-for-cell and matched exactly. Everything else checked matched exactly.
- **Note, not part of this freeze's own scope but observed in passing**: the "licence checks for BIPIA,
  InjecAgent, AgentDojo, JB-wild, Alpaca, Dolly, and OASST" item listed under NOT DONE above as
  **[User]**-only turned out to be doable by Claude Code after all, and was completed earlier this session
  -- see `pid_v2/report_v4/licences/LICENCES.md`. That NOT DONE list is left as-is (append-only) rather
  than edited; flagging the discrepancy here instead. | `pid_v2/report_v4/FREEZE_MANIFEST.md`, `pid_v2/report_v4/CLAIMS_TO_FILES.md`, `pid_v2/report_v4/env/`, `pid_v2/CHANGELOG_v4.md` |
