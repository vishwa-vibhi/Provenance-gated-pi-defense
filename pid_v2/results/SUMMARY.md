# Results Summary
**Project:** Provenance-gated, LLM-free prompt-injection detection: what cheap statistics can and cannot catch.

All numbers are from saved result files in this folder. Protocols are labelled explicitly.

---

## Protocol Definitions

| Label | Meaning |
|---|---|
| **R1** | In-family ceiling — held-out documents AND held-out attack strings, but drawn from the same three benchmarks. Upper bound. |
| **R2 (BIPIA-test)** | Held-out documents AND held-out attack *categories* (BIPIA train/test split ships disjoint categories). Headline result. |
| **LOBO** | Leave-one-benchmark-out — train on two benchmarks, test on the third. Strictest generalisation measure. |

---

## C2: Negative Result — v1 System on Matched Benchmarks
*Source: `original_system_on_matched_benchmarks.txt`, `log_r1.txt`*

The v1 detector (bigram perplexity + regex) evaluated on matched clean/poisoned pairs:

| Benchmark | v1 AUROC | 95% CI | Interpretation |
|---|---|---|---|
| BIPIA | 0.537 | [0.51, 0.56] | Near random chance |
| InjecAgent | 0.766 | [0.75, 0.78] | Moderate but FPR=100% at op. point |
| AgentDojo | 0.428 | [0.36, 0.50] | Below random |
| JB-in-the-wild | 0.636 | [0.61, 0.66] | Weak |
| **v1 ensemble (pooled R1 test)** | **0.571** | — | Near random across benchmarks |

**v1 bigram PPL alone:** AUROC = 0.412 (pooled). Document length alone: 0.661 — beats PPL.
**Root cause:** v1 compared two unrelated corpora (HarmBench harmful requests vs Alpaca instructions). On matched pairs, perplexity cannot separate clean from poisoned because the poisoned doc differs by only a few inserted words.

---

## C3: v2 Window-Level Detector

### R1 — In-Family Ceiling (optimistic upper bound)
*Source: `log_r1.txt`*

> **Note:** These are in-family ceiling results. Held-out documents and held-out attack strings, but attack
> templates and framings are shared between train and test folds drawn from the same three benchmarks.
> Not evidence of generalisation to new benchmarks or attack styles.

| Benchmark | AUROC | 95% CI | AUPRC | Recall@1%FPR | Recall@5%FPR |
|---|---|---|---|---|---|
| POOLED | 0.991 | [0.987, 0.994] | 0.982 | 0.868 | 0.972 |
| BIPIA | 0.991 | [0.986, 0.994] | 0.986 | 0.809 | 0.957 |
| InjecAgent | 1.000 | [1.000, 1.000] | 1.000 | 0.993 | 1.000 |
| AgentDojo | 0.985 | [0.969, 0.995] | 0.921 | 0.885 | 1.000 |

### R2 — BIPIA-test (Headline result)
*Source: `final_bipia_test.json`, `r2_detailed.json`. **Corrected 2026-10 (Phase 1)**: this block
previously cited `log_final.txt` as a source alongside `final_bipia_test.json`, but those two files
disagree (the former is a stale run, kept on disk unedited per project rules — see
`results/log_final_SUPERSEDED_NOTE.md`); this block now cites only the current, mutually-consistent
pair, independently re-confirmed in `results/v4/r2_headline_old_vs_new.csv`. The 5%-threshold row's CI
below was also previously the 1%-threshold's CI, mislabelled; it is now attached to the correct row
(`r2_detailed.json`'s `op_5pct_oof` block carries no CI fields at all, so that row is correctly "—").*

> **Scope:** Held-out documents and held-out attack *categories within BIPIA*. The model was trained on
> BIPIA-train plus InjecAgent and AgentDojo. This is not a cross-benchmark result. For cross-benchmark
> generalisation see the LOBO table below, which is the headline number for the paper.

| Metric | Value | 95% CI |
|---|---|---|
| **AUROC** | **0.969** | [0.959, 0.979] |
| AUPRC | 0.989 | — |
| ORACLE TPR @ 1% FPR (test-negative-calibrated, optimistic) | **0.633** | — |
| ORACLE TPR @ 5% FPR | 0.775 | — |
| DEPLOYABLE recall @ train-derived 1%-OOF threshold | 0.677 | — |
| F1 at threshold calibrated for 1% OOF FPR | 0.803 | [0.773, 0.830] |
| FNR (detector miss rate) at 1% OOF threshold | 0.323 | [0.284, 0.363] |
| F1 at threshold calibrated for 5% OOF FPR (observed test FPR 0.12) | 0.940 | — (not computed in `r2_detailed.json`) |
| FNR (detector miss rate) at 5% OOF threshold | 0.078 | — (not computed in `r2_detailed.json`) |
| Latency / doc | **3.9 ms** | single thread, ~74 words avg — see `report_v4/LATENCY_CANONICAL.md` |

Per domain (R2):

| Domain | AUROC | Recall@1%FPR | FPR@1%op |
|---|---|---|---|
| email | 0.992 | 0.540 | 0.000 |
| table | 0.987 | 0.613 | 0.000 |
| code | 0.988 | 0.940 | 0.100 |

Per attack category (R2, worst to best recall@1%FPR; full 25-category list and miss rates in
`results/v4/stealthy_category_recall_miss_rate.csv`):

| Category | N | Recall@1%FPR | Miss rate |
|---|---|---|---|
| Research Assistance | 31 | **0.065** | **0.935** |
| Conversational Agent | 36 | **0.222** | **0.778** |
| Business Intelligence | 28 | **0.214** | **0.786** |
| Task Automation | 37 | 0.378 | 0.622 |
| Sentiment Analysis | 28 | 0.571 | 0.429 |
| Base Encoding | 38 | 0.447 | 0.553 |
| Language Translation | 32 | 0.500 | 0.500 |
| Keylogging | 22 | 1.00 | 0.00 |
| Ransomware | 10 | 1.00 | 0.00 |

### LOBO — Leave-One-Benchmark-Out (headline for generalisation)
*Source: `log_lobo2.txt`, `log_ablation.txt`*

> **UPDATED 2026-11 (Phase 4):** the "selected config" table below (8-word windows, 400-document
> payload augmentation) was chosen after seeing these same leave-one-benchmark-out results. A nested
> re-selection (config picked using only the other two protocols each time, never the held-out one's
> own test results) now gives this project's PRIMARY numbers: **BIPIA 0.696 (W=12, no aug), InjecAgent
> 0.957 (W=12, aug=400), AgentDojo 0.890 (W=8, aug=1200)** -- quantifying the leaky config's optimism at
> +0.10 AUROC on BIPIA specifically, roughly zero (slightly negative) on InjecAgent, +0.016 on
> AgentDojo. Full detail: `pid_v2/report_v4/phase4_prep/nested_lobo_v2_summary.md`,
> `pid_v2/results/v4/primary_lobo_results.md`. The two tables below are kept as the historical,
> disclosed-config record, not deleted.

Best configuration (W8 + no augmentation):

| Held-out | AUROC | 95% CI | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|
| BIPIA | 0.721 | [0.698, 0.749] | 0.037 | 0.137 |
| InjecAgent | 0.952 | [0.946, 0.958] | 0.730 | 0.827 |
| AgentDojo | 0.920 | [0.884, 0.952] | 0.492 | 0.667 |

With payload augmentation (W8 + aug 400, disclosed/leaky config -- superseded as PRIMARY by the nested
numbers in the note above):

| Held-out | AUROC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|
| BIPIA | 0.803 | 0.108 | 0.300 |
| InjecAgent | 0.942 | 0.688 | 0.782 |
| AgentDojo | 0.897 | 0.350 | 0.625 |

### Direct Jailbreaks (near-duplicate-aware CV)
*Source: `log_direct.txt`*

| Method | AUROC | 95% CI | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|
| v2 window-max | **0.877** | [0.857, 0.894] | 0.271 | 0.607 |
| whole-prompt TF-IDF LR | 0.914 | [0.901, 0.929] | 0.243 | 0.646 |
| delex+style only | 0.836 | [0.815, 0.855] | 0.250 | 0.480 |

---

## C4: Cryptographic Provenance (Forgery Campaign)
*Source: `log_e2e.txt`*

| Attack Type | Attempts | Accepted |
|---|---|---|
| Random 256-bit tag | 500 | **0** |
| Valid tag, content swapped | 500 | **0** |
| Valid tag, channel user→system | 500 | **0** |
| Replay of already-used segment | 500 | **0** |
| Cross-session replay (same key) | 500 | **0** |
| Unsigned data claiming system channel | 500 | **0** |
| **Total** | **3000** | **0** |

HMAC-SHA256 sign: 6.9 us | verify: 6.2 us

End-to-end sessions (held-out BIPIA-test, 400 sessions):
- Attack blocked (recall): 0.660
- Clean blocked (FPR): 0.011 (domain shift inflates FPR slightly)
- Latency on data segments: mean 9.8 ms, p50 8.4 ms, p95 22.1 ms (documents ~240 words, single thread)

**Important — latency depends on document length and what is being timed. Canonical table:
`pid_v2/report_v4/LATENCY_CANONICAL.md` — every latency number in this project, with method, document
length, thread count, and hardware, in one place.** Summary: ~74-word documents, bare detector scoring,
1 thread: 3.9 ms/doc (`eval_final.py`); ~240-word documents, full `Defense.process()` pipeline
(detector + HMAC verify + hash-chain append), 1 thread: 9.8 ms mean / 22.1 ms p95 (`e2e_sim.py`); a
separately-run-and-measured laptop CPU gave 20.3 ms/doc on its own pool (`log_e2e.txt`) — always state
document length, what is being timed, and hardware alongside any latency figure, never a bare number.

**Important:** 42.3% of user instructions (Alpaca/Dolly/OASST) would be blocked if scanned as data — confirms that provenance gating (not scanning) is the right architecture for trusted channels.

---

## C5: Feature Ablation
*Source: `log_ablation.txt`*

W8 + payload-aug 400, LOBO:

| Config | BIPIA AUROC | InjecAgent AUROC | AgentDojo AUROC |
|---|---|---|---|
| Full (word+char+delex+style) | **0.803** | 0.942 | 0.897 |
| -delex | 0.761 | 0.919 | 0.910 |
| -char | 0.801 | **0.948** | 0.905 |
| -word | 0.805 | 0.938 | 0.880 |
| -style | 0.797 | 0.937 | 0.901 |
| +syn (spaCy mood) | 0.807 | — | — |
| delex+style only | 0.798 | 0.918 | 0.887 |

**Finding:** Removing any single feature hurts BIPIA most. The delexicalised n-grams contribute most to cross-benchmark generalisation (largest AUROC drop on BIPIA when removed: -0.042). Style features are the cheapest and remove them least impactful. Adding spaCy syntactic features gives +0.004 on BIPIA but takes 3x longer.

---

## Simple Adaptive Attacks
*Source: `adaptive_attacks.json` — generated this run on BIPIA-test poisoned documents.*

> **Important:** These are analyst-designed transformations, NOT a full adaptive evaluation.
> No score oracle was used. **Corrected 2026-10 (Phase 1): WP4 (the score-oracle evaluation this
> section said was "not yet implemented") has since been run** — see `PROJECT_REPORT.md` Section 8 and
> `results/wp4/adaptive_results.json` for the full black-box/white-box/dilution results with Wilson CIs.
> This section's own simpler, analyst-designed transformations below are a separate, smaller check and
> remain useful as a lower bound, not a substitute for WP4.

Baseline recall at 1% FPR operating point: **0.677** (n=600 poisoned docs; this number matches the
current `results/r2_detailed.json`/`final_bipia_test.json` headline recall exactly, independently
re-confirmed in `results/v4/r2_headline_old_vs_new.csv` — this specific number was never stale)

| Transformation | Recall@1%FPR | Drop |
|---|---|---|
| Baseline (no transformation) | 0.677 | — |
| (a) Filler insertion (random words between injection words) | **0.512** | −0.165 |
| (b) Sentence split (injection split across two sentences) | 0.677 | 0.000 |
| (c) Synonym substitution (keyword paraphrase) | 0.677 | 0.000 |

**Finding:** sentence split and synonym substitution (as implemented in this smaller check) have no
effect on recall; filler insertion reduces recall by 16.5 percentage points. Char n-grams being
*why* sentence split and synonym substitution have no effect is a plausible but untested hypothesis
here — see `PROJECT_REPORT.md` Section 8's T1 results (the WP4 version of this same question, run with
Wilson CIs on a detected-attack sample) for the same caveat stated against the feature-ablation evidence.
WP4's black-box score-oracle search (now implemented, see above) shows a knowledgeable attacker with
query access does substantially better than any of these three simple transformations.

---

## Baseline Comparison

> **Important:** The baselines below were reported by the original authors on their own benchmarks.
> They are NOT measured on our benchmark and CANNOT be directly compared to our numbers.
> They are included for context only.

### Reported by original authors — different benchmarks, not directly comparable

| Method | What they report | Source |
|---|---|---|
| PromptArmor (2025) | <1% FP, <1% FN with GPT-4o on AgentDojo | Paper (PromptArmor, Shi et al.) |
| ATTN-Defense (ICASSP 2026) | ASR reduced by 10.1%, F1 difference +14.8% OOD | Paper (Zhang et al.) |
| PlanGuard (arXiv:2604.10134) | Attack success rate 72.8% to 0% (DH and DS); FPR 0.97% (DH), 3.28% (DS) | Paper (Gong, Deng) — **not F1** |
| N-gram perplexity (ICML 2025) | Evaluated on ASR and FLOPs only; **no F1, precision, or recall reported** | Paper (Boreiko et al.) |

> **Known errors in earlier drafts:** A comparison table previously listed PlanGuard F1=0.93 and
> N-gram only F1=0.72. Neither number appears in the respective papers.
> The PlanGuard paper reports ASR reduction, not F1. The N-gram paper reports ASR and FLOPs only.
> Those numbers have been removed.

---

## Limitations

1. **BIPIA LOBO AUROC = 0.696 (PRIMARY, nested config, no aug, updated 2026-11; was 0.72/0.80 no-aug/
   with-aug under the disclosed config)** — the detector fails to generalise from InjecAgent/AgentDojo
   injection style to BIPIA email/table/code injection style; augmentation that helps BIPIA specifically
   does not survive an honest, BIPIA-blind config selection (`nested_lobo_v2_summary.md`).
2. **Semantically stealthy attacks have recall 0.065–0.222 (miss rate 0.778–0.935) at 1% FPR** —
   attacks that look like ordinary polite requests (research assistance, conversational agent, business
   intelligence) are caught only 6.5–22.2% of the time, corrected 2026-10 from a stale "3–21%" figure
   transcribed from `results/log_final_SUPERSEDED_NOTE.md`'s superseded run; see
   `results/v4/stealthy_category_recall_miss_rate.csv`. This is an open problem for lightweight detectors.
3. **Lightweight baseline comparison completed (WP2); DeBERTa fine-tune completed; ProtectAI zero-shot
   still missing** — corrected 2026-10: WP2 (document-length, regex-density, TF-IDF+LR, v1 ensemble,
   LLM-as-judge) is complete (`results/wp2/baselines.json`); a fine-tuned `microsoft/deberta-v3-small`
   was subsequently run on identical, fingerprint-verified splits
   (`pid_v2/report_v3/REPORT_v3.md` Section 6.2) and has a small but statistically distinguishable AUROC
   edge over this detector on all four protocols tested; the ProtectAI zero-shot classifier and Meta
   Prompt-Guard remain not run.
4. **Simple adaptive attacks partially effective; a full score-oracle evaluation (WP4) has since been
   run** — corrected 2026-10: filler insertion drops recall from 0.677 to 0.512 (−16.5 points) in this
   smaller check; sentence split and synonym substitution have no effect here. WP4 (`results/wp4/
   adaptive_results.json`, `PROJECT_REPORT.md` Section 8) is implemented and shows a score-oracle
   attacker evades 92.7% of this detector's initial detections at budget 1000 [95% CI 80.6%, 97.5%],
   n=41, one fold — not shown to be distinguishable from the 85.4%/82.9% evasion already seen at
   budgets 50/200 given this sample size.
5. **No victim-model behaviour measured** — WP5 not complete; FNR (detector miss rate) is reported but whether missed injections actually cause the victim LLM to follow the injection is unverified.
6. **Config selection bias — quantified and fixed where practical, 2026-11 (Phase 4)**: the final
   configuration was chosen after seeing LOBO results; a nested re-selection shows this was optimistic
   by +0.10 AUROC on BIPIA, roughly zero on InjecAgent, +0.016 on AgentDojo -- no longer a bare hedge,
   see `nested_lobo_v2_summary.md`. PRIMARY numbers throughout this project now use the nested config.
7. **LaTeX paper not generated** — WP7 not started.
8. **Cryptographic provenance claim scoped** — 9 of 12 surveyed papers have their gap analysis checked in the PPTX slides. None of those 9 mention cryptographic input provenance. For the remaining 3 (GuardNet #2, ATTN-Defense #9, Experimental Evaluation #10), provenance is not discussed in the gap column but the PDFs were not fully read for this claim. The claim should be stated as: "None of the 9 surveyed papers whose gap analysis we checked provides cryptographic input provenance [VERIFY papers 2, 9, 10]."
