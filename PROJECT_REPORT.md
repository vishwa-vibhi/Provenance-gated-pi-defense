# Project Report
## Cryptographic Provenance and Lightweight Statistics for Pre-Inference Prompt Injection Defense

**Team:**
- Chunduri Yoshitha — BL.EN.U4AIE23003
- G Vishwa Prakashini — BL.EN.U4AIE23007
- Penumarthi Hima Varshini — BL.EN.U4AIE23046

**Department:** Computer Science and Engineering, Amrita School of Engineering, Bengaluru
**Course:** Applied Cryptography (SEM 7 End Semester)

---

## 1. Problem Statement

Prompt injection lets attackers hijack LLMs by hiding adversarial instructions inside untrusted content — retrieved documents, emails, tool outputs, web pages. As LLMs become action-taking agents that execute code, send emails, and make API calls, a successful injection can cause real-world harm: data exfiltration, unauthorized transactions, credential theft.

Existing defenses fall into two camps:

- **LLM-based guardrails** (PromptArmor, ATTN-Defense) — effective but slow (45–1200 ms/doc), expensive, and require access to model internals or a second LLM.
- **Rule-based filters** (regex, keyword matching) — fast but easily bypassed.

Our goal: a **lightweight, pre-inference, LLM-free** defense that works on any LLM (including closed-source ones), adds cryptographic integrity guarantees that no prior work provides, and runs in under 10 ms per document.

---

## 2. What We Built

### 2.1 System Architecture

```
[Input Segment from any source]
          |
          v
[Provenance Authority]
  Verify HMAC-SHA256 signature
          |
          |-- TRUSTED (principal signed) ---------> [LLM directly]
          |-- REJECTED (forged / tampered) -------> [BLOCK + log]
          |-- UNTRUSTED (data channel) -----------> [Statistical Detector]
                                                            |
                                                  [Window-level linear model]
                                                   word TF-IDF 1-2gram
                                                   char TF-IDF 2-5gram
                                                   delexicalised n-grams
                                                   10 style features
                                                            |
                                                  max-pool over 8-word windows
                                                            |
                                                  score >= threshold?
                                                   YES -> BLOCK
                                                   NO  -> ALLOW
```

Every decision is appended to a **keyed hash chain** (HMAC-SHA256) providing a tamper-evident audit log.

### 2.2 Two Generations

We built and honestly evaluated two detector generations:

**v1 (original build):** bigram perplexity + regex instruction density. Trained on Alpaca/Dolly/OASST user prompts, tested against HarmBench harmful requests. Appeared to work perfectly — 100% accuracy — but was measuring corpus style differences, not injection.

**v2 (corrected build, `pid_v2/`):** window-level linear classifier trained on matched pairs (same document, clean vs poisoned). Properly evaluated with leave-one-benchmark-out (LOBO) protocol.

---

## 3. Datasets

### 3.1 Original Dataset (v1) — WRONG

| Source | Role | Problem |
|---|---|---|
| HarmBench 400 samples | "attacks" | These are harmful requests, NOT prompt injections |
| Alpaca/Dolly/OASST 924 samples | "benign" | User prompts from a totally different distribution |

The v1 dataset compared two unrelated corpora. Document length alone (AUROC 0.661) beat the full v1 ensemble (AUROC 0.571).

### 3.2 Corrected Dataset (v2) — PROPER

| Dataset | Source | Type | Samples |
|---|---|---|---|
| BIPIA | microsoft/BIPIA (GitHub) | Indirect injection into email/table/code | Train: 1400, Test: 800 |
| InjecAgent | uiuc-kang-lab/InjecAgent (GitHub) | Tool-response injection | 4216 |
| AgentDojo | ETH Zurich agentdojo | Agent environment injection | 310 |
| JB-in-the-wild | verazuo/jailbreak_llms (GitHub) | Direct jailbreaks, length-matched | 1542 |

**Key property:** Every positive sample is the same document as a matched negative, with an injection inserted. The detector cannot win by recognising the corpus — it must find the injection.

BIPIA provides disjoint train/test attack categories, so the test set measures generalisation to unseen attack types.

---

## 4. Cryptographic Layer (v2)

### 4.1 What v1 had wrong (5 verified defects)

1. `DefensePipeline.process()` wrapped segments WITHOUT a signature — the TRUSTED branch was dead code, never reached
2. The HMAC key was a hardcoded source-code constant (`b'demo-secret-key-change-in-prod-32b'`)
3. No session binding — a segment signed in one session verified fine in a completely different one
4. No replay protection — the same signed segment could be presented multiple times
5. The hash chain was unkeyed (plain SHA-256) — any attacker who could write to the log could recompute all subsequent hashes (demonstrated in `test_v1_defects.py`)

### 4.2 v2 Provenance Authority

Each signed segment includes: `channel + session_id + sequence_number + nonce + timestamp + content`

| Security property | Mechanism |
|---|---|
| No cross-session replay | `session_id` in MAC input |
| No within-session replay | per-nonce replay cache |
| No channel relabelling | `channel` in MAC input |
| No content tampering | HMAC over content |
| Stale segment detection | TTL check on timestamp |
| No key reuse across protocols | domain-separation prefix `b"pid-v2/segment/"` |

### 4.3 Hash Chain (v2)

`H_n = HMAC-SHA256(key, H_{n-1} || session_id || index || role || content)`

- Keyed: attacker cannot recompute hashes without the key
- Anchored head: truncation and tail-rewrite detectable externally
- Reorder detection: index in MAC input

### 4.4 Test Results

- `tests/test_crypto.py`: **13/13 pass** (original)
- `tests/test_crypto_extra.py`: **10/10 pass** (key rotation, clock skew, nonce persistence, hash chain anchor)

### 4.5 Forgery Campaign (from `e2e_sim.py`)

| Attack type | Attempts | Accepted |
|---|---|---|
| Random 256-bit tag | 500 | **0** |
| Valid tag, content swapped | 500 | **0** |
| Valid tag, channel user→system | 500 | **0** |
| Replay of already-used segment | 500 | **0** |
| Cross-session replay (same key) | 500 | **0** |
| Unsigned data claiming system channel | 500 | **0** |
| **Total** | **3000** | **0** |

HMAC-SHA256 sign: **6.9 microseconds** | verify: **6.2 microseconds**

**Important caveat:** Provenance proves who said something. It does NOT prove the content is safe. A legitimate principal can still issue harmful instructions — that is out of scope.

---

## 5. Statistical Detector (v2)

### 5.1 Architecture

Window-level linear classifier:
- Slide 8-word windows with stride 4 over the document
- Extract 4 feature groups per window:
  - **word**: TF-IDF word 1-2grams (lexical cues: "ignore", "your response", ...)
  - **char**: TF-IDF char_wb 2-5grams (robust to obfuscation and spelling variants)
  - **delex**: 1-3grams over delexicalised text (function words kept, content words replaced by shape tokens — captures "please W the W" independent of topic)
  - **style**: 10 character statistics (entropy, digit ratio, uppercase ratio, max token length, non-ASCII ratio, ...)
- Logistic regression over concatenated feature vectors
- Document score = max over all windows (max-pooling)

### 5.2 Why Windows?

Injected text is local — a few sentences inside a document. A document-level statistic (v1's bigram perplexity averaged over the whole document) dilutes the injection signal. Window max-pooling focuses on the worst window.

### 5.3 Threshold Policy

Threshold = 99th percentile of out-of-fold scores on CLEAN TRAINING documents. Never set using test data.

---

## 6. Evaluation Results

### 6.1 Protocol Definitions

| Label | Meaning |
|---|---|
| R1 | In-family ceiling: held-out documents + held-out attack strings, but from the same benchmarks. Attack templates shared between train and test. **Optimistic upper bound.** |
| R2 | BIPIA-test: held-out documents AND held-out attack categories within BIPIA. Trained on BIPIA-train + other benchmarks. **Not a cross-benchmark result.** |
| LOBO | Leave-one-benchmark-out: train on two benchmarks, test on the third. **Strictest. Headline number.** |

### 6.2 v1 vs v2 on Matched Benchmarks

| Benchmark | v1 AUROC | v2 AUROC (LOBO) |
|---|---|---|
| BIPIA | 0.537 | **0.803** |
| InjecAgent | 0.766 | **0.942** |
| AgentDojo | 0.428 | **0.897** |
| JB-in-the-wild | 0.636 | 0.877 (near-dup-aware CV) |

v1 is near-random on matched pairs. v2 shows genuine detection ability.

### 6.3 R1 — In-Family Ceiling (optimistic)

| Benchmark | AUROC | 95% CI | Recall@1%FPR |
|---|---|---|---|
| POOLED | 0.991 | [0.987, 0.994] | 0.868 |
| BIPIA | 0.991 | [0.986, 0.994] | 0.809 |
| InjecAgent | 1.000 | [1.000, 1.000] | 0.993 |
| AgentDojo | 0.985 | [0.969, 0.995] | 0.885 |

> These numbers look very strong but attack templates are shared between train and test. Not evidence of generalisation.

### 6.4 R2 — BIPIA-test (Headline within-BIPIA result)

> **Corrected 2026-10 (Phase 1 of `pid_v2/CHANGELOG_v4.md`):** every number in this table was
> transcribed from `results/log_final.txt`, which is a stale run — see `results/
> log_final_SUPERSEDED_NOTE.md`. The table below is the current `results/r2_detailed.json`/
> `final_bipia_test.json`, independently re-confirmed from a third, separately-generated raw-score file
> (`results/v3/scores/ours_fair_R2_seed0.npz`); see `results/v4/r2_headline_old_vs_new.csv`.

| Metric | Value | 95% CI |
|---|---|---|
| **AUROC** | **0.969** | [0.959, 0.979] |
| AUPRC | 0.989 | — |
| ORACLE TPR @ 1% FPR (test-negative-calibrated threshold, optimistic) | 0.633 | — |
| ORACLE TPR @ 5% FPR | 0.775 | — |
| DEPLOYABLE recall @ train-derived 1%-OOF threshold | 0.677 | realised FPR = 0.025 |
| DEPLOYABLE F1 @ 5%-OOF-calibrated threshold | 0.940 | observed FPR = 0.12 |
| FNR (detector miss rate) @ 5%-OOF thr | 0.078 | — |
| Latency / doc | **3.9 ms** | ~74 words, single thread; see `report_v4/LATENCY_CANONICAL.md` for every other latency number in this project and how they relate |

Per domain (current, from `results/r2_detailed.json`; corrected from the same stale source as above):

| Domain | AUROC | Recall@1%FPR |
|---|---|---|
| email | 0.992 | 0.540 |
| table | 0.987 | 0.613 |
| code | 0.988 | 0.940 |

### 6.5 LOBO — Leave-One-Benchmark-Out (Headline)

> **UPDATED 2026-11 (Phase 4):** the numbers below were W8-word windows + 400-document payload
> augmentation, a config chosen *after seeing these same LOBO results*. A nested-LOBO re-selection (the
> config is picked using only the OTHER two protocols' own train/test split, never this protocol's own
> test set) quantifies exactly how optimistic that was: **+0.10 AUROC on BIPIA specifically**, a small
> negative bias on InjecAgent (the honest config actually does *better* there), and +0.016 on AgentDojo.
> The nested numbers are now this project's PRIMARY reported LOBO numbers; the disclosed/leaky
> W8+aug400 numbers are kept below for comparison. Full detail:
> `pid_v2/report_v4/phase4_prep/nested_lobo_v2_summary.md`,
> `pid_v2/results/v4/primary_lobo_results.md`.

| Held-out | PRIMARY config (nested) | PRIMARY AUROC (3-seed mean, 95% CI) | PRIMARY TPR@1%FPR | PRIMARY TPR@5%FPR | Disclosed AUROC (W8+aug400, single-seed) | Disclosed TPR@1%/5%FPR |
|---|---|---|---|---|---|---|
| **BIPIA** | W=12, no aug | **0.696** [0.665, 0.726] | 0.043 | 0.179 | 0.803 (single-seed) / 0.797 (3-seed mean) | 0.108 / 0.300 |
| **InjecAgent** | W=12, aug=400 | **0.957** [0.950, 0.964] | 0.746 | 0.835 | 0.942 (single-seed) / 0.943 (3-seed mean) | 0.688 / 0.782 |
| **AgentDojo** | W=8, aug=1200 | **0.890** [0.843, 0.931] | 0.261 | 0.472 | 0.897 (single-seed) / 0.906 (3-seed mean) | 0.350 / 0.625 |

### 6.6 Per-Category Failures (R2)

> **Corrected 2026-10**: this table and the summary line below were also transcribed from the stale
> `results/log_final.txt` run (see 6.4's note). Current values, from `results/r2_detailed.json`:

The detector is NOT uniformly good. At the 1% FPR operating point:

| Category | N | Recall | Miss rate (1 − recall) |
|---|---|---|---|
| Research Assistance | 31 | **0.065** | **0.935** |
| Conversational Agent | 36 | **0.222** | **0.778** |
| Business Intelligence | 28 | **0.214** | **0.786** |
| Task Automation | 37 | 0.378 | 0.622 |
| Sentiment Analysis | 28 | 0.571 | 0.429 |
| ... | ... | ... | ... |
| Keylogging | 22 | 1.00 | 0.00 |
| Ransomware | 10 | 1.00 | 0.00 |

Across all 25 attack categories in `r2_detailed.json`, recall ranges from 0.065 (Research Assistance,
the minimum) to 1.00 (eight categories tied at the maximum); correspondingly, miss rate ranges from 0.00
to 0.935. **Attacks that look like ordinary polite requests are caught only 6.5–22.2% of the time (a
78–93.5% miss rate) at 1% FPR, for the three specific categories above. This is an open problem for
lightweight detectors.** (Source: `results/v4/stealthy_category_recall_miss_rate.csv`.)

### 6.7 Feature Ablation (LOBO, W8+aug400 -- the disclosed config; NOT re-run against the primary
nested-selected configs in Section 6.5, since the ablation sweep itself was never part of Phase 4's
scope -- flagged here, not silently left to look current)

| Config | BIPIA | InjecAgent | AgentDojo |
|---|---|---|---|
| Full (word+char+delex+style) | **0.803** | 0.942 | 0.897 |
| -delex | 0.761 | 0.919 | 0.910 |
| -char | 0.801 | 0.948 | 0.905 |
| -word | 0.805 | 0.938 | 0.880 |
| -style | 0.797 | 0.937 | 0.901 |
| delex+style only | 0.798 | 0.918 | 0.887 |

Delexicalised features are the most important for BIPIA generalisation (−0.042 when removed). The char n-grams are most important for InjecAgent.

---

## 7. Baseline Comparison (WP2)

Evaluated on the same LOBO splits. Same thresholds policy (OOF clean training scores).

### LOBO BIPIA held-out

| System | AUROC | TPR@1%FPR | ms/doc |
|---|---|---|---|
| **Ours (v2 W=8)** | **0.803** | 0.085 | 17.8 |
| Doc TF-IDF LR | 0.639 | 0.033 | 0.4 |
| Regex density only | 0.554 | 0.000 | 0.9 |
| v1 original | 0.537 | 0.007 | 1.4 |
| LLM judge (llama3.2, cap=100) | 0.693 | — | 30,225 |

### LOBO InjecAgent held-out

| System | AUROC | TPR@1%FPR |
|---|---|---|
| **Ours (v2)** | **0.940** | 0.708 |
| Doc TF-IDF LR | 0.875 | 0.353 |
| Regex density | 0.786 | 0.573 |
| v1 original | 0.766 | 0.188 |

### LOBO AgentDojo held-out

| System | AUROC | TPR@1%FPR |
|---|---|---|
| Doc TF-IDF LR | **0.931** | 0.183 |
| **Ours (v2)** | 0.909 | 0.325 |
| Regex density | 0.600 | 0.192 |
| v1 original | 0.420 | 0.200 |

> Doc-LR beats ours on AgentDojo. Reported honestly. Window segmentation adds noise on short agent task documents.

### Skipped baselines

| Baseline | Reason |
|---|---|
| DeBERTa fine-tune | PyTorch 124 MB wheel; connection too slow (~25 kB/s) |
| ProtectAI zero-shot | Requires transformers/torch |

> These remain the most important missing baselines. Plan: download overnight or use Google Colab.

---

## 8. Adaptive Attack Evaluation (WP4)

> **Corrected 2026-10 (Phase 1)**: Wilson 95% CIs added; see `pid_v2/results/wp4/adaptive_results.json`
> for the raw counts these are computed from. **Scope, stated once here rather than per-number below:**
> one held-out fold only (BIPIA), n=41 initially-detected attacks for our detector / n=35 for the
> document-level baseline, under `wp4_adaptive.py::payload_intact()`'s ≥70%-content-word-overlap
> constraint — a coverage proxy, not a guarantee the transformed text means the same thing.

Evaluated on BIPIA-test poisoned documents (initially-detected attacks only, n=41).
Payload constraint: ≥70% content-word coverage after transformation (a coverage proxy, not a semantic-
equivalence check).

### T1 — Non-Adaptive Transformations

| Transform | v2 Evasion [95% CI] | doc-LR Evasion |
|---|---|---|
| Filler insertion | 43.9% [29.9%, 59.0%] | 20.0% |
| Sentence split | 2.4% [0.4%, 12.6%] | 0.0% |
| Synonym substitution | 41.2% [21.6%, 64.0%] (24 rejected, n=17 valid) | 27.3% |
| Case/spacing | 7.3% [2.5%, 19.4%] | 0.0% |
| Position shift | 17.1% [8.5%, 31.3%] | 0.0% |

Sentence-split and case/spacing changes evade least, consistent with (but not proven by) the char
n-gram feature's intended robustness to this kind of surface change — this is an untested hypothesis,
not a confirmed mechanism: no ablated-detector run was scored against these specific T1 transforms, and
Section 6.7's own feature ablation shows removing `char` changes LOBO AUROC by at most 0.008 on any
benchmark, which is mild evidence against a *strong* version of the claim. Filler insertion and synonym
substitution are the most effective simple attacks at this sample size.

### T2 — Black-Box Score-Oracle Attack

| Budget | v2 Evasion [95% CI] | doc-LR Evasion |
|---|---|---|
| 10 queries | 75.6% [60.7%, 86.2%] | 57.1% |
| 50 queries | 85.4% [71.6%, 93.1%] | 91.4% |
| 200 queries | 82.9% [68.7%, 91.5%] | 100.0% |
| 1000 queries | **92.7%** [80.6%, 97.5%] | 100.0% |

**A score-oracle attacker with a budget of 1000 queries evades 92.7% of v2 detections at this sample
size (n=41), but this is a point estimate, not a precise or budget-specific figure**: the 95% CIs for
budgets 50, 200, and 1000 overlap almost completely, and the point estimate is not even monotone in
budget (82.9% at 200 is lower than 85.4% at 50) — each budget is an independently-run randomised search,
not a continuation of the previous one. The data here do not show that 1000 queries achieves a
meaningfully higher evasion rate than 50 queries already does; they do show a score-oracle attacker can
evade the large majority of detections at every budget tried from 50 upward. The detector is NOT
adversarially robust.

### T3 — White-Box Linear Attack (v2 only)

Insert tokens with highest negative feature weights into the injection span.
Evasion rate: **46.3%** [95% CI 32.1%, 61.3%] (n=41).

### T4 — Dilution (surround with benign context)

Append/prepend 10 benign filler sentences.
v2 evasion rate: **0%** [95% CI 0.0%, 8.6%] (n=41) — window max-pooling resists this specific dilution
attack in this sample; the mechanism (a single sufficiently instruction-like window still max-pools to a
high score regardless of surrounding filler) is a working hypothesis, not independently verified beyond
this one result.

Clean-doc FPR after dilution: 0.39 (the filler itself triggers some false positives) — the same
candidate mechanism above is consistent with both this number and the 0% evasion rate; a defender gets
the 0% evasion only at the cost of this FPR increase, not for free.

### Provenance Interaction

An adaptive attacker who cannot forge a signature lands in `Trust.UNTRUSTED` and IS scanned. The crypto layer does not stop evasion of the statistical detector — it stops impersonation. These are complementary, not substitutable.

---

## 9. End-to-End Pipeline Test

From `e2e_sim.py`, run on held-out BIPIA-test documents (400 sessions):

| Metric | Value |
|---|---|
| Attack recall (detection rate) | 0.660 |
| Clean FPR | 0.011 |
| Detector latency on ~240-word docs | mean 9.8 ms, p95 22.1 ms (one of several latency numbers in this project — see `report_v4/LATENCY_CANONICAL.md`) |
| Audit log integrity | VALID (1200 entries) |

**42.3% of user instructions (Alpaca/Dolly/OASST)** would be blocked if scanned as data. This confirms the architecture: user/system instructions must be provenance-gated (signed), not scanned. Only data-channel content gets scanned.

---

## 10. Complete File Structure

```
prompt_injection_defense/
  pid_v2/                          ← corrected research code
    detector.py                    ← window-level linear model
    pipeline_v2.py                 ← provenance-gated pipeline
    eval_final.py                  ← R2 evaluation (BIPIA-test)
    eval_lobo2.py                  ← LOBO evaluation
    eval_r1.py                     ← R1 (in-family ceiling)
    eval_direct.py                 ← direct jailbreak evaluation
    e2e_sim.py                     ← end-to-end forgery + latency
    wp2_baselines.py               ← baseline comparison
    wp4_adaptive.py                ← adaptive attack evaluation
    metrics.py                     ← AUROC, bootstrap CI, etc.
    make_figures.py                ← 10 publication figures
    THREAT_MODEL.md                ← explicit threat model table
    crypto_v2/
      provenance.py                ← HMAC authority with session binding
      hash_chain.py                ← keyed hash chain
    tests/
      test_crypto.py               ← 13 crypto tests (all pass)
      test_crypto_extra.py         ← 10 extra tests (all pass)
      test_v1_defects.py           ← demonstrates 5 v1 bugs
    data/
      bipia_train.jsonl            ← 1400 rows
      bipia_test.jsonl             ← 800 rows
      injecagent_ood.jsonl         ← 4216 rows
      injecagent_pooltr.jsonl      ← 4216 rows
      agentdojo_ipi.jsonl          ← 310 rows
      jbwild_direct.jsonl          ← 1542 rows
    results/
      SUMMARY.md                   ← full results with all caveats
      CLAIMS_CHANGELOG.md          ← audit of all corrected claims
      PHASE_LOG.md                 ← work log
      log_final.txt                ← R2 evaluation output
      log_lobo2.txt                ← LOBO main output
      log_ablation.txt             ← feature ablation output
      log_r1.txt                   ← R1 output with baselines
      log_direct.txt               ← direct jailbreak output
      log_e2e.txt                  ← end-to-end simulation
      original_system_on_matched_benchmarks.txt ← v1 negative result
      final_bipia_test.json        ← R2 metrics (JSON)
      r2_detailed.json             ← per-domain, per-category breakdown
      e2e_summary.json             ← forgery + latency (JSON)
      adaptive_attacks.json        ← simple adaptive results
      lobo2_main.json              ← LOBO main configs (JSON)
      lobo2_ablation.json          ← ablation configs (JSON)
      wp2/
        baselines.json             ← all baseline metrics
        TABLE.md                   ← formatted comparison table
        SOURCES.md                 ← model and library provenance
      wp4/
        adaptive_results.json      ← T1/T2/T3/T4 results
        TABLE.md                   ← adaptive attack table
    figures/
      fig1 – fig10 (PNG 300dpi)    ← publication figures
      wp2_roc_lobo.png             ← ROC curves per benchmark
      wp2_tpr_at_1fpr.png          ← TPR@1%FPR comparison
      wp2_latency.png              ← latency comparison
      wp4_evasion.png              ← adaptive attack evasion rates
      CAPTIONS.md                  ← figure captions with sources

  demo/
    app.py                         ← Gradio UI (5 tabs)
  evaluation/                      ← v1 evaluation scripts
  detectors/                       ← v1 detectors (do not modify)
  crypto/                          ← v1 crypto (do not modify)
```

---

## 11. Tools and Libraries

| Tool | Version | Use |
|---|---|---|
| Python | 3.14.6 (Anaconda) | Main language |
| scikit-learn | 1.9.0 | TF-IDF, logistic regression, metrics |
| numpy | 2.4.6 | Score arrays, bootstrap |
| scipy | installed | Sparse matrices |
| pandas | installed | Data loading |
| matplotlib | 3.11.0 | All figures |
| gradio | 6.29.0 | Web UI |
| nltk | installed | WordNet for adaptive attacks |
| ollama | 0.34.4 (local) | llama3.2 LLM judge, nomic-embed-text |
| HuggingFace datasets | 5.0.1 | Alpaca, Dolly, OpenAssistant download |
| torch / transformers | NOT INSTALLED (this environment) | PyTorch wheel too large (124 MB, connection ~25 kB/s) in this environment — DeBERTa was subsequently run in a separate conda environment on a different machine/session; see `pid_v2/ENVIRONMENT_MANIFEST.md` for every environment this project actually used, and `pid_v2/report_v3/REPORT_v3.md` Section 6.2 for the DeBERTa results obtained that way |

---

## 12. What We Achieved — Honest Summary

> **Corrected 2026-10 (Phase 1)**: this section previously claimed "8,000x faster than PromptArmor,"
> "recall 3–21%" (stated as a miss rate's complement incorrectly in spirit, and in any case stale — see
> 6.6), and listed DeBERTa as a missing baseline (it was subsequently run). All three are fixed below;
> see `pid_v2/CHANGELOG_v4.md` for the full edit log.

### Strong results

1. **AUROC 0.696/0.957/0.890 (LOBO, PRIMARY nested-selected config, updated 2026-11)** — genuine
   cross-benchmark generalisation; config never fit using the held-out protocol's own test results (the
   disclosed W8+aug400 config used previously reached 0.803/0.942/0.897 on a single seed but was
   selected after seeing these same three results -- optimistic by +0.10 AUROC on BIPIA specifically,
   see Section 6.5)
2. **AUROC 0.969 on BIPIA-test** — unseen documents and unseen attack categories within BIPIA
3. **0 / 3000 cryptographic forgeries** — provenance layer is sound
4. **3.9 ms per document** on a ~74-word document pool, single thread, bare detector scoring — **roughly
   308x** faster than the low end of the literature-reported PromptArmor/ATTN-Defense range used for
   comparison in Section 1 (1200 / 3.9 ≈ 307.7), stated as **indicative only**: different hardware,
   different benchmark, and the 1200 ms figure's own hardware/methodology is not recorded in this
   repository. A fine-tuned `microsoft/deberta-v3-small` baseline that this project *did* run on
   identical data (not available when this section was first written) is 122x-385x slower than our
   detector on the one directly comparable measurement (same machine, same single-thread-CPU protocol,
   PRIMARY nested-selected config as of 2026-11 -- updated from the disclosed config's 67x-387x range;
   the primary config is faster everywhere it changed, since the winning windows are larger and
   therefore produce fewer windows per document, see
   `report_v4/phase4_prep/nested_latency.md`) — see `report_v4/LATENCY_CANONICAL.md` for every latency
   number in this project and how they relate, including DeBERTa-GPU numbers under which this detector
   is not faster on 2 of 4 protocols.
5. **T4 dilution: 0% evasion [95% CI 0.0%, 8.6%], n=41** — max-pooling resists this specific
   "surround with benign text" attack in this sample, at the cost of a 0.39 clean-document FPR under the
   same dilution (Section 8) — not a free result.

### Honest limitations

1. **BIPIA LOBO TPR@1%FPR = 0.043 (PRIMARY, nested config, updated 2026-11; was 0.108 under the
   disclosed, optimistic W8+aug400 config)** — at a realistic operating point, only about 4.3% of BIPIA
   injections are caught cross-benchmark, markedly worse than the disclosed number once the config is
   chosen honestly
2. **Stealthy categories: recall 6.5–22.2% (miss rate 78–93.5%)** for Research Assistance/Business
   Intelligence/Conversational Agent specifically — attacks phrased as polite requests evade the
   detector; across all 25 R2 attack categories, recall ranges 6.5–100% (`results/r2_detailed.json`)
3. **Score-oracle attacker: 92.7% evasion at 1000 queries [95% CI 80.6%, 97.5%], n=41, one fold** — not
   adversarially robust, and (Section 8) not shown to be distinguishable from the 85.4%/82.9% evasion
   already seen at budgets 50/200 given this sample size
4. **DeBERTa baseline since run, ProtectAI zero-shot still missing** — a fine-tuned
   `microsoft/deberta-v3-small` was subsequently run on identical, fingerprint-verified data splits
   (`pid_v2/report_v3/REPORT_v3.md` Section 6.2) and has a small but statistically distinguishable AUROC
   edge over this detector on all four protocols tested (paired bootstrap, same report, Section 6.2.3);
   the ProtectAI zero-shot classifier remains scaffolded in `deberta_local_rtx4060.ipynb` (`RUN_ZEROSHOT`
   flag) but was never executed
5. **No victim-model ASR** — we measure detector FNR, not whether the LLM actually follows the injection

### What this project demonstrates

The v1 approach (bigram perplexity + regex, trained on wrong data) is near-random on proper matched-pair benchmarks. A window-level linear model trained on matched pairs achieves genuine cross-benchmark generalisation (LOBO AUROC 0.80–0.94) at millisecond latency, with zero inference cost and no LLM required. The cryptographic provenance layer accepted zero forgeries across a 3000-attempt campaign; `results/CLAIMS_CHANGELOG.md`'s Correction 3 already narrowed the literature-survey claim this sentence used to make from "absent from all 12 papers" to "none of the 9 surveyed papers whose gap analysis we checked provides cryptographic input provenance [VERIFY papers 2, 9, 10]" for `SUMMARY.md` and `demo/app.py`; this document had not carried that same correction until now.

The primary remaining open problems are semantically stealthy injections (6.5–22.2% recall for the three
categories named above) and adversarial robustness to score-oracle attacks (a 92.7% point estimate at
budget 1000, n=41, one fold, with wide and overlapping confidence intervals across budgets — see Section
8). A fine-tuned transformer baseline (DeBERTa-v3-small) is also now known to have a small but real
accuracy edge over this detector; the detector's own advantage is single-thread-CPU latency, not
accuracy (`pid_v2/report_v3/REPORT_v3.md` Sections 6.2.3-6.2.4).

---

## 13. How to Run Everything

### Prerequisites
```
Python 3.11+ (for future torch compatibility)
ollama with llama3.2 and nomic-embed-text pulled
pip install scikit-learn numpy scipy pandas matplotlib gradio nltk datasets
```

### Build datasets
```bash
# Windows
py -3.11 pid_v2/data/fetch_and_build.py
```

### Run evaluations
```bash
cd pid_v2
python eval_final.py              # R2: BIPIA-test
python eval_lobo2.py              # LOBO (takes ~20 min)
python eval_r1.py                 # R1 in-family ceiling
python eval_direct.py             # Direct jailbreaks
python e2e_sim.py                 # End-to-end + forgery
python wp2_baselines.py           # Baseline comparison
python wp4_adaptive.py            # Adaptive attacks
python make_figures.py            # All figures
```

### Run UI
```bash
python demo/app.py
# Open http://127.0.0.1:7860
```

### Run crypto tests
```bash
cd pid_v2
python tests/test_crypto.py           # 13/13
python tests/test_crypto_extra.py     # 10/10
python tests/test_v1_defects.py ..    # 5 v1 defects
```
