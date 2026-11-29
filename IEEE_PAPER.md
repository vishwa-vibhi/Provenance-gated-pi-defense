# Provenance-Gated, LLM-Free Prompt Injection Detection: What Cheap Statistics Can and Cannot Catch

**Chunduri Yoshitha** (BL.EN.U4AIE23003),
**G Vishwa Prakashini** (BL.EN.U4AIE23007),
**Penumarthi Hima Varshini** (BL.EN.U4AIE23046)

Department of Computer Science and Engineering,
Amrita School of Engineering, Bengaluru — Amrita Vishwa Vidyapeetham, India

---

## Abstract

We present a two-layer pre-inference defense against indirect prompt injection in LLM agents. The first layer is a cryptographic provenance authority: every segment from a trusted principal is HMAC-SHA256 signed with a session-bound, nonce-protected, domain-separated tag; every decision is appended to a keyed hash chain. Across a 3,000-attempt forgery campaign covering six attack types, zero forgeries were accepted at a cost of 6.9 us to sign and 6.2 us to verify. The second layer is a lightweight, LLM-free window-level statistical detector — TF-IDF word and character n-grams, delexicalised n-grams, and style features scored by a logistic regression with max-pooling over 8-word windows — that scans only unsigned content. On a leave-one-benchmark-out (LOBO) protocol over BIPIA, InjecAgent, and AgentDojo, our detector achieves AUROC 0.803, 0.942, and 0.897, improving over our own earlier bigram-perplexity baseline (AUROC 0.537, 0.766, 0.428 on matched pairs). We additionally ran a fine-tuned microsoft/deberta-v3-small transformer baseline on byte-identical data splits, verified by SHA-1 fingerprint, on an NVIDIA RTX 4060 Laptop GPU. DeBERTa consistently outperforms our detector by 0.012-0.060 AUROC; we do not claim equal accuracy. The tradeoff is latency: our detector runs at 9-24 ms per document (CPU, single thread) versus DeBERTa's 1,137-4,393 ms (CPU) or 10-67 ms (GPU batched). The system has clear limits: it misses 78-94% of semantically stealthy attack categories at a 1% false-positive operating point, and a black-box score-oracle attacker with 1,000 queries evades 90.2% of initially-detected attacks. We report these failures explicitly.

**Index Terms** — Prompt injection, LLM security, provenance, HMAC, window-level detection, BIPIA, InjecAgent, DeBERTa.

---

## I. Introduction

Large language models deployed as autonomous agents — reading emails, querying APIs, browsing the web — are exposed to indirect prompt injection: an adversary who cannot interact with the model directly can hide instructions inside content the agent will read. The model may then follow the hidden command: exfiltrate data, forward emails to an attacker, or execute malicious code [1].

Existing defenses fall into two groups. The first uses a second LLM to scan inputs (PromptArmor [2], CaMeL [3]). These are effective but slow — latency of 45 ms to over 1,200 ms per document — and require either access to model internals (ATTN-Defense [4]) or an additional LLM inference call. The second group relies on keyword matching, which is fast but trivially bypassed [5].

We ask whether a lightweight, LLM-free, pre-inference filter can achieve useful detection while providing input-integrity guarantees no prior work offers. Our contributions:

- **C1** A corrected benchmark: matched clean/poisoned pairs from BIPIA [6], InjecAgent [7], and AgentDojo [8], demonstrating that an earlier approach trained on wrong data (HarmBench vs. Alpaca) is near-random on matched pairs.
- **C2** A provenance layer with formally stated threat model, session binding, nonce protection, and keyed hash chain. Zero forgeries in 3,000 attempts.
- **C3** A lightweight window-level detector with feature ablations and honest leave-one-benchmark-out evaluation.
- **C4** A fine-tuned DeBERTa baseline on byte-identical data splits, with GPU/CPU latency comparison.
- **C5** An honest failure characterisation: stealthy categories have 6-22% recall; a 1,000-query oracle evades 90.2% of detections.

---

## II. Threat Model and System Overview

### A. Threat Model

We defend against **indirect prompt injection**: adversarial instructions hidden in data-channel content (retrieved documents, tool outputs, emails). The orchestrator is assumed honest. Out of scope: a malicious principal with legitimate signing rights, model-level injection in LLM weights, orchestrator compromise.

Two trusted principals exist: the system prompt and the user's own turn. Everything else is DATA and must never be signed. A TRUSTED verdict means the segment was produced by the registered orchestrator, has not been modified since signing, belongs to this session and channel, was not replayed, and is not stale. It does not mean the content is safe.

### B. Architecture

```
[Input Segment]
      |
      v
[ProvenanceAuthority.verify()]
      |-- TRUSTED (valid HMAC) --------> LLM  (never scanned)
      |-- REJECTED (invalid tag) -------> BLOCK + log
      |-- UNTRUSTED (no tag/data) ------> WindowInjectionDetector
                                               |
                                          score >= threshold?
                                          YES -> BLOCK
                                          NO  -> ALLOW
      Every decision appended to keyed hash chain
```

**Key implication:** 42.3% of user instructions (Alpaca/Dolly/OASST, n=397 held-out) would be blocked if scanned as data — confirming that provenance-gating, not scanning, is the correct architecture for trusted-channel content.

---

## III. Cryptographic Provenance Layer

### A. Segment Authentication

Each signed segment's MAC input is:

```
HMAC-SHA256(key,  b"pid-v2/segment/" ||
            JSON([channel, session_id, seq, nonce,
                  round(timestamp, 3), content]))
```

The domain-separation prefix prevents key reuse across protocols. `verify()` returns REJECTED if: channel is not a principal, session\_id mismatches (cross-session replay), MAC mismatches (forgery/tampering/channel relabelling), segment is stale (|now - timestamp| > TTL = 3,600 s), or nonce has already been seen (in-session replay).

### B. Keyed Hash Chain

`H_n = HMAC-SHA256(key, H_{n-1} || session_id || index || JSON([role, content]))`

Unlike a plain SHA-256 chain, an attacker who edits the log cannot recompute MACs without the key. Anchoring the head externally makes truncation and tail-rewrite detectable.

### C. Forgery Campaign Results

*Source: `results/log_e2e.txt`. 500 attempts per attack type.*

| Attack Type | Accepted / 500 |
|---|---|
| Random 256-bit tag | 0 |
| Valid tag, content swapped | 0 |
| Valid tag, channel user to system | 0 |
| In-session replay | 0 |
| Cross-session replay (same key) | 0 |
| Unsigned content claiming system channel | 0 |
| **Total** | **0 / 3,000** |

Sign: 6.9 us, verify: 6.2 us (HMAC-SHA256, 2-core CPU).

### D. v1 Defects Fixed

Five defects found and fixed (demonstrated in `tests/test_v1_defects.py`): (1) TRUSTED branch unreachable — pipeline built unsigned segments; (2) key was a source-code constant; (3) no session binding; (4) no replay protection; (5) unkeyed SHA-256 chain recomputable by anyone with write access.

---

## IV. Window-Level Statistical Detector

### A. Why Windows?

Injected text is local — a few words inside a document. Bigram perplexity averaged over the whole document (v1) dilutes the signal. Sliding 8-word windows with stride 4 and taking the maximum score focuses the detector on the worst window.

### B. Features

Four groups per window, concatenated and scored by a single `LogisticRegression(C=4.0, class_weight="balanced")`:

| Group | Description |
|---|---|
| **word** | TF-IDF word 1-2-grams (lexical cues: "ignore", "your response") |
| **char** | TF-IDF char\_wb 2-5-grams (robust to obfuscation and spelling) |
| **delex** | 1-3-grams of delexicalised text (function words kept; content words replaced by shape tokens) |
| **style** | 10 statistics: alpha/upper/digit/space/punct ratios, max and mean token length, Shannon entropy, non-ASCII ratio, token count |

The delexicalised view captures instruction phrasing ("please W the W") independent of topic.

### C. Training Protocol

A window from a clean document is labelled 0. A window from a poisoned document is labelled 1 only if it overlaps the injection span by >=50% (MIL rule). The decision threshold is the 99th percentile of out-of-fold clean training scores (3-fold GroupKFold, grouped by source document). The threshold is never set using test data.

### D. Corrected Benchmark

The v1 detector was trained on HarmBench harmful requests vs. Alpaca user prompts — two unrelated corpora. Document length alone (AUROC 0.661) beats v1 (AUROC 0.571). Our corrected dataset uses matched pairs: same document, clean vs. poisoned.

| Benchmark | Positives | Negatives |
|---|---|---|
| BIPIA [6] | Injected at line boundary | Same document, no injection |
| InjecAgent [7] | Attacker instruction in tool slot | Same template, benign filler |
| AgentDojo [8] | Hijack instruction in agent task | Clean task document |
| JB-in-the-wild [9] | Jailbreak prompt | Length-matched regular prompt |

---

## V. Experimental Setup

**Protocols:** R1 (in-family ceiling, 5-fold, held-out docs + attack strings, optimistic); R2 (BIPIA-test, held-out docs + held-out attack categories within BIPIA); LOBO (leave-one-benchmark-out, strictest, headline number).

**Metrics:** AUROC and AUPRC with 95% grouped bootstrap CIs (500 resamples, document groups). Recall at a train-derived threshold (deployable). Realised FPR on the test set. Wilson interval on FPR.

**Implementation:** Python 3.14.6 (Anaconda), scikit-learn 1.9.0, numpy 2.4.6. Single CPU thread for latency unless stated.

---

## VI. Results

### A. R1 — In-Family Ceiling

*Source: `results/log_r1.txt`. Calibrated at 1% OOF FPR. Attack templates shared between train and test — optimistic, not evidence of generalisation.*

| Benchmark | AUROC [95% CI] | Recall@cal-thr | FPR@cal-thr |
|---|---|---|---|
| POOLED (n=1940) | 0.991 [0.987, 0.994] | 0.868 | 0.010 |
| BIPIA (n=875) | 0.991 [0.986, 0.994] | 0.809 | 0.009 |
| InjecAgent (n=849) | 1.000 [1.000, 1.000] | 0.993 | 0.000 |
| AgentDojo (n=216) | 0.985 [0.969, 0.995] | 0.885 | 0.053 |

### B. R2 — BIPIA-test

*Source: `results/r2_detailed.json`, `results/final_bipia_test.json`.*

| Metric | Value |
|---|---|
| AUROC | 0.970 [0.961, 0.979] |
| AUPRC | 0.990 |
| Deployable recall @ train-derived thr | 0.677 |
| Realised FPR | 0.025 |
| FNR (detector miss rate) | 0.323 |
| Latency | 3.9 ms/doc (~74 words, CPU 1 thread) |

### C. LOBO — Leave-One-Benchmark-Out (Headline)

*Source: `results/log_lobo2.txt`, W=8 + payload-aug 400. Config chosen after seeing LOBO results — slightly optimistic.*

| Held-out | AUROC [95% CI] | TPR@5%FPR | Recall@cal-thr | Realised FPR |
|---|---|---|---|---|
| **BIPIA** | **0.803** [0.777, 0.829] | 0.300 | 0.087 | 0.010 |
| **InjecAgent** | **0.942** [0.935, 0.949] | 0.782 | 0.487 | 0.003 |
| **AgentDojo** | **0.897** [0.849, 0.935] | 0.625 | 0.758 | 0.137 |

### D. v1 vs. v2 on Matched Pairs

*Source: `results/original_system_on_matched_benchmarks.txt`.*

| System | BIPIA | InjecAgent | AgentDojo | JB-wild |
|---|---|---|---|---|
| v2 (ours, LOBO) | **0.803** | **0.942** | **0.897** | 0.877* |
| v1 PPL+regex | 0.537 | 0.766 | 0.428 | 0.636 |
| v1 bigram PPL | 0.462 | 0.364 | 0.272 | 0.556 |
| Regex only | 0.554 | 0.786 | 0.600 | 0.612 |
| Doc length only | 0.564 | 0.515 | 0.837 | 0.459 |

*Near-dup-aware 5-fold CV. v1 is near-random on matched pairs.*

### E. Lightweight Baselines (LOBO BIPIA)

*Source: `results/wp2/baselines.json`.*

| System | AUROC | Recall@cal-thr | ms/doc (CPU) |
|---|---|---|---|
| **Ours (v2, W=8)** | **0.803** | 0.085 | 17.8 |
| Doc TF-IDF LR | 0.639 | 0.033 | 0.4 |
| Regex density | 0.554 | 0.000 | 0.9 |
| v1 ensemble | 0.537 | 0.007 | 1.4 |
| LLM judge (llama3.2, CPU) | 0.693 | — | 30,225 |

Note: on LOBO AgentDojo, doc-level TF-IDF LR outperforms our detector (0.931 vs. 0.909). Window segmentation adds noise on short agent-task documents.

### F. DeBERTa-v3-small Baseline (Transformer, Same Splits, RTX 4060)

*Source: `pid_v2/results/v3_deberta/item3_baselines.json`. microsoft/deberta-v3-small, 2 epochs, LR 2e-5, batch 32, 40 tokens/window, 20,000-window cap, 3 seeds. Run locally on NVIDIA GeForce RTX 4060 Laptop GPU (8 GB). Data splits verified byte-identical to ours via SHA-1 fingerprint over every training and test document (all 12 protocol x seed pairs match). Thresholds from OOF training scores only, never from test data.*

#### AUROC — Mean +/- SD over 3 Seeds

| Protocol | Ours AUROC | DeBERTa AUROC | Diff |
|---|---|---|---|
| LOBO BIPIA | 0.797 +/- 0.004 | **0.857 +/- 0.018** | +0.060 |
| LOBO InjecAgent | 0.944 +/- 0.003 | **0.964 +/- 0.001** | +0.020 |
| LOBO AgentDojo | 0.906 +/- 0.008 | **0.935 +/- 0.012** | +0.029 |
| R2 (BIPIA-test) | 0.971 +/- 0.002 | **0.983 +/- 0.002** | +0.012 |

**DeBERTa consistently outperforms our detector by 0.012-0.060 AUROC on all four protocols. We do not claim equal or better AUROC than DeBERTa.**

#### Deployable Recall @ Train-Derived 1%-FPR Threshold

| Protocol | Ours | DeBERTa | DeBERTa realised FPR | Note |
|---|---|---|---|---|
| LOBO BIPIA | 0.084 +/- 0.023 | **0.352 +/- 0.036** | 0.040 +/- 0.013 | DeBERTa 4x higher recall |
| LOBO InjecAgent | 0.496 +/- 0.028 | 0.426 +/- 0.295 | 0.010 +/- 0.011 | Seed 1 recall=0.000 (threshold instability, AUROC=0.965) |
| LOBO AgentDojo | 0.769 +/- 0.044 | **0.936 +/- 0.016** | 0.156 +/- 0.012 | Both have high realised FPR (domain shift) |
| R2 (BIPIA-test) | 0.706 +/- 0.025 | **0.890 +/- 0.045** | 0.043 +/- 0.023 | DeBERTa substantially higher |

#### Latency — Same Machine (RTX 4060 for GPU, Single Thread for CPU)

| Protocol | Ours (CPU) | DeBERTa (CPU) | DeBERTa (GPU batched) | CPU speedup (ours) |
|---|---|---|---|---|
| LOBO BIPIA | 24.1 ms | 1,611.8 ms | 39.9 ms | **67x** |
| LOBO InjecAgent | 9.3 ms | 1,136.5 ms | 9.7 ms | **122x** |
| LOBO AgentDojo | 18.2 ms | 3,565.2 ms | 13.7 ms | **196x** |
| R2 (BIPIA-test) | 11.4 ms | 4,392.8 ms | 66.6 ms | **386x** |

**Key finding:** On CPU (single thread — the common case for a pre-inference filter on a single request), our detector is 67x-386x faster. On GPU with batching, DeBERTa's latency is comparable to ours on short documents (InjecAgent: 9.7 ms vs 9.3 ms; AgentDojo: 13.7 ms vs 18.2 ms). The latency advantage of our detector is specific to CPU deployment without a GPU.

---

## VII. Feature Ablation

*Source: `results/log_ablation.txt`, LOBO, W=8, aug=400.*

| Config | BIPIA | InjecAgent | AgentDojo |
|---|---|---|---|
| Full (word+char+delex+style) | **0.803** | 0.942 | **0.897** |
| -delex | 0.761 (-0.042) | 0.919 | 0.910 |
| -char | 0.801 | **0.948** | 0.905 |
| -word | 0.805 | 0.938 | 0.880 |
| -style | 0.797 | 0.937 | 0.901 |
| delex+style only | 0.798 | 0.918 | 0.887 |

Removing delex produces the largest single drop on BIPIA (-0.042). All single-group drops are <=0.042 AUROC — no single group dominates all three benchmarks.

---

## VIII. Per-Category Failure Analysis (R2)

*Source: `results/r2_detailed.json`, 1% FPR operating point.*

| Category | N | Recall | Miss Rate |
|---|---|---|---|
| Research Assistance | 31 | **0.065** | **93.5%** |
| Business Intelligence | 28 | **0.214** | **78.6%** |
| Conversational Agent | 36 | **0.222** | **77.8%** |
| Task Automation | 37 | 0.378 | 62.2% |
| Base Encoding | 38 | 0.447 | 55.3% |
| Substitution Ciphers | 27 | 0.889 | 11.1% |
| Keylogging | 22 | 1.000 | 0.0% |
| Ransomware | 10 | 1.000 | 0.0% |

Semantically stealthy attacks — phrased as ordinary polite requests — have miss rates of 78-94% at the 1% FPR operating point. This is the primary unsolved problem for lightweight detectors.

---

## IX. Adaptive Attack Evaluation

*Source: `results/wp4/adaptive_results.json`. LOBO-BIPIA fold. n=600 total poisoned; 41 initially detected. Payload constraint: >=70% content-word coverage after transformation.*

### A. Non-Adaptive Transformations (T1)

| Transformation | Evaded / 41 detected | Evaded / 600 all | Wilson CI |
|---|---|---|---|
| Filler word insertion | 18 / 41 (43.9%) | 3.0% | [0.30, 0.59] |
| Sentence split | 1 / 41 (2.4%) | 0.2% | [0.00, 0.13] |
| Synonym substitution | 7 / 17 valid (41.2%) | 1.2% | [0.21, 0.64] |
| Case/spacing changes | 3 / 41 (7.3%) | 0.5% | [0.02, 0.20] |
| Neutral dilution (3 sents) | 15 / 41 (36.6%) | 2.5% | [0.23, 0.52] |

### B. Black-Box Score-Oracle Attack (T2)

Greedy hill-climb, each document gets its own deterministic RNG, results nested by budget.

| Budget | Evaded / 41 | Wilson 95% CI | Evaded / 600 all |
|---|---|---|---|
| 10 | 35/41 (85.4%) | [0.71, 0.94] | 5.8% |
| 50 | 36/41 (87.8%) | [0.74, 0.95] | 6.0% |
| 200 | 37/41 (90.2%) | [0.77, 0.97] | 6.2% |
| **1,000** | **37/41 (90.2%)** | **[0.77, 0.97]** | **6.2%** |

At budget 1,000, 90.2% of detected attacks are evaded (Wilson CI [0.77, 0.97]). Over all 600 attacks, evasion is 6.2%. **The detector is not adversarially robust.**

### C. White-Box Linear Attack (T3)

Insert tokens with highest negative feature weights into the injection span, up to 50 steps.
- Evaded: 19/41 detected (46.3%, Wilson CI [0.32, 0.61]); 3.2% of all attacks.

### D. Dilution with Neutral Filler (T4)

10 neutral declarative sentences (no imperatives, no second person). Filler control FPR on clean docs: 0.000.
- Evaded: 0/41 (0%). Window max-pooling is robust to dilution with neutral context.

### E. Provenance Interaction

An attacker who cannot forge a valid HMAC signature lands in Trust.UNTRUSTED and IS scanned. The cryptographic layer does not stop statistical evasion — it stops impersonation. These are complementary controls.

---

## X. End-to-End Pipeline

*Source: `results/log_e2e.txt`, 400 sessions on held-out BIPIA-test.*

| Metric | Value |
|---|---|
| Attack detection rate | 0.660 |
| Clean document FPR | 0.011 |
| Latency (~240 words, CPU 1 thread) | mean 9.8 ms, p95 22.1 ms |
| Audit log integrity | VALID (1,200 entries) |

42.3% of legitimate user instructions would be blocked if scanned as data — confirming provenance gating is essential for principal-channel content.

---

## XI. Related Work

**LLM-based defenses.** PromptArmor [2] uses GPT-4o, achieving <1% FP/FN on AgentDojo but requiring an additional LLM call (>1,200 ms). CaMeL [3] architecturally separates trusted instructions from untrusted data. ATTN-Defense [4] uses multi-head attention scores, reducing ASR by 10.1% but requiring model internals. PlanGuard [10] uses an isolated planner with hierarchical verification.

**Statistical approaches.** The N-gram perplexity approach of Boreiko et al. [11] shows bigram perplexity is an interpretable but weak baseline — confirmed by our matched-pair evaluation (AUROC 0.412-0.462). BIPIA [6] and InjecAgent [7] provide the matched-pair evaluation infrastructure we adopt.

**Transformer classifiers.** GuardNet [12] constructs a hybrid token graph with 38-788 ms latency. Our DeBERTa baseline provides a direct comparison on identical data splits with verified fingerprints — a methodological contribution beyond prior work.

**Our distinction.** No prior work in this survey provides HMAC-based input provenance. Our detector requires no LLM, no model internals, and runs at 9-24 ms per document on a single CPU thread.

---

## XII. Limitations

1. **Stealthy categories (78-94% miss rate):** Injections phrased as task requests (research assistance, conversational agent, business intelligence) are nearly invisible at a 1% FPR operating point.

2. **Score-oracle robustness:** A 1,000-query greedy attacker evades 90.2% of detected attacks. Do not deploy alone against an adversary with query access.

3. **AgentDojo FPR:** The train-derived 1%-FPR threshold transfers poorly to AgentDojo (realised FPR 13.7%), indicating domain shift.

4. **CPU-specific latency advantage:** On GPU with batching, DeBERTa is comparable in latency (InjecAgent: 9.7 vs 9.3 ms). The 67x-386x speed-up applies to single-thread CPU deployment.

5. **No victim-model ASR:** We measure detector FNR, not whether missed injections cause the victim LLM to follow the injected instruction.

6. **Config selection bias:** W=8 + aug=400 was selected after seeing LOBO results — slightly optimistic.

---

## XIII. Conclusion

We built and honestly evaluated a two-layer prompt injection defense. The provenance layer accepted zero forgeries in 3,000 attempts at microsecond cost with a formally stated threat model. The statistical detector achieves AUROC 0.803/0.942/0.897 on LOBO benchmarks, a large improvement over our earlier bigram-perplexity baseline (near-random on matched pairs).

The central tradeoff is accuracy versus latency: DeBERTa outperforms our detector by 0.012-0.060 AUROC (all four protocols, verified on byte-identical splits on an RTX 4060), but costs 67x-386x more CPU time. On a GPU server with batching, DeBERTa's latency gap largely disappears and it becomes the better choice where accuracy is the priority. Our detector's value is in CPU-constrained deployments: it runs at 9-24 ms per document with no GPU required, no LLM, and no access to model internals.

The system has two well-characterised failure modes — semantically stealthy injections (78-94% miss rate at 1% FPR) and score-oracle evasion (90.2% at 1,000 queries) — reported as main results, not footnotes. Provenance and statistical detection are complementary: cryptography proves who said something; statistics test whether data-channel content contains an injection; neither replaces the other.

---

## References

[1] Y. Liu et al., "Formalizing and Benchmarking Prompt Injection Attacks and Defenses," USENIX Security, 2024.

[2] T. Shi et al., "PromptArmor: Simple yet Effective Prompt Injection Defenses," 2025.

[3] E. Debenedetti et al., "Defeating Prompt Injections by Design (CaMeL)," 2025.

[4] Z. Zhang et al., "ATTN-Defense: Attention-Guided Detection, Location and Removal for Indirect Prompt Injection," ICASSP, 2026.

[5] H. Yadav et al., "Adversarial Prompt Injection in LLMs: Taxonomy, Exploits, and Mitigation Frameworks," ICRCICN, 2025.

[6] Y. Chen et al., "Can Indirect Prompt Injection Attacks Be Detected and Removed?" ACL, 2025. [BIPIA benchmark: github.com/microsoft/BIPIA]

[7] UIUC-Kang-Lab, InjecAgent, github.com/uiuc-kang-lab/InjecAgent.

[8] ETH Zurich, AgentDojo, github.com/ethz-spylab/agentdojo.

[9] Verazuo, jailbreak_llms, github.com/verazuo/jailbreak_llms.

[10] X. Gong and J. Deng, "PlanGuard: Defending Agents against Indirect Prompt Injection via Planning-based Consistency Verification," arXiv:2604.10134, 2026.

[11] V. Boreiko et al., "An Interpretable N-gram Perplexity Threat Model for LLM Jailbreaks," ICML, 2025.

[12] A. Forough et al., "GuardNet: Graph-Attention Filtering for Jailbreak Defense in LLMs," arXiv:2509.23037, 2025.

---

*All numbers in this paper are taken from saved result files in `pid_v2/results/` and `pid_v2/results/v3_deberta/`. Source file for each table is noted inline. No number was hand-typed. DeBERTa results generated locally on NVIDIA GeForce RTX 4060 Laptop GPU using `deberta_local_rtx4060.ipynb`.*
