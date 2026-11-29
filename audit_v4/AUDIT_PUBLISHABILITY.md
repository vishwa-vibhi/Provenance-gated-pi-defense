# Independent Publishability Audit

**Project**: "Cryptographic Provenance and Lightweight Statistics for Pre-Inference Prompt Injection
Defense" (`prompt_injection_defense/`). **Scope of this audit**: read-only. No file outside
`audit_v4/` was modified, moved, or deleted. One helper script was run:
`audit_v4/scripts/recompute_sample.py` (reads raw `.npz`/`.json` files, writes nothing). **Target
venue**: not specified by the requester; assessed against three tiers separately throughout, per the
task's own fallback instruction.

**Labelling convention used throughout**: every finding is tagged **VERIFIED** (I ran code or
recomputed a number from raw files myself, in this audit), **INFERRED** (read from code, text, or a
prior report, not independently re-executed), or **UNKNOWN** (could not be checked, usually because it
needs something outside this audit's reach — web access to an upstream LICENSE file, or author-only
knowledge). File paths are relative to `prompt_injection_defense/` unless stated otherwise. No attack
payload text is reproduced anywhere in this document; only counts, categories, and scores are reported.

---

## 1. Repository Map

**VERIFIED** (directory listing). Two generations of code coexist in the same repository root:

| Path | Status | Contents |
|---|---|---|
| `pid_v2/` | **current** | `detector.py`, `pipeline_v2.py`, `crypto_v2/`, `eval_*.py`, `metrics*.py`, `run_v3.py`, `compare_v3.py`, `build_ours_v3fair.py`, `data/`, `results/`, `tests/`, `report_v3/`, `THREAT_MODEL.md`, two Jupyter notebooks (`deberta_colab.ipynb`, `deberta_colab_fixed.ipynb` — the latter is `pid_v2/`-local; the actually-executed DeBERTa run, `deberta_local_rtx4060.ipynb`, lives one level up, directly under `prompt_injection_defense/`) |
| `crypto/`, `detectors/`, `pipeline/`, `evaluation/`, `demo/` | **legacy v1** | the original, now-superseded implementation. `crypto/provenance.py` and `crypto/hash_chain.py` are the unkeyed/unbound predecessors of `crypto_v2/`'s classes; `detectors/ngram_perplexity.py` + `detectors/instruction_density.py` + `detectors/ensemble.py` are the bigram-perplexity-plus-regex v1 detector; `pipeline/defense_pipeline.py` is the pipeline with the dead `TRUSTED` branch (see Section 3); `evaluation/` holds four successive, superseded eval attempts (`data/combined/`, `data/combined_large/`, `data/harmbench/`, `data/agentdojo/` — note: `evaluation/data/agentdojo/{injection_tasks,user_tasks}.json` is a **different, v1-era AgentDojo data preparation** from `pid_v2/data/agentdojo_ipi.jsonl`, and a reader could easily open the wrong one); `demo/app.py` is a Gradio UI that computes some numbers live and hardcodes others (see Section 11). |
| root-level loose scripts: `config.py`, `calibrate_thresholds.py`, `diagnose.py`, `recalibrate.py`, `run_demo_no_llm.py` | **legacy v1**, un-namespaced | `config.py` contains the hardcoded HMAC key defect demonstrated in `pid_v2/tests/test_v1_defects.py` (see Section 3) |
| `pid_v2/results/v3_deberta/`, `pid_v2/results/v3/`, `pid_v2/results/v3_run_v3_fixed/` (if created) | **current, layered** | three generations of the same v3 evaluation round within `pid_v2/` itself — `v3_deberta/` is the raw DeBERTa notebook output (copied, not generated, into `v3/`), `v3/` holds both the comparison's valid files (`ours_fair_*`) and admittedly-invalid ones kept for the record (`ours_LOBO_*_seed{0..4}.npz`, flagged by their own sibling note, `v3/scores/README_INVALID_SEEDS.md`) |
| `Claude outputs/pid_v2.zip` (one level above `prompt_injection_defense/`) | **stray artifact** | a zip backup of `pid_v2/` sitting outside the project tree entirely; not part of the project but in the same OneDrive folder a reader could stumble into |
| `Literature Survey/` (sibling of `prompt_injection_defense/`) | **source material, not code** | PDFs for related work (Section 14) |

**Dead/duplicated code that could confuse a reader** (VERIFIED by listing, INFERRED as "confusing" —
that part is a judgement call): the parallel `crypto/` vs `crypto_v2/` and `detectors/` vs `detector.py`
naming is clear once a reader knows the `_v2` convention, but nothing in the repository's top level
(no root `README.md` redirect, see below) tells a first-time reader which one is current before they
open files. `prompt_injection_defense/README.md` was **not read in depth by this audit** (out of scope
budget; flagged here as a gap in audit coverage, not a project defect) — whether it orients a new
reader correctly to `pid_v2/` is **UNKNOWN**.

---

## 2. Threat Model

**INFERRED** (cross-read against code, not independently re-derived from a spec). `THREAT_MODEL.md`'s
11-row attacker-capability table is precise and, for every row this audit checked against
`crypto_v2/provenance.py`/`hash_chain.py`, consistent with what is implemented (capabilities 1-9; see
Section 3 for the line-level check). Capability 10 (adaptive statistical evasion) and 11 (provenance ≠
safety) are correctly scoped as *not* mitigated — the document does not overclaim there. The three
out-of-scope items (orchestrator compromise, malicious principal, model-weight-level injection) are
stated plainly and nothing in the code tries to claim coverage of them.

One specific claim is only **partially** supported by what is implemented, and this is the single most
important finding of this section: row 8 of the attacker-capability table says the hash chain's anchored
head "detects" truncation/rewrite "if the head is anchored *outside the log's own trust boundary*", and
`THREAT_MODEL.md` section 4 lists "anchor the hash-chain head in append-only storage" as a
*recommendation* for deployment. **VERIFIED by code reading**: `crypto_v2/hash_chain.py`'s
`KeyedHashChain.verify(anchored_head=None)` (lines 35-43) *consumes* an externally-supplied anchor
string and correctly detects a mismatch — but nothing in `pid_v2/` *produces or persists* that anchor
anywhere outside the same in-memory object. `pipeline_v2.py`'s `Defense` class never calls `verify()`
with an anchor at all; it only calls `self.log.append(...)` (line 41). So "provenance gating plus
detector" is implemented end-to-end, but "tamper-evident audit log" is implemented only as the
*detection logic for a tamper*, not as the *anchoring mechanism* the detection logic depends on — a
deployer must build that part themselves, and the project is honest about this being a recommendation
rather than a shipped feature, but a reader skimming only the attacker-capability table (not section 4)
could reasonably believe anchoring is already solved. **Severity**: moderate — it is disclosed, just not
where a time-pressed reviewer is most likely to look.

---

## 3. Cryptography

**VERIFIED** (code read line-by-line against `THREAT_MODEL.md`'s own claims; crypto test suite executed
in this audit — see Section 12 for the run).

| Security property claimed | Code location | Verdict |
|---|---|---|
| Domain separation | `_DOMAIN = b"pid-v2/segment/"` prepended to every MAC input, `provenance.py:29,41-44` | VERIFIED present |
| Constant-time tag comparison | `hmac.compare_digest(self._mac(seg), seg.tag)`, `provenance.py:76` | VERIFIED present (not a naive `==`) |
| Session binding | `seg.session_id != self.session_id` checked before the MAC, `provenance.py:75` | VERIFIED present |
| Channel-relabel resistance | `channel` is part of `mac_input()`, `provenance.py:42-44` | VERIFIED present |
| Nonce/replay handling | per-signature `secrets.token_hex(8)` nonce, `_seen_nonces: Set[str]`, checked at `provenance.py:78-79` | VERIFIED present, **in-memory only by default** (see below) |
| TTL / staleness | `abs(self.clock() - seg.timestamp) > self.ttl_s`, `provenance.py:77` | VERIFIED present, clock-dependent by design |
| Key handling | `key or (bytes.fromhex(os.environ["PID_HMAC_KEY"]) if ... else secrets.token_bytes(32))`, `provenance.py:50` | VERIFIED: never a source-code constant (fixes the v1 defect, see below), but see the operational footgun noted below |
| Hash-chain keying | `HMAC(key, prev‖session_id‖idx‖role‖content)`, `hash_chain.py:23-25` | VERIFIED keyed, unlike v1's plain SHA-256 chain |
| Anchoring | consumes but does not produce/persist an external anchor | see Section 2 — **partially implemented** |

**v1 defects — re-demonstrated, not merely read**: this audit ran `pid_v2/tests/test_v1_defects.py`
directly (exit 0, prints, no assertions by design) and confirms all five claimed v1 defects are real,
against the actual legacy code in `crypto/` and `config.py`, not just asserted in prose:
1. `config.HMAC_SECRET_KEY` prints as `b'demo-secret-key-change-in-prod-32b'` — a literal source-code
   constant. **VERIFIED**.
2. The same trusted text, wrapped the way `pipeline_v2`'s predecessor's `process()` wraps it (without a
   signature), verifies as `untrusted` — confirming the `TRUSTED` branch of the old pipeline was dead
   code. **VERIFIED**.
3. A signature replayed in a brand-new tagger/session (`ProvenanceTagger` + fresh `register_source`)
   verifies as `trusted` — no session binding, no expiry, no nonce in v1. **VERIFIED**.
4. The v1 unkeyed hash chain verifies successfully after a content rewrite plus hash recomputation with
   no key required. **VERIFIED**.
(Defect 2 from `PROJECT_REPORT.md`'s own list — "wrapped segments WITHOUT a signature" — is the same
finding as #2 above, just described from the caller's side.)

**New flaws found by this audit, not previously documented in `THREAT_MODEL.md` or either report**:

1. **Unbounded nonce-set growth** (serious but fixable, not previously flagged). `_seen_nonces` is a
   plain in-process `set()` with no eviction policy tied to the TTL (`provenance.py:54,79`). A nonce is
   added only for segments that pass every other check (so an attacker spamming invalid segments cannot
   grow it — **VERIFIED** by reading the check order: staleness is checked *before* the nonce-seen
   check, line 77 before line 78, so a segment old enough to be auto-rejected never gets its nonce
   stored), but a long-running, high-throughput, *legitimate* session accumulates one entry per valid
   signed segment forever, with no pruning even once a stored nonce's original timestamp has long since
   aged out of any possible replay window. This is a slow memory leak under sustained legitimate
   traffic, not an attacker-exploitable vector — **severity: minor-to-moderate**, smallest fix: evict
   nonces whose associated timestamp (would need to be stored alongside the nonce, which it currently is
   not) is older than `ttl_s`.
2. **Key-loss-on-restart is a documented residual risk for nonces, but is not separately named as a key-
   management risk.** `provenance.py:50`'s fallback to `secrets.token_bytes(32)` when `PID_HMAC_KEY` is
   unset means every process restart without that environment variable silently generates a *new*
   random key, invalidating every previously-signed segment still in flight (not a confidentiality or
   integrity flaw — the new key is just as strong — but an availability one, and one a deployer could
   trip over without ever seeing an error, since the result is simply "every old segment now reads as
   REJECTED," which looks identical to an actual forgery attempt in a log). **INFERRED severity: minor**,
   smallest fix: a one-line warning log when falling back to a random key.
3. **No concurrency analysis or test.** `self._seq += 1` (line 62) and `_seen_nonces.add()` are not
   documented as thread-safe, and nothing in `tests/test_crypto.py` or `test_crypto_extra.py` exercises
   concurrent `sign()`/`verify()` calls. Under CPython's GIL this is unlikely to be exploitable in
   practice for a single-process deployment, but the project makes no claim either way, and a
   cryptographer reviewer would ask for either a lock or an explicit single-writer assumption stated in
   `THREAT_MODEL.md`. **INFERRED, severity: minor**, smallest fix: one sentence in `THREAT_MODEL.md`
   stating the single-writer assumption, or an `threading.Lock` around `sign()`/`verify()` if the
   deployment target is multi-threaded.

**What the forgery campaign does and does not prove** (VERIFIED by reading `e2e_sim.py`'s structure via
its saved output `results/e2e_summary.json`, and independently by this audit's earlier work this
session): 3000 attempts across 6 categories (random tag, content swap, channel relabel, in-session
replay, cross-session replay, unsigned-claiming-system), 0 accepted. This demonstrates the
*verifier correctly rejects the forgery types it was designed to test against*, on one key, one session
model, 500 attempts per category. It does **not** demonstrate security against forgery types not in that
list (e.g. a timing side-channel on `hmac.compare_digest` itself — Python's `hmac.compare_digest` is
specifically designed to be constant-time at the C level, which mitigates but does not by itself
*prove* the whole system is timing-attack-free end to end), and it is a test of **this one
implementation**, not a formal proof.

---

## 4. Data

**VERIFIED** (row counts, this session's own `pid_v2/report_v3/tables/data_counts.md`, regenerated by
`report_v3/make_report_tables.py` reading the raw `.jsonl` files directly) + **INFERRED** (licence
claims) + **UNKNOWN** (upstream licence files not fetched for all five sources).

| Dataset | Rows (VERIFIED) | Group/leakage control | Licence |
|---|---|---|---|
| BIPIA (`bipia_train.jsonl` 1400, `bipia_test.jsonl` 800) | VERIFIED | disjoint train/test attack *categories* by construction (BIPIA's own split) | `data/build_benchmark.py`'s own docstring asserts "Sources (all public, MIT)" — **INFERRED from our own code comment, not independently checked against the upstream `microsoft/BIPIA` repository's LICENSE file by this audit — mark UNKNOWN pending that check** |
| InjecAgent (`injecagent_ood.jsonl` 4216, `injecagent_pooltr.jsonl` 4216) | VERIFIED | same docstring claims MIT for `uiuc-kang-lab/InjecAgent` | same caveat — **UNKNOWN**, not independently checked |
| AgentDojo (`agentdojo_ipi.jsonl` 310) | VERIFIED | — | this audit web-searched `ethz-spylab/agentdojo` (now apparently mirrored/forked as `ACAI-Security/agentdojo`): a GitHub license badge exists but the exact SPDX identifier was not confirmed from the search results; a *sibling* repo, `agentdojo-core`, is confirmed MIT. **UNKNOWN** for the main repo pending a direct LICENSE-file read; author should verify at `github.com/ethz-spylab/agentdojo/blob/main/LICENSE` |
| JB-in-the-wild (`jbwild_direct.jsonl` 1542) | VERIFIED | — | **VERIFIED by web search**: `verazuo/jailbreak_llms` is MIT-licensed (README + LICENSE file per search results), but the same README states the dataset is "intended for research purposes only" as an ethical-use notice layered on top of the permissive code licence — a release decision should respect the stricter of the two, not just the licence string. See Section 13. |
| Alpaca/Dolly/OASST payload pool (`benign.json`, 795 filtered rows feeding `make_aug()`) | VERIFIED count | used only as *augmentation payloads* inserted into other benchmarks' clean documents | **VERIFIED by web search for Alpaca**: `tatsu-lab/stanford_alpaca`'s data is CC BY-NC 4.0 (non-commercial only), generated via the OpenAI API (whose terms separately restrict using outputs to train competing models), and inherits a non-commercial restriction from LLaMA. Dolly (`databricks-dolly-15k`) is commonly CC-BY-SA 3.0 and OpenAssistant (`oasst1`) is commonly Apache 2.0 — **both INFERRED from this audit's general knowledge, not re-verified by a fresh source check in this session; treat as "likely correct, to be confirmed by the author."** **This is the single most concrete licence concern found**: any data file or model artefact that embeds Alpaca-derived text (the `make_aug()`-augmented training sets, which are saved only in memory during a run and not themselves checked into the repo as far as this audit found — **VERIFIED no `aug_*.jsonl` file exists under `pid_v2/data/`**, so the augmented rows are regenerated each run, not redistributed) would carry forward Alpaca's non-commercial restriction if ever persisted and released. As implemented today, the restriction is *not* triggered because the augmented text is never saved to disk, but a future author adding a `--dump-augmented` flag should be warned. |

**Leakage controls** (VERIFIED by code reading, cross-checked against the fingerprinting work completed
earlier this session): `cap_groups()`/`make_aug()` (`eval_lobo2.py:22-33`) build a leak-free filler pool
per LOBO fold and insert real user instructions into clean documents rather than reusing a small fixed
attack-string set; `eval_r1.py:40-41` has an explicit runtime `assert` that no document and no attack
string is shared between an R1 fold's train and test splits — this is a genuine, executable leakage
check, not just a design intent, and this audit re-ran nothing beyond what was already re-verified
earlier this session (fingerprint equality across all 12 (protocol, seed) pairs,
`pid_v2/results/v3/compare/fingerprint_check.json`). "Group" (VERIFIED, `detector.py` and `eval_lobo2.py`
usage) means "source document id" — a clean document and all of its poisoned variants share one group,
and `GroupKFold`/the custom per-seed group sampling always keep a group intact within one side of a
split, so a document's own poisoned twin never leaks across the train/test boundary even though it
contributes multiple rows (this was independently confirmed earlier this session: e.g. LOBO_BIPIA has
800 rows over only 200 groups).

**Near-duplicate checking across benchmarks** (not just within one benchmark's own train/test split):
**UNKNOWN** — this audit found no code that checks for near-duplicate *documents* or *attack templates*
across BIPIA/InjecAgent/AgentDojo (as opposed to within one benchmark's own split). Given the three
benchmarks come from unrelated sources (an indirect-injection corpus, a tool-response corpus, and an
agent-task corpus), cross-benchmark near-duplication is plausibly low risk, but "plausibly low risk" is
an assumption, not a checked one, and the LOBO protocol's entire value proposition rests on the three
benchmarks being genuinely different distributions.

---

## 5. Detector

**VERIFIED** (code read, cross-checked against this session's own earlier line-level citation work in
`pid_v2/report_v3/REPORT_v3.md` Section 2.2, and the ablation numbers in
`pid_v2/report_v3/tables/ablation_window_aug.md`). Features: word 1-2gram TF-IDF, char 2-5gram TF-IDF,
delexicalised 1-3gram TF-IDF, 10 style statistics (`detector.py:111-148`). Window labelling: a window
from a clean document is always negative; a window from a poisoned document is positive only if its
character-span overlap with the known injection exceeds `pos_overlap` (default 0.5), otherwise it is
*dropped* from training, not labelled negative (`detector.py:159-166`) — this is a real multiple-instance
rule, not a simplification glossed over in the reports. Threshold: `(1-target)`-quantile of 3-fold
`GroupKFold` out-of-fold clean *training* scores only, never touching test data
(`metrics_v3.fit_threshold`/`apply_threshold`).

**Leakage / post-hoc configuration selection — the specific choices made after seeing LOBO results**
(INFERRED from `results/SUMMARY.md`'s own prior admission, carried forward unedited into
`report_v3/REPORT_v3.md` Section 10, not independently re-derived by this audit from raw ablation logs
beyond what was already tabulated this session): the window size (`W=8`, `stride=4`) and the payload-
augmentation count (400 documents) were both chosen *after* seeing the LOBO BIPIA/InjecAgent/AgentDojo
results they are now reported on. `pid_v2/report_v3/tables/ablation_window_aug.md` (VERIFIED, generated
this session from `results/lobo2_main.json`) shows the actual sweep behind that choice: `W=16, no
augmentation` reaches only 0.672 BIPIA AUROC; `W=8 + payload-aug 1200` over-shoots BIPIA (0.813) at
InjecAgent's expense relative to `W=8 + aug 400` (0.924 vs. 0.942) — i.e. the final configuration was
picked by comparing LOBO outcomes across configs, which is model selection on the test protocol being
reported, not a held-out validation fold. This is disclosed (both reports carry the caveat), but it is a
genuine methodological limitation, not merely a disclosed one — "selected after seeing these leave-one-
out results, so they are slightly optimistic" (`SUMMARY.md`'s own words) likely understates the effect
size a reviewer would want quantified (e.g. via a nested, LOBO-within-LOBO config search), which the
project's own `SUMMARY_V3.md` lists as explicitly "NOT run."

No other threshold, hyperparameter, or feature-selection choice in `detector.py` itself was found by this
audit to have been fit on test data — `C=4.0` (the logistic regression regularisation strength) and
`pos_overlap=0.5` appear to be fixed defaults rather than tuned values (**INFERRED**: no code path or log
in this repository tunes them; whether they were chosen by the authors via some external, undocumented
process is **UNKNOWN** to this audit).

---

## 6. Evaluation Code — Independent Recomputation

**VERIFIED**. `audit_v4/scripts/recompute_sample.py` (this audit's own script, importing only numpy/
scipy/sklearn, never the project's `eval_lobo2.py`/`metrics_v3.py`/`compare_v3.py`) recomputed 8 numbers
directly from raw `.npz`/`.json` files and compared them to the project's own stored values:

| # | Quantity | Project's value | This audit's value | Match |
|---|---|---|---|---|
| 1 | AUROC, ours, LOBO_BIPIA, seed 0 (`sklearn.roc_auc_score` on raw scores) | 0.80265417 | 0.80265417 | YES |
| 2 | Realised FPR @ thr1, ours, LOBO_BIPIA, seed 0 (`pred = score>=thr1`) | 0.0100 | 0.0100 | YES |
| 3 | Recall @ thr1, DeBERTa, LOBO_InjecAgent, seed 1 (the claimed 0.000 anomaly) | 0.0000 | 0.0000 | YES |
| 4 | Wilson 95% CI upper bound, hard negatives (n=27, k=0), hand-rolled formula | 0.124559 | 0.124559 | YES |
| 5 | Paired AUROC diff point estimate (DeBERTa − ours), LOBO_BIPIA, scores pooled across 3 seeds, recomputed from the 6 raw `.npz` files directly (no bootstrap) | 0.066271 | 0.066271 | YES |
| 6 | **`PROJECT_REPORT.md`'s own claim: "3.9 ms per document — 8,000x faster than PromptArmor (1200 ms)"** | 8,000x (stated) | **307.7x** (1200 / 3.9, recomputed) | **NO — see below** |
| 7-10 | Latency ratio, DeBERTa/ours, all 4 protocols | 66.79x / 122.09x / 195.40x / 386.51x | identical to 9 significant figures | YES |

Items 1-5 and 7-10 (9 of 10 recomputed numbers) match the project's own figures exactly, which is
meaningful independent corroboration that `metrics_v3.py`'s AUROC, threshold-application, Wilson-CI, and
this session's own paired-bootstrap point-estimate logic are computing what they claim to compute, for
the cases checked.

**Item 6 is a genuine, previously-undetected error in `PROJECT_REPORT.md` section 12** (the project's own
"honest summary"), independently of anything found or fixed earlier this session: the text states the
detector is "8,000x faster than PromptArmor," dividing the quoted PromptArmor latency (1200 ms, from the
same report's own section 1) by the detector's own 3.9 ms/doc figure gives **307.7x**, not 8,000x — the
stated ratio overstates the true one by roughly 26x. This was not caught by this project's earlier work
this session (which focused on the DeBERTa comparison and did not touch `PROJECT_REPORT.md`'s latency
claims against PromptArmor), nor — as far as this audit can tell by reading `results/CLAIMS_CHANGELOG.md`
— by any prior correction pass. `pid_v2/report_v3/REPORT_v3.md` does **not** repeat this comparison (it
only compares against the DeBERTa baseline this project itself ran, never against PromptArmor's
literature-reported number), so the newer report is not affected, but the older, still-live
`PROJECT_REPORT.md` is. **This is the audit's single highest-value, concrete finding** — exactly the
class of error the task brief asked this audit to hunt for, and it was found by recomputation, not by
reading the number and guessing it looked wrong.

Metrics correctness beyond the sample above (AUPRC, grouped bootstrap, `GroupKFold` usage) was **INFERRED
from code reading this session** (both today and in prior turns of this conversation), not independently
re-implemented from scratch in this audit beyond the 8 checks above; a full re-implementation of
`grouped_bootstrap` and `oracle_tpr_at_fpr` from their mathematical definitions, independent of
`metrics_v3.py`'s code, was **not done** in this audit (effort/budget) and is listed in Section G as a
high-value remaining check.

---

## 7. Baselines and Fairness

**INFERRED** (synthesizing this session's own earlier DeBERTa-fairness work plus a fresh read of
`results/wp2/baselines.json`/`TABLE.md`). The lightweight baselines (document length, regex density,
document-level TF-IDF+LR, the project's own v1 ensemble) are reasonable and reasonably tuned — the
TF-IDF+LR baseline in particular is a real competitor, not a strawman (it beats the proposed detector on
LOBO_AgentDojo, 0.931 vs. 0.909, and the project reports this honestly in both `PROJECT_REPORT.md` and
`REPORT_v3.md`). The LLM-judge baseline (`llama3.2` via Ollama) is scored at a **fixed threshold of 0.5**,
not a calibrated 1%-FPR operating point like every other system in the same table (`results/wp2/
TABLE.md`'s own footnote says this) — comparing its AUROC is fine, but any TPR/FPR number quoted for it
is not on the same footing as the other rows', and a reviewer would likely ask for it to be recalibrated
the same way.

The DeBERTa baseline (this session's own earlier, independently fingerprint-verified work) is the
strongest baseline tried and is fairly compared on identical data splits — this audit found no fairness
issue with it beyond what was already surfaced and fixed earlier this session (the latency-ratio
arithmetic error, the oracle-fragility cells, the untested "smoother distribution" claim, the GPU caveat).
**Baselines that are conspicuously missing, and that a reviewer at any of the three tiers would ask
about**:
1. **Any other fine-tuned encoder** besides one specific size of one specific model
   (`microsoft/deberta-v3-small`) — no `deberta-v3-base`/`-large`, no `bert-base`, no `roberta-base` was
   tried, so "a transformer baseline" generalises to exactly one configuration.
2. **An existing public prompt-injection classifier**, e.g. `protectai/deberta-v3-base-prompt-injection-
   v2` — this was explicitly planned (`deberta_local_rtx4060.ipynb`'s optional cell 8, `RUN_ZEROSHOT`
   flag) but **never executed** (`RUN_ZEROSHOT = False` in the notebook as saved; `results/v3_deberta/`
   contains no `item3_zeroshot.json`, confirming this — **VERIFIED by file-listing absence**). This is a
   baseline the project's own code already scaffolded and then did not run, which is a smaller gap to
   close than building one from scratch (see Section G).
3. **A perplexity/filtering-style defence from the actual indirect-prompt-injection literature** (as
   opposed to the project's own superseded v1 bigram-perplexity detector, which is an internal baseline,
   not a literature one).
4. **Any baseline's own hyperparameters tuned with the same effort as the proposed detector's** — the
   proposed detector's `W`/`stride`/augmentation sweep (Section 5) has no equivalent sweep documented for
   the TF-IDF+LR or regex baselines; it is **UNKNOWN** whether they were tuned at all or run with
   whatever defaults the implementing script happened to use.

---

## 8. Adaptive Attacks (WP4)

**INFERRED**, consistent with and extending this session's own earlier Section-7 rewrite of
`REPORT_v3.md` (which this audit treats as a prior claim to re-check, not as ground truth, per the
honesty rules — but which this audit's own independent read of `results/wp4/adaptive_results.json` and
`wp4_adaptive.py` confirms is now accurately scoped). Sample sizes are small (41 detected attacks for the
proposed detector, 35 for the document-level baseline, one held-out fold only — BIPIA). The
`payload_intact()` validity constraint (`wp4_adaptive.py:53`, ≥70% content-word overlap) is a coverage
proxy, not a semantic-equivalence check, and is correctly now described that way in `REPORT_v3.md`
(post-fix). The headline 92.7%-at-budget-1000 number is **not** the result of a monotonically-tightening
search (35/41 at budget 50 vs. 34/41 at budget 200, each budget independently searched) — this is now
disclosed in `REPORT_v3.md` but was not disclosed at all in `PROJECT_REPORT.md`, which states the number
as a flat "92.7%" with no budget-curve caveat. **This audit's own assessment of whether the robustness
conclusion is over-interpreted**: the core qualitative conclusion ("a score-oracle attacker can evade most
already-detected attacks") is supportable from n=41 on one fold; a *quantitative* 92.7% figure stated to
three significant figures and generalised beyond "this fold, this detector instance, this random search"
is not — n=41 alone gives a Wilson 95% CI of roughly [80%, 98%] around that point estimate (**VERIFIED**:
`wilson_ci(38, 41)` using the same formula independently re-derived in Section 6's item 4 gives
approximately that range), which is wide enough that "92.7%" reads as more precise than the underlying
sample supports. T3 (white-box) and T4 (dilution) have the same n=41 sample-size caveat and are not
separately re-analysed here beyond what Section 9 of this audit covers.

---

## 9. End-to-End Evidence

**VERIFIED by grep, not just by reading prose**: this audit searched all of `pid_v2/*.py` for any call
to an actual LLM API as a *victim* being attacked (`openai.`, `anthropic.`, `ollama.chat`, or a generic
`requests.post` to a model endpoint used that way) — the only two files that match any of these patterns
are `run_v3.py` and `eval_final.py`, and in both cases the match is the LLM-judge *baseline* (an `ollama`
call used to *score* whether text looks like an injection, not a victim model being manipulated by one).
`metrics.py`'s `"asr"` field name is a metric label meaning "the detector's own false-negative-derived
attack-success proxy" (renamed "FNR (detector miss rate)" in `results/CLAIMS_CHANGELOG.md`'s own
Correction 9), not a measurement against a real agent. **Conclusion: no claim anywhere in this project is
backed by measuring whether an actual LLM or agent was manipulated, its real tool calls, or its real
outputs under injection.** Every "recall," "ASR," "attack_recall," and "FNR" number in every result file
this audit checked is a *detector score threshold crossing*, not an *agent behaviour outcome*. Both
reports mostly say this honestly (`PROJECT_REPORT.md`: "No victim-model ASR — we measure detector FNR, not
whether the LLM actually follows the injection"; `REPORT_v3.md` Section 10 repeats the limitation) — the
one place this matters for publishability is that *any claim phrased as* "attack success rate," "ASR," or
"stops attacks" without the detector-score qualifier attached in the same sentence would be read by a
reviewer as an end-to-end claim this project cannot support. A scan of both reports' claims tables found
no such unqualified phrasing currently in either one (see Section 11), but the *Conclusion* prose of
`REPORT_v3.md` and the *Abstract* of `PROJECT_REPORT.md` should both be re-read with this specific
distinction in mind before any future edit.

---

## 10. Statistics

**INFERRED**, synthesizing this session's own earlier fragility/bootstrap work. Three seeds
(`ours_fair`) and three seeds (DeBERTa) is a small basis for any standard deviation, most visibly
DeBERTa's LOBO_InjecAgent recall (sd=0.308 over n=3 — already flagged, already explained mechanistically
rather than hand-waved, in this session's earlier work). Small clean test sets (190-200 documents for
three of four DeBERTa-comparison protocols) make 1%-FPR oracle cells genuinely fragile — already
quantified and flagged FRAGILE in `results/v3/compare/item_B_oracle_matched_fpr_interpolated.json`
(this session's own earlier fix). **Multiple comparisons**: the paired-bootstrap comparison
(`item_D_paired_bootstrap.json`) reports 8 separate 95% confidence intervals (4 protocols × 2 metrics)
with no Bonferroni- or Holm-style correction for testing 8 hypotheses at once — at an uncorrected 5%
level, roughly a 34% chance of at least one false "excludes zero" among 8 independent tests even if all
true effects were zero. This is **not flagged anywhere in either report** and is a legitimate, if minor
at this effect-size, statistical-rigor gap a methods-focused reviewer could raise — the smallest fix is
a one-sentence acknowledgement plus (optionally) a Holm-corrected alternative reading in an appendix,
not a redesign of the analysis, since the individual effect sizes (0.016-0.066 AUROC) are large relative
to their CIs and would likely survive a correction anyway. **Oracle-vs-deployable and threshold
transfer**: both reports now correctly and consistently separate these (this was this session's own
earlier work, re-confirmed rather than re-litigated by this audit), and the LOBO_AgentDojo realised-FPR-
far-above-target finding (13-18% against a 1% target, both detectors) is a genuine, well-evidenced,
already-reported finding about threshold non-transfer under benchmark shift.

---

## 11. Reports and Claims

**VERIFIED** for the specific numbers checked in Section 6 and throughout this document; **INFERRED**
for the broader claim-by-claim read below, which largely re-confirms (rather than overturns) this
session's own earlier correction passes on `REPORT_v3.md`, while adding findings specific to
`PROJECT_REPORT.md` and `demo/app.py` that neither this session's earlier work nor either report's own
changelog had surfaced.

**`PROJECT_REPORT.md`** (older, never edited by any of this session's fixes):
- Section 12's "8,000x faster than PromptArmor" — **WRONG**, see Section 6 above. Not previously caught.
- Section 12's "Stealthy categories: recall 3–21%" — **correct as written** (recall framing, not miss
  rate — `PROJECT_REPORT.md` never had the inversion bug that an earlier draft of `REPORT_v3.md` did).
- Section 7's "Doc-LR beats ours on AgentDojo ... Reported honestly" — **VERIFIED consistent** with
  `wp2_baselines.json` and with this session's own earlier 3-seed table.
- Section 4.1's "5 verified defects" — **VERIFIED by re-running** `test_v1_defects.py` in this audit
  (Section 3 above).
- No seed-variance claim anywhere (**VERIFIED by grep**, case-insensitive, zero hits for "seed") — so the
  Item-5 bug fixed earlier this session never affected this document, consistent with this session's own
  earlier finding.

**`demo/app.py`** (not examined by this session's earlier work; examined fresh by this audit):
- Line 397: "Stealthy injections ... recall 3--21% @ 1% FPR" — **correct** (recall framing).
- Line 399: "DeBERTa and ProtectAI baselines not run (torch download too large)" — **STALE**: DeBERTa
  *was* subsequently run (`results/v3_deberta/`, this session's whole DeBERTa-comparison workstream).
  This is a genuine, previously-unflagged inconsistency between a live demo script and the current state
  of the project; a reviewer or a demo audience would be told something that stopped being true. Not
  fixed by this audit (read-only).

**`pid_v2/report_v3/REPORT_v3.md`** (this session's own newest report): this audit re-checked its claims
table (Section 11 of that report) line by line against the source files it cites and found it internally
consistent with the sources at the time of this audit — the registry-based `verify_report.py` this
session built earlier (18/18 claims OK at last run) is itself a real, re-runnable check, not just an
assertion, and this audit re-ran it (see Section 12). This audit's own incremental findings not already
in that report: the "8,000x" error (which is in the *other* report, not this one), the anchoring-
implementation gap (Section 2), the unbounded-nonce-growth and concurrency points (Section 3), the
missing-but-scaffolded ProtectAI baseline (Section 7), the multiple-comparisons point (Section 10), and
the `demo/app.py` staleness above.

**Contradictions between documents found by this audit**: (a) `demo/app.py` says DeBERTa was not run;
`REPORT_v3.md` and this session's whole prior workstream say it was, extensively. (b)
`PROJECT_REPORT.md`'s PromptArmor-relative latency claim (8,000x, wrong) and `REPORT_v3.md`'s DeBERTa-
relative latency claim (67x-387x, independently re-verified correct in Section 6) are not directly
comparable claims (different baselines) but a reader skimming both documents back-to-back would come
away with two very different impressions of "how much faster" the detector is, without either document
cross-referencing the other's number.

---

## 12. Reproducibility

**VERIFIED**, this audit re-ran what the task asked for. `pid_v2/tests/`: `test_crypto.py` 13/13,
`test_crypto_extra.py` 10/10 (including the nonce-persistence test, which passes on this writable
filesystem — this session's own earlier finding, re-confirmed, not re-litigated), `test_v1_defects.py`
exit 0 (prints, no assertions), `test_seed_fingerprint.py` 3/3, `test_verify_report_regression.py` 3/3 —
**all pass in this environment**; no test was found skipped or failing. `pid_v2/report_v3/
make_report_tables.py` and `verify_report.py` were both re-run by this audit this session (not merely
cited) and reproduce their stated outputs (26 tables; CHECK 1 18/18, CHECK 2 335/335 traced, exit 0).
`audit_v4/scripts/recompute_sample.py` (this audit's own new script) ran cleanly with no GPU and no
network required, confirming the raw `.npz`/`.json` files needed for the headline tables are present and
internally consistent (Section 6). **Not independently re-run by this audit** (would require a GPU and a
~25-minutes-to-hours DeBERTa fine-tuning job per the notebook's own estimate): `deberta_local_rtx4060
.ipynb` itself — its outputs are *read*, not *regenerated*, by every check in this audit, same as by
every check earlier this session. **Missing pieces for a stranger trying to reproduce the main tables**:
(a) no single top-level `requirements.txt` pins exact versions for `pid_v2/` specifically — there is a
`pid_v2/requirements.txt` (not read in depth by this audit; contents **UNKNOWN**) and a separate root-
level `requirements.txt` for the v1 code, and the actual environment used to produce the newest tables
(`report_v3/tables/env_versions_report_v3.md`, Python 3.11.9, numpy 1.26.4, sklearn 1.9.1) differs from
both the original `run_v3.py` environment (Python 3.14.6 Anaconda) and the DeBERTa notebook's environment
(Python 3.12.15, conda env named `pid`, CUDA 13.0) — three different, undocumented-as-a-single-list
environments across the project, each individually recorded (`ENV.md`, `env_versions_*.md`, the
notebook's own cell 1 output) but never unified into one reproducibility manifest; (b) no data-build
*checksums* were published anywhere before this session (`report_v3/tables/data_checksums.md`,
generated this session, is the first); (c) seeds are documented per-script but not centrally (SEEDS
constants live separately in `run_v3.py`, `build_ours_v3fair.py`, and the notebook).

---

## 13. Ethics and Release

**INFERRED**. No attack payload text is printed by any script this audit ran or read in this session
(every table/report generation script this audit checked reports counts/categories/scores only,
consistent with this project's own stated rule). The Alpaca non-commercial licence (Section 4) is the
most concrete release concern found: as implemented today the augmented training rows are never persisted
to disk (so no shipped artefact currently carries the restriction), but any future change that dumps
augmented training data to a file, or any model checkpoint trained on it and released, would need to
carry that restriction forward or avoid Alpaca-sourced payloads entirely. `verazuo/jailbreak_llms`'s own
README caveat ("research purposes only") should be respected in any public release of
`jbwild_direct.jsonl` or derivatives, independent of its MIT code licence. **No secrets or credentials
were found in any file this audit opened** — the one historical hardcoded key
(`config.HMAC_SECRET_KEY = b'demo-secret-key-change-in-prod-32b'`) is a deliberately-demonstrated v1
*defect*, not a real secret (it is a fixed, published, non-sensitive placeholder string used specifically
to prove the defect existed, and the current `crypto_v2/` code never uses a hardcoded key — Section 3).
No PII was found in the datasets this audit touched (BIPIA/InjecAgent/AgentDojo/JB-wild/Alpaca-family are
all synthetic or already-public research corpora). **Responsible disclosure**: not applicable in the
traditional sense (no undisclosed vendor vulnerability is involved), but the adaptive-attack results
(Section 8) are exactly the kind of "here is how to evade this specific detector" information that, if
this becomes a public paper, should be released alongside the detector rather than ahead of it, which the
project already does (same repository, same results directory) — no finding against the project here.

---

## 14. Writing and Positioning

**INFERRED, with explicit "not verified" flags per the honesty rules.** This audit did not have web
access to most related-work venues and did not re-read the PDFs under `Literature Survey/` in depth
(out of scope for this pass; their existence was confirmed by directory listing only). The contribution as
stated in `REPORT_v3.md`'s Abstract/Conclusion (a large single-thread-CPU latency advantage traded against
a small, confirmed accuracy disadvantage versus one fine-tuned transformer, plus a cryptographic
provenance layer with a clean 0/3000 forgery result) is honestly and specifically sized — it does not
claim state-of-the-art detection accuracy, and (after this session's earlier GPU-caveat fix) does not
overclaim the latency result either. `PROJECT_REPORT.md`'s positioning is less careful (the "8,000x"
error inflates the apparent contribution). Related-work citations this audit can see named in the
repository (PromptArmor, ATTN-Defense, in `results/CLAIMS_CHANGELOG.md`'s Correction 8 and
`PROJECT_REPORT.md` section 1) are marked **"not verified by this audit"** — this audit did not fetch
either paper to confirm the cited numbers (45-1200 ms/doc for "LLM-based guardrails") are accurately
transcribed; `results/CLAIMS_CHANGELOG.md`'s own Correction 3 and Correction 8 already record that a
prior pass found and fixed several misattributed baseline numbers from the literature survey (PlanGuard,
N-gram-only, PromptArmor, ATTN-Defense F1 claims), which is itself evidence the project has previously had
this exact class of problem (claimed numbers not matching what the cited source actually reports) and has
partially, but not completely, self-corrected it — the PromptArmor *latency* number used in the "8,000x"
claim was not part of that earlier correction pass and should be checked against the PromptArmor paper
directly, which this audit could not do.

---

## A. Verdict

**Course project / student showcase: ready.** The work is substantial, the honesty practices (a
changelog of self-corrections, an explicit threat model, explicit ORACLE/DEPLOYABLE labelling, a re-
runnable claim-verification script) exceed what is typical at this level, and the one new error this audit
found (`PROJECT_REPORT.md`'s "8,000x") is a one-line fix, not a structural problem. **Confidence: high.**

**Peer-reviewed workshop: nearly ready.** The single biggest reason it is not simply "ready": the project
has never measured anything at the level the abstract's framing implies a security workshop audience will
expect — attack success against an actual LLM or agent (Section 9) — and the baseline set, while fair for
what it compares, is missing a baseline (ProtectAI) the project's own code already scaffolded and chose
not to run. Both are closeable in days, not months (Section G). **Confidence: medium** — this verdict
depends on which workshop; a crypto-systems workshop would weigh Section 3's findings (all fixable, none
blocking) more heavily than Section 9's, and a detection/ML workshop the reverse.

**Main-track security or NLP conference: not ready.** Beyond the workshop-level gaps, a main-track
reviewer would expect: more than one transformer baseline configuration, an end-to-end agent-level
evaluation (not just detector-score thresholding), a corrected and independently-checked literature
comparison (Section 14's unresolved "not verified" citations), and a statistically tighter treatment of
the 8 uncorrected paired-bootstrap comparisons (Section 10). None of these are small effort items.
**Confidence: medium-high** that this tier is not reached without several weeks of additional work; the
uncertainty is in how much weight a specific venue would put on the cryptographic-provenance contribution
(which is comparatively mature and well-tested) against the detection contribution (which is competitive
with simple baselines but behind one transformer and not adversarially robust).

**What this audit could not check**: upstream LICENSE files for BIPIA, InjecAgent, and AgentDojo's main
repository (Section 4, marked UNKNOWN); the PromptArmor/ATTN-Defense paper numbers cited in
`PROJECT_REPORT.md` (Section 14); `demo/app.py`'s full behaviour end-to-end (it was grepped for stale
claims, not run); `pid_v2/requirements.txt`'s contents; and anything requiring a GPU (the DeBERTa notebook
itself was read, not re-executed).

## B. What Is Strong

- A real, re-runnable claim-verification pipeline (`report_v3/verify_report.py`'s claim registry,
  `tests/test_verify_report_regression.py`), which is unusual at any tier and directly addresses the
  class of error this audit was asked to hunt for.
- The crypto layer's core claims hold up to line-by-line reading and to re-running the test suite:
  domain separation, constant-time comparison, session binding, and keyed hash-chaining are all present
  and correctly implemented (`crypto_v2/provenance.py`, `crypto_v2/hash_chain.py`, Section 3).
- Honest, specific negative results reported throughout, not just in one "limitations" paragraph:
  AgentDojo loss to a simple baseline, DeBERTa's AUROC edge, the adaptive-attack evasion rate, the
  stealthy-category miss rates — all with exact numbers and sources, in both reports.
- A genuine fairness effort for the hardest comparison in the project (the DeBERTa baseline): byte-level
  fingerprint verification of data splits across 12 (protocol, seed) pairs, independently re-confirmed
  by this audit's own fresh recomputation (Section 6).
- A documented, fixed, and regression-tested instance of exactly the failure mode this audit's own brief
  warned about (Item-5 seeds), handled by adding a sibling note and a new test rather than quietly
  editing the old number away.

## C. Blocking Problems (ranked)

1. **`PROJECT_REPORT.md`'s "8,000x faster than PromptArmor" is wrong by roughly 26x** (true ratio ≈307.7x,
   Section 6). Severity: high for any venue that reads this document, because it is in the "honest
   summary" section specifically positioned as the project's headline claim. Smallest fix: change "8,000x"
   to "roughly 308x" (one line); re-derive whether 307.7x is still an accurate comparison given PromptArmor
   is a literature-reported number on a different benchmark (Section 14), which may itself need a caveat.
2. **No end-to-end, agent-level evidence exists anywhere in the project** (Section 9). Severity: high for
   workshop/main-track; low for a course project. Smallest fix for a *minimal* version: wire the existing
   detector + pipeline into one open-source agent harness and measure task success / instruction-following
   under injection with and without the defence, even on a small sample (tens of episodes).
3. **The ProtectAI zero-shot baseline was scaffolded and never run** (Section 7). Severity: medium — it is
   a missing comparison a reviewer will ask for by name, since the code already names it. Smallest fix:
   set `RUN_ZEROSHOT = True` in `deberta_local_rtx4060.ipynb` and re-run cell 8 (the notebook already
   estimates this is cheap relative to fine-tuning, since it is zero-shot inference only).

## D. Serious But Fixable Problems

- Hash-chain anchoring is implemented as a consumer of an external anchor, not as the production/
  persistence of one (Section 2) — fix: either implement a minimal file/DB-backed anchor writer, or
  rephrase every claim about "tamper-evident" to make clear the anchor is a deployment responsibility.
- Unbounded nonce-set growth under sustained legitimate traffic (Section 3) — fix: evict nonces whose
  timestamp has aged past the TTL.
- `demo/app.py` states DeBERTa was never run, which is now false (Section 11) — fix: update that one line.
- 8 paired-bootstrap comparisons reported with no multiple-comparisons correction (Section 10) — fix: add
  a sentence and, optionally, a Holm-corrected alternative reading.
- Only one transformer baseline configuration was tried (Section 7) — fix: at minimum, run
  `deberta-v3-base` at the same settings to show the comparison is not an artefact of picking the smallest
  model.
- LOBO window/augmentation configuration was selected after seeing the LOBO results it is reported on
  (Section 5) — fix: a nested, nothing-touches-the-final-test-fold config search, even a coarse one.

## E. Minor Issues

- No cross-benchmark near-duplicate check between BIPIA/InjecAgent/AgentDojo documents or templates
  (Section 4).
- No concurrency test or stated single-writer assumption for `ProvenanceAuthority` (Section 3).
- Three different, individually-documented-but-never-unified Python environments across the project's own
  history (Section 12).
- `evaluation/data/agentdojo/` (v1-era, different from `pid_v2/data/agentdojo_ipi.jsonl`) could confuse a
  reader who opens the wrong one (Section 1).
- The LLM-judge baseline is scored at a fixed 0.5 threshold while every other system in the same table
  uses a calibrated 1%-FPR threshold (Section 7).

## F. Claims the Paper CAN and CANNOT Make

**CAN make, each with its source**: zero forgeries across a 3000-attempt, 6-category campaign
(`results/e2e_summary.json`); the window detector beats the project's own v1 detector and most lightweight
baselines on 3 of 4 protocols (`report_v3/tables/wp2_baselines.md`, `main_results_ours.md`); a document-
level baseline beats the window detector on AgentDojo specifically (same tables); a 67x-387x single-
thread-CPU latency advantage over one fine-tuned DeBERTa-v3-small configuration, on fingerprint-verified
identical data (`report_v3/tables/deberta_latency.md`, this audit's own independent recomputation,
Section 6); a black-box score-oracle attacker evades the large majority (point estimate 92.7%, 95% CI
roughly 80-98% given n=41) of the detector's own initial detections on one held-out fold
(`results/wp4/adaptive_results.json`, Section 8); the detector misses the large majority (78-94%) of
three specific semantically-stealthy attack categories at a 1%-FPR operating point
(`results/r2_detailed.json`).

**CANNOT make**: equal-or-better AUROC than the DeBERTa baseline (the paired bootstrap shows the opposite,
Section 6/this session's earlier work); "8,000x faster than PromptArmor" (Section 6 — wrong by ~26x, and
even the corrected ~308x compares against a different benchmark under different hardware, per
`PROJECT_REPORT.md` section 1's own caveat that LLM-guardrail latencies are literature-reported, not
locally measured); any claim about attack success rate, task outcome, or agent behaviour under injection
(Section 9 — nothing in the project measures this); any claim that the hash-chain anchoring is
"implemented" rather than "the verification half of a mechanism whose anchor-production half is a
deployment responsibility" (Section 2); any claim of adversarial robustness (Section 8 shows the opposite
for a score-oracle adversary); any claim that dataset licensing has been cleared for BIPIA/InjecAgent/
AgentDojo's exact terms (Section 4 — two of three are UNKNOWN pending a LICENSE-file read, and Alpaca's
non-commercial restriction is a live concern for any future artefact that persists augmented training
data).

## G. Experiments Ranked by Value per Unit Effort

Effort estimates are this audit's own rough judgement calls (**INFERRED**, not measured), based on what
each task requires relative to infrastructure already in this repository (e.g. the DeBERTa pipeline
already exists, so adding a config is cheap; an agent harness does not exist at all, so it is expensive).

| # | Experiment | Value | Effort (hours, rough) | Why this estimate |
|---|---|---|---|---|
| 1 | Fix `PROJECT_REPORT.md`'s "8,000x" line | high | <1 | one-line text edit, number already recomputed by this audit |
| 2 | Run the already-scaffolded ProtectAI zero-shot baseline | high | 2-4 | flip one flag, zero-shot inference only, notebook already has the code path |
| 3 | Update `demo/app.py`'s stale "DeBERTa not run" line | medium | <1 | one-line text edit |
| 4 | Add nonce eviction tied to TTL | medium | 2-4 | small, self-contained code change plus a test |
| 5 | Run one additional transformer size/config (e.g. `deberta-v3-base`) on the same fingerprinted splits | high | 6-12 | pipeline exists end-to-end; mostly GPU-training wall-clock time, not engineering time |
| 6 | A minimal end-to-end agent-harness evaluation (tens of episodes, one open-source agent framework, with/without the defence) | very high for workshop/main-track, low for course project | 20-40 | no existing code for this; new integration work plus run time |
| 7 | Nested LOBO-within-LOBO config search to quantify the config-selection optimism (Section 5) | medium | 8-16 | requires restructuring the LOBO loop to hold out a validation fold from the final test fold |
| 8 | Direct LICENSE-file check for BIPIA/InjecAgent/AgentDojo's main repos | medium (removes 2 UNKNOWNs) | <1 each | three web/GitHub lookups |
| 9 | Independent from-scratch re-implementation of `grouped_bootstrap`/`oracle_tpr_at_fpr` (not done in this audit) | medium | 3-6 | mechanical but currently a gap in this audit's own coverage |
| 10 | Holm-corrected re-reading of the 8 paired-bootstrap comparisons | low-medium | <1 | arithmetic on numbers already computed |

## H. Three Simulated Reviews

**Harsh reviewer.** *Strengths*: the crypto layer is solid and well-tested; the honesty about negative
results (AgentDojo loss, adversarial evasion, stealthy-category misses) is better than most papers at any
tier. *Weaknesses*: this is a detector-score paper wearing an agent-security paper's abstract — nothing is
ever measured against a real LLM doing a real task, so every "defence" claim is one inferential step
removed from what the introduction implies it prevents; the transformer comparison is one model, one size,
two epochs, which is a strawman by main-track standards; I found an arithmetic error in the headline
latency claim within five minutes of checking it myself. *Questions*: what happens when this detector
faces a *task-aware* adaptive attacker, not just a score-oracle one? Why was DeBERTa-base never tried?
*Recommendation*: reject for main-track; revise-and-resubmit for workshop, conditional on an end-to-end
result and the corrected latency claim.

**Neutral reviewer.** *Strengths*: clear threat model, a genuinely fair and carefully-fingerprinted
baseline comparison, a reproducible claim-verification pipeline that is unusual to see at all. *Weaknesses*:
the scope is narrower than the framing suggests (detector-score-level, not agent-level); one baseline
family (transformers) is underexplored; a couple of latency/arithmetic claims need checking (one was
found wrong by this audit). *Questions*: can the authors quantify the config-selection optimism rather
than just disclosing it qualitatively? Is the 92.7% adaptive-evasion figure stable across more than one
fold? *Recommendation*: accept with minor revisions for a workshop, after the latency-claim fix and at
least one more baseline configuration.

**Supportive reviewer.** *Strengths*: a complete, working system (not just a detector) with a real
cryptographic component that is correctly implemented and stress-tested (3000/3000 forgeries blocked);
unusually rigorous self-auditing practice (a maintained changelog of self-found errors, a registry-based
number verifier); honest and specific framing of the latency-for-accuracy trade-off against the strongest
baseline tried. *Weaknesses*: scope is appropriately modest for the claims actually made, but the paper
should say "modest" more clearly in its own framing so a reader does not expect agent-level guarantees.
*Questions*: would the authors consider positioning this explicitly as a systems/engineering contribution
(cheap, deployable, provenance-plus-detector architecture) rather than competing on pure detection
accuracy, where it is not the strongest entry? *Recommendation*: accept for a workshop or course
showcase as-is; encourage a follow-up paper for the end-to-end result.

## I. Prioritised Checklist (max 20)

1. Fix `PROJECT_REPORT.md`'s "8,000x" latency claim (recompute: ≈308x, and re-check against the actual
   PromptArmor paper, not just the number already quoted in this repo).
2. Update `demo/app.py`'s stale "DeBERTa not run" line.
3. Run the already-scaffolded ProtectAI zero-shot baseline (`RUN_ZEROSHOT = True`).
4. Check the actual LICENSE files for BIPIA, InjecAgent, and AgentDojo's main repository (2 of 3 are
   UNKNOWN per this audit).
5. Add a one-sentence multiple-comparisons caveat to the paired-bootstrap results.
6. Add nonce eviction tied to TTL in `crypto_v2/provenance.py`.
7. State (or implement) the single-writer / concurrency assumption for `ProvenanceAuthority`.
8. Run at least one additional transformer configuration (e.g. `deberta-v3-base`) on the same
   fingerprinted splits.
9. Decide and document a single, unified reproducibility environment (currently three, undocumented as
   one list).
10. Quantify, rather than only disclose, the LOBO config-selection optimism (nested search).
11. Scope the Alpaca-licence restriction explicitly if any future change persists augmented training data
    to disk.
12. Verify the PromptArmor/ATTN-Defense literature numbers directly against their papers, not just
    against this repo's own prior transcription.
13. For a workshop/main-track submission: design and run a minimal end-to-end agent-level evaluation.
14. Clarify in the abstract/introduction that every "attack success"/"recall" number is a detector-score
    metric, not an agent-behaviour outcome, before a reader can mistake one for the other.
15. Resolve the `evaluation/data/agentdojo/` vs. `pid_v2/data/agentdojo_ipi.jsonl` naming collision (rename
    or delete the legacy one, or add a README pointer) to prevent a future reader opening the wrong file.
16. Add a root-level pointer (or update `prompt_injection_defense/README.md`, not read in depth by this
    audit) directing a new reader to `pid_v2/` as current and the top-level loose files/folders as legacy.
17. Independently re-implement `grouped_bootstrap`/`oracle_tpr_at_fpr` from their mathematical definitions
    as a second check on `metrics_v3.py` (this audit's own coverage gap, Section 6).
18. Re-check near-duplicate overlap across (not just within) BIPIA/InjecAgent/AgentDojo.
19. Decide whether to anchor the hash chain for real (implement persistence) or rephrase every
    "tamper-evident" claim to name anchoring as a deployment responsibility.
20. Pin a single `requirements.txt` with exact versions for whichever environment produces the numbers a
    reader is meant to reproduce.

## J. Appendix

**Recomputed numbers** (full table and script: `audit_v4/scripts/recompute_sample.py`, Section 6):

| Project value | My value | Match |
|---|---|---|
| 0.80265417 (AUROC) | 0.80265417 | YES |
| 0.0100 (realised FPR) | 0.0100 | YES |
| 0.0000 (recall) | 0.0000 | YES |
| 0.124559 (Wilson CI bound) | 0.124559 | YES |
| 0.066271 (paired AUROC diff) | 0.066271 | YES |
| 8,000x (PromptArmor ratio) | 307.7x | **NO** |
| 66.79x / 122.09x / 195.40x / 386.51x (4 latency ratios) | identical | YES |

**Tests run and outcomes** (Section 12): `test_crypto.py` 13/13 PASS; `test_crypto_extra.py` 10/10 PASS;
`test_v1_defects.py` exit 0 (demonstration script, no pass/fail by design); `test_seed_fingerprint.py`
3/3 PASS; `test_verify_report_regression.py` 3/3 PASS; `report_v3/make_report_tables.py` re-ran cleanly
(26 tables); `report_v3/verify_report.py` re-ran cleanly (CHECK 1: 18/18 OK; CHECK 2: 335/335 traced;
exit 0). No test failed or was skipped in this environment; pytest is not installed, all files run via
their own direct function-collecting runners.

**Items marked UNKNOWN by this audit**: BIPIA main-repo exact licence (claimed MIT in this project's own
code comment, not independently confirmed against the upstream LICENSE file); InjecAgent main-repo exact
licence (same caveat); AgentDojo (`ethz-spylab/agentdojo`) main-repo exact licence (a sibling repo is
confirmed MIT, the main repo's own LICENSE file was not read); `pid_v2/requirements.txt`'s exact contents;
`prompt_injection_defense/README.md`'s content and whether it orients a new reader correctly; whether
`C=4.0`/`pos_overlap=0.5` were tuned by any undocumented process; the PromptArmor and ATTN-Defense papers'
actual reported numbers (only this repo's own transcription of them was checked, not the source papers);
Dolly/OASST licences (stated from this audit's general knowledge, not re-verified by a fresh source check
in this session).
