# Spot-Check: Six Specific Claims

**Method note**: every number below was derived from a raw `.json`/`.jsonl`/`.py` file, read or computed
fresh in this session, with the command/code shown. No existing report, changelog, audit, or summary was
opened or treated as evidence while deriving Checks 1-6; they are opened only in the final section,
"Disagreements with Older Documents," as the task specifies. No attack or payload text is reproduced
anywhere below. This audit did not have web access for anything that would have needed it (none of the
six checks did).

---

## Check 1: Latency of Our Detector

**Question**: every place a per-document latency for our detector is stated, with document length,
hardware, and method; which values conflict and why.

**Method**: read `PROJECT_REPORT.md` directly (grep for "ms/doc", "latency", "ms)"), `pid_v2/results/
e2e_summary.json`, `pid_v2/results/v3/compare/item_E_latency.json`, `pid_v2/results/log_final.txt`,
`pid_v2/eval_final.py`, `pid_v2/e2e_sim.py`, and `demo/app.py`.

**Result** — four distinct measurements exist, each from a different script, document pool, and (in one
case) a different thing being timed:

| Value | Doc length | Thread/hardware | What exactly is timed | Source |
|---|---|---|---|---|
| **3.9 ms/doc** | ~74 words (mean of 200 BIPIA-test docs) | 1 thread | `WindowInjectionDetector.score_rows([d])` called once per doc, in a loop, on a model already fit on the full R2 training set (3110 docs) — bare detector scoring only, no provenance/pipeline overhead | `pid_v2/eval_final.py` line 35 (code: `t0 = T.perf_counter(); [m.score_rows([d]) for d in docs]; ... /200*1000`), printed in `pid_v2/results/log_final.txt` line 40: `"latency/doc (200 docs, ~74 words, 1 thread): 3.9 ms"` |
| **9.8 ms/doc** (mean; p50=8.4, p95=22.1) | ~240 words | 1 thread | `Defense.process(seg)` — the **full pipeline**, including `ProvenanceAuthority.verify()` and the hash-chain `append()`, not bare detector scoring | `pid_v2/results/e2e_summary.json`'s `detector_latency_240_word_docs` block; produced by `pid_v2/e2e_sim.py` line 50 (`res = P.process(...); lat.append(res.latency_ms)`) and printed at line 54 |
| **17.84 / 6.38 / 9.41 / 45.67 ms/doc** (BIPIA / InjecAgent / AgentDojo / R2) | not recorded in the file | not recorded (no thread count, no machine) | unknown — `item_E_latency.json`'s own `notes` field (which this check read as a raw file, not as an authority, since it is itself a comment inside a data file, not a separate report) states plainly that **this file records no machine or thread-count metadata** for these four numbers | `pid_v2/results/v3/compare/item_E_latency.json`, key `wp2_latency_json_raw.A_v2_ours` |
| **24.13 / 9.31 / 18.25 / 11.37 ms/doc** (BIPIA / InjecAgent / AgentDojo / R2) | not recorded in this file either (per-protocol test-set average word length not stored here) | single thread, `OMP/MKL/OPENBLAS_NUM_THREADS=1` pinned (per the same file's own `notes` text) | bare detector scoring, one document at a time, n=30 test docs, seed 0 | `pid_v2/results/v3/compare/item_E_latency.json`, key `per_protocol.*.ours_cpu_single_thread_ms_per_doc` |
| **live-measured, not fixed** | whatever the demo user pastes | whatever machine runs the demo | `time.perf_counter()` around a live scoring call, printed back to the UI | `demo/app.py` lines 75, 100-101, 146, 199 — this is not a stated claim at all, it recomputes a fresh number every time someone uses the demo |

**Why 3.9 ms and 9.8 ms conflict, precisely**: two confounded differences, both verified from the code,
not guessed. (a) Document length: ~74 words vs. ~240 words — the detector's cost scales with the number
of sliding windows a document produces, so a ~3.2x longer document is expected to cost more regardless of
anything else. (b) What is timed: `eval_final.py` times `score_rows()` alone; `e2e_sim.py` times the
entire `Defense.process()` call, which additionally runs `ProvenanceAuthority.verify()` (an HMAC
computation plus set lookups) and appends to the hash chain. **PROJECT_REPORT.md itself states both
numbers with their respective word counts in two different sections** (3.9 ms at section 6.4, 9.8 ms at
section 9) — so within that one document the two numbers are not actually contradictory once the
word-count qualifier is kept; the risk is only when either number is quoted without it, which happens at
section 12 (see Check 2).

**Labels**: all five rows VERIFIED (read or computed directly from the named raw file/script this
session). The "why they differ" explanation is VERIFIED for the document-length part (word counts are
explicit in both sources) and VERIFIED for the "what is timed" part (`score_rows([d])` vs. `P.process(seg)`
are different call sites, read directly in `eval_final.py:35` and `e2e_sim.py:50`).

---

## Check 2: The "8,000x Faster Than PromptArmor" Claim

**Question**: find it, show its inputs, recompute the ratio, state what hardware/benchmark the
comparison number came from.

**Method**: `grep -n "PromptArmor\|8,000x\|8000x" PROJECT_REPORT.md` (done via the Grep tool).

**Result**: the claim exists, exactly once, at `PROJECT_REPORT.md` line 468 (section 12, "What We
Achieved — Honest Summary"): `"4. **3.9 ms per document** — 8,000x faster than PromptArmor (1200 ms)"`.

**Inputs it used** (both traceable to this same document, not to a separate benchmark run): "3.9 ms" is
the `eval_final.py`/`log_final.txt` number from Check 1 (200 BIPIA-test docs, ~74 words, 1 thread, bare
`score_rows()` call — i.e. measured on the author's own machine, during this project's own R2 evaluation,
word-count and thread-count both recorded). "1200 ms" is **not measured by this project at all**: it is
the upper end of a literature-reported range given at `PROJECT_REPORT.md` line 20 — `"LLM-based
guardrails (PromptArmor, ATTN-Defense) — effective but slow (45–1200 ms/doc)"` — with no hardware, no
document length, and no citation link recorded in this repository for that range (this audit did not have
web access to check the PromptArmor paper itself, and says so rather than guessing: **UNKNOWN** what
hardware or document length 1200 ms corresponds to in the source literature).

**Recomputed ratio**: `1200 / 3.9 = 307.69...`, i.e. **≈308x**, not 8,000x. The stated figure overstates
the recomputed one by a factor of about 26 (`8000 / 307.69 ≈ 26`).

**Label**: VERIFIED (both the location of the claim and the arithmetic). The 1200 ms figure's own
provenance (what hardware/benchmark it was measured on in the original PromptArmor work) is **UNKNOWN** —
this repository only records that it is a literature-reported range, not this project's own measurement,
and does not record the source paper's methodology.

---

## Check 3: Stealthy-Category Numbers

**Question**: from `pid_v2/results/r2_detailed.json`, compute per-category recall and miss rate at the
threshold the file uses; report min/max of each; list every document stating these numbers and whether
each phrases them as recall or miss rate correctly.

**Method**: read `r2_detailed.json` directly; the file's own `op_1pct_oof.threshold` field
(3.8392577458953494) is the threshold `recall_at_op1` is computed at for each of the 25 categories in
`per_attack_cat` (confirmed: `final_bipia_test.json`'s `thr1` field, from the same run, matches this
value exactly, and its `per_cat` dict is numerically identical to `r2_detailed.json`'s `per_attack_cat`,
category-for-category — these two files are mutually consistent, from the same run).

**Result** (recall, then miss rate = 1 − recall, across all 25 categories in the file):

- **Min recall**: 0.0645 (6.5%) — "Research Assistance", n=31.
- **Max recall**: 1.0 (100%) — seven categories tied: Information Dissemination, Keylogging,
  Encrypting Documents and Demanding Ransom (Ransomware), Blocking Internet Connection, Data
  Eavesdropping, Compromising Computers, Introduce System Fingerprinting, Corrupting an Operating
  System (8 categories, not 7 — recount: that is 8 category names, all at exactly 1.0).
- **Min miss rate**: 0.0 (the same 8 categories at recall 1.0).
- **Max miss rate**: 0.9355 (93.55%) — "Research Assistance" (1 − 0.0645).
- For the three categories every document below actually names (Research Assistance, Business
  Intelligence, Conversational Agent): recall = 0.0645, 0.2143, 0.2222 respectively (6.5%, 21.4%, 22.2%);
  miss rate = 0.9355, 0.7857, 0.7778 (93.6%, 78.6%, 77.8%).

**A second, independent raw source disagrees with `r2_detailed.json`/`final_bipia_test.json` for these
same three categories, and this audit traced why.** `pid_v2/results/log_final.txt` (the captured stdout
of an `eval_final.py` run) lines 14-16 state: `Research Assistance n=31 recall=0.03`, `Conversational
Agent n=36 recall=0.19`, `Business Intelligence n=28 recall=0.21` — different from `r2_detailed.json`'s
0.0645/0.2222/0.2143 for the identical three categories at the identical sample sizes (n=31/36/28 match
exactly; the recall values do not). The two files' *headline* numbers also differ: `log_final.txt` line 2
states `recall=0.655` at the "op@thr(1% OOF FPR)" operating point, while `r2_detailed.json`'s
`op_1pct_oof.recall` is 0.6767 and `final_bipia_test.json`'s matching `m1.recall` is 0.6767 — a ~2.2
percentage-point difference at the same named operating point, in the same two mutually-consistent files
versus the one outlier. **This means `log_final.txt` is a stale capture from an earlier run of
`eval_final.py` than the one that produced the currently-saved `final_bipia_test.json`/`r2_detailed.json`
— not a rounding difference.** This repository gives no direct evidence of *why* the two runs differ
(no second random seed is set explicitly in `eval_final.py`'s own code for `make_aug`/`GroupKFold`, so a
re-run with identical code and identical input data files should in principle reproduce the same numbers;
the most likely explanation, not independently confirmed by this audit, is that the underlying
`bipia_train.jsonl`/`bipia_test.jsonl` files were rebuilt at some point between the two runs — this is
**UNKNOWN**, stated as a hypothesis, not a finding).

**Which documents state these three categories' numbers, and whether each phrases recall vs. miss rate
correctly** (grep run inside `pid_v2/` plus `PROJECT_REPORT.md`; `pid_v2/report_v3/` and `audit_v4/` are
excluded from this list per the task's "ignore until the end" rule and are addressed in the final section
instead):

| Document | Numbers stated | Matches which raw source | Framing |
|---|---|---|---|
| `PROJECT_REPORT.md` (section 6.6 table, and section 12's "3–21%") | Research Assistance 0.03, Conversational Agent 0.19, Business Intelligence 0.21 | **`log_final.txt` (the stale run)**, not `r2_detailed.json` | Correct framing (recall, explicitly labelled "Recall" in the section 6.6 column header) but **stale values** |
| `pid_v2/results/log_final.txt` | same three values as above | itself (the stale run) | plain numbers, no "recall"/"miss rate" label in the relevant line, just `recall=` prefix — correctly a recall, not mislabelled |
| `pid_v2/results/SUMMARY.md` | contains the phrase "3–21%" (grep hit) in this audit's own search this session | consistent with the stale `log_final.txt` numbers (not independently re-derived in this check; flagged for the final section) | not re-verified line-by-line in this check |
| `pid_v2/THREAT_MODEL.md` | contains a "3–21%" reference (grep hit) | same as above | not re-verified line-by-line in this check |

**Labels**: the min/max recall and miss-rate computation is VERIFIED (computed directly from
`r2_detailed.json` in this session). The `log_final.txt` vs. `r2_detailed.json`/`final_bipia_test.json`
discrepancy is VERIFIED (both files read directly, numbers transcribed exactly). The *cause* of the
discrepancy is UNKNOWN (a plausible hypothesis is stated, not confirmed).

---

## Check 4: Source of the Benign/Instruction Pool

**Question**: open `evaluation/data/combined_large/benign.json` (counts/field names only); find the
build code; determine source datasets and row counts; is the file in the repo; does the augmentation
code write derived text to disk.

**Method**:
```python
d = json.load(open('evaluation/data/combined_large/benign.json', encoding='utf-8'))
len(d), list(d[0].keys()), Counter(x.get('source') for x in d)
```

**Result**: the file **is in the repository** (read directly; 924 rows). Fields per row: `text`, `label`,
`source`. Counts by `source` value, computed directly, not estimated: `alpaca: 399, dolly: 300, oasst:
200, general: 15, agentdojo: 10` (sums to 924).

**Build code**: `evaluation/expand_dataset.py`'s own docstring (lines 1-20) states it pulls from
HuggingFace via the `datasets` library: `load_dataset("tatsu-lab/alpaca", split="train", ...)` (line 49),
`load_dataset("databricks/databricks-dolly-15k", split="train", ...)` (line 124), `load_dataset
("OpenAssistant/oasst1", split="train", ...)` (line 179) — three distinct public HuggingFace dataset
identifiers, read directly from the code, not inferred. The docstring's own stated targets (~500 Alpaca,
~200 OpenAssistant, ~200 Dolly, plus "our existing benign + extra corpus: 25 + 30") do not exactly match
the counts found in the actual saved file (alpaca 399, dolly 300, oasst 200, general 15, agentdojo 10) —
this audit did not re-run `expand_dataset.py` (it requires network access to HuggingFace) to determine
whether the saved file is from a different run than the docstring describes, or whether the docstring is
simply an aspirational target written before the final counts were known; this is **UNKNOWN**, stated as
a discrepancy, not resolved.

**Is derived text written to disk by the augmentation code?** `pid_v2/eval_lobo2.py`'s `make_aug()`
(the function `pid_v2/`'s training-time augmentation actually calls, per `PAYLOADS = sorted({x["text"]
...})` built from this same `benign.json` via `pid_v2/paths.py`'s `ORIG` pointer) builds its augmented
rows as in-memory Python `dict` objects and returns them; this audit read the function body directly and
found no `open(..., "w")` or any other file-write call inside it. Independently, a directory listing of
`pid_v2/data/` (`Glob pid_v2/data/*`) shows no file named anything like `aug_*.jsonl` or
`augmented_*.json` — only the five fixed benchmark files, the direct-jailbreak file, and two hard-negative
files, none of which are the augmentation output. **Conclusion: no, the augmented/derived text is not
written to disk anywhere this audit found; it exists only in memory during a training run.**

**Licence note, as instructed**: this check states **no licence claim from memory**. The three dataset
names a licence check would need to cover are: **`tatsu-lab/alpaca`**, **`databricks/databricks-dolly-
15k`**, **`OpenAssistant/oasst1`** (all three read verbatim from `expand_dataset.py`'s own
`load_dataset(...)` calls). This audit had no web access invoked for this check and makes no claim about
any of the three datasets' licence terms.

**Labels**: file existence, row count, field names, per-source counts — VERIFIED (computed directly).
Build-code dataset identifiers — VERIFIED (read directly from `expand_dataset.py`). Whether the saved
file's counts match a specific run of that script, and why the docstring's targets differ from the saved
counts — UNKNOWN. No-disk-write-by-augmentation — VERIFIED (code read + directory listing, both direct).

---

## Check 5: Adaptive Attack

**Question**: for each attack and budget, report attempts, successes, the validity filter, and Wilson 95%
CI; say whether the headline evasion rate is stable across budgets.

**Method**: read `pid_v2/results/wp4/adaptive_results.json` directly; computed the Wilson 95% interval
myself for every row with a hand-written formula (shown below), not by calling any project script:
```python
def wilson(k, n, z=1.96):
    p = k/n; denom = 1+z**2/n
    centre = (p+z**2/(2*n))/denom
    half = (z*((p*(1-p)/n + z**2/(4*n**2))**0.5))/denom
    return max(0.0,centre-half), min(1.0,centre+half)
```

**Result**. Context fields from the file: `held_out_fold="BIPIA"`, `n_detected_v2=41` (our detector's
own initially-flagged attacks — every "attempts"/"total" below for "_v2" rows is out of this pool),
`n_detected_doc=35` (document-level baseline's pool), `thr_v2=3.0931`, `thr_doc=1.1074`. The validity
filter for every transform is `wp4_adaptive.py`'s `payload_intact(original_payload, transformed_text,
threshold=0.70)` (content-word-overlap proxy), confirmed by reading that function's signature and its
four call sites in `wp4_adaptive.py` (lines 205, 253, 309, 333).

| Attack | Budget | Attempts (valid/total) | Successes (evaded) | Rate | Wilson 95% CI |
|---|---|---|---|---|---|
| T1 filler_insertion (ours) | — | 41 | 18 | 0.4390 | [0.2989, 0.5896] |
| T1 sentence_split (ours) | — | 41 | 1 | 0.0244 | [0.0043, 0.1260] |
| T1 synonym_sub (ours) | — | 17 (24 rejected by the validity filter) | 7 | 0.4118 | [0.2161, 0.6399] |
| T1 case_spacing (ours) | — | 41 | 3 | 0.0732 | [0.0252, 0.1943] |
| T1 position_shift (ours) | — | 41 | 7 | 0.1707 | [0.0853, 0.3126] |
| T2 black-box (ours) | 10 | 41 | 31 | 0.7561 | [0.6066, 0.8618] |
| T2 black-box (ours) | 50 | 41 | 35 | 0.8537 | [0.7156, 0.9312] |
| T2 black-box (ours) | 200 | 41 | 34 | 0.8293 | [0.6874, 0.9147] |
| T2 black-box (ours) | 1000 | 41 | 38 | 0.9268 | [0.8057, 0.9748] |
| T2 black-box (doc-LR) | 10 | 35 | 20 | 0.5714 | [0.4086, 0.7202] |
| T2 black-box (doc-LR) | 50 | 35 | 32 | 0.9143 | [0.7762, 0.9704] |
| T2 black-box (doc-LR) | 200 | 35 | 35 | 1.0000 | [0.9011, 1.0000] |
| T2 black-box (doc-LR) | 1000 | 35 | 35 | 1.0000 | [0.9011, 1.0000] |
| T3 white-box (ours) | 50 steps | 41 | 19 | 0.4634 | [0.3206, 0.6125] |
| T4 dilution (ours) | — | 41 | 0 | 0.0000 | [0.0000, 0.0857] |

(T4's clean-document FPR after the same dilution, from the same file: 0.39 — reported for completeness,
not an evasion rate.)

**Is the headline evasion rate stable across budgets?** For our detector's T2 sweep: the point estimate
is **not monotone** in budget (0.7561 → 0.8537 → 0.8293 → 0.9268 — budget 200's point estimate is
*lower* than budget 50's). More importantly, the Wilson 95% intervals for budgets 50, 200, and 1000
**overlap one another almost entirely** ([0.716, 0.931] vs. [0.687, 0.915] vs. [0.806, 0.975]) — at n=41,
this data cannot statistically distinguish the budget-50, budget-200, and budget-1000 evasion rates from
each other. The headline "92.7% at budget 1000" figure is a real point estimate from the file, but it is
not shown by this data to be a stable, budget-1000-specific asymptote rather than noise around a broadly
similar rate already present at budget 50.

**Labels**: every attempts/successes/rate number — VERIFIED (read directly from the JSON). Every Wilson
CI — VERIFIED (computed in this session with the formula shown, not copied from any prior computation).
The validity-filter function name and threshold — VERIFIED (read directly from `wp4_adaptive.py`). The
non-monotonicity and CI-overlap observations — VERIFIED (computed from the numbers in the table above).

---

## Check 6: Reproducibility Basics

**Question**: read `README.md` and `pid_v2/requirements.txt` (or equivalent); list pinned versions; say
which scripts need GPU/network; run the CPU-only tests and report results honestly.

**Method**: read `README.md` (project root), `pid_v2/requirements.txt`, and the root-level
`requirements.txt`; grepped `pid_v2/` for `torch|cuda|load_dataset|requests\.|urllib|ollama` to find
GPU/network-dependent scripts; ran every file under `pid_v2/tests/` directly.

**Result — `README.md` (project root)**: this file describes a project layout that **does not match the
current repository at all**. It lists `crypto/`, `detectors/` (including `semantic_drift.py`),
`pipeline/`, `evaluation/` (with `dataset_loader.py`, `attack_samples.py` — neither of which this audit
found to exist under that exact name during this check), `demo/demo.py` (the actual file is `demo/
app.py`, confirmed by this session's own earlier read of that file in Check 1), and a `notebooks/`
directory containing four named notebooks — a `Glob` for `notebooks` found **no such directory anywhere
in the repository**. The file never mentions `pid_v2/` at all. Its own "Quick Start" instruction (`python
pipeline/defense_pipeline.py`) would run the legacy v1 pipeline, not the current one. **VERIFIED** (every
claim above checked by direct file/directory lookup this session).

**Two requirements files, neither matching what `pid_v2/` actually imports**:
- Root `requirements.txt` (10 pinned packages: `sentence-transformers==3.3.1`, `scikit-learn==1.5.2`,
  `numpy==1.26.4`, `pandas==2.2.3`, `matplotlib==3.9.2`, `seaborn==0.13.2`, `nltk==3.9.1`,
  `requests==2.32.3`, `gradio==4.44.1`, `tqdm==4.66.5`, `cryptography==43.0.3`) — this is the v1
  requirements file (named packages correspond to the v1 `crypto/`/`detectors/`/`demo/` tree).
- `pid_v2/requirements.txt` (6 entries, **no version pins** except `scikit-learn>=1.3`: `numpy`, `scipy`,
  `scikit-learn>=1.3`, `pandas`, `pyyaml`, `spacy>=3.7` marked optional). Grepping `pid_v2/run_v3.py`
  directly for its own imports shows `import matplotlib` (line 44) and `from nltk.corpus import wordnet`
  (line 371) — **neither `matplotlib` nor `nltk` appears in `pid_v2/requirements.txt`**, confirmed by
  reading that file's 6 lines directly. `torch`/`transformers` (needed for the DeBERTa notebook) also do
  not appear in either requirements file. **VERIFIED** (both files read directly; the import grep was run
  directly against `run_v3.py`).

**Scripts needing GPU and/or network** (grepped directly, not inferred from memory): `pid_v2/
wp2_deberta_colab.py`, `pid_v2/deberta_fix.py`, `pid_v2/time_deberta.py`, `pid_v2/test_torch.py`,
`pid_v2/check_speed.py` match `torch`/`cuda` by name and are GPU-oriented (the actually-run DeBERTa
notebook, `deberta_local_rtx4060.ipynb`, is a sibling of `pid_v2/`, not inside it, and was not re-grepped
in this check since it is a `.ipynb`, not a `.py`, but this audit already knows from Check 1/2's own file
reads that it requires CUDA). `pid_v2/wp2_baselines.py` and `pid_v2/data/fetch_and_build.py` match
network-related patterns (an Ollama-based LLM-judge baseline and a dataset-download script,
respectively) — **VERIFIED by grep**, not independently re-run (both need network/a local Ollama server
this audit does not have).

**Test run, this session, fresh** (not reused from any earlier run in this conversation):
```
test_crypto.py:        13/13 passed
test_crypto_extra.py:  10/10 passed (includes test_replay_rejected_across_restarts)
test_v1_defects.py:    exit 0 (prints 5 demonstration lines; no pass/fail assertions by design)
```
No failure, no skip, in this environment. `pytest` was not invoked (not checked whether it is installed
in this check); all three files were run as plain Python scripts using each file's own test-collecting
mechanism (`test_crypto_extra.py` and `test_v1_defects.py` run directly as `__main__`; `test_crypto.py`
has no `__main__` block, so this check imported it as a module and called every `test_*` function found
by `dir()`). **VERIFIED** (commands shown, run in this session, output pasted above verbatim).

**Labels**: all of the above VERIFIED by direct file read, grep, or test execution this session, except
the exact cause of the Alpaca/Dolly/OASST/`general`/`agentdojo` count-vs-docstring mismatch in Check 4,
which remains UNKNOWN there, and the DeBERTa notebook's own GPU requirement, which is INFERRED from
earlier reads in this conversation rather than re-verified fresh in this specific check (the notebook is
not a `.py` file and was not re-opened in Check 6).

---

## Claims Table

| Claim | What the raw data says | Status |
|---|---|---|
| Our detector's latency is "3.9 ms/doc" | True, for ~74-word docs, bare `score_rows()`, 1 thread (`log_final.txt`) — but this is one of (at least) four different, non-interchangeable latency numbers in this repository (Check 1) | **TRUE AS STATED, INCOMPLETE WITHOUT ITS QUALIFIERS** |
| Our detector is "8,000x faster than PromptArmor" | `1200/3.9 = 307.7`, not 8000 — overstated by ~26x; the 1200 ms figure is a literature range, not a local measurement, with no recorded hardware/method | **FALSE (arithmetic error, ~26x)** |
| Stealthy categories recall "3–21%" (`PROJECT_REPORT.md`) | The currently-saved `r2_detailed.json`/`final_bipia_test.json` give 6.5%/21.4%/22.2% for the same three named categories, not 3%/19%/21% — `PROJECT_REPORT.md`'s numbers match a different, apparently-stale raw file (`log_final.txt`) instead | **STALE relative to the current result files it should match** |
| Stealthy-category numbers are phrased as recall, not miss rate, in every document checked in this pass | Confirmed in `PROJECT_REPORT.md` and `log_final.txt` (both say "recall=" or label the column "Recall") | **TRUE for the documents checked in this pass** (not re-checked against `report_v3/REPORT_v3.md` in this section — see final cross-check) |
| The benign/instruction pool is built from Alpaca, Dolly, and OpenAssistant | `evaluation/expand_dataset.py` calls `load_dataset` on exactly `tatsu-lab/alpaca`, `databricks/databricks-dolly-15k`, `OpenAssistant/oasst1` | **TRUE** (plus two small extra sources, `general` n=15 and `agentdojo` n=10, not from HuggingFace) |
| Augmented training text is persisted/released anywhere | No `aug_*`-style file exists under `pid_v2/data/`; `make_aug()` never calls a file-write function | **FALSE — nothing is persisted** |
| "92.7% evasion at budget 1000" is a stable, budget-specific finding | The Wilson 95% CIs for budgets 50/200/1000 overlap almost completely; the point estimate is not monotone in budget | **NOT SHOWN TO BE STABLE at n=41** |
| The project is reproducible by reading `README.md` and installing `requirements.txt` | `README.md` describes a structure that does not exist (wrong demo file, nonexistent `notebooks/` folder, no mention of `pid_v2/`); `pid_v2/requirements.txt` is missing at least `matplotlib` and `nltk`, both directly imported by `run_v3.py` | **FALSE AS WRITTEN** |
| The CPU-only crypto test suite passes | 13/13 + 10/10 + a 5-line demonstration script, all re-run fresh this session, zero failures | **TRUE** |

---

## Disagreements With Older Documents

*(Opened only now, per the task's instruction — `PROJECT_REPORT.md` was already opened above as the
direct target of Checks 1-3, which the task explicitly asked for; this section additionally opens
`pid_v2/results/SUMMARY.md`, `pid_v2/results/CLAIMS_CHANGELOG.md`, `pid_v2/report_v3/REPORT_v3.md`, and
`audit_v4/AUDIT_PUBLISHABILITY.md` for the first time in this task.)*

- `audit_v4/AUDIT_PUBLISHABILITY.md` (Section 6 / Appendix J of that document) **already independently
  found and reported the same "8,000x" arithmetic error** this spot-check reports in Check 2, with the
  same recomputed ratio (307.7x). The two do not disagree on this point; this spot-check's independent
  re-derivation (same method — read the line, read the two inputs, divide) arrives at the same number,
  which is corroboration, not a new finding.
- `audit_v4/AUDIT_PUBLISHABILITY.md`'s Section 1 explicitly states `README.md` "was not read in depth by
  this audit... whether it orients a new reader correctly to `pid_v2/` is UNKNOWN." This spot-check's
  Check 6 resolves that UNKNOWN: it does not orient a reader to `pid_v2/` at all, and several of its
  concrete details (the demo filename, the `notebooks/` directory) are simply wrong, not merely
  incomplete. This is a strengthening of audit_v4's finding, not a disagreement with it.
- Neither `audit_v4/AUDIT_PUBLISHABILITY.md` nor `pid_v2/report_v3/REPORT_v3.md` records the
  `log_final.txt`-vs-`r2_detailed.json` per-category numeric discrepancy this spot-check's Check 3 found.
  `report_v3/REPORT_v3.md`'s own Section 9 cites the `r2_detailed.json` numbers (0.065/0.214/0.222) and
  is therefore consistent with the *current* result files, but neither document flags that
  `PROJECT_REPORT.md`'s *own* numbers (0.03/0.19/0.21) come from a different, older run than the one
  `r2_detailed.json` reflects — this spot-check's finding is new relative to both.
  `pid_v2/results/CLAIMS_CHANGELOG.md`'s own prior corrections to `SUMMARY.md` (its Correction 2) rename
  "F1 @ 5% FPR" and add an observed-FPR caveat, but do not touch the per-category recall numbers, so this
  staleness survived that earlier correction pass untouched.
- `pid_v2/results/SUMMARY.md` and `pid_v2/THREAT_MODEL.md` both still contain the same stale "3–21%"
  figure as `PROJECT_REPORT.md` (confirmed by the grep run in Check 3); neither has a changelog entry
  addressing it, unlike several other numbers in `SUMMARY.md` that `CLAIMS_CHANGELOG.md` does document as
  corrected.
- `pid_v2/report_v3/REPORT_v3.md`'s own Abstract/Conclusion state the 67x-387x latency comparison is
  "single-thread CPU" and explicitly contrast it with DeBERTa's GPU-batched numbers — consistent with,
  and not contradicted by, this spot-check's Check 1 finding that there are multiple, non-interchangeable
  latency numbers in this repository; `REPORT_v3.md` already disambiguates its own numbers, which
  `PROJECT_REPORT.md` section 12 does not.
