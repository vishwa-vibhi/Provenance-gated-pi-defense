# Claims Changelog
*All corrections made to text files (SUMMARY.md, demo/app.py) without changing any result numbers.*

---

| File | Old text | New text | Reason |
|---|---|---|---|
| `SUMMARY.md` | "R2 — BIPIA-test (Headline: unseen documents + unseen attack categories)" | "R2 — BIPIA-test (Headline result)" + scope note | Correction 1: scope is within-BIPIA, not cross-benchmark |
| `SUMMARY.md` | No scope caveat on R2 | Added: "Held-out documents and categories within BIPIA. The model was trained on BIPIA-train plus InjecAgent and AgentDojo. This is not a cross-benchmark result." | Correction 1 |
| `SUMMARY.md` | `F1 @ 5% FPR op. point: 0.942` | `F1 at threshold calibrated for 5% OOF FPR (observed test FPR 0.12): 0.942` | Correction 2: must state observed FPR |
| `SUMMARY.md` | `ASR @ 5% FPR op. point: 0.073` | `FNR (detector miss rate) at 5% OOF threshold: 0.073` | Correction 9: ASR → FNR for detector miss rate |
| `SUMMARY.md` | R1 table header — no caveat | Added: "in-family ceiling, optimistic: held-out documents and held-out attack strings, but attack templates and framings are shared between train and test. Not evidence of generalisation." | Correction 5 |
| `SUMMARY.md` | LOBO table — no config selection note | Added: "The final configuration (8-word windows, instruction-payload augmentation of 400 documents) was selected after seeing these leave-one-benchmark-out results, so they are slightly optimistic." | Correction 6 |
| `SUMMARY.md` | Latency: "3.9 ms" without doc length | "3.9 ms/doc single thread, ~74 words avg" + note on 240-word latency | Correction 4 |
| `SUMMARY.md` | "Cryptographic integrity guarantee absent in all 12 surveyed papers" | "None of the 9 surveyed papers whose gap analysis we checked provides cryptographic input provenance [VERIFY papers 2, 9, 10]" | Correction 3 |
| `SUMMARY.md` | No failure caveat text on stealthy categories | Added: "Attacks that look like ordinary polite requests (research assistance, conversational agent, business intelligence) are caught only 3-21% of the time at 1% FPR. This is an open problem for lightweight detectors." | Correction 7 |
| `SUMMARY.md` | Baseline table had PromptArmor F1=0.980, ATTN-Defense F1=0.910, PlanGuard F1=0.930, N-gram only F1=0.720 in a comparison table | Moved to separate section "Reported by original authors — different benchmarks, not directly comparable"; removed PlanGuard F1 (paper reports ASR not F1); removed N-gram F1 (paper reports ASR and FLOPs only) | Correction 8 |
| `demo/app.py` | "AUROC 0.970 on genuinely unseen attack categories (R2)" | "AUROC 0.970 [0.961, 0.979] on BIPIA-test (held-out documents and categories within BIPIA)" | Correction 1 |
| `demo/app.py` | "Cryptographic integrity guarantee absent in all 12 surveyed papers" | "None of the 9 surveyed papers whose gap analysis we checked provides cryptographic input provenance [VERIFY papers 2, 9, 10]" | Correction 3 |
| `demo/app.py` | "F1 @ 5% FPR: 0.942" | Removed row; kept TPR@1%FPR=0.655 and TPR@5%FPR=0.778 | Correction 2 |
| `demo/app.py` | "3.9 ms / doc" | "3.9 ms/doc (~74 words); ~10 ms/doc (~240 words)" | Correction 4 |
| `demo/app.py` | R1 in-family ceiling row — no caveat | Added "in-family ceiling, optimistic; attack templates shared between train and test" | Correction 5 |
| `demo/app.py` | ASR column in batch eval | Renamed "Attack Success Rate" → "FNR (detector miss rate)" | Correction 9 |

---

## Numbers confirmed unchanged from saved result files

The following numbers were verified to match their source files exactly and were NOT changed:

| Number | Source file | Value |
|---|---|---|
| R2 AUROC | `log_final.txt`, `final_bipia_test.json` | 0.970 [0.961, 0.979] |
| R2 TPR@1%FPR | `log_final.txt` | 0.655 |
| R2 TPR@5%FPR | `log_final.txt` | 0.778 |
| R1 pooled AUROC | `log_r1.txt` | 0.991 |
| LOBO BIPIA (W8+aug400) | `log_lobo2.txt` | 0.803 |
| LOBO InjecAgent | `log_lobo2.txt` | 0.942 |
| LOBO AgentDojo | `log_lobo2.txt` | 0.897 |
| Forgery campaign | `log_e2e.txt` | 0/3000 |
| v1 BIPIA AUROC | `original_system_on_matched_benchmarks.txt` | 0.537 |

---

## Numbers that could NOT be verified from saved files

| Claim | Status |
|---|---|
| PlanGuard F1=0.93 | REMOVED — paper reports ASR reduction (72.8%→0%), not F1 |
| N-gram only F1=0.72 | REMOVED — paper (Boreiko et al., ICML 2025) reports ASR and FLOPs, no F1 |
| PromptArmor F1=0.980 | MOVED to "different benchmark" table — verified paper claims <1% FP and <1% FN |
| ATTN-Defense F1=0.910 | MOVED to "different benchmark" table — paper reports ASR-10.1% and F1-diff+14.8%, not absolute F1 |
| Provenance absent in papers 2 (GuardNet), 9 (ATTN-Defense), 10 (Eval of PI attacks) | [VERIFY] — PDFs not fully read for this specific claim |

---

## 2026-10-09 — Fair comparison vs. DeBERTa baseline (Item 3) added: results/v3/compare/

No existing claim text was edited in this entry; this records what the new comparison in
`results/v3/compare/` (README.md, COMPARISON_TABLE.md) now supports, weakens, or leaves unsupported.
Full numbers and all CIs: `results/v3/compare/*.json`.

### Claims now supported

- Our detector is dramatically faster than a fine-tuned DeBERTa-v3-small baseline on the same test sets:
  roughly 65x-315x on directly comparable, same-machine, same-protocol single-thread CPU latency (9-24
  ms/doc vs. 1137-4393 ms/doc across LOBO_BIPIA/InjecAgent/AgentDojo/R2). [source:
  results/v3/compare/item_E_latency.json]
- On LOBO_InjecAgent, our detector's deployable recall (train-derived 1%-FPR threshold) is far more
  stable across seeds than DeBERTa's: sd=0.028 vs. sd=0.308 over the same 3 seeds; DeBERTa's deployable
  recall on this protocol is 0.000 for one of the three seeds. [source:
  results/v3/compare/item_C_deployable.json, injecagent_seed_variance_note.txt]
- The train-derived-threshold methodology (`fit_threshold`/`apply_threshold`, never touching test data)
  used throughout this project's existing results is reproduced identically for a fair baseline
  comparison and did not need correction. [source: results/v3/compare/README.md]

### Claims weakened

- Any future claim that our detector "matches" or "is competitive with" a fine-tuned transformer
  baseline on discriminative power (AUROC) needs qualification: under a paired grouped bootstrap (1000
  resamples, scores pooled across 3 seeds per document), DeBERTa's AUROC is higher than ours by an amount
  distinguishable from 0 on all 4 protocols (LOBO_BIPIA +0.066, LOBO_InjecAgent +0.028, LOBO_AgentDojo
  +0.031, R2 +0.016; all 95% CIs exclude 0). The gaps are small in absolute AUROC terms but are real,
  not noise, under this test. [source: results/v3/compare/item_D_paired_bootstrap.json]
- DeBERTa's ORACLE recall@5%-FPR is also higher than ours, distinguishably from 0, on LOBO_InjecAgent
  (+0.087) and R2 (+0.115); any claim that our detector has equal or better oracle recall on these two
  protocols is not supported. [source: results/v3/compare/item_D_paired_bootstrap.json]

### Claims NOT supported (checked, no clear difference either way)

- On LOBO_BIPIA and LOBO_AgentDojo, the ORACLE recall@5%-FPR difference between DeBERTa and ours is NOT
  distinguishable from 0 under the paired bootstrap (95% CIs include 0: [-0.008,+0.222] and
  [-0.213,+0.174] respectively). Neither "DeBERTa is better" nor "ours is better" at this operating
  point on these two protocols is supported for recall; only the AUROC gap is. [source:
  results/v3/compare/item_D_paired_bootstrap.json]
- No claim is supported about which system is latency-comparable using `results/wp2/latency.json`'s
  numbers against DeBERTa's: that file records no machine or measurement-protocol metadata, so it could
  not be verified as comparable and was not used for the headline latency claim above (a fresh,
  verified-comparable measurement was taken instead). [source: results/v3/compare/item_E_latency.json]
- This comparison used a single DeBERTa configuration (`microsoft/deberta-v3-small`, 2 epochs, fixed
  hyperparameters, 20,000-window training cap, 3 seeds); it supports no claim about transformer baselines
  in general, nor about what a longer-trained or differently-tuned DeBERTa run would show. [source:
  results/v3/compare/README.md, "Limitations"]

---

## 2026-10-09 — Correction: latency ratio range in results/v3/compare/

**Old text** (README.md, COMPARISON_TABLE.md, and this changelog's 2026-10-09 entry above, all three
identical): "our detector is roughly 65x-315x faster per document than DeBERTa". This range was computed
by hand and was wrong.

**New text**: "our detector is roughly **67x-387x** faster per document than DeBERTa (LOBO_BIPIA 67x,
LOBO_InjecAgent 122x, LOBO_AgentDojo 195x, R2 387x)".

The per-protocol ratios were recomputed by a new script, `fix_latency_ratios.py`, reading only
`results/v3/compare/item_E_latency.json`'s already-verified `*_cpu_single_thread_ms_per_doc` fields
(deberta/ours), with output saved to `results/v3/compare/item_E_latency_ratios.json`:

| Protocol | DeBERTa ms/doc | Ours ms/doc | Ratio |
|---|---|---|---|
| LOBO_BIPIA | 1611.8 | 24.1 | 66.8x |
| LOBO_InjecAgent | 1136.5 | 9.3 | 122.1x |
| LOBO_AgentDojo | 3565.2 | 18.2 | 195.4x |
| R2 | 4392.8 | 11.4 | 386.5x |

`README.md` and `COMPARISON_TABLE.md` (both outputs of this same comparison task) were corrected in
place to the new range; this changelog's original 2026-10-09 entry above was left unedited and this
correction was appended below it instead, per the project's "never silently edit a past entry" rule.

---

## 2026-10-09 — Part 1 fixes (4 problems) + comprehensive report (`pid_v2/report_v3/`)

Four problems in the DeBERTa comparison were found (by the user, independently re-deriving numbers from
the same `.npz`/JSON files) and fixed; a new, independently-verified comprehensive report was then built
on top of the corrected evidence. No pre-existing result file was edited or deleted; every fix added a
new file alongside the old one, per the project's ground rules.

**Fix 1 (latency range)** — covered by its own correction entry immediately above this one.

**Fix 2 (AgentDojo oracle-recall fragility)** — `metrics_v3.oracle_tpr_at_fpr()`'s exact definition was
written out (floor-based threshold, strict `>`, never interpolated) and a second, linearly-interpolated
definition was computed alongside it for every (protocol, method, seed, FPR-target) cell
(`oracle_recall_both_methods.py` → `results/v3/compare/item_B_oracle_matched_fpr_interpolated.json`). Cells
where the expected number of clean test documents defining the threshold is below 10 are flagged FRAGILE:
LOBO_BIPIA@1%FPR, LOBO_AgentDojo@1%FPR, LOBO_AgentDojo@5%FPR (borderline), and R2@1%FPR. DeBERTa's
LOBO_AgentDojo@1%FPR oracle recall moves from mean 0.142 (sd 0.027, floor definition) to mean 0.192 (sd
0.095, interpolated definition) — this independently reproduced the user's own recomputation (floor
0.108/0.142/0.175 vs. interpolated 0.108/0.142/0.325 per seed) exactly. `README.md` and
`COMPARISON_TABLE.md` were updated with the fragility table and an explicit instruction that this cell
must not appear in headline claims; `report_v3/REPORT_v3.md` Section 6.2.2 and claims-table row 8 follow
the same rule.

**Fix 3 (untested "smoother distribution" explanation)** — tested, not just asserted
(`injecagent_distribution_test.py` → `results/v3/compare/injecagent_distribution_test.json`). The literal
original claim ("our test-score distribution is smoother near the operating point") is **retracted**: the
raw gap between the 99th and 99.9th percentile of TEST clean scores is actually *narrower* for DeBERTa
(0.18-0.30) than for ours (1.13-1.41), the opposite of what "smoother" would predict. What IS tested and
supported: the fraction of test positives sitting in that narrow band is itself unstable across DeBERTa's
3 by-seed retrainings (24.0%/64.7%/52.2%) but stable for ours (29.8%/30.7%/31.1%), and this — not a
difference in clean-score shape — is what the data show drives DeBERTa's 0.000-0.720 deployable-recall
range on LOBO_InjecAgent against our 0.457-0.525 on the identical three seeds.
`injecagent_seed_variance_note.txt` now carries both the original (kept verbatim, marked untested) and the
tested replacement text; `README.md` and `COMPARISON_TABLE.md` were updated to cite the tested mechanism.

**Fix 4 (Item 5 seeds invalid)** — verified by script (`item5_seed_audit.py` →
`results/v3/ITEM5_SEED_AUDIT.json`) that `results/v3/scores/ours_{LOBO_BIPIA,LOBO_InjecAgent,
LOBO_AgentDojo}_seed{0..4}.npz` have byte-identical `score`/`group` arrays across all 5 "seeds" (the
`run_v3.py` bug: `cap_groups()`/`make_aug()` always used their default `seed=0`), and that
`ours_R2_seed{0..4}.npz` varied only partially (make_aug seeded, cap_groups not). A sibling note,
`results/v3/scores/README_INVALID_SEEDS.md`, was added (the 10 affected `.npz` files themselves are
untouched). `run_v3.py` was fixed in place to reuse `build_ours_v3fair.py`'s `get_data()`/`fingerprint()`
instead of duplicating the broken logic, to write `train_fingerprint`/`test_fingerprint` into its own
output, and its output directory was changed to `results/v3_run_v3_fixed/` so it can never again overwrite
the old, invalid files if run again (it was not re-run over the old paths). A new regression test,
`tests/test_seed_fingerprint.py` (3/3 passing), fails if two seeds ever again produce the same train
fingerprint in `by_seed` mode. Every pre-existing file that stated a "mean ± sd over 5 seeds" claim for
our detector using the invalid numbers — `results/v3/SUMMARY_V3.md`, `results/v3/CLAIMS_ALLOWED.md`,
`results/v3/ITEM1_TABLE.md` (sd = 0.0000 for 3 of 4 protocols, because those "seeds" never varied the
data) — is listed with exact lines and a script-computed replacement (valid 3-seed `by_seed` numbers) in
`results/v3/ITEM5_AFFECTED_CLAIMS.md`; none of those three files was edited. `PROJECT_REPORT.md` and
`results/SUMMARY.md` were checked and contain no seed-variance claim at all (grep, case-insensitive, zero
hits), so neither is affected.

**Comprehensive report** — `pid_v2/report_v3/` was created (nothing in `PROJECT_REPORT.md` was touched):
`make_report_tables.py` (writes every table this report cites, as CSV+MD, from existing result files
only), `REPORT_v3.md` (12 sections: threat model, system design with file/line citations, data/protocols,
metrics, main results using the valid 3-seed `ours_fair` numbers, baselines including the corrected
DeBERTa comparison, adaptive attacks, ablations/hard-negatives, failure analysis, threats to validity
including this task's own Item-5 fix, a claims table with every claim marked SUPPORTED/WEAKENED/NOT
SUPPORTED and its source, and a reproducibility appendix), `verify_report.py` (extracts every decimal/
percentage/ratio number from `REPORT_v3.md` and checks it traces to a table or named source file; result:
293/293 traced, 0 untraced, exit 0 — see `VERIFICATION.txt`). The report's ABSTRACT and CONCLUSION use
only claims marked SUPPORTED in its own Section 11, and explicitly state the latency-for-accuracy trade-
off against DeBERTa (67x-387x faster, small but real AUROC disadvantage) rather than claiming equal-or-
better accuracy.

**Tests** (Part 3): `tests/test_crypto.py` 13/13 pass, `tests/test_crypto_extra.py` 10/10 pass — including
`test_replay_rejected_across_restarts`, the nonce-persistence test noted elsewhere as having failed on a
read-only mount in an earlier environment; it passed in this environment because this filesystem (a local
OneDrive-synced Windows folder) is writable, not read-only, so the underlying "must persist across
restarts" behaviour was exercised successfully rather than the environment constraint that caused the
earlier failure — `tests/test_v1_defects.py` runs and demonstrates all 5 v1 defects (exit 0, no
pass/fail assertions by design, it is a print-based demonstration script), `tests/test_seed_fingerprint.py`
3/3 pass (new, this task). No test suite failed in this environment; pytest itself is not installed in
the interpreter used for this task, so all four files were run directly via their own `__main__`
function-collecting runners (three files already had one; one, `test_crypto.py`, was run via an equivalent
ad hoc runner rather than being edited to add one, since it is a pre-existing file).

---

## 2026-10-30 — REPORT_v3.md corrections (5 problems) + verify_report.py rewrite

Only `pid_v2/report_v3/REPORT_v3.md`, `pid_v2/report_v3/verify_report.py`,
`pid_v2/report_v3/make_report_tables.py`, and `pid_v2/report_v3/VERIFICATION.txt` were edited/regenerated.
No result file and no earlier report (`PROJECT_REPORT.md`, `results/SUMMARY.md`) was touched.

**1. Inverted recall/miss-rate claim ("misses 3-21%").** This was a genuine error, not a rewording: recall
for the three stealthiest attack categories is 3-21% (Research Assistance 0.065, Business Intelligence
0.214, Conversational Agent 0.222, `results/r2_detailed.json`), so the MISS rate is the complement, 78-94%
(93.5%, 78.6%, 77.8%), not 3-21% as the Abstract, Conclusion, and Section 1 previously stated. Fixed in all
three locations (and the existing, correct Section 9 breakdown was left as it was), plus added the overall
op-point numbers (recall 0.677, miss rate 0.323, observed FPR 0.025) with their own source citation. Numbers
generated by `make_report_tables.py`'s new `stealthy_categories_recall_and_miss_rate` / `r2_op1_overall`
tables, reading only `results/r2_detailed.json`.

**2. `verify_report.py` rewritten to be claim-aware.** The previous version only checked that a report
number existed *somewhere* in a broad corpus of known values, which cannot catch a number that is
individually correct but attached to the wrong claim (exactly problem 1, above: 0.065 is a real number in
the source file, just not the miss rate). The script now has two checks: CHECK 1 is a `CLAIM_REGISTRY` of
18 entries, each pinning a specific phrase in `REPORT_v3.md` to a specific JSON key in a specific source
file, with a regex that extracts the number playing a *specific role* (recall vs. miss rate vs. ratio vs.
GPU latency, etc.) rather than "the nearest number." A mismatch or a missing pinned phrase fails the run
(exit 1); this is the authoritative check. CHECK 2 keeps the old broad-corpus trace as an explicitly
weaker, informational-only signal, with its limits stated in the script's own docstring rather than
summarised as "all numbers verified." Current result: 18/18 registry claims OK, 335/335 broad-corpus
tokens traced, exit 0 (`VERIFICATION.txt`). A regression test, `tests/test_verify_report_regression.py`
(3/3 passing), feeds the exact historical bug (recall values substituted into the miss-rate slot) through
the new CHECK 1 and asserts it is caught as a MISMATCH, and that correctly-worded text passes.

**3. Section 7 overclaims removed/downgraded.** "a confound-free confirmation of the design rationale"
(claiming the T1 sentence-split/case-spacing results prove the char-n-gram feature is responsible) is
retracted: no ablated-detector run was ever scored against those specific T1 transforms, and Section 8.1's
actual ablation is mild evidence against a strong version of the claim (removing `char` changes LOBO AUROC
by at most 0.008 on any of the three benchmarks). Re-labelled an untested hypothesis with the ablation
numbers cited against it. The T4 dilution-robustness mechanism ("window max-pooling is robust ... because
...") is likewise re-labelled a hypothesis, not a proven mechanism; the 0/41 evasion count itself is
unaffected (it is a direct count, not a hypothesis) -- only the causal explanation for it was downgraded.

**4. GPU caveat added.** The latency comparison throughout this report (Abstract, Conclusion, claims-table
row 5) was single-thread-CPU-only; `item_E_latency.json`'s own `deberta_gpu_batched_ms_per_doc` column
shows DeBERTa run batched on a GPU is NOT slower than our CPU number on 2 of 4 protocols (LOBO_InjecAgent:
9.7ms GPU vs. 9.3ms our-CPU, effectively tied; LOBO_AgentDojo: 13.7ms GPU vs. 18.2ms our-CPU, DeBERTa-GPU
faster) and is slower only on LOBO_BIPIA and R2. The 67x-387x headline figure is now explicitly scoped to
"single-thread CPU, no GPU available" everywhere it appears as a claim (not merely in the detailed Section
6.2.4 table, which already carried the GPU column).

**5. Adaptive-attack scope stated wherever 92.7% appears.** Every occurrence (Abstract, Conclusion, Section
7, claims-table row 11) now states: one held-out fold (BIPIA), 41 initially-detected attacks, the
`wp4_adaptive.py::payload_intact()` >=70%-content-word-coverage proxy constraint (not a semantic-
equivalence guarantee), and that each query budget is an independent randomised search rather than a
continuation of the previous budget's run -- stated explicitly via the non-monotone counts (35/41 at
budget 50 vs. 34/41 at budget 200) so 92.7% is read as "at this specific budget and random seed," not as
a smooth asymptote.
