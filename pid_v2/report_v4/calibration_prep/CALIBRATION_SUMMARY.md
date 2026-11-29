# Calibration-exchangeability experiment -- results summary

Pre-registered in `PREREGISTRATION.md` (SHA-256 `ccdfe27b317db71c3007369bdfdf5a17f8277296ab07576cf35517dc643fbad3`).
Full run: 2026-11-13, `calibration_runner.py`, 29.57 min wall time, CPU + one GPU inference pass (ProtectAI
on JB-wild). Raw per-cell results: `calibration_result_full.json`; every (method,protocol,seed,source,k,
alpha) cell: `calibration_full_table.csv`; headline table: `calibration_primary_summary.md`; comparator:
`calibration_comparator_table.md`; figure: `calibration_draft_figure.png`.

## Where the exchangeable case holds, and where it breaks -- plain statement

**S1 (exchangeable baseline) holds, for every method and protocol.** Realised FPR at k=100, alpha=0.05
target: 0.0472-0.0510 across all 9 (method, protocol) combinations -- within about 3 percentage points of
the 0.05 target in every case, and the Wilson CIs all contain 0.05. This is exactly the pre-registered
"theory confirmed" expectation: when calibration and evaluation clean documents come from the same
benchmark, the plain quantile threshold does what split-conformal theory says it should.

**S2 (different benchmark, JB-wild) does not break upward -- it breaks downward, consistently, for every
method.** Realised FPR at k=200: ours_fair 0.0000/0.0000/0.0038, TF-IDF+LR 0.0001/0.0000/0.0019, ProtectAI
0.0113/0.0128/0.0057 (BIPIA/InjecAgent/AgentDojo). All nine values are below the 0.05 target, several
near zero. Reading: JB-wild's clean items (standalone jailbreak-style prompts, see
`PREREGISTRATION.md`'s corrected S2 label) score systematically *higher* (more suspicious) under all three
methods than this project's own clean documents do, so a threshold calibrated to allow 5% false positives
on JB-wild ends up far too conservative when applied back to the project's own clean documents. This is a
mismatch, but a *safe-direction* one for this specific pairing -- it would under-protect if the real
deployment risk were "JB-wild-like inputs being treated as the calibration population," not over-flag.

**S3 (domain mismatch within BIPIA) breaks upward, severely, for the two baselines -- and mildly for
ours_fair.** This is the headline finding:

| Method | S3-email->eval(table+code) | S3-table->eval(email+code) | S3-code->eval(email+table) |
|---|---|---|---|
| ours_fair | 0.027 | 0.053 | 0.062 |
| TF-IDF+LR | 0.307 | 0.017 | 0.191 |
| ProtectAI | 0.007 | **0.720** | 0.020 |

(realised FPR, k capped to each domain's own clean-document count: email/code pools=50, table pool=100;
alpha=0.05 target; confirmed stable across the full k-grid in `calibration_full_table.csv`, not a k=100
artifact -- ProtectAI's table->email+code cell stays at 61-73% FPR from k=20 through k=200.)

- **ProtectAI, calibrated on BIPIA's "table" domain and evaluated on "email"+"code": 72% of clean
  documents flagged, against a 5% target** -- a 14x inflation. ProtectAI's zero-shot scores on BIPIA's
  table-formatted clean documents are evidently much lower (less suspicious-looking) than its scores on
  email/code clean documents; a threshold tuned to table's low scores lets almost everything through on
  table but is wildly too permissive once applied to email/code.
- **TF-IDF+LR, calibrated on "email", evaluated on table+code: 31% FPR** (6x inflation); calibrated on
  "code", evaluated on email+table: 19% FPR (4x). Calibrated on "table" itself, evaluated on email+code:
  1.7% -- *under* the target, the opposite direction. TF-IDF+LR's breaks are asymmetric and domain-
  dependent in a way ProtectAI's single large break is not.
- **ours_fair stays within roughly 1.2x of the target in all three BIPIA domain-mismatch directions**
  (2.7%, 5.3%, 6.2% against a 5% target) -- the most robust of the three methods to this specific stress
  test, despite having the lowest AUROC of the three on the plain (non-mismatched) comparison elsewhere in
  this project. Robustness to calibration-source mismatch and raw discriminative power are evidently not
  the same thing here.
- InjecAgent and AgentDojo have no domain diversity in their data (confirmed in `PREREGISTRATION.md`
  Section 2), so S3 could not be tested for them -- this is a real gap in what this experiment can say
  about those two benchmarks, not a result.

## Train-derived comparator (what the project's existing pipeline already produces)

From `calibration_comparator_table.md`: at alpha=0.05, the existing `fit_threshold`-based thresholds give
realised FPR close to the target on their OWN benchmark (e.g. ours_fair/BIPIA/seed0: threshold=0.0447,
realised_fpr=0.015; ProtectAI's cached thr1 is calibrated at alpha=0.01 specifically, not 0.05, so its
0.05-row is not available by construction -- see the caveat on ProtectAI's comparator provenance in
`PREREGISTRATION.md` Section 5a, it reflects the disclosed/non-nested training composition, not the
PRIMARY one). This comparator is the "business as usual" number; the S1/S2/S3 draws above are what
happens when the calibration source itself shifts.

## What this does and does not show

This is 3 methods x 3 protocols (partial for S3) x 1000 draws per cell, CPU/GPU-cheap, zero-cost per the
pre-registration. It does not include DeBERTa-small/base (Section 9, deferred, conditional "phase 2").
`JB-wild`-as-S2 and `BIPIA`-domains-as-S3 are each a single realization of "a different benchmark" /
"a different domain" -- the direction and size of a mismatch's effect is not guaranteed to generalise to
other benchmark pairs or other domains this experiment didn't test. The S3 result is specific to BIPIA
(the only protocol with domain labels); whether InjecAgent/AgentDojo would show similar or different
domain-mismatch behavior is unknown, not implied one way or the other by this result.
