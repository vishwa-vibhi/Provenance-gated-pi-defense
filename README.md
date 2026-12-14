# Applied Cryptography Project

# Cryptographic Provenance and Lightweight Statistics for Pre-Inference Prompt Injection Defense

> **Rewritten 2026-10 (Phase 1 of `pid_v2/CHANGELOG_v4.md`).** The previous version of this file
> described a project layout that no longer exists (a `demo/demo.py` that was never the real demo file,
> and a `notebooks/` directory that was never created) and never mentioned `pid_v2/` at all, even though
> `pid_v2/` has been the current, actively-developed code since early in this project's history. If you
> are looking for the actual detector, crypto layer, evaluation code, or results: they are all under
> `pid_v2/`.

**Framing** (do not read more into this project than this): a cheap, cryptographically-grounded
pre-filter. The provenance layer gates signed (principal) vs. untrusted (data) content exactly — it is
not a detector and makes no claim about content safety. The statistical window detector is a fast,
lower-accuracy second layer that only ever sees untrusted content. A fine-tuned transformer baseline
(DeBERTa-v3-small) this project ran is *more accurate* than the window detector on every protocol
tested; the window detector's own advantage is single-thread-CPU latency, not accuracy. Adaptive
attackers with query access to the detector's score can evade most of what it initially flags.

## Current code: `pid_v2/`

| Path | What it is |
|---|---|
| `pid_v2/detector.py` | the window-level statistical detector |
| `pid_v2/crypto_v2/` | the current provenance authority (`provenance.py`) and keyed hash chain (`hash_chain.py`) |
| `pid_v2/pipeline_v2.py` | wires the two together (`Defense.process()`) |
| `pid_v2/eval_*.py`, `metrics*.py`, `run_v3.py`, `compare_v3.py`, `build_ours_v3fair.py` | evaluation code for the R1/R2/LOBO protocols and the DeBERTa comparison |
| `pid_v2/data/` | scripts to fetch and build the matched-pair benchmarks; generated `.jsonl` inputs are excluded from this public repository |
| `pid_v2/results/` | every saved result file (never edit in place — see `pid_v2/CHANGELOG_v4.md`'s rules) |
| `pid_v2/report_v3/`, `pid_v2/report_v4/` | generated report tables and write-ups (`report_v4/consolidated/REPORT_V4.md` is current) |
| `pid_v2/tests/` | the test suite — see "Reproduce" below |
| `pid_v2/THREAT_MODEL.md` | the explicit threat model the crypto and detector claims are checked against |
| `demo/app.py` (project root, **not** `pid_v2/`) | a legacy Gradio demo built on the superseded v1 modules; it is not the current `pid_v2` detector |

## Legacy v1 (superseded; kept for the record, not maintained)

`crypto/`, `detectors/`, `pipeline/`, `evaluation/`, and the root-level loose scripts `config.py`,
`calibrate_thresholds.py`, `diagnose.py`, `recalibrate.py`, `run_demo_no_llm.py` are the original v1
implementation. `pid_v2/tests/test_v1_defects.py` demonstrates five specific defects in this code
(hardcoded HMAC key, a dead `TRUSTED` branch, no session binding, no replay protection, an unkeyed hash
chain) — it is kept specifically so that comparison can be re-run, not because the code should be used.
Do not build on `crypto/`, `detectors/`, or `pipeline/`; use `pid_v2/crypto_v2/` and `pid_v2/detector.py`
instead.

## Reproduce the main tables

```bash
cd pid_v2
python -m pip install -r requirements.txt
python -m pytest tests/ -q --ignore=tests/test_v1_defects.py
python data/fetch_and_build.py            # optional; fetches benchmark sources to build local data files
python report_v3/make_report_tables.py
python report_v3/verify_report.py
```

The `.jsonl` benchmark files are intentionally not stored in this public repository. The optional
data-build command downloads source datasets and creates local copies; review
`pid_v2/report_v4/licences/LICENCES.md` first and comply with each source's terms. Dataset-dependent
evaluation and report regeneration require those local files. The test suite and demo do not require
the benchmark files. Dataset-dependent evaluation in the demo does. Reproducing the DeBERTa baseline
itself (`deberta_local_rtx4060.ipynb`, one level above `pid_v2/`) needs a CUDA GPU.

## Run the demo

```bash
python -m pip install -r requirements.txt
python demo/app.py
```

This dashboard uses the legacy v1 implementation; use `pid_v2/` for the maintained detector and
provenance code.

## Full write-ups

- `PROJECT_REPORT.md` (this directory) — the original project report.
- `pid_v2/report_v4/consolidated/REPORT_V4.md` — the current consolidated report; `pid_v2/report_v3/REPORT_v3.md`
  retains the earlier report and its number-verification output.
- `pid_v2/results/SUMMARY.md` — a shorter results summary.
- `pid_v2/results/CLAIMS_CHANGELOG.md` and `pid_v2/CHANGELOG_v4.md` — every correction made to the
  above, with before/after text and the reason.
