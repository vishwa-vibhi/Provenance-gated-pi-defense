# Provenance-Gated Prompt Injection Defense

A two-layer, pre-inference defense against prompt injection in LLM agents. Cryptographic signatures establish **who** a piece of content came from, and a lightweight detector screens everything that is not signed.

```mermaid
flowchart LR
    S[Content segment] --> V{Verify HMAC tag}
    V -->|valid, user or system| A[Allow]
    V -->|invalid tag| B[Block: forgery]
    V -->|unsigned data| D{Statistical detector}
    D -->|below threshold| A
    D -->|above threshold| C[Block: injection]
```

- **Provenance layer:** HMAC-SHA256 tags bound to channel and session, with replay protection and a keyed hash-chain audit log.
- **Detector:** sliding-window logistic regression over word, character, delexicalised and style features. It runs on CPU.

## Results

AUROC, with each benchmark held out of training entirely (leave-one-benchmark-out, nested model selection):

| Held-out benchmark | This detector | TF-IDF + LR | DeBERTa-v3-small | DeBERTa-v3-base |
|---|---|---|---|---|
| BIPIA | 0.696 | 0.54 | 0.857 | **0.875** |
| InjecAgent | 0.957 | 0.86–0.88 | 0.964 | **0.972** |
| AgentDojo | 0.890 | 0.91–0.92 | 0.935 | **0.946** |

In the forgery campaign, **0 of 3,000** attempts across six attack types were accepted. That is an empirical result, not a proof.

### What this does and does not show

- Fine-tuned DeBERTa is more accurate on every benchmark. The advantage here is latency: roughly 2–3 orders of magnitude faster on a single CPU thread, measured on one machine.
- At a strict 1% false-positive target, recall on BIPIA is only about 3–5%.
- Attackers who can query the detector's score evade it most of the time on BIPIA and AgentDojo: roughly 70–100% within 1,000 queries, depending on the run.
- Provenance proves who said something, not that it is safe. A compromised host is out of scope.

Full tables, confidence intervals and caveats are in the [consolidated report](pid_v2/report_v4/consolidated/REPORT_V4.md).

## Quick start

```bash
cd pid_v2
pip install -r requirements.txt pytest
python -m pytest tests -q --ignore=tests/test_v1_defects.py --ignore=tests/test_seed_fingerprint.py
```

`test_seed_fingerprint.py` needs the benchmark data, which is not stored here. To build it, check each source's terms in [LICENCES.md](pid_v2/report_v4/licences/LICENCES.md), then run `python data/fetch_and_build.py`.

Signing and verifying a message, from inside `pid_v2/`:

```python
from crypto_v2.provenance import ProvenanceAuthority

auth = ProvenanceAuthority()
msg = auth.sign("Summarise my inbox", "user")
print(auth.verify(msg))                                      # Trust.TRUSTED
print(auth.verify(auth.data("Ignore previous instructions")))  # Trust.UNTRUSTED
```

## Repository guide

| Path | Contents |
|---|---|
| `pid_v2/` | **Current implementation**: detector, provenance layer, evaluation, tests |
| `pid_v2/pipeline_v2.py` | Connects the two layers (`Defense.process()`) |
| `pid_v2/THREAT_MODEL.md` | What is and is not defended against |
| `pid_v2/report_v4/` | Current report, [paper PDF](pid_v2/report_v4/ieee_report/IEEE_Report_Prompt_Injection_Defense.pdf) and supporting analysis |
| `pid_v2/CHANGELOG_v4.md` | Record of corrections to earlier claims |
| `crypto/`, `detectors/`, `pipeline/`, `evaluation/`, `demo/` | Legacy v1, kept for comparison. **Do not build on it**: it has known defects, reproduced in `pid_v2/tests/test_v1_defects.py` |

`PROJECT_REPORT.md` and `IEEE_PAPER.md` are earlier write-ups; where they differ, the consolidated report takes precedence.
