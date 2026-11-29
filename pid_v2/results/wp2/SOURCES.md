# WP2 — External Models and Libraries

| System | Identifier | Version / Commit | Notes |
|---|---|---|---|
| Our detector (v2) | `pid_v2/detector.py` WindowInjectionDetector W=8 | this repo | word+char+delex+style |
| v1 original | `detectors/ngram_perplexity.py` + `detectors/instruction_density.py` | this repo | PPL×0.8 + density×0.2 |
| Doc-level TF-IDF LR | scikit-learn `TfidfVectorizer` + `LogisticRegression` | scikit-learn==1.9.0 (installed) | No windows |
| DeBERTa fine-tune | `microsoft/deberta-v3-small` | from HuggingFace hub | Window-level, CPU, subsampled training |
| ProtectAI zero-shot | `ProtectAI/deberta-v3-base-prompt-injection-v2` | from HuggingFace hub, pipeline text-classification | Zero-shot — may have seen BIPIA/AgentDojo-style text |
| LLM Judge | `llama3.2:latest` via Ollama local API | Ollama 0.34.4 | No API key; local inference; capped at N=100 docs/fold |

## Contamination note for ProtectAI zero-shot model
ProtectAI/deberta-v3-base-prompt-injection-v2 was trained on prompt injection data from public sources.
It is possible its training set contains examples similar to BIPIA, InjecAgent or AgentDojo.
It is evaluated zero-shot with no training on our splits and labelled "zero-shot, possible contamination" in all tables.
