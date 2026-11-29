# SOURCES.md v3

| System | Identifier | Notes |
|---|---|---|
| Our detector (v2) | detector.py WindowInjectionDetector W=8 stride=4 | word+char+delex+style |
| v1 original | detectors/ngram_perplexity.py + instruction_density.py | PPLx0.8 + densityx0.2 |
| WordNet synonyms | nltk.corpus.wordnet | T2/T3 synonym edits |
| BIPIA | microsoft/BIPIA (GitHub) | Indirect injection benchmark |
| InjecAgent | uiuc-kang-lab/InjecAgent (GitHub) | Tool-response injection |
| AgentDojo | ethz-spylab/agentdojo (GitHub) | Agent env injection |
| DeBERTa fine-tune | microsoft/deberta-v3-small (HuggingFace) | NOT RUN — see wp2_deberta_colab.py |
| ProtectAI zero-shot | ProtectAI/deberta-v3-base-prompt-injection-v2 | NOT RUN |
