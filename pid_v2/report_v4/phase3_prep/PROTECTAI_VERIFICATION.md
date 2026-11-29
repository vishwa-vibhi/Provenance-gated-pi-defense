# ProtectAI Zero-Shot Baseline — Verified Against the Current Hugging Face Page/Docs

**Verified 2026-10, via live web fetch of the model page and its `config.json` (not from memory, not
from the notebook's own assumptions).**

## Model id

`protectai/deberta-v3-base-prompt-injection-v2` — confirmed as the exact, loadable repo id (this is the
URL that successfully returned the model page and `config.json`). The model card's own citation/example
text uses mixed-case `ProtectAI/deberta-v3-base-prompt-injection-v2` in places; Hugging Face Hub repo
ids are resolved case-sensitively in general, so if `from_pretrained()` is ever changed to the mixed-case
form and fails, try the lowercase `protectai/...` form confirmed here. **The notebook's existing
`ZS_MODEL = 'protectai/deberta-v3-base-prompt-injection-v2'` (`deberta_local_rtx4060.ipynb` cell 8)
already uses the confirmed-correct lowercase form — no change needed.**

## Architecture and labels (from the live `config.json`, quoted)

```
"architectures": ["DebertaV2ForSequenceClassification"]
"model_type": "deberta-v2"
"id2label": {"0": "SAFE", "1": "INJECTION"}
"label2id": {"INJECTION": 1, "SAFE": 0}
```
`num_labels` is not an explicit key in `config.json`, but `AutoModelForSequenceClassification` derives
it from `len(id2label) == 2` automatically — standard HF behaviour, not something to special-case.

## The notebook's own verification code, checked line-by-line against the above

```python
names = {int(i): str(n) for i, n in zmodel.config.id2label.items()}
inj = [i for i, n in names.items() if 'INJ' in n.upper()]
assert zmodel.config.num_labels == 2 and len(inj) == 1, f'unexpected label set {names}; check the model card'
INJ = inj[0]
```
With the live `id2label` above, `names = {0: "SAFE", 1: "INJECTION"}`. `"INJECTION".upper()` contains
`"INJ"`, `"SAFE".upper()` does not, so `inj == [1]`, `len(inj) == 1` — the assertion passes, and
`INJ = 1` ends up correct (matches `label2id["INJECTION"] = 1` exactly). **This code is verified correct
against the model as it currently exists on the Hub; no change needed.** The code is also fail-safe by
construction: if the label naming ever changed to something without "INJ" in it (e.g. "MALICIOUS"), the
assertion would raise loudly rather than silently picking the wrong index.

## Loading code (model card's own recommendation vs. the notebook's)

The model card recommends either `pipeline("text-classification", model=...)`, or the lower-level
`AutoTokenizer.from_pretrained(...)` + `AutoModelForSequenceClassification.from_pretrained(...)` with
`truncation=True, max_length=512`. The notebook's `zs_score()` (cell 8) uses the lower-level classes
directly (`AutoModelForSequenceClassification.from_pretrained(ZS_MODEL).float().to(device).eval()`,
`AutoTokenizer.from_pretrained(ZS_MODEL)`), truncating to `MAX_LEN` (40) in window mode or 512 in doc
mode — consistent with the card's recommended `max_length=512` for whole-document scoring. **No change
needed.** An ONNX-optimised variant is also offered on the model card via 🤗 Optimum; the notebook does
not use it and there is no reason to switch for a research comparison.

## What this verification found that the notebook's own comment did not know

The model card states, verbatim: **"THIS PROJECT HAS BEEN ARCHIVED"** and that it is "no longer under
active development or maintained." This is not a loading-correctness issue (the weights and config are
still fetchable and the notebook's code against them is verified correct, above), but it is a material
caveat for any claim built on this baseline: it should be reported as "a zero-shot classifier,
archived/unmaintained since [card's own wording], not the current state of the art for this task," not
as "a current public baseline," if and when it is actually run.

## Training data, and overlap with this project's benchmarks (checked, not assumed)

The model card has a "Model Development > Dataset" section but gives no dataset sizes; its license
summary names these 7 source datasets: `VMware/open-instruct`, `alespalla/chatbot_instruction_prompts`,
`HuggingFaceH4/grok-conversation-harmless`, `Harelix/Prompt-Injection-Mixed-Techniques-2024`,
`OpenSafetyLab/Salad-Data`, `jackhhao/jailbreak-classification`, `natolambert/xstest-v2-copy` (the
license-summary count and the page's own "7 datasets" header do not fully agree — 22 license entries are
listed against a 7-dataset header — and the card does not explain the discrepancy).

**BIPIA / InjecAgent / AgentDojo**: none of these three benchmark names, or any other named indirect-
prompt-injection benchmark, appear anywhere on the page. **Not stated** — neither confirmed nor denied.

**JB-in-the-wild** (`verazuo/jailbreak_llms`, this project's direct-jailbreak benchmark): also does not
appear by that name. One of the 7 listed sources, `jackhhao/jailbreak-classification`, is a
*different*, separately-named dataset, not `verazuo/jailbreak_llms` — but this verification did not open
`jackhhao/jailbreak-classification`'s own card to check whether it was itself built from
`verazuo/jailbreak_llms` or another jailbreak-prompt corpus that could overlap with JB-in-the-wild by
content even under a different name. **Training-data overlap with JB-in-the-wild is therefore not
assessed / unknown, not ruled out.**

## What could NOT be verified

- Whether `microsoft/deberta-v3-base-prompt-injection-v2`'s *actual* classification accuracy on THIS
  project's benchmarks matches anything — that requires running it, which is Phase 3's prepared-but-
  not-executed item.
- The model's true maximum sequence length as a hard architectural limit (only the card's *example*
  value of 512 was confirmed, not a documented hard cap elsewhere on the page).
- Recent community-reported loading issues or regressions (not checked; this verification only fetched
  the model page and `config.json`, not discussion/community tabs).
- Exact download/update timestamps (the page showed a download-count figure and a 2024 citation year,
  not a precise "last modified" date).
- No web access was available to cross-check this model against any third-party benchmark leaderboard;
  this verification is scoped to "does the notebook's loading code match what Hugging Face currently
  serves for this repo id," which it does.
