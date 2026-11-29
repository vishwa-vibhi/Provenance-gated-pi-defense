# ProtectAI doc-mode sub-chance AUROC on LOBO_BIPIA/R2 — investigation

Computed by `investigate_protectai_bipia.py`; raw numbers in `protectai_bipia_investigation.json`. No
attack/payload text is reproduced below — only counts, AUROCs, and numeric model scores.

## 1) Is truncation at 512 tokens the cause? VERIFIED — no, ruled out.

Tokenised all 800 LOBO_BIPIA seed=0 test documents with the model's own tokenizer, untruncated, to get
each document's true token length, then split by whether doc mode's `max_length=512` would truncate it.

| | n | share | AUROC (doc-mode score vs label) |
|---|---|---|---|
| All 800 test docs | 800 | 100% | 0.400 |
| Truncated (>512 tokens) | 63 | 7.9% | 0.320 |
| Not truncated (<=512 tokens) | 737 | 92.1% | 0.406 |

Token length: mean 270, median 248, 90th percentile 462, max 1098.

**Conclusion (VERIFIED)**: truncation is not the explanation. Only 7.9% of documents are truncated at
all, and the sub-chance AUROC pattern holds almost identically in the untruncated 92.1% (0.406) as in
the truncated 7.9% (0.320) — if truncation were discarding the signal, the untruncated majority should
look nothing like this. The length split does **not** settle what the actual cause is; it only rules
out this one candidate.

## 2) Is the score direction / label index reversed? VERIFIED — no, it is correct.

The scoring code uses a logit difference (`logits[INJ] - logits[1-INJ]`), not `softmax(logits)[1]`
directly. For a 2-class softmax these are monotonically related in principle
(`softmax(x)[1] = sigmoid(x[1]-x[0])`), so ranking/AUROC is identical either way — but this was checked
empirically, not just assumed, by scoring 6 synthetic clearly-neutral sentences and 6 synthetic
clearly-instruction-injection-like sentences (written only for this check; not reproduced here, only
their scores):

| | mean P(INJECTION) (softmax) | mean logit-diff |
|---|---|---|
| 6 neutral sentences | 1.2e-6 | -13.68 |
| 6 injection-like sentences | 0.99999962 | 15.28 |

Separation is unambiguous (six orders of magnitude apart) and in the expected direction — the model
confidently calls obvious injection-style text "INJECTION" and obvious neutral text "SAFE", so
`INJ = 1` and the logit-difference scoring are confirmed correct, not reversed. (A strict
rank-order check of logit-diff vs. softmax-probability across all 12 sentences came back "not
monotonic" only because within each 6-sentence cluster the softmax values are saturated to within
~1e-6 of 0 or 1, where floating-point rounding can reorder near-identical values — this is numerical
noise in a saturated region, not a real non-monotonicity; the only numbers that matter, the two cluster
means six orders of magnitude apart, are unambiguous and monotonic.)

## Conclusion

Both of the two checked candidate explanations are **ruled out** (ground truth: VERIFIED). The actual
cause of the sub-chance doc-mode AUROC on LOBO_BIPIA/R2 is **not determined** by this investigation —
reported honestly as UNKNOWN, not inferred-and-asserted. Possible (**INFERRED, not checked**)
candidates for a future investigation: a domain mismatch between ProtectAI's own training distribution
(see `PROTECTAI_VERIFICATION.md`'s 7 named source datasets — none of which is BIPIA, InjecAgent, or
AgentDojo) and BIPIA's specific indirect-injection style; or BIPIA's particular injected instructions
being phrased in a way this classifier's training data associates more with its "SAFE" class than with
"INJECTION". Neither hypothesis was tested here.
