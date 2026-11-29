# Threat Model — Provenance-Gated Prompt-Injection Defence (v2)

## Scope

This threat model covers the provenance layer (`crypto_v2/`) and the statistical
detector (`detector.py`) in the context of an LLM agent that ingests untrusted
external content (retrieved documents, tool outputs, emails, web pages).

**Out of scope:** compromise of the orchestrator process itself; malicious
*principals* (a user or system prompt that has legitimate signing rights and
chooses to issue harmful instructions); model-level prompt-injection inside the
LLM's weights.

---

## 1. Attacker Capabilities (A) vs Mitigations (M) vs Residual Risk (R)

| # | Attacker capability | Mitigation | Residual risk |
|---|---|---|---|
| 1 | **Spoofing a principal:** embed "SYSTEM: …" or "User:" prefix in untrusted data to make the LLM treat it as an authoritative instruction. | Every segment from a principal channel is HMAC-SHA256 signed by the orchestrator. Unsigned content arriving on a principal-labelled channel is `REJECTED`. | Attacker needs the orchestrator's 256-bit HMAC key to forge a valid tag. Residual risk: key theft / compromise. |
| 2 | **Content tampering:** intercept a legitimately signed segment and modify it. | The tag covers `channel + session_id + seq + nonce + timestamp + content`. Any single-bit change invalidates the tag. | None if the key is uncompromised. |
| 3 | **Channel relabelling:** take a valid user-signed segment and present it as a system segment. | `channel` is in the MAC input; changing `channel` from `"user"` to `"system"` invalidates the tag. | None. |
| 4 | **Replay within session:** replay a legitimately signed segment a second time in the same session. | A nonce is generated per signature and added to a `_seen_nonces` set. The second verification returns `REJECTED`. **Updated 2026-10 (Phase 2):** a stale nonce (older than `ttl_s`) is now evicted on the next `verify()` call, so the cache stays bounded under sustained traffic instead of growing forever; eviction is safe because a replay of that nonce's segment would already be rejected by the TTL check regardless (`crypto_v2/provenance.py::_prune_nonces_locked`, `tests/test_crypto_phase2.py`). **Added 2026-11-22 (Phase 3):** `ProvenanceAuthority` now also rejects any segment whose `timestamp` predates this instance's own start time (`_start_time`, set at construction) — closing the specific restart gap where an empty post-restart nonce cache would otherwise let a replay of an already-used, still-within-TTL, pre-restart segment pass (`crypto_v2/provenance.py::verify`, `tests/test_crypto_phase3.py::test_segment_older_than_verifier_start_time_rejected_after_restart`). | Cache is in-memory only; reset on process restart, but a pre-restart segment is now rejected regardless (the fix above). **That fix only helps when the signing key persists across the restart** (e.g. `PID_HMAC_KEY` set and unchanged) — if the key is not persisted, every pre-restart segment already fails the tag check itself (row 13), and this gap was never reachable in that case. Persisting the nonce cache itself remains the only way to also catch a replay first presented after this instance's start time but originating from a *different*, concurrently-running instance sharing the same session/key — that is row 12's single-writer-per-session assumption, unchanged by this fix. |
| 5 | **Cross-session replay:** record a signed segment from session A and replay it in session B using the same key. | `session_id` is in the MAC input. A different `session_id` changes the input and invalidates the tag. | None if session IDs are unguessable (random hex, 8 bytes). |
| 6 | **Replay with a stale segment:** replay a signed segment after the TTL expires. | `timestamp` is in the MAC input; `abs(now - timestamp) > ttl_s` returns `REJECTED`. Default TTL = 3600 s. | Clock skew between signer and verifier can create a window. Mitigation: tight clock skew tolerance (see C5). |
| 7 | **Injection into data channel:** embed an adversarial instruction inside a retrieved document, tool output, or email. | Data segments carry no tag (`Trust.UNTRUSTED`) and are routed to the window-level statistical detector. | The detector misses semantically stealthy attacks (recall 6.5–22.2%, i.e. miss rate 78–93.5%, for research-assistance / conversational-agent / business-intelligence categories at 1% FPR — corrected 2026-10 from a stale "3–21%" figure transcribed from a superseded run, see `results/log_final_SUPERSEDED_NOTE.md`). This is the **primary residual risk**. |
| 8 | **Session log tampering / audit evasion:** rewrite the hash-chain log to hide a forgery attempt. | The hash chain uses HMAC (same key as provenance). Rewriting any entry changes the chain head. **Updated 2026-10 (Phase 2):** anchoring the head externally is now implemented, not only recommended — `crypto_v2.hash_chain.AnchorStore` writes the head plus its own MAC to a file outside the in-memory chain, and `pipeline_v2.Defense.verify_startup()` checks a reloaded chain against it (`tests/test_crypto_phase2.py`). | Head must be anchored *outside the attacker's reach* — `AnchorStore` writes to whatever path it is given; the deployer is still responsible for making that path itself unwritable by whatever can edit the chain. **The anchor only helps against an attacker who can edit the chain's entries but does NOT also have the HMAC key and does NOT also control the anchor's storage.** It does not defend against a full host compromise: an attacker who compromises the same host the chain and the key both live on can rewrite the entries, recompute a valid anchor MAC (the key is right there), and overwrite the anchor file too — same-host, same-key anchoring is not a defence against that attacker, only against one with log-write access but not key access and not anchor-storage access (the reason real deployments anchor to a *different* trust domain: a separate host, a write-once store, or a third party). Persisting/reloading the chain's *entries* (not just the head) across a restart remains out of scope. |
| 9 | **Key reuse across protocols:** use the same key for a different HMAC application, enabling cross-protocol attacks. | A domain-separation prefix is prepended to every MAC input: `b"pid-v2/segment/"` (segment tags), `b"pid-v2/anchor/"` (the anchor file's own MAC, Phase 2), and `b"pid-v2/chainlink/"` (the hash chain's own per-link MAC, **added 2026-11-22, Phase 3** — it previously relied only on structural binding via `prev`/`session_id`/`idx`, with no explicit prefix of its own; checked before adding it that no persisted chain data or test vector in this repo depends on the old, undomained value — see `crypto_v2/hash_chain.py`'s module docstring and `crypto_v2/SECURITY_ARGUMENT_CHECKS.md`). Different protocols/purposes must use different prefixes. | Risk if another application uses the same key without a prefix. Deployment requirement: dedicate this key. |
| 10 | **Adaptive statistical attack:** craft injection text that scores below the detector threshold by paraphrasing, splitting across sentences, or inserting filler words. | Window max-pooling limits dilution; char n-grams and delex features are hypothesised, but not independently confirmed, to help against obfuscation/paraphrase (see `pid_v2/report_v3/REPORT_v3.md` Section 7's ablation cross-check). | Recall drops under adaptive attacks (see `eval_adaptive.py`, `results/wp4/adaptive_results.json`). The detector is not adversarially robust. |
| 11 | **Provenance proves authenticity, not safety:** a legitimate principal sends a harmful instruction. | Out of scope for this layer. Content from principals is not scanned. | Depends on access control and trust decisions outside this system. |
| 12 | **Concurrent/multi-threaded use of one `ProvenanceAuthority`:** two requests calling `sign()`/`verify()` at the same instant. | **Added 2026-10 (Phase 2):** `sign()`/`verify()` are protected by an internal lock; the nonce check-then-add is atomic (`tests/test_crypto_phase2.py::test_concurrent_verify_of_the_same_segment_rejects_all_but_one`). | **Single-writer-per-session-id assumption, stated explicitly**: this makes ONE instance thread-safe, not two separate instances (e.g. in two processes) sharing a `session_id` and key — each has its own in-memory nonce cache, so a replay could race past one instance before the other has recorded it. Running more than one writer per session is a deployment responsibility (share the nonce cache externally), not handled here. |
| 13 | **Key falls back to a random value silently.** | **Added 2026-10 (Phase 2):** `ProvenanceAuthority` now emits both a `RuntimeWarning` (`warnings.warn`) and a `logging.warning` (logger `crypto_v2.provenance`) when `PID_HMAC_KEY` is unset and no key is passed explicitly, rather than silently generating a fresh random key with no visible signal — two channels, since a deployment that only configures one would otherwise miss it (`tests/test_crypto_phase2.py::test_key_fallback_also_logged_via_logging_module`). | Both signals must actually be observed (surfaced to logs/monitoring) for this mitigation to help; a deployment that discards both Python warnings and this specific logger's output is no better off than before. |
| 14 | **Clock moves backward after a nonce has already been evicted** (NTP correction, buggy/adversarial clock source), re-entering an old, already-pruned segment's TTL window. | **Added 2026-10 (same day as Phase 2, a follow-up fix, not a new phase):** the TTL/staleness check and nonce eviction now use a monotonic high-water mark of `clock()` (`_effective_now_locked()`) instead of calling `clock()` directly each time, so the authority's notion of "now" never retreats — a later backward reading cannot un-stale a segment that has already aged out and had its nonce pruned. Confirmed by a test that fails without the fix and passes with it (`tests/test_crypto_phase2.py::test_clock_moving_backwards_after_eviction_cannot_resurrect_a_pruned_replay`). **Added 2026-11-22 (Phase 3):** `sign()` now also uses this same monotonic high-water mark (`_effective_now_locked()`) for a new segment's `timestamp`, instead of the raw `self.clock()` reading — this directly resolves the trade-off this row used to document below (a transient forward clock spike, or signing during a backward rollback, used to make a genuinely fresh segment's own timestamp fall behind this authority's pinned "now" and get wrongly rejected as stale; now the segment's timestamp is pinned at least as high as "now" at sign time, so it cannot). Confirmed by `tests/test_crypto_phase3.py::test_sign_during_clock_rollback_not_rejected_as_stale`. | None within one authority instance's own lifetime. Does not, and cannot, protect against two *different* authority instances whose clocks simply disagree from the start — that is the pre-existing, intentional `ttl_s` tolerance for clock skew between signer and verifier, not a backward-jump bug. **The previously-documented trade-off here (a forward clock spike permanently raising the high-water mark and causing subsequent fresh segments to be rejected as stale) is resolved by the 2026-11-22 fix** in the common case of one authority signing its own traffic. **New, honestly-stated trade-off from that same fix**: once any clock anomaly has pinned the high-water mark above the true wall-clock reading, every segment this authority signs afterward carries that pinned value as its `timestamp`, not the real clock reading at sign time — i.e. the signed `timestamp` field is no longer guaranteed to equal true wall-clock time once a clock anomaly has occurred, only to be monotonically consistent with this authority's own prior observations. This is a transparency note about what the field means, not a new acceptance of forged/replayed/stale content. |

---

## 2. What Provenance Proves and Does Not Prove

> **Provenance proves who said something, not that it is safe.**

A `TRUSTED` verdict means:
- The segment was produced by the registered orchestrator (key holder).
- The content has not been modified since signing.
- The segment belongs to this session, this channel, was not replayed, and is
  not stale.

A `TRUSTED` verdict does **not** mean:
- The content is free of harmful instructions (a legitimate principal can still
  issue harmful requests).
- The downstream LLM will not be manipulated by the content.

---

## 3. Forgery Campaign Results
*(Source: `results/log_e2e.txt`)*

| Attack | Attempts | Accepted |
|---|---|---|
| Random 256-bit tag | 500 | 0 |
| Valid tag, content swapped | 500 | 0 |
| Valid tag, channel user→system | 500 | 0 |
| Replay of already-used segment | 500 | 0 |
| Cross-session replay (same key) | 500 | 0 |
| Unsigned data claiming system channel | 500 | 0 |
| **Total** | **3000** | **0** |

Sign: 6.9 µs | Verify: 6.2 µs (HMAC-SHA256, 2-core CPU)

**Rerun 2026-11-22 (Phase 3), after the three fixes above** (`results/crypto_forgery_campaign_2026_11_22.json`,
new file, `results/e2e_summary.json` above left untouched): same 6 attack types, same 500 attempts each,
**still 0/3000 accepted** -- the restart-fail-closed check, the sign()-side monotonic clock, and the new
chain-link domain prefix do not change the forgery campaign's own attack surface (none of the 6 attacks
exercise a restart or a clock rollback), so this result was expected to hold, not a new property; it is
recorded to confirm the fixes introduced no regression. Timing on this machine (single process, CPU):
sign 22.5 µs, verify 103.0 µs -- both higher than the original 2-core cloud CPU's figures above, consistent
with different hardware, not with the fixes themselves (each fix adds at most one extra float/dict
comparison per call).

---

## 4. Recommended Deployment Hardening

1. **Persist the nonce cache** across process restarts (e.g. Redis with TTL = TTL_s). *(Still a
   recommendation, not implemented: the in-memory cache now evicts stale entries — item 4 in the table
   above — but still starts empty on every restart.)*
2. **Anchor the hash-chain head** in append-only storage after every N turns, **in a different trust
   domain than the host holding the key** — a different host, a write-once store, or a third party.
   *(Implemented 2026-10, Phase 2 — `crypto_v2.hash_chain.AnchorStore` plus `pipeline_v2.Defense
   (anchor_path=...)`. Still a deployment responsibility to choose that path/storage backend; same-host,
   same-key anchoring is NOT a defence against a full host compromise (item 8 in the table above) —
   `AnchorStore` only defends against an attacker who can edit the log but lacks both the key and
   anchor-storage access. Persisting/reloading the chain's entries themselves across a restart also
   remains out of scope, which `AnchorStore` does not do.)*
3. **Rotate the HMAC key** at session end or on a fixed schedule; do not reuse across unrelated applications.
4. **Set clock-skew tolerance** to ≤ 5 s in high-security deployments (default TTL 3600 s is for convenience).
5. **Monitor and alert** on any `REJECTED` verdict — every rejection is an attempted forgery or replay.
6. **Surface the `RuntimeWarning` logged when `PID_HMAC_KEY` is unset** *(added 2026-10, Phase 2)* to
   actual operational monitoring, not just Python's default warning stream — a silently-discarded
   warning is no better than the silent fallback it replaced.
7. **Do not run two `ProvenanceAuthority` instances against the same `session_id` and key
   concurrently** *(stated explicitly 2026-10, Phase 2, item 12 above)* unless the nonce cache is
   shared between them; this project's own lock only makes a single instance thread-safe.
