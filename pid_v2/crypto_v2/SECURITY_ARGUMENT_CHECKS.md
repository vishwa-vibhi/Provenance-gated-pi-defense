# Security argument checks -- `crypto_v2/` (2026-11-22, read-only review, no code/results changed)

**Update, 2026-11-22 (later the same day): three of the gaps this review found were fixed.** The
analysis below is kept exactly as written -- it is an accurate description of the code as it stood at
the time of the review -- with this note added rather than editing history. See
`pid_v2/CHANGELOG_v4.md`'s 2026-11-22 "three small fixes" entry for the full change record.

- **Question 3 (restart/empty nonce set)**: fixed. `ProvenanceAuthority` now records `self._start_time`
  at construction and `verify()` rejects any segment whose `timestamp` predates it
  (`crypto_v2/provenance.py`, `verify()`, the `seg.timestamp < self._start_time` check). This closes
  exactly the gap this review described ("a legitimately-signed segment that is still within its TTL
  window at restart time, if replayed, would be accepted"). **Still true, now stated as the fix's own
  documented limit rather than an open gap**: this only helps when the signing key persists across the
  restart -- if it does not, every pre-restart segment already fails the tag check first (as this review
  already noted), and the new check is simply never reached in that case. Test:
  `tests/test_crypto_phase3.py::test_segment_older_than_verifier_start_time_rejected_after_restart`.
- **Question 4 (clock rollback)**: the "verified-by-code consequence not covered by any existing test"
  section 4 identified (a segment signed during a rollback could be falsely rejected as stale by this same
  authority, because `sign()` used the raw, non-monotonic `self.clock()` while `verify()` used the pinned
  high-water mark) is fixed: `sign()` now calls the same `_effective_now_locked()` `verify()` uses.
  Test: `tests/test_crypto_phase3.py::test_sign_during_clock_rollback_not_rejected_as_stale`. This also
  resolves the related trade-off `THREAT_MODEL.md` row 14 used to document (a forward clock spike causing
  all later genuinely-fresh segments to be rejected until restart) -- see that file's updated row 14 for
  the honestly-stated new trade-off this fix introduces instead (the signed `timestamp` field can now be
  pinned above the true wall-clock reading after any clock anomaly, rather than ever falsely rejecting).
- **Question 5 (domain prefix)**: `KeyedHashChain`'s per-link MAC, previously the one MAC site in this
  package with no explicit literal domain prefix (relying only on structural binding), now has one:
  `_DOMAIN = b"pid-v2/chainlink/"` (`crypto_v2/hash_chain.py`), checked beforehand against persisted data
  and test vectors (none depend on the old value -- see that file's module docstring). Test:
  `tests/test_crypto_phase3.py::test_chain_link_mac_uses_new_domain_prefix_distinct_from_anchor_and_segment`.
  The deployment-level open question this review raised (whether any real deployment actually shares one
  raw key across all three classes) is **unchanged, still UNVERIFIED** -- that remains a caller/deployment
  decision the class definitions do not settle, though `pipeline_v2.Defense.__init__` is confirmed (by
  reading it) to construct its own `ProvenanceAuthority` and `KeyedHashChain` from the same key
  (`self.auth._key`), i.e. this sharing is actually exercised by this project's own pipeline code, not only
  hypothetical.
- **Question 1 (encoding) and 2 (constant-time comparison)**: unchanged -- the user's fix request did not
  touch the signed encoding (explicitly out of scope: "Do not change the signed encoding or the existing
  segment/anchor prefixes") or the tag-comparison function, and nothing elsewhere in this round altered
  either. Both answers below still hold as written.

Five specific questions about `crypto_v2/provenance.py` and `crypto_v2/hash_chain.py`, answered directly
from the installed source with file:line citations. No test was run and no code/result file was touched;
this is a reading of the code as it currently stands. No attack/payload text appears below.

## 1. How is the signed tuple encoded before HMAC? Is it injective? Can content shift bytes between fields?

**VERIFIED, `crypto_v2/provenance.py:73-76`** (`Segment.mac_input`):

```
body = json.dumps([self.channel, self.session_id, self.seq, self.nonce, round(self.timestamp, 3), self.content],
                  ensure_ascii=False, separators=(",", ":")).encode("utf-8")
return _DOMAIN + body
```

It is **JSON array encoding**, not length-prefixing and not naive delimiter-joining. Each field is a
distinct element of a Python list passed to `json.dumps`, which individually quotes and escapes every
string element (`channel`, `session_id`, `nonce`, `content`) -- it does not concatenate raw field bytes
with a literal separator character.

**Injective, with one caveat -- VERIFIED by reading `json.dumps`'s escaping behaviour**: because each
string field is JSON-escaped (quotes and backslashes inside `content` are escaped, not left as literal
delimiter-equivalent bytes), a value in `content` containing `,`, `[`, `]`, or `"` cannot shift bytes into
a neighbouring field -- the escaping keeps the array structure (and therefore each field's boundary)
unambiguous. **Caveat (VERIFIED)**: `round(self.timestamp, 3)` is lossy -- two distinct raw float
timestamps that round to the same millisecond produce the identical encoded field. This is not a
field-boundary/injectivity bug in the sense asked about (it cannot be exploited by *content*, since
`timestamp` is set by `self.clock()` at `sign()` time, line 136, never by the signed party's text), but it
does mean the encoding is not strictly injective over the full `(channel, session_id, seq, nonce,
timestamp, content)` tuple -- two signs within the same millisecond of each other, all other fields equal,
would encode identically. `seq` (a strictly incrementing per-authority counter, line 134-135) and `nonce`
(a fresh `secrets.token_hex(8)`, line 136) make this practically unreachable for two *different* real
segments, but it is worth naming precisely rather than asserting unqualified injectivity.

## 2. Is tag comparison constant-time? Name the function.

**VERIFIED, `crypto_v2/provenance.py:149`**:

```
if not hmac.compare_digest(self._mac(seg), seg.tag): return Trust.REJECTED
```

Uses Python's standard-library `hmac.compare_digest`, the constant-time comparison function built for
exactly this purpose. (The hash-chain module uses the same function for its own MAC checks:
`crypto_v2/hash_chain.py:47` and `:49` for the per-link chain MAC and the anchored-head check, and
`crypto_v2/hash_chain.py:98` for `AnchorStore`'s own file MAC -- all three MAC-verification sites in this
package use `hmac.compare_digest`, none use `==`.)

## 3. After a restart, what does the verifier do about the empty nonce set?

**VERIFIED by reading `__init__` and `verify()`**: a freshly constructed `ProvenanceAuthority` starts with
`self._seen_nonces: Set[str] = set()` and `self._nonce_timestamps: Dict[str, float] = {}`, both empty
(`provenance.py:99-100`), and `self._clock_high_water = 0.0` (`:102`).

- **The TTL/staleness check is unaffected and active immediately -- it does not "wait" anything.**
  `_effective_now_locked()` (`:107-115`) computes `now = max(self.clock(), self._clock_high_water)`; on
  the very first call after a restart, a real wall clock returns a value far above the reset `0.0`
  high-water mark, so `now` becomes the real current time on that first call, not something that ramps up
  over one TTL. The staleness check at `:152` (`abs(now - seg.timestamp) > self.ttl_s`) therefore rejects
  any segment older than `ttl_s` from the first `verify()` call onward, exactly as before the restart.
- **The nonce-based replay check does NOT reject old timestamps by itself, and nothing fills the gap.**
  The replay check at `:154` (`if seg.nonce in self._seen_nonces: return Trust.REJECTED`) can only ever
  reject a nonce this *instance* has already recorded. With the cache wiped, **a legitimately-signed
  segment that is still within its TTL window at restart time, if replayed, would be accepted
  (`Trust.TRUSTED`)** even though it would have been caught as an in-session replay before the restart --
  because its nonce is gone from the (empty) set and the TTL check alone does not know it was already used.
  This is a direct, necessary reading of `:99-100` + `:152-156` together, not a hypothetical. The module's
  own docstring (`:24-27`) documents the same underlying cause (an in-memory-only nonce cache) but frames
  it as a *concurrent, multiple-instance* replay gap ("a replay could pass one instance before the other
  has seen it ... persist and share the nonce cache externally") -- it does not separately name the
  *sequential restart* case, though the mechanism and the fix (persist the nonce cache externally) are
  identical. **So: not "reject old timestamps" and not "wait one TTL" -- nothing in the code closes this
  specific gap for a single restarting instance; it is a documented, known class of gap, not a separately
  called-out restart-specific behaviour.**
- A second, independent effect, also from `:86-95`: if `PID_HMAC_KEY` was not set and no `key=` was passed
  explicitly, every restart generates a brand-new random key (`secrets.token_bytes(32)`, `:95`), which
  makes **every** previously-signed segment fail the tag check at `:149` outright, before the nonce/TTL
  checks are even reached -- in that (default, unconfigured) deployment, the restart invalidates
  everything via the MAC itself, and the empty-nonce-set gap above is moot. The gap only matters when the
  key *is* persisted/supplied the same way across the restart.

## 4. On clock rollback, what happens, exactly?

**VERIFIED, `provenance.py:107-115`** (`_effective_now_locked`): `verify()`'s notion of "now" is a
monotonic high-water mark -- `now = max(self.clock(), self._clock_high_water)`, and `self._clock_high_water`
is updated to this `now` every call. If `self.clock()` returns a value lower than any previously observed
(a rollback), `now` **does not decrease**; it stays pinned at the highest value ever seen by this
authority. This is exactly the fix the module docstring (`:33-46`) describes and that
`tests/test_crypto_phase2.py::test_clock_moving_backwards_after_eviction_cannot_resurrect_a_pruned_replay`
exercises (read-only reference, not re-run as part of this review -- the project's last recorded full run
was 47/47 passing). Its effect: a nonce already pruned under a high reading cannot be "un-staled" by a
later low reading, so the specific replay-after-rollback attack the docstring names is blocked.

**A second, verified-by-code consequence not covered by that test**: `sign()` (`:130-138`) stamps a new
segment's `timestamp` directly from `self.clock()` (line 136) -- it does **not** go through
`_effective_now_locked()`, which only exists on the `verify()` path (called at `:150-151`, under the
lock). So if the clock has rolled back and a new segment is signed *while it is still rolled back*, that
segment's `timestamp` reflects the low, rolled-back reading, while this same authority's `verify()` calls
still use the pinned high-water-mark `now`. `abs(now - seg.timestamp)` can then exceed `ttl_s` even for a
segment signed moments ago, and `verify()` would return `Trust.REJECTED` for it as "stale" (`:152`) --
i.e. the monotonic-clock fix that correctly blocks replay-after-rollback can, as a side effect, cause
genuinely fresh segments signed during the rollback window to be rejected by this same instance, until the
real clock value climbs back above the pinned high-water mark. This is a direct reading of `:107-115`
against `:136`, not speculation, but **UNVERIFIED by any existing test** -- grepped
`tests/test_crypto_phase2.py`, `tests/test_crypto.py`, `tests/test_crypto_extra.py` for a test combining a
rollback with a `sign()` call made *during* the rollback window: none exists. This is a
false-rejection/availability cost, not a security hole (it fails closed, rejecting legitimate traffic,
never accepting a forgery or replay it shouldn't).

## 5. Does the domain prefix differ per use of the key?

**VERIFIED, mixed answer depending on what "per use" means**:

- **Within one MAC purpose, no -- it is one fixed constant applied identically to every call.**
  `provenance.py:61` defines `_DOMAIN = b"pid-v2/segment/"` at module scope; every `Segment`'s
  `mac_input()` (`:73-76`) prepends this exact same literal, regardless of channel, session, or content.
  Likewise `hash_chain.py:62` defines `AnchorStore._DOMAIN = b"pid-v2/anchor/"`, used identically for
  every anchor-file MAC (`:67-68`).
- **Across different MAC purposes that can share the same underlying key, yes -- by design.**
  `hash_chain.py:59` states the intent directly in `AnchorStore`'s own docstring: "The anchor file carries
  its own HMAC (**same key**, domain-separated from segment/chain MACs)". So the codebase's own stated
  design assumes one raw key may be reused across `ProvenanceAuthority` (`pid-v2/segment/`, `:61`) and
  `AnchorStore` (`pid-v2/anchor/`, `hash_chain.py:62`), and the two distinct literal prefixes are exactly
  what keeps those two uses' MAC input spaces from colliding if that assumption holds.
- **A third MAC purpose in this package, `KeyedHashChain`'s own per-link chain MAC
  (`hash_chain.py:31-33`), uses no explicit literal domain-prefix constant at all** -- it instead relies on
  structural binding (`prev` hash + `session_id` + `idx.to_bytes(8,"big")` + `json.dumps([role,
  content])`) to keep its MAC inputs distinct from the other two namespaces. This is a different
  separation mechanism (structural, not a named prefix), not a gap as such, but it means the answer to
  "does every MAC site in this package use an explicit domain-separation prefix" is **no** -- two of three
  do (`:61`, `hash_chain.py:62`); the chain-link MAC does not.
- **Not verified by this review**: whether any actual caller/deployment in this codebase constructs
  `ProvenanceAuthority`, `KeyedHashChain`, and `AnchorStore` with literally the same key bytes (as opposed
  to three independently-generated keys, which would make the domain separation moot but harmless) --
  each class accepts `key: bytes` independently in its constructor and nothing in the code enforces
  sharing. This is a deployment/caller decision, not something the three class definitions themselves
  settle.
