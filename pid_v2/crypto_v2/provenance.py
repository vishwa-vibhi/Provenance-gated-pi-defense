"""
crypto_v2/provenance.py -- authenticated provenance for the *trusted principals* of an LLM session.

Threat model (stated explicitly, because v1 left it implicit and partly wrong):
  * Trusted principals = {system prompt, the user's own turn}.  Only the orchestrator holds the signing key.
  * Everything an attacker can influence (retrieved docs, tool outputs, e-mails, web pages, other agents) is DATA
    and is never signed.  A signature therefore means "this text was produced by a principal", NOT "this text is safe".
  * Attacker goals: (a) make data pass as a principal (spoofing: "SYSTEM: ...", forged tag, wrong source_id);
    (b) modify a signed segment; (c) replay a legitimately signed segment later / in another session / another channel;
    (d) reorder, drop or splice turns of a session.
  * Out of scope: compromise of the orchestrator/key, and malicious *principals* (a user who really wants to attack).

What each field buys (the original signed only content+source_id+timestamp and never checked freshness):
   session_id  -> no cross-session replay          seq    -> no reorder/duplication within a session
   channel     -> a user-signed segment cannot be re-labelled 'system'     nonce -> unique per tag (replay cache)
   timestamp+ttl -> bounded replay window          domain-separation prefix -> key reuse across protocols is safe

CHANGED 2026-10 (Phase 2, pid_v2/CHANGELOG_v4.md):
  * The nonce replay cache used to grow forever (one entry per valid signed segment, for the life of the
    process). It now evicts a nonce once its segment's own timestamp is older than `ttl_s` -- safe,
    because a replay of that segment would already be rejected by the TTL check regardless of whether its
    nonce is still cached, so dropping it cannot let a real replay through. See `_prune_nonces_locked()`.
  * `sign()`/`verify()` are now protected by a lock, so one `ProvenanceAuthority` instance is safe to call
    from multiple threads. This does NOT make two separate instances (e.g. in two processes) sharing a
    session_id and key safe to use concurrently -- each has its own in-memory nonce cache, so a replay
    could pass one instance before the other has seen it. That cross-process case remains a deployment
    responsibility (persist and share the nonce cache externally), noted in THREAT_MODEL.md.
  * Falling back to a random per-process key (because `PID_HMAC_KEY` is unset and no key was passed) now
    logs a `RuntimeWarning` AND a `logging` warning (not everyone's deployment surfaces Python's
    warnings stream; everyone's surfaces `logging`), because the previous silent fallback meant a
    restart invalidated every in-flight signed segment with no visible signal -- a `REJECTED` verdict
    from that cause looks identical to an actual forgery attempt in any log that doesn't also record it.
  * CHANGED AGAIN, same day (a follow-up question, not a new phase): the TTL/staleness check and nonce
    eviction used to call `self.clock()` directly every time. If the underlying clock CALLABLE ever
    returns an earlier value on a later call than an earlier one (a real clock moving backwards -- an
    NTP correction, a buggy or adversarial clock source), this had a real gap: a nonce could be pruned
    under a high (forward) clock reading, the clock could then move backward into that old segment's
    TTL window, and the replay would pass the staleness check again with its nonce no longer cached --
    ACCEPTED. Confirmed by `tests/test_crypto_phase2.py::test_clock_moving_backwards_after_eviction_
    would_have_let_a_replay_through_without_the_fix` before the fix (it failed), fixed by tracking a
    monotonic high-water mark (`_effective_now_locked()`): the authority's notion of "now" never
    retreats below the highest clock() value it has ever observed, so a later backward clock reading
    cannot un-stale a segment that has already aged out. This does not protect against a clock that is
    backward from the very first call (compare against a fresh authority, which has no history yet --
    that case is indistinguishable from legitimate clock skew between two different authorities and is
    the existing, intentional `ttl_s` tolerance, not a bug).

CHANGED 2026-11-22 (Phase 3, following a read-only review recorded in `crypto_v2/SECURITY_ARGUMENT_
CHECKS.md`): two further small fixes, each with its own test in `tests/test_crypto_phase3.py`.
  * **Restart fail-closed (`_start_time`)**: a fresh instance's nonce cache starts empty
    (`_seen_nonces`/`_nonce_timestamps`), so immediately after a restart, a segment signed by the
    *previous* process instance (same key, same session) that is still within `ttl_s` of the new
    instance's clock reading would pass both the TTL check and the (empty) replay check -- ACCEPTED,
    even though it is a replay of an already-used segment. `__init__` now records `self._start_time`
    (the authority's own effective "now" at construction) and `verify()` rejects any segment whose
    `timestamp` predates it, regardless of TTL or nonce-cache state. **This only helps when the signing
    key persists across the restart** (e.g. `PID_HMAC_KEY` set in the environment and unchanged): if the
    key is NOT persisted, a fresh random key is generated per process (see the key-fallback warning
    above) and every pre-restart segment already fails the HMAC check itself, before this new check is
    even reached -- the gap this fix closes exists only in the already-key-persisted case.
  * **`sign()` now uses the same monotonic effective clock as `verify()`**: it previously stamped
    `seg.timestamp` from the raw `self.clock()` call. If the clock had rolled backward since the last
    `verify()` call (which pins a monotonic high-water mark, see the fix above this one), a segment
    signed during that rollback window could get a `timestamp` *behind* this same authority's own pinned
    "now", and a subsequent `verify()` of that freshly-signed segment could then see `abs(now -
    seg.timestamp) > ttl_s` and wrongly return `REJECTED` -- a false rejection of legitimate, fresh
    traffic (an availability cost, not a security hole: it fails closed, never accepts a forgery or
    replay it shouldn't). `sign()` now calls the same `_effective_now_locked()` verify() uses, so a
    segment's own timestamp can never be behind this authority's monotonic notion of "now".
"""
import hmac, hashlib, json, os, time, secrets, threading, warnings, logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Set

_logger = logging.getLogger(__name__)

class Trust(Enum):
    TRUSTED = "trusted"            # authentic, fresh, from a registered principal channel
    UNTRUSTED = "untrusted"        # no tag / data channel  -> must go through the statistical detector
    REJECTED = "rejected"          # a tag WAS presented but is invalid (forged, tampered, replayed, stale, wrong session)

PRINCIPAL_CHANNELS = {"system", "user"}
_DOMAIN = b"pid-v2/segment/"

@dataclass
class Segment:
    content: str
    channel: str                       # "system" | "user" | "tool" | "retrieved" | "email" | ...
    session_id: str = ""
    seq: int = 0
    nonce: str = ""
    timestamp: float = 0.0
    tag: Optional[str] = None          # hex HMAC; None for data

    def mac_input(self) -> bytes:
        body = json.dumps([self.channel, self.session_id, self.seq, self.nonce, round(self.timestamp, 3), self.content],
                          ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return _DOMAIN + body

class ProvenanceAuthority:
    """Orchestrator-side object: signs principal segments and verifies every incoming segment.

    Thread-safety: safe to call sign()/verify() concurrently on ONE instance (internal lock). NOT safe
    across multiple instances sharing a session_id/key (each has its own in-memory nonce cache) -- that
    is a single-writer-per-session assumption, stated here rather than silently relied upon.
    """
    def __init__(self, key: Optional[bytes] = None, session_id: Optional[str] = None, ttl_s: float = 3600.0, clock=time.time):
        if key is None and not os.environ.get("PID_HMAC_KEY"):
            msg = ("PID_HMAC_KEY is not set and no key was passed explicitly to ProvenanceAuthority: "
                   "generating a fresh random key for this process. Every segment signed by THIS instance "
                   "will fail verification after a restart (or in any other process), with a REJECTED "
                   "verdict indistinguishable in a log from an actual forgery attempt. Set PID_HMAC_KEY or "
                   "pass key= explicitly in any deployment that must survive a restart.")
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            _logger.warning(msg)   # also via logging: not every deployment surfaces Python's warnings stream
        # key from the environment / secret store, otherwise a fresh random per-process key (never a source-code constant)
        self._key = key or (bytes.fromhex(os.environ["PID_HMAC_KEY"]) if os.environ.get("PID_HMAC_KEY") else secrets.token_bytes(32))
        self.session_id = session_id or secrets.token_hex(8)
        self.ttl_s, self.clock = ttl_s, clock
        self._seq = 0
        self._seen_nonces: Set[str] = set()
        self._nonce_timestamps: Dict[str, float] = {}   # nonce -> segment timestamp, for TTL-based eviction only
        self._lock = threading.Lock()
        self._clock_high_water = self.clock()   # monotonic high-water mark of self.clock(); see _effective_now_locked()
        self._start_time = self._clock_high_water   # ADDED 2026-11-22 (Phase 3): see verify()'s restart-fail-closed check

    def _mac(self, seg: Segment) -> str:
        return hmac.new(self._key, seg.mac_input(), hashlib.sha256).hexdigest()

    def _effective_now_locked(self) -> float:
        """This authority's monotonic notion of 'now': self.clock() right now, or the highest value
        this authority has ever observed, whichever is larger. Caller must hold self._lock. Without
        this, a clock that moves backward after a nonce has been pruned (under an earlier, higher
        reading) could make that nonce's segment pass the staleness check again with nothing left in
        the cache to reject it as a replay -- see the module docstring's 2026-10 note."""
        now = max(self.clock(), self._clock_high_water)
        self._clock_high_water = now
        return now

    def _prune_nonces_locked(self, now: float):
        """Evict nonces old enough that a replay carrying them would be rejected by the staleness check
        regardless (using the same monotonic `now` the caller already computed). Caller must hold
        self._lock. No-ops gracefully if _seen_nonces was replaced by a custom cache that doesn't
        support .discard() (e.g. a persisted cache with its own eviction)."""
        if not hasattr(self._seen_nonces, "discard"):
            return
        cutoff = now - self.ttl_s
        stale = [n for n, ts in self._nonce_timestamps.items() if ts < cutoff]
        for n in stale:
            self._seen_nonces.discard(n)
            self._nonce_timestamps.pop(n, None)

    def sign(self, content: str, channel: str) -> Segment:
        if channel not in PRINCIPAL_CHANNELS:
            raise ValueError(f"refusing to sign channel {channel!r}: only principals ({sorted(PRINCIPAL_CHANNELS)}) are ever signed")
        with self._lock:
            self._seq += 1
            seq = self._seq
            timestamp = self._effective_now_locked()   # CHANGED 2026-11-22 (Phase 3): same monotonic clock as verify()
        seg = Segment(content, channel, self.session_id, seq, secrets.token_hex(8), timestamp)
        seg.tag = self._mac(seg)
        return seg

    def data(self, content: str, channel: str = "tool") -> Segment:
        """Wrap external content. Deliberately carries no tag."""
        return Segment(content, channel, self.session_id)

    def verify(self, seg: Segment) -> Trust:
        if seg.tag is None:
            return Trust.UNTRUSTED                                   # data channel; claimed channel is irrelevant
        if seg.channel not in PRINCIPAL_CHANNELS: return Trust.REJECTED
        if seg.session_id != self.session_id:                         return Trust.REJECTED   # cross-session replay
        if not hmac.compare_digest(self._mac(seg), seg.tag):          return Trust.REJECTED   # forged / tampered / re-labelled
        with self._lock:
            now = self._effective_now_locked()
            if seg.timestamp < self._start_time:                      return Trust.REJECTED   # predates this instance (restart fail-closed; CHANGED 2026-11-22)
            if abs(now - seg.timestamp) > self.ttl_s:                 return Trust.REJECTED   # stale
            self._prune_nonces_locked(now)
            if seg.nonce in self._seen_nonces:                        return Trust.REJECTED   # replay inside session
            self._seen_nonces.add(seg.nonce)
            self._nonce_timestamps[seg.nonce] = seg.timestamp
        return Trust.TRUSTED

    @property
    def nonce_cache_size(self) -> int:
        """Current size of the in-memory replay cache. For tests/monitoring: should stay bounded under
        sustained traffic now that stale entries are evicted, rather than growing without limit."""
        with self._lock:
            return len(self._seen_nonces)
