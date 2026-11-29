"""
tests/test_crypto_phase3.py -- Phase 3 (crypto_v2/SECURITY_ARGUMENT_CHECKS.md follow-up) fixes:
  1. restart fail-closed: a segment signed by a now-gone instance, still within ttl_s, is rejected by a
     fresh instance (same key/session, empty nonce cache) because it predates the fresh instance's start.
  2. sign() uses the same monotonic effective clock as verify(), so a segment signed during a clock
     rollback is not then rejected as stale by this same authority's own verify() call.
  3. KeyedHashChain's per-link MAC now has its own explicit domain prefix, distinct from AnchorStore's
     and ProvenanceAuthority's, and the prefix is confirmed to actually participate in the computed MAC.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crypto_v2.provenance import ProvenanceAuthority, Trust, _DOMAIN as SEGMENT_DOMAIN
from crypto_v2.hash_chain import KeyedHashChain, AnchorStore


def auth(**kw):
    return ProvenanceAuthority(key=b"k" * 32, session_id="S1", **kw)


# ── 1. restart fail-closed ────────────────────────────────────────────────────────
def test_segment_older_than_verifier_start_time_rejected_after_restart():
    """Simulate a restart with a persisted key: an OLD authority instance signs a segment and is then
    discarded; a NEW instance (same key, same session, but its own empty nonce cache) is presented with
    that same segment shortly afterward, still well within ttl_s. Without the fix, the new instance's
    empty nonce cache cannot recognise this as a replay and the TTL check alone would accept it
    (TRUSTED). With the fix, it must be rejected because the segment's timestamp predates the new
    instance's own start time."""
    key = b"k" * 32
    t = [1000.0]
    old = ProvenanceAuthority(key=key, session_id="S1", ttl_s=3600.0, clock=lambda: t[0])
    seg = old.sign("approve payment", "user")
    assert old.verify(seg) == Trust.TRUSTED   # legitimate use by the original instance

    t[0] = 1010.0   # 10s later, well within ttl_s=3600 -- then the process "restarts"
    new = ProvenanceAuthority(key=key, session_id="S1", ttl_s=3600.0, clock=lambda: t[0])
    assert new.verify(seg) == Trust.REJECTED, (
        "a segment signed before this instance started was accepted -- the restart fail-closed check "
        "is not working (the empty post-restart nonce cache would otherwise let this replay through)"
    )


def test_fresh_segment_signed_after_restart_is_still_accepted():
    """Negative control for the fix above: a segment signed by the NEW instance itself, after its own
    start, must still verify normally -- the restart check must not reject all post-restart traffic."""
    key = b"k" * 32
    t = [1000.0]
    old = ProvenanceAuthority(key=key, session_id="S1", ttl_s=3600.0, clock=lambda: t[0])
    old.sign("irrelevant", "user")
    t[0] = 1010.0
    new = ProvenanceAuthority(key=key, session_id="S1", ttl_s=3600.0, clock=lambda: t[0])
    fresh = new.sign("hello after restart", "user")
    assert new.verify(fresh) == Trust.TRUSTED


# ── 2. sign() uses the same monotonic clock as verify() ──────────────────────────
def test_sign_during_clock_rollback_not_rejected_as_stale():
    """Establish a high clock reading (raising the authority's monotonic high-water mark), then roll the
    clock BACK and sign a new segment while it is rolled back. Before the fix, that segment's timestamp
    would be the raw (low) clock() reading, while verify()'s pinned 'now' stays at the earlier high
    value -- abs(now - timestamp) could exceed ttl_s and wrongly reject fresh, legitimate traffic. After
    the fix, sign() uses the same pinned monotonic 'now', so the segment's own timestamp can never be
    behind it."""
    t = [1000.0]
    a = auth(ttl_s=60.0, clock=lambda: t[0])
    assert a.verify(a.sign("warm up", "user")) == Trust.TRUSTED   # high-water mark = 1000.0
    t[0] = 1100.0
    assert a.verify(a.sign("advance", "user")) == Trust.TRUSTED   # high-water mark = 1100.0
    t[0] = 1000.0   # clock rolls BACK 100s -- more than ttl_s=60 behind the high-water mark
    rolled_back = a.sign("signed during rollback", "user")
    assert a.verify(rolled_back) == Trust.TRUSTED, (
        "a segment signed while the clock was rolled back was rejected as stale -- sign() is not using "
        "the same monotonic effective-now as verify()"
    )


# ── 3. chain-link MAC domain prefix ───────────────────────────────────────────────
def test_chain_link_mac_uses_new_domain_prefix_distinct_from_anchor_and_segment():
    """KeyedHashChain's per-link MAC now carries its own explicit domain prefix, distinct from
    AnchorStore's and ProvenanceAuthority's segment MAC, and the prefix actually participates in the
    computed MAC rather than being a dead class attribute."""
    assert KeyedHashChain._DOMAIN == b"pid-v2/chainlink/"
    assert AnchorStore._DOMAIN == b"pid-v2/anchor/"
    assert SEGMENT_DOMAIN == b"pid-v2/segment/"
    assert len({KeyedHashChain._DOMAIN, AnchorStore._DOMAIN, SEGMENT_DOMAIN}) == 3   # all three distinct

    k1 = KeyedHashChain(b"k" * 32, "S1")
    k1.append("user", "hello")

    class _NoDomainChain(KeyedHashChain):
        _DOMAIN = b""

    k2 = _NoDomainChain(b"k" * 32, "S1")
    k2.append("user", "hello")
    assert k1.head != k2.head, "the domain prefix is not actually affecting the computed chain-link MAC"

    # the chain still verifies correctly end-to-end with the new prefix (basic sanity, not a regression)
    ok, idx = k1.verify(k1.head)
    assert (ok, idx) == (True, -1)
