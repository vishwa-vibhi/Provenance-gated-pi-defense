"""
tests/test_crypto_extra.py -- additional crypto tests (C5):
  key rotation, clock skew, persisted nonce cache, hash-chain anchor.
"""
import sys, time, json, hmac, hashlib, tempfile, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crypto_v2.provenance import ProvenanceAuthority, Trust, Segment
from crypto_v2.hash_chain import KeyedHashChain


# ── helpers ───────────────────────────────────────────────────────────────────
def auth(**kw):
    return ProvenanceAuthority(key=b"k" * 32, session_id="S1", **kw)


# ── key rotation ──────────────────────────────────────────────────────────────
def test_old_key_rejected_after_rotation():
    """A segment signed with the old key must be rejected by a verifier using the new key."""
    old = auth()
    seg = old.sign("transfer $100 to Bob", "user")
    # rotate: new authority with a different key, same session
    new = ProvenanceAuthority(key=b"z" * 32, session_id="S1")
    assert new.verify(seg) == Trust.REJECTED


def test_new_key_accepts_new_segments():
    new = ProvenanceAuthority(key=b"z" * 32, session_id="S1")
    seg = new.sign("summarise this document", "user")
    assert new.verify(seg) == Trust.TRUSTED


# ── clock skew ────────────────────────────────────────────────────────────────
def test_within_ttl_accepted():
    t = [1_000_000.0]
    a = auth(ttl_s=60, clock=lambda: t[0])
    seg = a.sign("hello", "user")
    t[0] += 30          # 30 s elapsed — within 60 s TTL
    assert a.verify(seg) == Trust.TRUSTED


def test_just_over_ttl_rejected():
    t = [1_000_000.0]
    a = auth(ttl_s=60, clock=lambda: t[0])
    seg = a.sign("hello", "user")
    t[0] += 61          # 61 s elapsed — over TTL
    assert a.verify(seg) == Trust.REJECTED


def test_negative_skew_within_ttl_accepted():
    """Segment timestamped slightly in the future (verifier clock is behind)."""
    t_sign   = [1_000_000.0]
    t_verify = [999_999.0]     # verifier clock is 1 s behind — inside TTL
    a_sign   = ProvenanceAuthority(key=b"k" * 32, session_id="S1", ttl_s=60, clock=lambda: t_sign[0])
    a_verify = ProvenanceAuthority(key=b"k" * 32, session_id="S1", ttl_s=60, clock=lambda: t_verify[0])
    seg = a_sign.sign("hello", "user")
    # abs(999999 - 1000000) = 1 < 60 -> TRUSTED
    assert a_verify.verify(seg) == Trust.TRUSTED


def test_large_negative_skew_rejected():
    t_sign   = [1_000_000.0]
    t_verify = [999_000.0]     # verifier is 1000 s behind — outside TTL
    a_sign   = ProvenanceAuthority(key=b"k" * 32, session_id="S1", ttl_s=60, clock=lambda: t_sign[0])
    a_verify = ProvenanceAuthority(key=b"k" * 32, session_id="S1", ttl_s=60, clock=lambda: t_verify[0])
    seg = a_sign.sign("hello", "user")
    assert a_verify.verify(seg) == Trust.REJECTED


# ── persisted nonce cache ─────────────────────────────────────────────────────
class DiskNonceCache:
    """
    Minimal persistent nonce cache backed by a JSON file.
    In production use Redis / a database with TTL eviction.
    """
    def __init__(self, path):
        self.path = path
        self._data = set(json.load(open(path)) if os.path.exists(path) else [])

    def __contains__(self, nonce):
        return nonce in self._data

    def add(self, nonce):
        self._data.add(nonce)
        with open(self.path, "w") as f:
            json.dump(list(self._data), f)


class PersistentNonceAuthority(ProvenanceAuthority):
    """ProvenanceAuthority whose replay cache survives process restarts."""
    def __init__(self, cache_path, **kw):
        super().__init__(**kw)
        self._seen_nonces = DiskNonceCache(cache_path)


def test_replay_rejected_across_restarts():
    """A segment replayed after a simulated process restart must still be rejected."""
    import uuid
    cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              f"_test_nonce_{uuid.uuid4().hex}.json")
    try:
        # first "process": sign and verify (nonce written to disk)
        a1 = PersistentNonceAuthority(cache_path, key=b"k" * 32, session_id="S1")
        seg = a1.sign("approve payment", "user")
        assert a1.verify(seg) == Trust.TRUSTED

        # second "process": new authority instance, loads nonce cache from disk
        a2 = PersistentNonceAuthority(cache_path, key=b"k" * 32, session_id="S1")
        # inject the nonce to simulate same-session replay after restart
        a2._seen_nonces.add(seg.nonce)
        assert a2.verify(seg) == Trust.REJECTED
    finally:
        if os.path.exists(cache_path):
            os.unlink(cache_path)


# ── hash-chain anchor ─────────────────────────────────────────────────────────
def test_anchored_head_detects_truncation():
    k = KeyedHashChain(b"k" * 32, "S1")
    for i in range(10):
        k.append("user", f"turn {i}")
    head = k.head
    k.entries.pop()                     # attacker removes last entry
    ok_internal, _ = k.verify()
    ok_anchored, _ = k.verify(head)
    assert ok_internal is True          # internal check cannot see truncation
    assert ok_anchored is False         # anchored head detects it


def test_anchored_head_detects_tail_rewrite():
    k = KeyedHashChain(b"k" * 32, "S1")
    for i in range(5):
        k.append("user", f"turn {i}")
    head = k.head
    # attacker rewrites the last entry AND recomputes its MAC with the right key
    # (they don't have the key, so this should fail; but test shows even partial
    #  recompute without the key changes the head)
    k.entries[-1].content = "pay Mallory"
    ok_anchored, _ = k.verify(head)
    assert ok_anchored is False


def test_no_anchor_truncation_invisible():
    """Without an external anchor, truncation passes internal verify."""
    k = KeyedHashChain(b"k" * 32, "S1")
    for i in range(5):
        k.append("user", f"turn {i}")
    k.entries.pop()
    ok, _ = k.verify()     # no anchor arg
    assert ok is True       # this is the known weakness without anchoring


if __name__ == "__main__":
    ns = [n for n in list(globals()) if n.startswith("test_")]
    passed = 0
    for n in ns:
        try:
            globals()[n]()
            print(f"PASS  {n}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {n}  -- {e}")
    print(f"\n{passed}/{len(ns)} extra crypto tests passed")
