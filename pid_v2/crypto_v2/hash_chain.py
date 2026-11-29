"""
crypto_v2/hash_chain.py -- tamper-EVIDENT session log.

v1 used an UNKEYED SHA-256 chain.  Anyone who can edit the log can simply recompute every later hash, so it detects
accidents, not an adversary.  v2 uses HMAC with the orchestrator key and exposes a signed head ("anchor") that is
stored outside the log's trust boundary; truncation, reordering, splicing and rewriting then all change the head.

CHANGED 2026-10 (Phase 2, pid_v2/CHANGELOG_v4.md): `KeyedHashChain.verify(anchored_head=...)` always
consumed an externally-supplied anchor correctly, but nothing in this project previously PRODUCED or
PERSISTED that anchor anywhere outside the same in-memory chain object -- "anchor the head externally"
was a deployment recommendation in THREAT_MODEL.md, not a shipped feature. `AnchorStore` below is a
minimal (<80 line) implementation that does both: write the head to a separate file (its own MAC,
independent of the in-memory chain, so editing the anchor file alone cannot forge a match), and verify a
reloaded chain against that file at startup.

CHANGED 2026-11-22 (Phase 3, following a read-only review in `crypto_v2/SECURITY_ARGUMENT_CHECKS.md`):
`KeyedHashChain._mac` previously had no explicit domain-separation prefix of its own -- it relied only on
structural binding (`prev` hash + `session_id` + index + `[role, content]`) to keep its MAC inputs
distinct from `AnchorStore`'s (`pid-v2/anchor/`) and `ProvenanceAuthority`'s segment MAC
(`pid-v2/segment/`), both of which already used an explicit prefix. Added `_DOMAIN = b"pid-v2/chainlink/"`
for the same explicit-prefix style as the other two. **Checked before changing**: no persisted chain data
or test vector in this repository depends on the old (undomained) MAC input -- every `KeyedHashChain` in
this codebase is constructed fresh in memory at runtime (`pipeline_v2.Defense.__init__`,
`tests/test_crypto*.py`) and none is ever deserialized from a prior run; no anchor file exists on disk in
this repository. The old chain-link MAC value is therefore not reachable from any file this project keeps,
so changing the formula is safe. `tests/test_crypto_phase3.py::test_chain_link_mac_uses_new_domain_
prefix_distinct_from_anchor_and_segment` confirms the prefix is distinct from the other two and that it
actually participates in the computed MAC (not a dead class attribute).
"""
import hmac, hashlib, json, os, time
from dataclasses import dataclass
from typing import List, Tuple, Optional

GENESIS = b"\x00" * 32

@dataclass
class Entry:
    role: str; content: str; mac: str

class KeyedHashChain:
    _DOMAIN = b"pid-v2/chainlink/"   # ADDED 2026-11-22 (Phase 3); see the module docstring's CHANGED note

    def __init__(self, key: bytes, session_id: str):
        self._key, self.session_id = key, session_id.encode()
        self.entries: List[Entry] = []; self._prev = GENESIS

    def _mac(self, prev: bytes, idx: int, role: str, content: str) -> bytes:
        msg = self._DOMAIN + prev + self.session_id + idx.to_bytes(8, "big") + json.dumps([role, content], ensure_ascii=False).encode()
        return hmac.new(self._key, msg, hashlib.sha256).digest()

    def append(self, role: str, content: str) -> str:
        m = self._mac(self._prev, len(self.entries), role, content)
        self.entries.append(Entry(role, content, m.hex())); self._prev = m
        return m.hex()

    @property
    def head(self) -> str: return self._prev.hex()          # anchor this value externally (e.g. every N turns)

    def verify(self, anchored_head: str = None) -> Tuple[bool, int]:
        prev = GENESIS
        for i, e in enumerate(self.entries):
            m = self._mac(prev, i, e.role, e.content)
            if not hmac.compare_digest(m.hex(), e.mac): return False, i
            prev = m
        if anchored_head is not None and not hmac.compare_digest(prev.hex(), anchored_head):
            return False, len(self.entries)                  # truncation / tail rewrite changes the head
        return True, -1

class AnchorStore:
    """Minimal external anchor: persists a chain's `head` to a file OUTSIDE the chain's own trust
    boundary (a real deployment would use append-only storage reachable by a different principal than
    whatever can edit the in-memory/on-disk log; this is deliberately storage-agnostic -- any path the
    chain's own writer does not exclusively control satisfies the threat model's requirement).

    The anchor file carries its own HMAC (same key, domain-separated from segment/chain MACs) so that
    editing the anchor file alone, without the key, cannot make it agree with a tampered chain.
    """
    _DOMAIN = b"pid-v2/anchor/"

    def __init__(self, path: str, key: bytes):
        self.path, self._key = path, key

    def _mac(self, session_id: bytes, head: str) -> str:
        return hmac.new(self._key, self._DOMAIN + session_id + head.encode(), hashlib.sha256).hexdigest()

    def write(self, chain: "KeyedHashChain") -> None:
        """Call after appending new entries (e.g. every N turns, or every turn for a short session)."""
        head = chain.head
        payload = {"head": head, "mac": self._mac(chain.session_id, head)}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        # os.replace() is atomic on POSIX and Windows (no half-written anchor file), but on Windows a
        # sync/indexing tool (observed: OneDrive) can hold a transient exclusive lock on the destination
        # path for a few hundred ms, surfacing as PermissionError even though nothing is actually wrong.
        # Retry a few times before giving up, rather than letting a benign lock blip fail the write.
        for attempt in range(3):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.2)

    def verify(self, chain: "KeyedHashChain") -> Tuple[bool, Optional[str]]:
        """Call at startup (or whenever a chain is reloaded) to detect truncation/rewrite against the
        last-written anchor. Returns (ok, reason); reason is None iff ok. If no anchor file exists yet,
        returns (True, None) -- nothing has been anchored, so there is nothing to contradict."""
        if not os.path.exists(self.path):
            return True, None
        with open(self.path, encoding="utf-8") as f:
            payload = json.load(f)
        if not hmac.compare_digest(self._mac(chain.session_id, payload["head"]), payload["mac"]):
            return False, "anchor file itself fails its own MAC check (tampered or wrong key)"
        ok, idx = chain.verify(anchored_head=payload["head"])
        if not ok:
            return False, f"chain does not match the anchored head (verify() failed at index {idx})"
        return True, None


class UnkeyedChain:
    """The v1 construction, kept only so the tests can demonstrate why it is insufficient."""
    def __init__(self): self.entries = []; self._prev = "0" * 64
    def append(self, role, content):
        h = hashlib.sha256(f"{self._prev}|{role}|{content}".encode()).hexdigest(); self.entries.append([role, content, h]); self._prev = h
    def verify(self):
        prev = "0" * 64
        for i, (r, c, h) in enumerate(self.entries):
            if hashlib.sha256(f"{prev}|{r}|{c}".encode()).hexdigest() != h: return False, i
            prev = h
        return True, -1
