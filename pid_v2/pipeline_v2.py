"""
pipeline_v2.py -- provenance-gated, channel-aware pre-inference defence.

        segment ──► ProvenanceAuthority.verify()
                      ├─ TRUSTED   (valid tag, principal channel)  ─► ALLOW   (never scanned: instructions from the user/system are legitimate)
                      ├─ REJECTED  (tag presented but invalid)      ─► BLOCK   (spoof / tamper / replay attempt, logged)
                      └─ UNTRUSTED (data: tool output, web, e-mail) ─► WindowInjectionDetector ─► score >= thr ? BLOCK : ALLOW
        every decision is appended to a keyed hash chain (tamper-evident audit log)

CHANGED 2026-10 (Phase 2): `Defense` now optionally writes the hash chain's head to an external anchor
file after every decision (`anchor_path=`), and exposes `verify_startup()` to check a reloaded chain
against that anchor -- see `crypto_v2.hash_chain.AnchorStore`. Reloading a session's prior entries
themselves (as opposed to the anchor) is still a deployment responsibility, not implemented here.
"""
import time, pickle
from dataclasses import dataclass
from enum import Enum
from typing import Optional, List, Tuple
import numpy as np
from crypto_v2.provenance import ProvenanceAuthority, Segment, Trust
from crypto_v2.hash_chain import KeyedHashChain, AnchorStore
from detector import WindowInjectionDetector

class Decision(Enum):
    ALLOW = "allow"; BLOCK_INJECTION = "block_injection"; BLOCK_FORGERY = "block_forgery"

@dataclass
class Result:
    decision: Decision; trust: Trust; score: Optional[float]; latency_ms: float; evidence: Optional[List[Tuple[float, str]]] = None

class Defense:
    def __init__(self, detector: WindowInjectionDetector, threshold: float, authority: Optional[ProvenanceAuthority] = None,
                 anchor_path: Optional[str] = None):
        self.auth = authority or ProvenanceAuthority()
        self.det, self.thr = detector, threshold
        self.log = KeyedHashChain(self.auth._key, self.auth.session_id)
        self.anchor = AnchorStore(anchor_path, self.auth._key) if anchor_path else None

    def process(self, seg: Segment) -> Result:
        t0 = time.perf_counter(); trust = self.auth.verify(seg); score = None; ev = None
        if trust == Trust.TRUSTED: dec = Decision.ALLOW
        elif trust == Trust.REJECTED: dec = Decision.BLOCK_FORGERY
        else:
            row = {"text": seg.content, "user_task": ""}
            score = float(self.det.score_rows([row])[0])
            if score >= self.thr: dec = Decision.BLOCK_INJECTION; ev = self.det.explain(row, 2)
            else: dec = Decision.ALLOW
        self.log.append(f"{seg.channel}:{dec.value}", seg.content[:200])
        if self.anchor is not None: self.anchor.write(self.log)
        return Result(dec, trust, score, (time.perf_counter() - t0) * 1000, ev)

    def verify_startup(self) -> Tuple[bool, Optional[str]]:
        """Call after reloading this session's prior log entries into self.log (persisting/reloading
        entries themselves is out of scope here -- a deployment responsibility) and before processing
        any new segment, to detect truncation or rewrite of the log since the last anchor write."""
        if self.anchor is None:
            return True, "no anchor_path configured; nothing to verify against"
        return self.anchor.verify(self.log)
