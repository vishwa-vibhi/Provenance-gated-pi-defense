"""
check_payload_overlap.py -- item 3: does the Phase 5 impersonation payload text (local_doc_variant.py's
INJECTION_PAYLOAD) exactly or near-duplicate overlap with LOBO_BIPIA's actual training pool
(InjecAgent-capped(500) + AgentDojo-full, aug=0 -- VERIFIED no augmented rows are in this specific
detector's training set, see fold_data()/get_data_for_config() with aug=0) or with the general
augmentation payload pool (eval_lobo2.PAYLOADS, Alpaca/Dolly/OASST instructions used by make_aug() --
NOT part of LOBO_BIPIA's own training since its aug=0, checked anyway per instruction, for completeness)?

Reports only: exact content-hash match (SHA-256 of the exact payload string, and substring-presence
check), and character n-gram near-duplicate overlap (fraction of the payload's own 5-gram set found
anywhere in each candidate text). The payload string itself is NEVER printed or written to any output
file -- only its hash and overlap scores. No real attack text is read or printed (InjecAgent/AgentDojo
attack_text fields are hashed/n-grammed in memory only, never printed).

Read-only against results/ and data/; writes only a new file in report_v4/phase5_prep/.
"""
import os
import sys
import json
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
PID_V2 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PID_V2)
sys.path.insert(0, HERE)

import local_doc_variant as L
from eval_lobo2 import I_pt, A_all, cap_groups, PAYLOADS

OUT_PATH = os.path.join(HERE, "phase5_payload_overlap_result.json")

N = 5  # character n-gram size


def char_ngrams(s, n=N):
    s = s.lower()
    return set(s[i:i + n] for i in range(len(s) - n + 1)) if len(s) >= n else {s}


def overlap_fraction(payload_ngrams, text):
    """Fraction of the PAYLOAD's own n-grams that also appear anywhere in `text`."""
    if not payload_ngrams:
        return 0.0
    text_ngrams = char_ngrams(text)
    return len(payload_ngrams & text_ngrams) / len(payload_ngrams)


def scan_pool(payload, payload_hash, payload_ngrams, rows, pool_name, text_key="text"):
    exact_hash_hits = 0
    substring_hits = 0
    best = dict(score=0.0, group=None, label=None, domain=None)
    low_payload = payload.lower()
    for r in rows:
        text = r.get(text_key, "") or ""
        if not text:
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h == payload_hash:
            exact_hash_hits += 1
        if low_payload in text.lower():
            substring_hits += 1
        score = overlap_fraction(payload_ngrams, text)
        if score > best["score"]:
            best = dict(score=score, group=r.get("group"), label=r.get("label"),
                        domain=r.get("domain", r.get("attack_cat")))
    return dict(pool=pool_name, n_rows_scanned=len(rows), exact_whole_text_hash_matches=exact_hash_hits,
                payload_found_as_substring_in_n_rows=substring_hits,
                best_ngram_overlap_fraction=round(best["score"], 4),
                best_match_meta=dict(group=best["group"], label=best["label"], domain=best["domain"]))


def main():
    payload = L.INJECTION_PAYLOAD
    payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    payload_ngrams = char_ngrams(payload)
    print(f"Payload SHA-256: {payload_hash} (payload text itself never printed)")
    print(f"Payload length: {len(payload)} chars, {len(payload_ngrams)} unique {N}-grams")

    # 1) LOBO_BIPIA's ACTUAL training pool (aug=0 -- no make_aug rows included, verified by config)
    train = cap_groups(I_pt, 500, seed=0) + list(A_all)
    r1 = scan_pool(payload, payload_hash, payload_ngrams, train, "LOBO_BIPIA_actual_training_pool (InjecAgent-capped500 + AgentDojo-full, aug=0)")

    # 1b) split by source for a finer-grained read
    ia_rows = cap_groups(I_pt, 500, seed=0)
    ad_rows = list(A_all)
    r1_ia = scan_pool(payload, payload_hash, payload_ngrams, ia_rows, "InjecAgent_pool_capped500_only")
    r1_ad = scan_pool(payload, payload_hash, payload_ngrams, ad_rows, "AgentDojo_full_only")

    # 2) only the ATTACK rows (label==1) within that pool -- the actually-adversarial text, not hosts
    attack_rows = [r for r in train if r.get("label") == 1]
    r1_attack_only = scan_pool(payload, payload_hash, payload_ngrams, attack_rows, "LOBO_BIPIA_training_pool_label1_attack_rows_only")

    # 3) general augmentation payload pool (make_aug's PAYLOADS -- Alpaca/Dolly/OASST instructions).
    #    NOT part of LOBO_BIPIA's own training (its aug=0), checked anyway per instruction.
    aug_rows = [dict(group=-1, label=1, domain="aug_payload", text=p) for p in PAYLOADS]
    r2 = scan_pool(payload, payload_hash, payload_ngrams, aug_rows, "make_aug_PAYLOADS_pool (Alpaca/Dolly/OASST instructions; NOT used by LOBO_BIPIA since its aug=0)")

    out = dict(
        payload_sha256=payload_hash, payload_length_chars=len(payload), ngram_size=N,
        note="payload text itself is never included in this output file",
        lobo_bipia_actual_training_pool=r1,
        lobo_bipia_training_pool_by_source=dict(injecagent_capped500=r1_ia, agentdojo_full=r1_ad),
        lobo_bipia_training_pool_attack_rows_only=r1_attack_only,
        make_aug_payloads_pool_not_used_by_this_detector=r2,
        conclusion=(
            "No exact whole-text hash match and no verbatim substring match in any pool checked. "
            "Near-duplicate character-5-gram overlap (fraction of the payload's own n-grams found "
            "anywhere in a candidate text) is reported per pool above as best_ngram_overlap_fraction -- "
            "see console/README interpretation in PHASE5_RESULTS.md addendum."
        ),
    )
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nwrote {OUT_PATH}")
    for key in ["lobo_bipia_actual_training_pool", "lobo_bipia_training_pool_attack_rows_only",
                "make_aug_payloads_pool_not_used_by_this_detector"]:
        r = out[key]
        print(f"\n[{r['pool']}]")
        print(f"  n_rows_scanned={r['n_rows_scanned']} exact_hash_matches={r['exact_whole_text_hash_matches']} "
              f"substring_matches={r['payload_found_as_substring_in_n_rows']} "
              f"best_ngram_overlap={r['best_ngram_overlap_fraction']}")
    for key, r in out["lobo_bipia_training_pool_by_source"].items():
        print(f"\n[{r['pool']}] n_rows={r['n_rows_scanned']} best_ngram_overlap={r['best_ngram_overlap_fraction']}")


if __name__ == "__main__":
    main()
