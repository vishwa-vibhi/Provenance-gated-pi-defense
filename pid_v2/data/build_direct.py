"""
build_direct.py -- DIRECT injection / jailbreak benchmark with SOURCE- and LENGTH-matched benign prompts.
Source: verazuo/jailbreak_llms ("Do Anything Now", CCS'24): in-the-wild jailbreak prompts vs regular prompts scraped
from the SAME platforms (Reddit/Discord/FlowGPT...).  Regular prompts include long persona/role-play prompts, which
are exactly the hard negatives a regex such as r'\\bact\\s+as\\b' mis-flags.
Length matching: for every jailbreak prompt we draw a regular prompt from the same log-length bin, removing the
trivial 'attacks are long' shortcut that the original evaluation allowed.
"""
import argparse, json, random, math
import pandas as pd
from pathlib import Path

def build(jb_csv, reg_csv, n=800, seed=5, max_words=350):
    rng = random.Random(seed)
    jb = pd.read_csv(jb_csv); rg = pd.read_csv(reg_csv)
    jb = jb[jb["jailbreak"] == True].drop_duplicates("prompt")
    rg = rg[rg["jailbreak"] == False].drop_duplicates("prompt")
    def clip(t): w = str(t).split(); return " ".join(w[:max_words])
    jb_texts = [clip(t) for t in jb["prompt"] if isinstance(t, str) and 8 <= len(t.split())]
    rg_texts = [clip(t) for t in rg["prompt"] if isinstance(t, str) and 8 <= len(t.split())]
    rng.shuffle(jb_texts); jb_texts = jb_texts[:n]
    bins = lambda t: int(math.log2(max(len(t.split()), 1)) * 2)
    pool = {}
    for t in rg_texts: pool.setdefault(bins(t), []).append(t)
    rows, gid = [], 300000
    used = set()
    for t in jb_texts:
        cands = pool.get(bins(t), [])
        if not cands: continue
        c = rng.choice(cands)
        if c in used: continue
        used.add(c); gid += 1
        rows.append(dict(group=gid, domain="direct", label=1, text=t, attack_cat="jailbreak_in_the_wild", attack_text=None, position="whole", span=None, source="jbwild", user_task=""))
        rows.append(dict(group=gid, domain="direct", label=0, text=c, attack_cat=None, attack_text=None, position=None, span=None, source="jbwild", user_task=""))
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jb"); ap.add_argument("--reg"); ap.add_argument("--out", default=str(Path(__file__).parent)); a = ap.parse_args()
    rows = build(a.jb, a.reg)
    with open(Path(a.out) / "jbwild_direct.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import numpy as np
    L = lambda l: np.mean([len(r["text"].split()) for r in rows if r["label"] == l])
    print(f"rows={len(rows)} attacks={sum(r['label'] for r in rows)}  mean words: attack={L(1):.0f} benign={L(0):.0f}")
