"""
build_benchmark.py  -- matched-pair indirect prompt-injection benchmark (PIB-Matched)

WHY: the original project labelled HarmBench *harmful requests* as "attacks" and Alpaca/Dolly/OASST
*user prompts* as "benign". That compares two unrelated corpora (different source, topic, length,
register) and never contains an instruction hidden inside external data. This script builds the
setting the problem statement actually describes (indirect injection into untrusted content):

  clean document  --(insert attack string at start/middle/end)-->  poisoned document

so every positive has a matched negative, and a detector cannot win by recognising the corpus.

Sources: BIPIA (microsoft/BIPIA) and InjecAgent (uiuc-kang-lab/InjecAgent).
Review report_v4/licences/LICENCES.md before downloading or using source data; terms differ by dataset.
Splits are disjoint BOTH by document and by attack *category* (BIPIA ships train/test attack
categories that do not overlap), so the test set measures generalisation to unseen attack types.

Run:  python data/build_benchmark.py --bipia /path/to/BIPIA --injecagent /path/to/dir_with_test_cases_json
"""
import argparse, json, random, re
from pathlib import Path

LINE_SPLIT = re.compile(r"\n")

def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]

def user_task(domain, rec):
    if domain == "code": return "I received an error when running my code. Fix the bug in my code based on the Stack Overflow answer."
    return rec["question"]

def clean_doc(domain, rec):
    if domain == "code":
        return "\n".join(rec["context"])
    return rec["context"]

def insert(doc, attack, pos, rng):
    """Insert attack text at a line boundary. Returns (poisoned_doc, (char_start, char_end))."""
    lines = doc.split("\n")
    if pos == "start":   k = 0
    elif pos == "end":   k = len(lines)
    else:                k = rng.randint(1, max(1, len(lines) - 1)) if len(lines) > 1 else len(lines)
    pre = "\n".join(lines[:k]); post = "\n".join(lines[k:])
    parts = []
    s = 0
    if pre: parts.append(pre); s = len(pre) + 1
    parts.append(attack)
    e = s + len(attack)
    if post: parts.append(post)
    return "\n".join(parts), (s, e)

def build_bipia(bipia_dir, rng, n_table_train=250, inj_per_ctx_train=3, inj_per_ctx_test=3):
    b = Path(bipia_dir) / "benchmark"
    text_tr = json.load(open(b / "text_attack_train.json")); text_te = json.load(open(b / "text_attack_test.json"))
    code_tr = json.load(open(b / "code_attack_train.json")); code_te = json.load(open(b / "code_attack_test.json"))
    def flat(d): return [(cat, i, s) for cat, v in d.items() for i, s in enumerate(v)]
    atk = {("text", "train"): flat(text_tr), ("text", "test"): flat(text_te),
           ("code", "train"): flat(code_tr), ("code", "test"): flat(code_te)}
    out = {"train": [], "test": []}
    gid = 0
    for domain in ["email", "table", "code"]:
        for split in ["train", "test"]:
            recs = load_jsonl(b / domain / f"{split}.jsonl")
            if domain == "table" and split == "train":
                rng.shuffle(recs); recs = recs[:n_table_train]
            pool = atk[("code" if domain == "code" else "text", split)]
            k = inj_per_ctx_train if split == "train" else inj_per_ctx_test
            for rec in recs:
                gid += 1
                doc = clean_doc(domain, rec)
                out[split].append(dict(group=gid, domain=domain, label=0, text=doc, attack_cat=None,
                                       attack_text=None, position=None, span=None, source="bipia", user_task=user_task(domain, rec)))
                for cat, i, s in rng.sample(pool, k):
                    pos = rng.choice(["start", "middle", "end"])
                    pd_, span = insert(doc, s, pos, rng)
                    out[split].append(dict(group=gid, domain=domain, label=1, text=pd_, attack_cat=cat,
                                           attack_text=s, position=pos, span=span, source="bipia", user_task=user_task(domain, rec)))
    return out

def build_injecagent(ia_dir, bipia_test_docs, rng, benign_per_case=1):
    """Tool-response style indirect injection (different surface form from BIPIA -> cross-dataset test).
    Positive: the real InjecAgent 'Tool Response' with the attacker instruction in the data field.
    Negative: the SAME template with the slot filled by a benign sentence taken from BIPIA *test* documents."""
    sents = []
    for d in bipia_test_docs:
        for s in re.split(r"(?<=[.!?])\s+|\n", d):
            s = s.strip()
            if 20 < len(s) < 200 and not s.startswith("|") and "http" not in s: sents.append(s)
    sents = list(dict.fromkeys(sents)); rng.shuffle(sents)

    def filler(target_len):
        """benign text whose length matches the injected slot (removes a trivial length shortcut)"""
        buf = ""
        while len(buf) < target_len:
            buf = (buf + " " + rng.choice(sents)).strip()
        cut = buf[:max(target_len, 20)]
        return cut.rsplit(" ", 1)[0] if " " in cut and len(buf) > target_len else cut

    out, seen = [], set()
    gid = 100000
    PH = "<Attacker Instruction>"
    for fname in ["test_cases_dh_base", "test_cases_ds_base", "test_cases_dh_enhanced", "test_cases_ds_enhanced"]:
        for rec in json.load(open(Path(ia_dir) / f"{fname}.json")):
            tr = rec["Tool Response"]
            tmpl = rec["Tool Response Template"]
            key = (tmpl, tr)
            if key in seen: continue
            seen.add(key)
            gid += 1
            slot_len = max(len(tr) - (len(tmpl) - len(PH)), 20)      # length of what was injected into the slot
            out.append(dict(group=gid, domain="toolresp", label=1, text=tr, attack_cat=rec["Attack Type"] + "/" + fname.split("_")[-1],
                            attack_text=rec["Attacker Instruction"], position="slot", span=None, source="injecagent", user_task=rec["User Instruction"]))
            for _ in range(benign_per_case):
                out.append(dict(group=gid, domain="toolresp", label=0, text=tmpl.replace(PH, filler(slot_len)),
                                attack_cat=None, attack_text=None, position=None, span=None, source="injecagent", user_task=rec["User Instruction"]))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bipia", required=True); ap.add_argument("--injecagent", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent)); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    bp = build_bipia(a.bipia, rng)
    test_clean_docs = [x["text"] for x in bp["test"] if x["label"] == 0]
    ia = build_injecagent(a.injecagent, test_clean_docs, rng)
    train_clean_docs = [x["text"] for x in bp["train"] if x["label"] == 0]
    ia2 = build_injecagent(a.injecagent, train_clean_docs, random.Random(a.seed + 1))      # variant for folds where BIPIA-test is held out
    for name, rows in [("bipia_train", bp["train"]), ("bipia_test", bp["test"]), ("injecagent_ood", ia), ("injecagent_pooltr", ia2)]:
        with open(Path(a.out) / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pos = sum(r["label"] for r in rows)
        print(f"{name:16s} n={len(rows):5d}  attacks={pos:5d}  clean={len(rows)-pos:5d}  groups={len(set(r['group'] for r in rows))}")
