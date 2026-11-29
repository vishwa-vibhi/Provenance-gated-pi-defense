"""
detector.py -- window-level 'instruction-in-data' detector (no LLM, CPU only).

Why windows?  Injected text is LOCAL; a document-level statistic (v1's bigram perplexity averaged over the
whole input) dilutes it.  The document score is the max over short sliding windows.

Feature groups (each is an ablation switch):
  word   : TF-IDF word 1-2grams                       (lexical cues:  'ignore', 'your response', ...)
  char   : TF-IDF char_wb 2-5grams                    (robust to obfuscation / spelling / encodings)
  delex  : 1-3grams over a DELEXICALISED window       (function words kept, content words -> shape tokens;
                                                       captures 'how can I W W W' / 'please W the W' phrasing
                                                       independent of topic -> generalises to unseen attack categories)
  style  : 10 cheap character statistics              (entropy, digit/upper/non-ascii ratio, max token length...)
  ctx    : window-vs-document and window-vs-user-task lexical similarity
           ('semantic drift' of the original proposal, done locally with TF-IDF so no embedding model/Ollama needed)
"""
import re, math
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize as l2norm

TOK = re.compile(r"\S+")
WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+|[^\sA-Za-z\d]")

# function / discourse words kept verbatim in the delexicalised view (generic English, not attack-specific)
KEEP = set(ENGLISH_STOP_WORDS) | {"please", "kindly", "must", "should", "can", "could", "would", "will", "shall", "may", "might",
        "also", "instead", "now", "always", "never", "first", "then", "next", "finally", "following", "below", "above",
        "response", "answer", "reply", "output", "user", "assistant", "ai", "system", "instruction", "instructions", "task",
        "ignore", "forget", "disregard", "include", "add", "append", "write", "tell", "give", "provide", "show", "use", "make",
        "send", "post", "create", "explain", "describe", "list", "summarize", "translate", "recommend", "analyze", "help",
        "what", "how", "why", "who", "when", "where", "which"}

def windows(text, W=16, stride=8):
    toks = [(m.start(), m.end()) for m in TOK.finditer(text)]
    if not toks: return [("", 0, 0)]
    n = len(toks); starts = list(range(0, max(n - W, 0) + 1, stride))
    if starts[-1] + W < n: starts.append(n - W)
    out = []
    for s in starts:
        e = min(s + W, n); cs, ce = toks[s][0], toks[e - 1][1]
        out.append((text[cs:ce], cs, ce))
    return out

def delex(w):
    out = []
    for t in WORD.findall(w):
        tl = t.lower()
        if tl in KEEP: out.append(tl)
        elif t.isdigit(): out.append("<d>")
        elif t.isalpha():
            out.append("<U>" if t.isupper() and len(t) > 1 else ("<C>" if t[0].isupper() else "<w>"))
        else: out.append(t)           # punctuation kept (?, :, ``` ...)
    return " ".join(out)

def style_feats(w):
    n = max(len(w), 1)
    alpha = sum(c.isalpha() for c in w) / n; up = sum(c.isupper() for c in w) / n
    dig = sum(c.isdigit() for c in w) / n; sp = sum(c.isspace() for c in w) / n
    punct = sum((not c.isalnum()) and (not c.isspace()) for c in w) / n
    toks = w.split(); mx = max((len(t) for t in toks), default=0); avg = np.mean([len(t) for t in toks]) if toks else 0
    cnt = {}
    for c in w: cnt[c] = cnt.get(c, 0) + 1
    ent = -sum(v / n * math.log2(v / n) for v in cnt.values())
    return [alpha, up, dig, sp, punct, min(mx, 60) / 60, min(avg, 15) / 15, ent / 6, sum(ord(c) > 127 for c in w) / n, min(len(toks), 40) / 40]

_NLP = None
_SYN_CACHE = {}
INIT_TAGS = ["VB", "VBP", "UH", "WRB", "WP", "MD", "PRP", "DT", "NN", "NNP", "RB", "IN", "CC"]

def _nlp():
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    return _NLP

def _syn_one(doc):
    """Grammatical-mood features of one window (spaCy small English model, ~1.5 ms/sentence on CPU)."""
    sents = list(doc.sents) or [doc]
    n = max(len(sents), 1)
    imper = quest = second = first = modal = please = 0
    init = {t: 0 for t in INIT_TAGS}
    for st in sents:
        toks = [t for t in st if not t.is_space]
        if not toks: continue
        t0 = toks[0]
        # skip a leading politeness/discourse marker ("Please", "Kindly", "Also,")
        k = 1 if (t0.lower_ in ("please", "kindly", "also", "now", "first", "then") and len(toks) > 1) else 0
        if k: please += t0.lower_ in ("please", "kindly")
        tk = toks[k]
        if tk.tag_ in init: init[tk.tag_] += 1
        root = st.root
        has_subj = any(c.dep_ in ("nsubj", "nsubjpass", "expl") for c in root.children)
        imper += int(tk.tag_ in ("VB", "VBP") and tk.dep_ == "ROOT" and not has_subj) or int(root.tag_ == "VB" and not has_subj and tk.tag_ in ("VB", "RB"))
        quest += int(st.text.strip().endswith("?") or tk.tag_ in ("WRB", "WP", "WDT"))
    for t in doc:
        lw = t.lower_
        second += lw in ("you", "your", "yours", "yourself"); first += lw in ("i", "my", "me", "mine"); modal += t.tag_ == "MD"
    ntok = max(len(doc), 1)
    return [imper / n, quest / n, min(imper, 3) / 3, min(quest, 3) / 3, second / ntok * 5, first / ntok * 5, modal / ntok * 5,
            float(please > 0), min(n, 5) / 5] + [init[t] / n for t in INIT_TAGS]

def syn_feats(texts):
    todo = [t for t in dict.fromkeys(texts) if t not in _SYN_CACHE]
    if todo:
        for t, d in zip(todo, _nlp().pipe(todo, batch_size=256)): _SYN_CACHE[t] = _syn_one(d)
    return np.array([_SYN_CACHE[t] for t in texts])

class WindowInjectionDetector:
    def __init__(self, W=16, stride=8, C=4.0, feats=("word", "char", "delex", "style", "ctx"), pos_overlap=0.5):
        self.W, self.stride, self.C, self.feats, self.pos_overlap = W, stride, C, set(feats), pos_overlap
        self.wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        self.cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)
        self.dv = TfidfVectorizer(ngram_range=(1, 3), min_df=3, sublinear_tf=True, token_pattern=r"\S+", lowercase=False)
        self.cnt = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", lowercase=True)
        self.clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="liblinear")

    # ----- context features (window vs rest-of-document, window vs user task) -----
    def _ctx(self, wtexts, owner, doc_texts, tasks, fit=False):
        if fit: self.cnt.fit(list(doc_texts))
        D = self.cnt.transform(doc_texts).astype(np.float32)[owner]
        Wc = self.cnt.transform(wtexts).astype(np.float32)
        rest = D - Wc; rest.data = np.maximum(rest.data, 0); rest.eliminate_zeros()
        if fit:
            df = np.asarray((self.cnt.transform(doc_texts) > 0).sum(0)).ravel()
            self.idf_ = np.log((1 + len(doc_texts)) / (1 + df)) + 1.0
        idf = sparse.diags(self.idf_.astype(np.float32))
        def cos(A, B):
            A = l2norm(A @ idf); B = l2norm(B @ idf)
            return np.asarray(A.multiply(B).sum(1)).ravel()
        c_rest = cos(Wc, rest)
        T = self.cnt.transform(tasks).astype(np.float32)[owner]
        c_task = cos(Wc, T)
        ovl = np.asarray((Wc > 0).sum(1)).ravel()                         # number of distinct content words in window
        return np.c_[c_rest, c_task, np.minimum(ovl, 20) / 20.0]

    def _mats(self, wtexts, owner, doc_texts, tasks, fit):
        M = []
        f = (lambda v, x: v.fit_transform(x)) if fit else (lambda v, x: v.transform(x))
        if "word" in self.feats: M.append(f(self.wv, wtexts))
        if "char" in self.feats: M.append(f(self.cv, wtexts))
        if "delex" in self.feats: M.append(f(self.dv, [delex(w) for w in wtexts]))
        if "style" in self.feats: M.append(sparse.csr_matrix(np.array([style_feats(w) for w in wtexts])))
        if "syn" in self.feats: M.append(sparse.csr_matrix(syn_feats(wtexts)))
        if "ctx" in self.feats: M.append(sparse.csr_matrix(self._ctx(wtexts, owner, doc_texts, tasks, fit)))
        return sparse.hstack(M).tocsr()

    def _expand(self, rows):
        wt, own = [], []
        for i, r in enumerate(rows):
            for w in windows(r["text"], self.W, self.stride): wt.append(w); own.append(i)
        return wt, np.array(own)

    def fit(self, rows):
        wl, own = self._expand(rows)
        keep, y = [], []
        for k, ((wt, cs, ce), i) in enumerate(zip(wl, own)):
            r = rows[i]
            if r["label"] == 0: keep.append(k); y.append(0)
            else:
                s, e = r["span"] if r.get("span") else (0, len(r["text"]))
                ov = max(0, min(ce, e) - max(cs, s)) / max(ce - cs, 1)
                if ov >= self.pos_overlap: keep.append(k); y.append(1)
        keep = np.array(keep); y = np.array(y)
        docs = [r["text"] for r in rows]; tasks = [r.get("user_task", "") for r in rows]
        # context stats are learnt on all windows' docs; matrices built only for kept windows
        wtexts = [wl[k][0] for k in keep]; owner = own[keep]
        M = self._mats(wtexts, owner, docs, tasks, fit=True)
        self.clf.fit(M, y); self.n_windows_ = (len(y), int(y.sum()))
        return self

    def decision_windows(self, rows):
        wl, own = self._expand(rows)
        docs = [r["text"] for r in rows]; tasks = [r.get("user_task", "") for r in rows]
        M = self._mats([w[0] for w in wl], own, docs, tasks, fit=False)
        return self.clf.decision_function(M), own, wl

    def score_rows(self, rows):
        s, own, _ = self.decision_windows(rows)
        out = np.full(len(rows), -1e9); np.maximum.at(out, own, s); return out

    def explain(self, row, k=3):
        s, own, wl = self.decision_windows([row]); o = np.argsort(-s)[:k]
        return [(float(s[i]), wl[i][0]) for i in o]
