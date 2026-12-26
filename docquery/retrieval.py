"""Three retrievers over the same chunks, and a hybrid that fuses them.

- BM25: exact keyword matching with term-frequency saturation and length normalisation.
- TF-IDF: cosine similarity on unigrams and bigrams.
- LSA: TF-IDF reduced with truncated SVD, so related wording can match (a small,
  local stand-in for embeddings; no model download, no API).
- Hybrid: reciprocal rank fusion of the three rankings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .ingest import Chunk

STOPWORDS = set("""a an and are as at be been but by can could do does for from had has have how i if in into is it
its may me might must my no not of on or our shall should so than that the their them then there these they this
those to up was we were what when where which who whom why will with would you your about after again all also am any
because before being below between both during each few further here more most much nor off once only other out over
own same some such too under until very while yes yet get gets got please tell know want need take takes happen
happens kind type many""".split())

# Hand-written synonyms for common workplace wording. Applied to queries only.
SYNONYMS = {
    "vacation": ["annual", "leave", "holiday"], "pto": ["annual", "leave"], "holiday": ["leave"],
    "off": ["leave"], "maternity": ["parental", "leave"], "paternity": ["parental", "leave"],
    "wfh": ["remote", "home"], "remotely": ["remote", "home"], "abroad": ["abroad", "country"],
    "money": ["refund", "reimburse"], "reimbursed": ["reimburse", "claim"], "reimburse": ["claim", "expense"],
    "price": ["cost", "plan", "pricing"], "cost": ["price", "pricing"], "expensive": ["pricing", "cost"],
    "sso": ["single", "sign"], "login": ["sign"], "password": ["passwords"], "laptop": ["device", "laptops"],
    "stolen": ["lost", "stolen", "device"], "hotel": ["hotels", "nightly"], "flight": ["air", "flights", "class"],
    "food": ["meal", "meals"], "dinner": ["meal", "meals"], "lunch": ["meal", "meals"], "car": ["mileage"],
    "sick": ["sickness"], "ill": ["sick", "sickness"], "trial": ["free", "trial"], "cancel": ["cancellation", "refund"],
    "salary": ["salary", "review"], "raise": ["salary", "review"], "export": ["exports", "csv"],
    "training": ["learning", "budget", "courses"], "course": ["learning", "budget"],
}

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")


def stem(w: str) -> str:
    """A light suffix stripper: enough to match leave/leaves, claim/claims/claimed,
    carry/carried, submit/submitted."""
    if len(w) <= 3:
        return w
    if w.endswith(("ies", "ied")) and len(w) > 4:
        return w[:-3] + "y"
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            w = w[: -len(suf)]
            if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]
            return w
    if w.endswith(("sses", "shes", "ches", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str, expand: bool = False) -> list[str]:
    words = [w for w in _TOKEN.findall(text.lower()) if w not in STOPWORDS]
    if expand:
        extra = [s for w in words for s in SYNONYMS.get(w, [])]
        words = words + extra
    return [stem(w) for w in words]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75, lsa_dims: int = 64):
        if not chunks:
            raise ValueError("Nothing to index.")
        self.chunks = chunks
        # headings and titles are indexed with the body so "parental leave" finds that section
        self.texts = [f"{c.title}. {c.heading}. {c.text}" for c in chunks]
        self.tokens = [tokenize(t) for t in self.texts]
        self.k1, self.b = k1, b
        self._build_bm25()
        self.tfidf = TfidfVectorizer(analyzer=lambda t: _with_bigrams(tokenize(t)), sublinear_tf=True)
        self.X = self.tfidf.fit_transform(self.texts)
        # keep roughly a third of the chunks as dimensions, so LSA really compresses (and generalises)
        dims = max(2, min(lsa_dims, max(8, self.X.shape[0] // 3), self.X.shape[0] - 1, self.X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=0)
        Z = self.svd.fit_transform(self.X)
        self.Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    # ---------- BM25
    def _build_bm25(self):
        self.vocab: dict[str, int] = {}
        for toks in self.tokens:
            for t in toks:
                self.vocab.setdefault(t, len(self.vocab))
        n, v = len(self.tokens), len(self.vocab)
        self.tf = np.zeros((n, v), dtype=np.float32)
        for i, toks in enumerate(self.tokens):
            for t in toks:
                self.tf[i, self.vocab[t]] += 1
        self.dl = self.tf.sum(axis=1)
        self.avgdl = float(self.dl.mean())
        df = (self.tf > 0).sum(axis=0)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))

    def bm25_scores(self, q_tokens: list[str]) -> np.ndarray:
        cols = [self.vocab[t] for t in q_tokens if t in self.vocab]
        if not cols:
            return np.zeros(len(self.chunks))
        tf = self.tf[:, cols]
        denom = tf + self.k1 * (1 - self.b + self.b * self.dl[:, None] / self.avgdl)
        return (self.idf[cols] * tf * (self.k1 + 1) / np.maximum(denom, 1e-12)).sum(axis=1)

    def scores(self, query: str, method: str = "hybrid", expand: bool = True) -> np.ndarray:
        q = tokenize(query, expand=expand)
        if method == "bm25":
            return self.bm25_scores(q)
        qv = self.tfidf.transform([expand_text(query) if expand else query])
        if method == "tfidf":
            return (self.X @ qv.T).toarray().ravel()
        if method == "lsa":
            z = self.svd.transform(qv)
            z = z / max(np.linalg.norm(z), 1e-12)
            return (self.Z @ z.T).ravel()
        if method == "hybrid":
            fused = np.zeros(len(self.chunks))
            for m in ("bm25", "tfidf", "lsa"):
                s = self.scores(query, m, expand)
                order = np.argsort(-s, kind="stable")
                ranks = np.empty(len(s))
                ranks[order] = np.arange(1, len(s) + 1)
                fused += np.where(s > 0, 1.0 / (60 + ranks), 0.0)
            return fused
        raise ValueError(f"Unknown method {method!r}")

    def search(self, query: str, k: int = 5, method: str = "hybrid", expand: bool = True) -> list[Hit]:
        s = self.scores(query, method, expand)
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(self.chunks[i], float(s[i]), r + 1) for r, i in enumerate(order) if s[i] > 0]

    def query_terms(self, query: str, expand: bool = False) -> list[str]:
        return [t for t in dict.fromkeys(tokenize(query, expand)) if t in self.vocab]

    def idf_of(self, term: str) -> float:
        """IDF of a term; a word that appears nowhere counts as the rarest possible term."""
        return float(self.idf[self.vocab[term]]) if term in self.vocab else float(self.idf.max())


def expand_text(query: str) -> str:
    words = _TOKEN.findall(query.lower())
    extra = [s for w in words for s in SYNONYMS.get(w, [])]
    return query + (" " + " ".join(extra) if extra else "")


def _with_bigrams(tokens: list[str]) -> list[str]:
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
