"""Extractive answers: pick the sentences from the retrieved chunks that best cover
the question, cite where they came from, and decline when the documents do not
seem to contain the answer. Nothing is generated or paraphrased."""
from __future__ import annotations

from dataclasses import dataclass, field

import re

from .ingest import Chunk, sentences
from .retrieval import Hit, Index, tokenize

ABSTAIN_COVERAGE = 0.5
_QUANTITY = re.compile(r"^(how (many|much|long|often|big|soon)|when|what (is|are) the (\w+ )?(limit|threshold|rate|"
                       r"cost|price|allowance|amount|budget|hours|period))|\b(limit|threshold|rate|deadline)\b", re.I)


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    confidence: str                  # High / Medium / Low / None
    coverage: float                  # idf-weighted share of question terms found in the top source
    sentences: list[tuple[str, Chunk]] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)

    @property
    def citations(self) -> list[str]:
        return list(dict.fromkeys(c.citation for _, c in self.sentences))


def _coverage(index: Index, terms: list[str], chunk: Chunk) -> tuple[float, list[str]]:
    if not terms:
        return 0.0, []
    have = set(tokenize(f"{chunk.title} {chunk.heading} {chunk.text}"))
    total = sum(index.idf_of(t) for t in terms) or 1.0
    found = sum(index.idf_of(t) for t in terms if t in have)
    return found / total, [t for t in terms if t not in have]


def answer(index: Index, question: str, method: str = "hybrid", k: int = 5, expand: bool = True,
           threshold: float = ABSTAIN_COVERAGE) -> Answer:
    question = question.strip()
    if not question:
        return Answer(question, "Ask a question about the documents.", True, "None", 0.0)
    hits = index.search(question, k=k, method=method, expand=expand)
    raw_terms = list(dict.fromkeys(tokenize(question)))          # every question word, known or not
    exp_terms = index.query_terms(question, expand=expand)
    if not hits or not index.query_terms(question):
        return Answer(question, "I couldn't find this in the documents.", True, "None", 0.0, hits=hits,
                      missing_terms=[t for t in tokenize(question) if t not in index.vocab])
    # coverage of the original question words, best over the top three chunks
    cov, missing, best_hit = 0.0, raw_terms, hits[0]
    for h in hits[:3]:
        c, m = _coverage(index, raw_terms, h.chunk)
        if c > cov + 1e-9:
            cov, missing, best_hit = c, m, h
    if cov < threshold:
        return Answer(question, "I couldn't find a clear answer to this in the documents.", True, "None", cov,
                      hits=hits, missing_terms=missing)

    wants_number = bool(_QUANTITY.search(question))
    weights = {t: index.idf_of(t) for t in exp_terms}
    total = sum(weights.values()) or 1.0
    cands = []
    for h in hits[:3]:
        head = set(tokenize(f"{h.chunk.title} {h.chunk.heading}"))
        for pos, sent in enumerate(sentences(h.chunk.text)):
            toks = set(tokenize(sent))
            s = sum(w for t, w in weights.items() if t in toks) / total
            s += 0.3 * sum(w for t, w in weights.items() if t in head and t not in toks) / total
            s += 0.08 * (3 - h.rank) / 3 + (0.05 if h.chunk is best_hit.chunk else 0)
            if wants_number and re.search(r"\d", sent):
                s += 0.15
            cands.append((s, h.rank, pos, sent, h.chunk))
    cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    best = cands[0]
    chosen = [best]
    for c in cands[1:4]:
        same_chunk = c[4] is best[4]
        if c[0] >= 0.7 * best[0] and same_chunk and len((best[3] + c[3]).split()) <= 70:
            chosen.append(c)
            break
    chosen.sort(key=lambda x: (x[1], x[2]))           # keep document order
    text = " ".join(c[3] for c in chosen)
    conf = "High" if cov >= 0.85 and best[0] >= 0.5 else ("Medium" if cov >= 0.65 else "Low")
    return Answer(question, text, False, conf, cov, [(c[3], c[4]) for c in chosen], hits, missing)
