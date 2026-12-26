import pytest

from docquery import evaluation
from docquery.answer import answer
from docquery.retrieval import Index, stem, tokenize


@pytest.mark.parametrize("a,b", [("leaves", "leave"), ("carried", "carry"), ("submitted", "submit"),
                                 ("policies", "policy"), ("booking", "book"), ("expenses", "expense")])
def test_stemmer_conflates(a, b):
    assert stem(a) == stem(b)


def test_tokenize_drops_stopwords_and_expands():
    assert "the" not in tokenize("What is the hotel limit?")
    assert "annual" in tokenize("How much vacation?", expand=True)
    assert "annual" not in tokenize("How much vacation?", expand=False)


@pytest.mark.parametrize("method", ["bm25", "tfidf", "lsa", "hybrid"])
def test_each_method_finds_obvious_section(index, method):
    hits = index.search("hotel nightly limit London", k=3, method=method)
    assert any("Hotel" in h.chunk.heading or "hotel" in h.chunk.text.lower() for h in hits)
    assert [h.rank for h in hits] == [1, 2, 3]


def test_empty_and_stopword_query_returns_nothing(index):
    assert index.search("", k=3) == []
    assert index.search("what is the", k=3) == []


def test_oov_terms_get_max_idf(index):
    assert index.idf_of("zzqx") >= max(index.idf_of(t) for t in ["leave", "hotel"])


def test_answer_quotes_source_verbatim(index):
    a = answer(index, "How many days of annual leave do full-time employees get?")
    assert not a.abstained and "24 days" in a.text
    assert a.citations and "Leave" in a.citations[0]
    for sent, chunk in a.sentences:
        assert sent in chunk.text


@pytest.mark.parametrize("q", ["What is the capital of France?", "How do I reset the office coffee machine?"])
def test_out_of_scope_is_declined(index, q):
    a = answer(index, q)
    assert a.abstained and a.confidence == "None" and not a.citations


def test_threshold_controls_abstention(index):
    q = "How do I book a meeting room?"
    assert answer(index, q, threshold=0.5).abstained
    assert not answer(index, q, threshold=0.3).abstained


def test_small_index_builds():
    from docquery.ingest import Chunk
    idx = Index([Chunk("a-0", "a.md", "A", "Intro", "Cats sleep a lot."),
                 Chunk("b-0", "b.md", "B", "Intro", "Dogs bark at night.")])
    assert idx.search("dogs bark", k=1)[0].chunk.id == "b-0"


def test_evaluation_matches_readme_numbers(index):
    s = evaluation.compare(index).set_index("method")
    h = s.loc["hybrid"]
    assert h["standard_hit@3"] == 1.0 and h["standard_answer_accuracy"] == 1.0
    assert h["out_of_scope_declined"] == 1.0
    assert 0.4 <= h["paraphrased_answer_accuracy"] <= 0.7
    assert len(evaluation.IN_SCOPE) == 39 and len(evaluation.PARAPHRASED) == 8 and len(evaluation.OUT_OF_SCOPE) == 8


def test_evaluation_labels_point_to_real_sections(index):
    pairs = {(c.doc, c.heading) for c in index.chunks}
    for _, doc, heading, _ in evaluation.IN_SCOPE + evaluation.PARAPHRASED:
        assert (doc, heading) in pairs, (doc, heading)
