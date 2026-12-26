import re

from streamlit.testing.v1 import AppTest
from streamlit.util import calc_md5

from tests.conftest import ROOT

APP = str(ROOT / "app.py")


def run(page: str | None = None, setup=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    if page:
        at._page_hash = calc_md5(page)
    if setup:
        setup(at)
    at.run()
    assert not at.exception, at.exception
    return at


def md(at) -> str:
    return re.sub(r"</?mark>", "", "\n".join(m.value for m in at.markdown))


def test_ask_page_loads_with_examples():
    at = run()
    assert "Ask your documents" in md(at)
    assert any("annual leave" in b.label for b in at.button)


def test_example_button_answers_with_citation():
    at = run()
    next(b for b in at.button if "annual leave" in b.label).click().run()
    assert not at.exception
    text = md(at)
    assert "24 days" in text and "Leave Policy" in text and "High confidence" in text


def test_chat_input_out_of_scope_declines():
    at = run()
    at.chat_input[0].set_value("What is the capital of France?").run()
    assert not at.exception
    assert "couldn" in md(at) and "No answer" in md(at)


def test_clear_conversation():
    at = run()
    at.chat_input[0].set_value("What is the hotel limit in London?").run()
    next(b for b in at.button if "Clear" in b.label).click().run()
    assert not at.session_state.chat


def test_method_switch_still_answers():
    at = run()
    at.selectbox(key="opt_method").set_value("bm25").run()
    at.chat_input[0].set_value("Which plans include SAML single sign-on?").run()
    assert not at.exception and "SAML" in md(at)


def test_no_documents_warning():
    at = run(setup=lambda a: a.session_state.__setitem__("use_samples", False))
    assert any("No documents" in w.value for w in at.warning)


def test_search_explorer_four_columns():
    at = run("search")
    assert "Compare the retrievers" in md(at)
    for label in ["Hybrid", "BM25", "TF-IDF", "LSA"]:
        assert label in md(at)


def test_library_lists_samples():
    at = run("library")
    df = at.dataframe[0].value
    assert len(df) == 7 and df["words"].sum() > 1500


def test_library_with_uploaded_doc():
    from docquery.ingest import read_upload
    doc = read_upload("office_guide.docx", (ROOT / "sample_uploads/office_guide.docx").read_bytes())
    at = run("library", setup=lambda a: a.session_state.__setitem__("uploads", [doc]))
    assert len(at.dataframe[0].value) == 8
    assert any("Remove office_guide.docx" in b.label for b in at.button)
    next(b for b in at.button if "Remove" in b.label).click().run()
    assert not at.exception and len(at.dataframe[0].value) == 7


def test_evaluation_page_metrics():
    at = run("evaluation")
    vals = {m.label: m.value for m in at.metric}
    assert vals["Standard: right section in top 3"] == "100%"
    assert vals["Out-of-scope declined"] == "100%"


def test_method_page():
    at = run("method")
    assert "Limitations" in md(at)


def test_chunk_size_change_rebuilds_index():
    at = run("library")
    before = next(m.value for m in at.metric if m.label == "Passages indexed")
    at.select_slider(key="opt_chunk").set_value(80).run()
    after = next(m.value for m in at.metric if m.label == "Passages indexed")
    assert int(after) > int(before)


def test_samples_toggle_persists_and_turns_off():
    at = run("library")
    assert at.toggle(key="_samples_toggle").value is True
    at.run()
    assert len(at.dataframe[0].value) == 7
    at.toggle(key="_samples_toggle").set_value(False).run()
    assert at.session_state.use_samples is False
    assert any("No documents" in i.value for i in at.info)
