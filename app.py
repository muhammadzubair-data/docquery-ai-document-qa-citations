"""DocQuery AI | ZubairLabs: ask questions of your documents and get cited answers."""
from __future__ import annotations

import hashlib
import re
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from docquery import evaluation
from docquery.answer import answer
from docquery.ingest import MAX_FILES, IngestError, chunk_documents, load_samples, read_upload
from docquery.retrieval import Index, stem, tokenize

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="DocQuery AI | ZubairLabs", page_icon="assets/icon.svg", layout="wide")

st.markdown("""
<style>
.dq-hero{background:linear-gradient(120deg,#1e1b4b 0%,#312e81 50%,#2563eb 100%);border-radius:18px;
 padding:26px 30px 22px;margin:0 0 18px;color:#fff;position:relative;overflow:hidden}
.dq-hero:after{content:"";position:absolute;right:-50px;top:-70px;width:280px;height:280px;border-radius:50%;
 background:radial-gradient(circle,rgba(255,255,255,.16),rgba(255,255,255,0) 70%)}
.dq-eyebrow{font-size:.74rem;letter-spacing:.14em;text-transform:uppercase;color:#c7d2fe;font-weight:600}
.dq-hero h1{color:#fff;font-size:2rem;margin:.2rem 0 .3rem;padding:0;line-height:1.2}
.dq-hero p{color:#e0e7ff;margin:0 0 .8rem;max-width:880px}
.dq-pill{display:inline-block;font-size:.78rem;padding:3px 10px;border-radius:999px;margin:0 6px 4px 0;
 background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.28);color:#fff}
.dq-pill.warn{background:rgba(251,179,21,.22);border-color:rgba(251,179,21,.6)}
.dq-cite{font-size:.85rem;opacity:.85}
.dq-badge{display:inline-block;font-size:.75rem;font-weight:600;padding:2px 9px;border-radius:999px;margin-right:6px}
.dq-High{background:rgba(12,163,12,.16);color:#0a7d0a}
.dq-Medium{background:rgba(251,179,21,.2);color:#9a6700}
.dq-Low{background:rgba(236,131,90,.2);color:#b4471a}
.dq-None{background:rgba(120,120,120,.18);color:inherit}
mark{background:rgba(250,204,21,.45);color:inherit;padding:0 2px;border-radius:3px}
</style>""", unsafe_allow_html=True)


def _dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


if _dark():
    st.markdown("<style>.dq-High{color:#7ee07e}.dq-Medium{color:#f7c948}.dq-Low{color:#f4a27f}</style>",
                unsafe_allow_html=True)

METHODS = {"hybrid": "Hybrid (BM25 + TF-IDF + LSA)", "bm25": "BM25 (keywords)", "tfidf": "TF-IDF (cosine)",
           "lsa": "LSA (latent semantic)"}
EXAMPLES = ["How many days of annual leave do full-time employees get?", "What is the hotel limit in London?",
            "Can I get a refund on an annual plan?", "Which plans include SAML single sign-on?",
            "What should I do if my laptop is stolen?", "How many days a year can I work abroad?"]


# ---------------------------------------------------------------- state & index
def init_state():
    ss = st.session_state
    ss.setdefault("uploads", [])          # list of Document
    ss.setdefault("use_samples", True)
    ss.setdefault("chat", [])             # list of dict(question, answer)
    ss.setdefault("uploader_gen", 0)
    ss.setdefault("opt_method", "hybrid")
    ss.setdefault("opt_k", 5)
    ss.setdefault("opt_chunk", 120)
    ss.setdefault("opt_expand", True)
    ss.setdefault("opt_threshold", 0.5)


@st.cache_resource(show_spinner=False)
def samples():
    return load_samples(ROOT / "sample_docs")


def active_docs():
    ss = st.session_state
    return (list(samples()) if ss.use_samples else []) + list(ss.uploads)


@st.cache_resource(show_spinner="Building the search index…", max_entries=8)
def build_index(key: str, _docs, chunk_words: int) -> Index:
    return Index(chunk_documents(_docs, max_words=chunk_words))


def current_index():
    docs = active_docs()
    if not docs:
        return None, docs
    key = hashlib.sha1("|".join(f"{d.name}:{d.words}:{d.sections[0].text[:80]}" for d in docs).encode()).hexdigest()
    return build_index(key, docs, st.session_state.opt_chunk), docs


def hero(eyebrow: str, title: str, text: str):
    st.markdown(
        f'<div class="dq-hero"><div class="dq-eyebrow">{escape(eyebrow)}</div><h1>{escape(title)}</h1>'
        f'<p>{escape(text)}</p><span class="dq-pill">Runs locally · no paid APIs</span>'
        f'<span class="dq-pill warn">Answers are quoted from the documents, never generated</span></div>',
        unsafe_allow_html=True)


def footer():
    st.divider()
    st.caption("DocQuery AI · built by [ZubairLabs](https://zubairlabs.com) · sample documents describe a fictional "
               "company · uploads stay in this browser session.")


def highlight(text: str, question: str) -> str:
    stems = set(tokenize(question, expand=st.session_state.opt_expand))
    out = []
    for part in re.split(r"(\W+)", text):
        if part and re.match(r"\w", part) and stem(part.lower()) in stems:
            out.append(f"<mark>{escape(part)}</mark>")
        else:
            out.append(escape(part))
    return "".join(out)


def badge(conf: str) -> str:
    label = {"None": "No answer"}.get(conf, f"{conf} confidence")
    return f'<span class="dq-badge dq-{conf}">{label}</span>'


# ---------------------------------------------------------------- pages
def render_answer(item):
    a = item["answer"]
    st.markdown(badge(a.confidence) + (f'<span class="dq-cite">{len(a.citations)} source(s)</span>'
                                       if not a.abstained else ""), unsafe_allow_html=True)
    st.markdown(highlight(a.text, a.question), unsafe_allow_html=True)
    if a.abstained:
        if a.missing_terms:
            st.caption("Not found in the documents: " + ", ".join(sorted(set(a.missing_terms))[:8]))
        if a.hits:
            st.caption(f"Closest section: {a.hits[0].chunk.citation}")
    else:
        st.markdown("<div class='dq-cite'>📎 " + " · ".join(escape(c) for c in a.citations) + "</div>",
                    unsafe_allow_html=True)
    if a.hits:
        with st.expander("Sources searched"):
            for h in a.hits:
                st.markdown(f"**{h.rank}. {escape(h.chunk.citation)}** · score {h.score:.3f}")
                st.markdown(f"<div class='dq-cite'>{highlight(h.chunk.text, a.question)}</div>",
                            unsafe_allow_html=True)


def ask(question: str):
    idx, _ = current_index()
    ss = st.session_state
    a = answer(idx, question, method=ss.opt_method, k=ss.opt_k, expand=ss.opt_expand, threshold=ss.opt_threshold)
    ss.chat = (ss.chat + [{"question": question, "answer": a}])[-30:]


def page_ask():
    idx, docs = current_index()
    hero("Ask", "Ask your documents",
         "Type a question. DocQuery finds the most relevant passages, quotes the sentences that answer it and shows "
         "exactly where they came from. If the documents don't cover it, it says so.")
    if idx is None:
        st.warning("No documents are loaded. Turn the sample documents back on or upload files on the Library page.",
                   icon="📚")
        footer()
        return
    st.caption(f"Searching {len(docs)} documents · {len(idx.chunks)} passages · {METHODS[st.session_state.opt_method]}")
    if not st.session_state.chat:
        st.markdown("**Try one of these:**")
        cols = st.columns(3)
        for i, q in enumerate(EXAMPLES):
            if cols[i % 3].button(q, key=f"ex_{i}", width="stretch"):
                ask(q)
                st.rerun()
    for item in st.session_state.chat:
        with st.chat_message("user"):
            st.markdown(escape(item["question"]))
        with st.chat_message("assistant", avatar="📄"):
            render_answer(item)
    q = st.chat_input("Ask about leave, expenses, remote work, security, refunds, the product…")
    if q:
        ask(q)
        st.rerun()
    if st.session_state.chat:
        rows = [{"question": c["question"], "answer": c["answer"].text, "confidence": c["answer"].confidence,
                 "sources": "; ".join(c["answer"].citations)} for c in st.session_state.chat]
        md = "\n\n".join(f"**Q: {r['question']}**\n\n{r['answer']}\n\n_Sources: {r['sources'] or 'none'}_" for r in rows)
        c1, c2, c3 = st.columns([1, 1, 1])
        c1.download_button("⬇️ Conversation (Markdown)", md.encode(), "docquery_conversation.md", "text/markdown",
                           width="stretch")
        c2.download_button("⬇️ Conversation (CSV)", _csv(pd.DataFrame(rows)), "docquery_conversation.csv", "text/csv",
                           width="stretch")
        if c3.button("🗑 Clear conversation", width="stretch"):
            st.session_state.chat = []
            st.rerun()
    footer()


def _csv(df: pd.DataFrame) -> bytes:
    safe = df.copy()
    for c in safe.columns:
        if safe[c].dtype == object:
            safe[c] = safe[c].map(lambda v: "'" + v if isinstance(v, str) and re.match(r"^[=+\-@\t\r]", v) else v)
    return safe.to_csv(index=False).encode()


def _clip(text: str, n: int = 260) -> str:
    if len(text) <= n:
        return text
    return text[:n].rsplit(" ", 1)[0].rstrip(".,;:") + "…"


def page_search():
    idx, _ = current_index()
    hero("Search explorer", "Compare the retrievers side by side",
         "See which passages each retrieval method returns for the same query, with their scores. Useful for "
         "understanding why an answer was or wasn't found.")
    if idx is None:
        st.warning("No documents are loaded.", icon="📚")
        footer()
        return
    q = st.text_input("Query", value="Can I work from another country?", key="explore_q")
    k = st.slider("Results per method", 1, 10, 3, key="explore_k")
    if q.strip():
        cols = st.columns(4)
        for col, (m, label) in zip(cols, METHODS.items()):
            with col:
                st.markdown(f"**{label}**")
                hits = idx.search(q, k=k, method=m, expand=st.session_state.opt_expand)
                if not hits:
                    st.caption("No matching passages.")
                for h in hits:
                    with st.container(border=True):
                        st.markdown(f"**{h.rank}.** {escape(h.chunk.citation)}  \n<span class='dq-cite'>score "
                                    f"{h.score:.3f}</span>", unsafe_allow_html=True)
                        st.markdown(f"<div class='dq-cite'>{highlight(_clip(h.chunk.text), q)}</div>",
                                    unsafe_allow_html=True)
        terms = tokenize(q, expand=st.session_state.opt_expand)
        known = [t for t in dict.fromkeys(terms) if t in idx.vocab]
        unknown = [t for t in dict.fromkeys(terms) if t not in idx.vocab]
        st.caption(f"Query terms after stemming{' and synonym expansion' if st.session_state.opt_expand else ''}: "
                   f"{', '.join(known) or '—'}" + (f" · not in any document: {', '.join(unknown)}" if unknown else ""))
    footer()


def add_uploads():
    ss = st.session_state
    files = ss.get(f"files_{ss.uploader_gen}") or []
    errors, added = [], 0
    names = {d.name for d in ss.uploads}
    for f in files:
        if len(ss.uploads) >= MAX_FILES:
            errors.append(f"Limit of {MAX_FILES} uploaded documents reached; {f.name} was skipped.")
            continue
        if f.name in names:
            continue
        try:
            doc = read_upload(f.name, f.getvalue())
            ss.uploads = ss.uploads + [doc]
            names.add(f.name)
            added += 1
            errors.extend(doc.notes)
        except IngestError as exc:
            errors.append(str(exc))
    ss.upload_messages = errors
    ss.upload_added = added
    ss.uploader_gen += 1
    ss.chat = []


def _toggle_samples():
    ss = st.session_state
    ss.use_samples = ss._samples_toggle
    ss.chat = []


def remove_doc(name: str):
    ss = st.session_state
    ss.uploads = [d for d in ss.uploads if d.name != name]
    ss.chat = []


def page_library():
    ss = st.session_state
    hero("Library", "The documents being searched",
         "Seven sample documents from a fictional company are included. Upload your own Markdown, text, PDF or Word "
         "files to search them too, or switch the samples off. Uploads stay in this browser session and are never "
         "stored.")
    st.toggle("Include the sample documents", value=ss.use_samples, key="_samples_toggle", on_change=_toggle_samples)
    st.file_uploader("Add documents", type=["md", "txt", "pdf", "docx"], accept_multiple_files=True,
                     key=f"files_{ss.uploader_gen}", on_change=add_uploads,
                     help=f"Up to {MAX_FILES} files, 5 MB each. Scanned PDFs without a text layer can't be read.")
    for m in ss.pop("upload_messages", []) or []:
        st.warning(m, icon="⚠️")
    if ss.pop("upload_added", 0):
        st.success("Document added and indexed.", icon="✅")
    idx, docs = current_index()
    if not docs:
        st.info("No documents are loaded.", icon="📚")
        footer()
        return
    counts = pd.Series([c.doc for c in idx.chunks]).value_counts()
    table = pd.DataFrame([{"document": d.title, "file": d.name, "source": d.source, "sections": len(d.sections),
                           "words": d.words, "passages": int(counts.get(d.name, 0))} for d in docs])
    k = st.columns(3)
    k[0].metric("Documents", len(docs), border=True)
    k[1].metric("Passages indexed", len(idx.chunks), f"~{st.session_state.opt_chunk} words each", delta_color="off",
                delta_arrow="off", border=True)
    k[2].metric("Words", f"{int(table['words'].sum()):,}", border=True)
    st.dataframe(table, hide_index=True, width="stretch")
    for d in ss.uploads:
        st.button(f"🗑 Remove {d.name}", key=f"rm_{d.name}", on_click=remove_doc, args=(d.name,))
    st.subheader("Browse passages")
    pick = st.selectbox("Document", [d.name for d in docs], format_func=lambda n: next(d.title for d in docs if d.name == n))
    for c in [c for c in idx.chunks if c.doc == pick]:
        with st.container(border=True):
            st.markdown(f"**{escape(c.heading)}**{f' · p. {c.page}' if c.page else ''} · `{c.id}`")
            st.markdown(f"<div class='dq-cite'>{escape(c.text)}</div>", unsafe_allow_html=True)
    footer()


@st.cache_data(show_spinner="Running the evaluation…")
def run_eval(chunk_words: int, expand: bool, k: int):
    idx = Index(chunk_documents(samples(), max_words=chunk_words))
    summary = evaluation.compare(idx, expand=expand, k=k)
    detail, _ = evaluation.run(idx, "hybrid", expand, k)
    return summary, detail


def page_eval():
    ss = st.session_state
    hero("Evaluation", "How often does it find the right answer?",
         f"{len(evaluation.IN_SCOPE)} standard questions and {len(evaluation.PARAPHRASED)} harder paraphrased ones, "
         f"each labelled with the section that answers it, plus {len(evaluation.OUT_OF_SCOPE)} questions the "
         "documents don't cover. Run on the sample documents with the current settings.")
    summary, detail = run_eval(ss.opt_chunk, ss.opt_expand, ss.opt_k)
    h = summary.set_index("method").loc["hybrid"]
    k = st.columns(4)
    k[0].metric("Standard: right section in top 3", f"{h['standard_hit@3']:.0%}", border=True)
    k[1].metric("Standard: answer correct", f"{h['standard_answer_accuracy']:.0%}", border=True)
    k[2].metric("Paraphrased: answer correct", f"{h['paraphrased_answer_accuracy']:.0%}",
                f"{h['paraphrased_declined']:.0%} declined", delta_color="off", delta_arrow="off", border=True)
    k[3].metric("Out-of-scope declined", f"{h['out_of_scope_declined']:.0%}", border=True)
    st.subheader("By retrieval method")
    show = summary.copy()
    show["method"] = show["method"].map(METHODS)
    names = {"standard_hit@1": "Std hit@1", "standard_hit@3": "Std hit@3", "standard_mrr@5": "Std MRR@5",
             "standard_answer_accuracy": "Std answer", "paraphrased_hit@3": "Para hit@3",
             "paraphrased_answer_accuracy": "Para answer", "out_of_scope_declined": "Out-of-scope declined"}
    st.dataframe(show[["method", *names]], hide_index=True, width="stretch", column_config={
        "method": "Method", **{c: st.column_config.NumberColumn(lab, format="%.3f") for c, lab in names.items()}})
    st.caption("Std = the 39 standard questions; Para = the 8 paraphrased ones. Hit@k: the labelled section is among "
               "the top k passages. Answer: the answer contains the labelled key phrase.")
    m = "dark" if _dark() else "light"
    pal = {"light": ["#257de0", "#f47230", "#00b894", "#f2a600"], "dark": ["#338ced", "#e76624", "#00a888", "#d28e05"]}[m]
    fig = go.Figure()
    metrics = ["standard_hit@1", "standard_answer_accuracy", "paraphrased_hit@3", "paraphrased_answer_accuracy"]
    labels = ["Standard hit@1", "Standard answer", "Paraphrased hit@3", "Paraphrased answer"]
    for i, (mk, lab) in enumerate(METHODS.items()):
        row = summary.set_index("method").loc[mk]
        fig.add_trace(go.Bar(x=labels, y=[row[c] for c in metrics], name=lab, marker=dict(color=pal[i], cornerradius=4),
                             hovertemplate="%{x}: %{y:.0%}<extra>" + lab + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06, yaxis_tickformat=".0%", height=360,
                      margin=dict(l=8, r=8, t=36, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), yaxis=dict(range=[0, 1.05]))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Every question (hybrid)")
    only_misses = st.toggle("Show only misses", value=False)
    d = detail[~detail["correct"]] if only_misses else detail
    st.dataframe(d[["type", "question", "expected", "rank", "confidence", "correct", "answer"]], hide_index=True,
                 width="stretch", column_config={"rank": st.column_config.NumberColumn("rank of right section")})
    st.download_button("⬇️ Evaluation results (CSV)", _csv(detail), "docquery_evaluation.csv", "text/csv")
    st.caption("A question counts as answered correctly when the answer contains the labelled key phrase. The "
               "paraphrased set is never used to tune the synonym list.")
    footer()


def page_method():
    hero("Methodology & limitations", "How DocQuery works", "Classical information retrieval, fully local. No paid APIs, no model downloads.")
    st.markdown("""
### Ingestion
- **Formats**: Markdown and text (headings become sections), PDF (one section per page, via pypdf) and Word
  (heading styles become sections, tables are included). Scanned PDFs without a text layer are reported, not read.
- **Chunking**: each section is split into passages of whole sentences, up to the chosen size (default 120 words),
  with one sentence of overlap between neighbouring passages. Every passage keeps its document, section and page.

### Retrieval
- **Text processing**: lower-casing, stop-word removal and a light suffix stemmer (leave/leaves, carry/carried).
- **BM25** (k1 = 1.5, b = 0.75): keyword relevance with term-frequency saturation and length normalisation.
- **TF-IDF**: cosine similarity on unigrams and bigrams.
- **LSA**: TF-IDF compressed with truncated SVD to roughly a third as many dimensions as passages, so
  documents that share related vocabulary can match even without the exact word.
- **Hybrid** (default): reciprocal rank fusion of the three rankings (k = 60).
- **Synonyms** (optional): a short hand-written list maps everyday words to policy wording (vacation → annual leave,
  WFH → remote, SSO → single sign-on). It is applied to questions only.

### Answering
- The sentences in the top three passages are scored by how much of the question's (IDF-weighted) wording they
  contain, with small bonuses for the section heading, the passage rank and, for "how many / how much / when"
  questions, sentences that contain a number. The best sentence, plus a close neighbour from the same passage, is
  returned **verbatim** with its citation.
- **Declining**: if the best passage covers less than half of the question's IDF-weighted words (words that appear in
  no document count as the rarest possible), DocQuery says it couldn't find an answer instead of guessing.
- **Confidence**: High when the passage covers at least 85% of the question and the sentence matches strongly,
  Medium from 65%, Low otherwise.

### Evaluation
The labelled set (Evaluation page) measures whether the right section is retrieved (hit@1, hit@3, MRR@5), whether
the answer contains the labelled key phrase, and whether out-of-scope questions are declined.

### Limitations
- **No language model.** Answers are quoted sentences, so questions that need combining facts from several places,
  or reasoning ("if I start in May, how much leave do I get?"), get the most relevant sentence, not a worked answer.
- **Paraphrases are hard.** With little word overlap ("frequent flyer miles" vs "loyalty points") keyword and LSA
  retrieval often miss; the evaluation shows this openly. Neural embeddings would help and can be added.
- **English only**, and tuned for policy and FAQ style documents.
- **No OCR** for scanned PDFs, and complex PDF layouts (columns, tables) may extract out of order.
- The sample documents describe a fictional company; nothing in them is real policy.
""")
    footer()


# ---------------------------------------------------------------- shell
init_state()
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")
nav = st.navigation([
    st.Page(page_ask, title="Ask", icon="💬", url_path="ask", default=True),
    st.Page(page_search, title="Search Explorer", icon="🔎", url_path="search"),
    st.Page(page_library, title="Library", icon="📚", url_path="library"),
    st.Page(page_eval, title="Evaluation", icon="🎯", url_path="evaluation"),
    st.Page(page_method, title="Methodology", icon="📘", url_path="method"),
])
with st.sidebar:
    st.markdown("**Search settings**")
    st.selectbox("Retrieval method", list(METHODS), format_func=METHODS.get, key="opt_method")
    st.select_slider("Passages to search", [3, 5, 8, 10], key="opt_k")
    st.select_slider("Passage size (words)", [80, 120, 200], key="opt_chunk")
    st.toggle("Synonym expansion", key="opt_expand", help="Maps everyday words to policy wording, e.g. vacation → annual leave.")
    st.slider("Decline below coverage", 0.3, 0.8, step=0.05, key="opt_threshold",
              help="If the best passage covers less of the question than this, DocQuery says it couldn't find an answer.")
    st.caption("No paid APIs · documents stay in this browser session.")
nav.run()
