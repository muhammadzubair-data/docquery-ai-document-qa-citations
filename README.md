<p align="center"><img src="assets/logo.svg" alt="DocQuery AI" width="300"></p>

# DocQuery AI: document Q&A with citations

<p align="center"><a href="https://docquery-ai-zubairlabs.streamlit.app/"><b>▶ Open the live app: docquery-ai-zubairlabs.streamlit.app</b></a></p>

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://docquery-ai-zubairlabs.streamlit.app/)
[![CI](https://github.com/muhammadzubair-data/docquery-ai-document-qa-citations/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammadzubair-data/docquery-ai-document-qa-citations/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.52-red)
![No paid APIs](https://img.shields.io/badge/paid%20APIs-none-success)

Ask a question in plain English and get the answer **quoted from your documents**, with the document,
section and page it came from. If the documents don't cover the question, DocQuery says so instead of
guessing.

Built for the everyday "where does it say that?" problem: HR handbooks, expense rules, IT policies,
refund terms, product FAQs. It runs fully locally with classical retrieval (BM25, TF-IDF, LSA and a hybrid
of the three). No paid APIs and no model downloads.

![Asking questions](assets/screenshots/ask_answers.png)

## Live app

**https://docquery-ai-zubairlabs.streamlit.app/** runs on Streamlit Community Cloud, deployed from `app.py` on `main` with Python 3.11.

Checked in a browser after deployment on 26 Dec 2026: the Ask page loads the 7 sample documents (48 passages), and the example "What should I do if my laptop is stolen?" is answered with High confidence, quoted from Information Security Policy › Devices.

The free tier puts the app to sleep after a while without visitors; the first visit after that takes about a minute to wake it. Uploaded files live only in your browser session.

## What it does

- **Ask**: chat-style questions, answered with verbatim sentences, a confidence level and clickable source
  passages with the matching words highlighted. Download the conversation as Markdown or CSV.
- **Declines when it should**: if the best passage covers less than half of the question's important
  words, the answer is "I couldn't find this in the documents", with the words that were missing.
- **Library**: seven sample documents from a fictional company, plus your own uploads (Markdown, text,
  PDF, Word; up to 10 files, 5 MB each). PDF answers cite the page; Word headings become sections.
  Uploads stay in the browser session and are never stored.
- **Search Explorer**: run one query through all four retrievers side by side, with scores.
- **Evaluation**: a labelled question set with retrieval and answer accuracy for every method, and every
  question's result. Downloadable as CSV.
- **Settings**: retrieval method, number of passages, passage size, synonym expansion and the decline
  threshold, all in the sidebar.

| Search Explorer | Library with uploads |
|---|---|
| ![Search explorer](assets/screenshots/search_explorer.png) | ![Library](assets/screenshots/library.png) |

| Evaluation | Dark mode |
|---|---|
| ![Evaluation](assets/screenshots/evaluation.png) | ![Dark mode](assets/screenshots/ask_dark.png) |

## How it works

![Architecture](assets/architecture.svg)

1. **Ingest**: Markdown and text are split on headings; PDFs are read page by page with pypdf (short
   title-like lines become section headings); Word files use their heading styles, and tables are included.
   Scanned PDFs without a text layer, encrypted PDFs and broken files are rejected with a clear message.
2. **Chunk**: each section is split into passages of whole sentences (about 120 words, one sentence of
   overlap). Every passage keeps its document, section and page for the citation.
3. **Retrieve**: lower-casing, stop words and a light stemmer, then
   - **BM25** (k1 = 1.5, b = 0.75),
   - **TF-IDF** cosine on unigrams and bigrams,
   - **LSA**: TF-IDF reduced with truncated SVD (16 dimensions for the 48 sample passages),
   - **Hybrid** (default): reciprocal rank fusion of the three (k = 60).

   An optional, short synonym list maps everyday words to policy wording (vacation → annual leave,
   WFH → remote, SSO → single sign-on). It is applied to questions only.
4. **Answer**: sentences in the top three passages are scored by how much of the question's IDF-weighted
   wording they contain, with small bonuses for the section heading and passage rank, and for sentences
   with numbers when the question asks "how many / how much / when". The best sentence (plus a close
   neighbour from the same passage) is returned verbatim.
5. **Decide**: coverage is the IDF-weighted share of the question's words found in the best passage.
   Words that appear in no document count as the rarest possible, so "What is the capital of France?" is
   declined rather than matched on "what". Coverage below 0.5 means no answer. High confidence at 85% and
   above, Medium from 65%, Low below that.

## Evaluation

The labelled set has **39 standard questions** and **8 paraphrased questions** (deliberately worded
away from the documents, e.g. "frequent flyer miles" for loyalty points), each labelled with the section
that answers it and a key phrase the answer must contain, plus **8 out-of-scope questions** the documents
don't cover. The paraphrased set is kept separate and is never used to tune the synonym list.

Results on the sample documents with the default settings (`python -m scripts.ask --evaluate`):

| Method | Standard hit@1 | Standard hit@3 | Standard MRR@5 | Standard answer correct | Paraphrased hit@3 | Paraphrased answer correct | Out-of-scope declined |
|---|---|---|---|---|---|---|---|
| BM25 | 97.4% | 100% | 0.987 | 100% | 75.0% | 50.0% | 100% |
| TF-IDF | 97.4% | 100% | 0.987 | 100% | 75.0% | 50.0% | 100% |
| LSA | 94.9% | 100% | 0.970 | 100% | 75.0% | 50.0% | 100% |
| **Hybrid** | 97.4% | 100% | 0.987 | 100% | 75.0% | 50.0% | 100% |

How to read this honestly:

- On questions worded close to the documents, retrieval and answers are essentially perfect. But the
  standard set was written alongside the documents, and the stemmer, stop words and answer scoring were
  developed against it, so treat 100% as "works as designed", not as a general accuracy figure.
- The paraphrased set is the more realistic test. Half the answers are right; of the rest, most are
  declined (3 of 8 for the hybrid) rather than answered wrongly. Paraphrase is where an embedding model
  would help most.
- On a corpus this small the four methods score almost the same; the hybrid is the default because it is
  the most stable when one method misses.
- Seven short documents (about 1,900 words) is a demo, not a benchmark.

## Run it

```bash
git clone https://github.com/muhammadzubair-data/docquery-ai-document-qa-citations.git
cd docquery-ai-document-qa-citations
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Command line:

```bash
python -m scripts.ask "How many days of annual leave do full-time employees get?"
python -m scripts.ask --docs sample_uploads/benefits_overview.pdf -- "What is the pension match?"
python -m scripts.ask --evaluate
```

`sample_uploads/` holds a Word file and a two-page PDF to try the upload path.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q                         # 47 tests: ingestion, retrieval, answers, evaluation, app pages
streamlit run app.py --server.headless true &
python -m playwright install chromium
python tests/e2e_ui.py                      # 10 browser checks, including real DOCX/PDF uploads
```

CI runs the unit and app tests on Python 3.11 and 3.12, the CLI, and the browser checks against a
running app.

## Project layout

```
app.py                      Streamlit app (Ask, Search Explorer, Library, Evaluation, Methodology)
docquery/ingest.py          parsing (md, txt, pdf, docx), upload checks, chunking
docquery/retrieval.py       tokenizer, stemmer, synonyms, BM25 / TF-IDF / LSA / hybrid index
docquery/answer.py          sentence selection, coverage, confidence, declining
docquery/evaluation.py      labelled questions and metrics
scripts/ask.py              command line
scripts/make_upload_samples.py, scripts/capture_screenshots.py
sample_docs/                7 sample documents (fictional company)
sample_uploads/             a .docx and a .pdf for testing uploads
tests/                      pytest suite and Playwright browser test
```

## Limitations

- **No language model.** Answers are quoted sentences, so questions that need several facts combined or a
  calculation get the most relevant sentence, not a worked answer.
- **Paraphrases are hard** for keyword and LSA retrieval, as the evaluation shows.
- **English only**, tuned for policy and FAQ style writing.
- **No OCR**: scanned PDFs are rejected; multi-column PDFs may extract out of order.
- Everything in `sample_docs/` and `sample_uploads/` describes a fictional company. None of it is real
  policy.

## Possible next steps

Local sentence embeddings (e.g. a small open model) alongside BM25, OCR for scanned PDFs, and an optional
local LLM to write a summary answer on top of the cited sentences.

---

Built by **Muhammad Zubair** · [ZubairLabs](https://zubairlabs.com) ·
[GitHub](https://github.com/muhammadzubair-data)
