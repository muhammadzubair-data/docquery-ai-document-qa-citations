"""Browser test against a running app (default http://localhost:8501).

    streamlit run app.py --server.headless true &
    python tests/e2e_ui.py [base_url] [--chrome /path/to/chrome]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = next((a for a in sys.argv[1:] if a.startswith("http")), "http://localhost:8501")
CHROME = sys.argv[sys.argv.index("--chrome") + 1] if "--chrome" in sys.argv else None
passed: list[str] = []


def ok(msg: str) -> None:
    passed.append(msg)
    print("PASS", msg, flush=True)


def settle(page: Page) -> None:
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=90_000)
    page.wait_for_timeout(800)
    for _ in range(120):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(800)
    assert page.locator('[data-testid="stException"]').count() == 0, "Python exception shown on page"


def nav(page: Page, title: str) -> None:
    page.locator('[data-testid="stSidebarNav"]').get_by_role("link", name=title).click()
    settle(page)


def ask(page: Page, q: str) -> None:
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill(q)
    box.press("Enter")
    settle(page)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"]) if CHROME else p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1400, "height": 1000}, accept_downloads=True)
        page = ctx.new_page()
        page.goto(BASE)
        settle(page)
        expect(page.get_by_text("Ask your documents", exact=True)).to_be_visible()
        ok("ask page loads")

        page.get_by_role("button", name="What is the hotel limit in London?").click()
        settle(page)
        expect(page.get_by_text("Expense Policy ›").first).to_be_visible()
        ok("example question answered with a citation")

        ask(page, "What is the capital of France?")
        expect(page.get_by_text(re.compile(r"couldn.t find")).last).to_be_visible()
        ok("out-of-scope question declined")

        with page.expect_download() as d:
            page.get_by_role("button", name="⬇️ Conversation (CSV)").click()
        conv = pd.read_csv(d.value.path())
        assert len(conv) == 2 and {"question", "answer", "confidence", "sources"} <= set(conv.columns)
        ok("conversation CSV downloads")

        nav(page, "Library")
        page.locator('[data-testid="stFileUploaderDropzoneInput"]').set_input_files(
            [str(ROOT / "sample_uploads/office_guide.docx"), str(ROOT / "sample_uploads/benefits_overview.pdf")])
        settle(page)
        expect(page.get_by_text("Document added and indexed.")).to_be_visible()
        expect(page.get_by_text("Include the sample documents")).to_be_visible()
        assert page.get_by_role("checkbox", name="Include the sample documents").is_checked()
        expect(page.get_by_role("button", name="🗑 Remove benefits_overview.pdf")).to_be_visible()
        ok("docx and pdf upload indexed")

        nav(page, "Ask")
        ask(page, "What is the pension match?")
        expect(page.get_by_text("📎 Benefits Overview › Pension (p. 1)")).to_be_visible()
        ok("answer cites the uploaded PDF with page number")

        nav(page, "Library")
        page.get_by_role("button", name="🗑 Remove benefits_overview.pdf").click()
        settle(page)
        expect(page.get_by_role("button", name="🗑 Remove benefits_overview.pdf")).to_have_count(0)
        ok("uploaded document removed")

        nav(page, "Search Explorer")
        expect(page.get_by_text("LSA (latent semantic)", exact=True)).to_be_visible()
        ok("search explorer shows all methods")

        nav(page, "Evaluation")
        expect(page.get_by_text("Standard: right section in top 3", exact=True)).to_be_visible()
        with page.expect_download() as d:
            page.get_by_role("button", name="⬇️ Evaluation results (CSV)").click()
        ev = pd.read_csv(d.value.path())
        assert len(ev) == 55, len(ev)
        ok("evaluation page and CSV")

        nav(page, "Methodology")
        expect(page.get_by_role("heading", name="Limitations")).to_be_visible()
        ok("methodology page")
        browser.close()
    print(f"\n{len(passed)} checks passed")


if __name__ == "__main__":
    main()
