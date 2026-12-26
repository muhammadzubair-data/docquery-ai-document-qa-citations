"""Capture the README screenshots from a running app.

    streamlit run app.py --server.headless true &
    python scripts/capture_screenshots.py [base_url] [--chrome /path/to/chrome]
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "screenshots"
BASE = next((a for a in sys.argv[1:] if a.startswith("http")), "http://localhost:8501")
CHROME = sys.argv[sys.argv.index("--chrome") + 1] if "--chrome" in sys.argv else None
SIDEBAR = 256


def settle(page: Page) -> None:
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=90_000)
    page.wait_for_timeout(1000)
    for _ in range(120):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(2000)


def nav(page: Page, title: str) -> None:
    page.locator('[data-testid="stSidebarNav"]').get_by_role("link", name=title).click()
    settle(page)


def ask(page: Page, q: str) -> None:
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill(q)
    box.press("Enter")
    settle(page)


def shot(page: Page, name: str, keep_sidebar: bool = False, max_h: int | None = None) -> None:
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path))
    im = Image.open(path).convert("RGB")
    px = im.load()
    bg = px[im.width - 6, im.height - 6]
    bottom = im.height
    for y in range(im.height - 1, 0, -1):
        if any(sum(abs(a - b) for a, b in zip(px[x, y], bg)) > 30 for x in range(SIDEBAR + 40, im.width - 40, 7)):
            bottom = min(im.height, y + 28)
            break
    if max_h:
        bottom = min(bottom, max_h)
    im.crop((0 if keep_sidebar else SIDEBAR, 0, im.width, bottom)).save(path)
    print("saved", path.relative_to(ROOT), im.width, bottom)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"]) if CHROME else p.chromium.launch()
        for scheme in ("light", "dark"):
            ctx = b.new_context(viewport={"width": 1440, "height": 1600}, color_scheme=scheme)
            page = ctx.new_page()
            page.goto(BASE)
            settle(page)
            if scheme == "dark":
                ask(page, "Can I get a refund on an annual plan?")
                shot(page, "ask_dark", keep_sidebar=True, max_h=1100)
                ctx.close()
                continue
            shot(page, "ask_start", keep_sidebar=True, max_h=1000)
            ask(page, "How many days of annual leave do full-time employees get?")
            ask(page, "What is the capital of France?")
            page.get_by_text("Sources searched").first.click()
            page.wait_for_timeout(800)
            shot(page, "ask_answers", keep_sidebar=True)
            nav(page, "Search Explorer")
            shot(page, "search_explorer")
            nav(page, "Library")
            page.locator('[data-testid="stFileUploaderDropzoneInput"]').set_input_files(
                [str(ROOT / "sample_uploads/office_guide.docx"), str(ROOT / "sample_uploads/benefits_overview.pdf")])
            settle(page)
            shot(page, "library", max_h=1250)
            nav(page, "Evaluation")
            shot(page, "evaluation", max_h=1500)
            ctx.close()
        b.close()


if __name__ == "__main__":
    main()
