"""Build the Word and PDF files in sample_uploads/ used to demo and test uploads.

The PDF is printed from HTML with Playwright's Chromium (dev dependency only)."""
from pathlib import Path

import docx

OUT = Path(__file__).resolve().parents[1] / "sample_uploads"

OFFICE = [
    ("Office Guide", "title", ""),
    ("Meeting rooms", "h", "Meeting rooms are booked in the RoomBook app up to four weeks ahead. Rooms for more than "
     "eight people need a manager's approval. Please release a booking you no longer need so others can use it."),
    ("Dress code", "h", "The dress code is smart casual. For client meetings, follow the client's own dress code."),
    ("Parking", "h", "There are 20 parking spaces, allocated each month by lottery. Bicycle storage and showers are on "
     "the ground floor."),
]
BENEFITS = """<html><body style="font-family:Arial;font-size:13px;line-height:1.5;margin:40px">
<h1>Benefits Overview</h1><p>Larkspur Analytics is a fictional company. This document was written for the DocQuery AI demo.</p>
<h2>Pension</h2><p>The company matches pension contributions up to 5% of base salary. Employees are enrolled
automatically after their first month and can change their contribution in PeopleDesk at any time.</p>
<h2>Health insurance</h2><p>Private health insurance covers employees from their first day. Partners and children can
be added at a discounted rate during the annual enrolment window in November.</p>
<div style="page-break-before:always"></div>
<h2>Cycle to work</h2><p>The cycle to work scheme lets employees lease a bicycle and safety equipment up to $2,000,
paid from salary before tax over twelve months.</p>
<h2>Employee assistance</h2><p>A free, confidential employee assistance line is available 24 hours a day for
counselling, legal and financial guidance.</p></body></html>"""


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = docx.Document()
    d.add_paragraph("Larkspur Analytics is a fictional company. This guide was written for the DocQuery AI demo.")
    for heading, kind, body in OFFICE:
        if kind == "title":
            d.add_heading(heading, level=0)
        else:
            d.add_heading(heading, level=1)
            d.add_paragraph(body)
    d.save(OUT / "office_guide.docx")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        import shutil
        chrome = shutil.which("google-chrome")
        b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"]) if chrome else p.chromium.launch()
        page = b.new_page()
        page.set_content(BENEFITS)
        page.pdf(path=str(OUT / "benefits_overview.pdf"), format="A4")
        b.close()
    print("written:", *sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
