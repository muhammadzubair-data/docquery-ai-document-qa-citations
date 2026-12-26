"""A labelled question set for the sample documents and the metrics computed on it."""
from __future__ import annotations

import pandas as pd

from .answer import answer
from .retrieval import Index

# question, expected document, expected section heading, phrase the answer must contain
IN_SCOPE = [
    ("How many days of annual leave do full-time employees get?", "leave_policy.md", "Annual leave", "24 days"),
    ("How many vacation days can I carry over to next year?", "leave_policy.md", "Annual leave", "five unused days"),
    ("When do carried-over leave days expire?", "leave_policy.md", "Annual leave", "31 March"),
    ("How much notice do I need to give for a week off?", "leave_policy.md", "Requesting time off", "two weeks"),
    ("When do I need a doctor's note for sick leave?", "leave_policy.md", "Sick leave", "three consecutive"),
    ("How many paid sick days do we get?", "leave_policy.md", "Sick leave", "10 days"),
    ("How long is maternity leave for the primary caregiver?", "leave_policy.md", "Parental leave", "16 weeks"),
    ("How much parental leave does the secondary caregiver get?", "leave_policy.md", "Parental leave", "4 weeks"),
    ("How many days of bereavement leave are there?", "leave_policy.md", "Bereavement and other leave", "five days"),
    ("What is the receipt threshold for expenses?", "expense_policy.md", "General principles", "$25"),
    ("How long do I have to submit an expense claim?", "expense_policy.md", "General principles", "30 days"),
    ("Who approves expense claims over $1,000?", "expense_policy.md", "Approval", "finance team"),
    ("Can I fly business class?", "expense_policy.md", "Air travel", "business class"),
    ("When is premium economy allowed?", "expense_policy.md", "Air travel", "six hours"),
    ("What is the hotel limit in London?", "expense_policy.md", "Hotels", "$250"),
    ("What is the daily meal allowance when travelling?", "expense_policy.md", "Meals and per diem", "$60"),
    ("Is alcohol reimbursed?", "expense_policy.md", "Meals and per diem", "Alcohol is not reimbursed"),
    ("What is the mileage rate for using my own car?", "expense_policy.md", "Ground transport and mileage", "$0.67"),
    ("Which days do we have to be in the office?", "remote_work_policy.md", "Office days", "Tuesdays and Thursdays"),
    ("What are the core hours?", "remote_work_policy.md", "Core hours", "10:00 to 15:00"),
    ("How much is the home office stipend?", "remote_work_policy.md", "Home office setup", "$500"),
    ("Is there an internet allowance for working from home?", "remote_work_policy.md", "Home office setup", "$40 per month"),
    ("How many days a year can I work abroad?", "remote_work_policy.md", "Working from another location", "30 days"),
    ("How long must passwords be?", "it_security_policy.md", "Passwords and sign-in", "14 characters"),
    ("How do I report a phishing email?", "it_security_policy.md", "Phishing and incidents", "Report Phish"),
    ("What should I do if my laptop is stolen?", "it_security_policy.md", "Devices", "24 hours"),
    ("Can I store customer data on a USB drive?", "it_security_policy.md", "Data classification", "USB drives"),
    ("Can I get a refund on an annual plan?", "refund_policy.md", "Annual plans", "30 days"),
    ("How long does a refund take to arrive?", "refund_policy.md", "How to request a refund", "5 to 10 business days"),
    ("What happens if I cancel a monthly subscription?", "refund_policy.md", "Monthly plans", "end of the current billing month"),
    ("How much does the Team plan cost?", "product_faq.md", "Plans and pricing", "$99 per month"),
    ("How long is the free trial?", "product_faq.md", "Free trial", "14-day"),
    ("How long is raw data kept on the Starter plan?", "product_faq.md", "Data and retention", "13 months"),
    ("Which plans include SAML single sign-on?", "product_faq.md", "Single sign-on and security", "Enterprise only"),
    ("What are the support hours?", "product_faq.md", "Support", "08:00 to 20:00"),
    ("How long is the probation period?", "onboarding_guide.md", "Probation", "90 days"),
    ("When are performance reviews held?", "onboarding_guide.md", "Performance reviews", "April and October"),
    ("How big is the yearly learning budget?", "onboarding_guide.md", "Learning budget", "$1,000"),
    ("When does my laptop arrive before I start?", "onboarding_guide.md", "Before your first day", "three business days"),
]

# Harder: paraphrased, with little word overlap with the source sentence. Kept separate so
# the synonym list is never tuned to them.
PARAPHRASED = [
    ("Can I keep my frequent flyer miles from work trips?", "expense_policy.md", "Air travel", "loyalty points"),
    ("Do I get paid for unused holiday when I quit?", "leave_policy.md", "Annual leave", "final salary"),
    ("What happens to my work equipment when I leave the company?", "remote_work_policy.md", "Home office setup", "returned"),
    ("How fast do urgent Enterprise issues get a response?", "product_faq.md", "Support", "four-hour"),
    ("Can European customers keep their data in Europe?", "product_faq.md", "Data and retention", "Frankfurt"),
    ("Is there a cap on what we spend entertaining clients?", "expense_policy.md", "Meals and per diem", "$90"),
    ("What if our service goes down for a whole day?", "refund_policy.md", "Exceptions", "service credit"),
    ("Who do I talk to for informal questions in my first months?", "onboarding_guide.md", "Onboarding buddy", "buddy"),
]

OUT_OF_SCOPE = [
    "What is the CEO's favourite food?",
    "How do I reset the oil light on my car?",
    "What is the company's share price today?",
    "Who won the football match last night?",
    "What is the dress code for client meetings?",
    "Does the company offer a pension match?",
    "How do I book a meeting room?",
    "What is the capital of Australia?",
]


def run(index: Index, method: str = "hybrid", expand: bool = True, k: int = 5) -> tuple[pd.DataFrame, dict]:
    rows = []
    for group, items in (("standard", IN_SCOPE), ("paraphrased", PARAPHRASED)):
      for q, doc, heading, phrase in items:
        hits = index.search(q, k=k, method=method, expand=expand)
        rank = next((h.rank for h in hits if h.chunk.doc == doc and h.chunk.heading == heading), None)
        a = answer(index, q, method=method, k=k, expand=expand)
        rows.append({"question": q, "type": group, "expected": f"{doc} › {heading}", "rank": rank,
                     "answer": a.text, "abstained": a.abstained, "confidence": a.confidence,
                     "correct": (not a.abstained) and phrase.lower() in a.text.lower()})
    for q in OUT_OF_SCOPE:
        a = answer(index, q, method=method, k=k, expand=expand)
        rows.append({"question": q, "type": "out of scope", "expected": "should decline", "rank": None,
                     "answer": a.text, "abstained": a.abstained, "confidence": a.confidence,
                     "correct": a.abstained})
    df = pd.DataFrame(rows)
    oos = df[df["type"] == "out of scope"]
    summary = {"method": method}
    for group in ("standard", "paraphrased"):
        g = df[df["type"] == group]
        ranks = g["rank"]
        summary.update({
            f"{group}_n": len(g),
            f"{group}_hit@1": float((ranks == 1).mean()), f"{group}_hit@3": float((ranks <= 3).mean()),
            f"{group}_mrr@5": float(ranks.fillna(0).map(lambda r: 1 / r if r else 0).mean()),
            f"{group}_answer_accuracy": float(g["correct"].mean()),
            f"{group}_declined": float(g["abstained"].mean()),
        })
    summary["out_of_scope_n"] = len(oos)
    summary["out_of_scope_declined"] = float(oos["abstained"].mean())
    return df, summary


def compare(index: Index, expand: bool = True, k: int = 5) -> pd.DataFrame:
    return pd.DataFrame([run(index, m, expand, k)[1] for m in ("bm25", "tfidf", "lsa", "hybrid")])
