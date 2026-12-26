"""Ask the sample documents (plus any files given) from the command line, or run the evaluation.

    python -m scripts.ask "How many days of annual leave do we get?"
    python -m scripts.ask --docs sample_uploads/benefits_overview.pdf "What is the pension match?"
    python -m scripts.ask --evaluate
"""
import argparse
import sys
from pathlib import Path

from docquery import evaluation
from docquery.answer import answer
from docquery.ingest import IngestError, chunk_documents, load_samples, read_upload
from docquery.retrieval import Index

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--docs", nargs="*", default=[], type=Path)
    ap.add_argument("--method", default="hybrid", choices=["hybrid", "bm25", "tfidf", "lsa"])
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    docs = load_samples(ROOT / "sample_docs")
    for p in args.docs:
        try:
            docs.append(read_upload(p.name, p.read_bytes()))
        except (IngestError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    index = Index(chunk_documents(docs))
    if args.evaluate:
        s = evaluation.compare(index)
        print(f"{len(evaluation.IN_SCOPE)} standard, {len(evaluation.PARAPHRASED)} paraphrased, "
              f"{len(evaluation.OUT_OF_SCOPE)} out-of-scope questions")
        print("method   std hit@1  std hit@3  std answer  para hit@3  para answer  out-of-scope declined")
        for _, r in s.iterrows():
            print(f"{r['method']:<8} {r['standard_hit@1']:>9.1%} {r['standard_hit@3']:>10.1%} "
                  f"{r['standard_answer_accuracy']:>11.1%} {r['paraphrased_hit@3']:>11.1%} "
                  f"{r['paraphrased_answer_accuracy']:>12.1%} {r['out_of_scope_declined']:>22.1%}")
        return 0
    q = " ".join(args.question) or "How many days of annual leave do full-time employees get?"
    a = answer(index, q, method=args.method)
    print(f"Q: {q}\nA: {a.text}\nconfidence: {a.confidence}  coverage: {a.coverage:.0%}")
    for c in a.citations:
        print("source:", c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
