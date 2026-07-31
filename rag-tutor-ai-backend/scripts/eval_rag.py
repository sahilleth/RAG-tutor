#!/usr/bin/env python3
"""Lightweight RAG evaluation helper.

Example:
  python scripts/eval_rag.py --questions data/eval_questions.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.db.database import vector_db
from app.rag.query_enhancement import build_search_queries


def evaluate(questions_path: Path):
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    report = []

    for item in questions:
        question = item["question"]
        expected_keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
        queries = build_search_queries(question)
        documents = vector_db.enhanced_search(question)

        combined = " ".join(doc.page_content.lower() for doc in documents)
        keyword_hits = [
            keyword for keyword in expected_keywords if keyword in combined
        ]

        report.append(
            {
                "question": question,
                "queries": queries,
                "retrieved_chunks": len(documents),
                "keyword_hits": keyword_hits,
                "keyword_recall": (
                    len(keyword_hits) / len(expected_keywords)
                    if expected_keywords
                    else None
                ),
            }
        )

    output = {
        "count": len(report),
        "average_keyword_recall": (
            sum(item["keyword_recall"] or 0 for item in report) / len(report)
            if report
            else 0
        ),
        "results": report,
    }
    print(json.dumps(output, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/eval_questions.example.json"),
    )
    args = parser.parse_args()
    evaluate(args.questions)


if __name__ == "__main__":
    main()
