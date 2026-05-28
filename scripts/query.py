"""
Interactive query interface for the Vietnamese legal GraphRAG index.

Usage:
    python scripts/query.py
    python scripts/query.py --method local
    python scripts/query.py --method global --query "Điều kiện thành lập công ty TNHH là gì?"
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def auto_route(question: str) -> str:
    q = question.lower()

    global_signals = [
        "tổng quan",
        "tổng hợp",
        "so sánh",
        "khác biệt",
        "toàn bộ",
        "các nghĩa vụ",
        "các quyền",
        "các điều kiện",
        "chủ đề",
        "lĩnh vực",
        "overview",
        "summarize",
        "compare",
        "all",
    ]
    local_signals = [
        "điều ",
        "khoản ",
        "điểm ",
        "định nghĩa",
        "là gì",
        "như thế nào",
        "điều kiện để",
        "quy định về",
        "theo điều",
        "cụ thể",
    ]

    global_score = sum(1 for signal in global_signals if signal in q)
    local_score = sum(1 for signal in local_signals if signal in q)
    return "global" if global_score > local_score else "local"


def run_query(question: str, method: str) -> str:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "graphrag",
            "query",
            "--root",
            ROOT,
            "--method",
            method,
            question,
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if result.returncode != 0:
        return f"Query failed:\n{result.stderr or result.stdout}"
    return result.stdout


def has_index_data() -> bool:
    output_dir = os.path.join(ROOT, "output")
    if not os.path.exists(output_dir):
        return False

    required_files = {
        "documents.parquet",
        "text_units.parquet",
        "entities.parquet",
        "relationships.parquet",
        "communities.parquet",
        "community_reports.parquet",
    }
    existing_files = {
        filename
        for _, _, filenames in os.walk(output_dir)
        for filename in filenames
        if filename.endswith(".parquet")
    }
    return required_files.issubset(existing_files)


def print_separator() -> None:
    print("\n" + "=" * 60 + "\n")


def interactive_mode(forced_method: str | None = None) -> None:
    print("=== Vietnamese Legal GraphRAG Query Interface ===")
    print("Type your question in Vietnamese or English.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break

        method = forced_method or auto_route(question)
        print(f"\n[Mode: {method}] Searching...\n")
        print(run_query(question, method))
        print_separator()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["local", "global", "auto"],
        default="auto",
        help="Search method: local, global, or auto.",
    )
    parser.add_argument("--query", "-q", type=str, default=None, help="Run one query and exit.")
    args = parser.parse_args()

    if not has_index_data():
        print("ERROR: No indexed data found.")
        print("Run indexing first: python scripts/run_index.py")
        sys.exit(1)

    forced_method = None if args.method == "auto" else args.method

    if args.query:
        method = forced_method or auto_route(args.query)
        print(f"[Mode: {method}]\n")
        print(run_query(args.query, method))
    else:
        interactive_mode(forced_method)


if __name__ == "__main__":
    main()
