"""
Run a RAGAS benchmark against the current legal hybrid retrieval pipeline.

Inputs:
    benchmarks/legal_eval_set.jsonl
    output/jina_text_embeddings_all.json

Outputs:
    output/ragas_benchmark_rows.jsonl
    output/ragas_results.csv
    output/ragas_summary.json

Usage:
    python scripts/run_ragas_benchmark.py
    python scripts/run_ragas_benchmark.py --top-k 8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset

from vector_query_gemini import (
    DEFAULT_GROQ_CHAT_MODEL,
    answer_with_groq,
    api_key_for_provider,
    embed_batch,
    embed_one,
    focused_snippet,
    load_dotenv,
    retrieve,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_SET = ROOT / "benchmarks" / "legal_eval_set.jsonl"
DEFAULT_INDEX = ROOT / "output" / "jina_text_embeddings_all.json"
DEFAULT_BENCHMARK_OUTPUT_DIR = ROOT / "output" / "benchmarks" / "ragas_current"
DEFAULT_ROWS_OUTPUT = DEFAULT_BENCHMARK_OUTPUT_DIR / "ragas_benchmark_rows.jsonl"
DEFAULT_RESULTS_OUTPUT = DEFAULT_BENCHMARK_OUTPUT_DIR / "ragas_results.csv"
DEFAULT_SUMMARY_OUTPUT = DEFAULT_BENCHMARK_OUTPUT_DIR / "ragas_summary.json"


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def source_hit(matches: list[dict[str, Any]], expected_sources: list[str], k: int) -> bool:
    expected = {source.replace("/", "\\") for source in expected_sources}
    retrieved = {match["source_file"].replace("/", "\\") for match in matches[:k]}
    return bool(expected & retrieved)


def expected_source_rank(matches: list[dict[str, Any]], expected_sources: list[str]) -> int | None:
    expected = {source.replace("/", "\\") for source in expected_sources}
    for index, match in enumerate(matches, start=1):
        if match["source_file"].replace("/", "\\") in expected:
            return index
    return None


def run_pipeline(index: dict[str, Any], sample: dict[str, Any], top_k: int) -> dict[str, Any]:
    provider = index.get("metadata", {}).get("provider", "jina")
    model = index.get("metadata", {}).get("embedding_model", "jina-embeddings-v3")
    dimensions = int(index.get("metadata", {}).get("dimensions", 768))
    api_key = api_key_for_provider(provider)

    start = time.perf_counter()
    query_vector = embed_one(provider, sample["question"], model, api_key, dimensions)
    matches = retrieve(index, query_vector, top_k, sample["question"])
    answer = answer_with_groq(sample["question"], matches, os.getenv("GROQ_CHAT_MODEL") or DEFAULT_GROQ_CHAT_MODEL)
    latency_seconds = time.perf_counter() - start

    contexts = [focused_snippet(match["text"], sample["question"]) for match in matches]
    return {
        "id": sample["id"],
        "user_input": sample["question"],
        "response": answer,
        "reference": sample["reference"],
        "retrieved_contexts": contexts,
        "expected_sources": sample["expected_sources"],
        "retrieved_sources": [match["source_file"] for match in matches],
        "retrieval_scores": [
            {
                "source_file": match["source_file"],
                "score": match["score"],
                "vector_score": match.get("vector_score"),
                "keyword_score": match.get("keyword_score"),
            }
            for match in matches
        ],
        "source_hit_at_1": source_hit(matches, sample["expected_sources"], 1),
        "source_hit_at_3": source_hit(matches, sample["expected_sources"], 3),
        "source_hit_at_5": source_hit(matches, sample["expected_sources"], 5),
        "expected_source_rank": expected_source_rank(matches, sample["expected_sources"]),
        "latency_seconds": latency_seconds,
    }


def ragas_evaluate(rows: list[dict[str, Any]], metric_mode: str) -> pd.DataFrame:
    from langchain_groq import ChatGroq
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    load_dotenv()
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise SystemExit("Set GROQ_API_KEY before running RAGAS with Groq.")

    dataset = Dataset.from_list(
        [
            {
                "user_input": row["user_input"],
                "response": row["response"],
                "retrieved_contexts": row["retrieved_contexts"],
                "reference": row["reference"],
            }
            for row in rows
        ]
    )

    class JinaLangchainEmbeddings:
        def __init__(self) -> None:
            self.provider = "jina"
            self.model = "jina-embeddings-v3"
            self.dimensions = 768
            self.api_key = api_key_for_provider("jina")

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embed_batch(
                self.provider,
                texts,
                self.model,
                self.api_key,
                self.dimensions,
                task="retrieval.passage",
            )

        def embed_query(self, text: str) -> list[float]:
            return embed_one(
                self.provider,
                text,
                self.model,
                self.api_key,
                self.dimensions,
                task="retrieval.query",
            )

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

        async def aembed_query(self, text: str) -> list[float]:
            return await asyncio.to_thread(self.embed_query, text)

    llm = LangchainLLMWrapper(
        ChatGroq(
            model=os.getenv("RAGAS_GROQ_MODEL") or os.getenv("GROQ_CHAT_MODEL") or DEFAULT_GROQ_CHAT_MODEL,
            temperature=0,
            api_key=groq_key,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(JinaLangchainEmbeddings())
    if metric_mode == "llm":
        from ragas.metrics import (
            answer_correctness,
            context_precision,
            context_recall,
            faithfulness,
        )

        metrics = [
            faithfulness,
            context_precision,
            context_recall,
            answer_correctness,
        ]
    else:
        from ragas.metrics import answer_similarity

        metrics = [
            answer_similarity,
        ]

    result = evaluate(
        dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=360, max_retries=4, max_wait=30, max_workers=4),
        raise_exceptions=False,
        batch_size=2,
    )
    return result.to_pandas()


def summarize(rows: list[dict[str, Any]], ragas_df: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "sample_count": len(rows),
        "source_hit_at_1": sum(row["source_hit_at_1"] for row in rows) / len(rows),
        "source_hit_at_3": sum(row["source_hit_at_3"] for row in rows) / len(rows),
        "source_hit_at_5": sum(row["source_hit_at_5"] for row in rows) / len(rows),
        "mean_latency_seconds": statistics.mean(row["latency_seconds"] for row in rows),
        "ragas": {},
    }
    for column in ragas_df.columns:
        if column in {"user_input", "response", "retrieved_contexts", "reference"}:
            continue
        numeric = pd.to_numeric(ragas_df[column], errors="coerce")
        if numeric.notna().any():
            summary["ragas"][column] = float(numeric.mean())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rows-output", type=Path, default=DEFAULT_ROWS_OUTPUT)
    parser.add_argument("--results-output", type=Path, default=DEFAULT_RESULTS_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument("--reuse-rows", action="store_true", help="Reuse existing generated rows and only rerun RAGAS.")
    parser.add_argument(
        "--metric-mode",
        choices=["fast", "llm"],
        default="fast",
        help="fast uses RAGAS embedding/string metrics. llm uses Groq judge metrics and consumes more tokens.",
    )
    args = parser.parse_args()

    if not args.eval_set.exists():
        raise SystemExit(f"Eval set not found: {args.eval_set}")
    if not args.index.exists():
        raise SystemExit(f"Vector index not found: {args.index}")

    if args.reuse_rows:
        if not args.rows_output.exists():
            raise SystemExit(f"Cannot reuse rows; file not found: {args.rows_output}")
        rows = read_jsonl(args.rows_output)
        print(f"Reusing {len(rows)} generated rows from {args.rows_output}", flush=True)
    else:
        samples = read_jsonl(args.eval_set)
        index = json.loads(args.index.read_text(encoding="utf-8"))

        rows = []
        for sample in samples:
            print(f"Running sample {len(rows) + 1}/{len(samples)}: {sample['id']}", flush=True)
            rows.append(run_pipeline(index, sample, args.top_k))

        args.rows_output.parent.mkdir(parents=True, exist_ok=True)
        args.rows_output.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )

    print("Running RAGAS evaluation...", flush=True)
    ragas_df = ragas_evaluate(rows, args.metric_mode)
    ragas_df.insert(0, "id", [row["id"] for row in rows])
    ragas_df.insert(1, "source_hit_at_1", [row["source_hit_at_1"] for row in rows])
    ragas_df.insert(2, "source_hit_at_3", [row["source_hit_at_3"] for row in rows])
    ragas_df.insert(3, "source_hit_at_5", [row["source_hit_at_5"] for row in rows])
    ragas_df.insert(4, "expected_source_rank", [row["expected_source_rank"] for row in rows])
    ragas_df.insert(5, "retrieved_sources", [";".join(row["retrieved_sources"]) for row in rows])
    ragas_df.to_csv(args.results_output, index=False, encoding="utf-8-sig")

    summary = summarize(rows, ragas_df)
    args.summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote rows: {args.rows_output}")
    print(f"Wrote RAGAS results: {args.results_output}")
    print(f"Wrote summary: {args.summary_output}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
