"""
Create a Neo4j Browser visualization query from the local vector search results.

Usage:
    python scripts/neo4j_visualize_query.py "trách nhiệm của cảnh sát giao thông là gì?"
    python scripts/neo4j_visualize_query.py --top-k 8 --output output/neo4j_visualize_last_query.cypher "quản lý kết cấu hạ tầng đường bộ"

Run the generated Cypher in Neo4j Browser after importing the graph JSON/Cypher.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vector_query_gemini import (
    DEFAULT_INDEX,
    api_key_for_provider,
    embed_one,
    retrieve,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "output" / "neo4j_visualize_last_query.cypher"


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def cypher_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def cypher_list(values: list[str]) -> str:
    return "[" + ", ".join(cypher_string(value) for value in values) + "]"


def build_cypher(source_files: list[str]) -> str:
    source_list = cypher_list(source_files)
    return "\n".join(
        [
            "// Paste this into Neo4j Browser to visualize the graph around vector-search hits.",
            "// It expects nodes imported with scripts/import_neo4j_graph.py or output/neo4j_import*.cypher.",
            "",
            f":params {{source_files: {source_list}}};",
            "",
            "MATCH (d:GraphNode:DIEU)",
            "WHERE d.source_file IN $source_files",
            "OPTIONAL MATCH chapter_path=(root:GraphNode)-[:contains*0..3]->(d)",
            "OPTIONAL MATCH detail_path=(d)-[:contains*0..2]->(detail:GraphNode)",
            "OPTIONAL MATCH semantic_path=(d)-[:contains*0..3]->(:GraphNode)-[semantic]->(semantic_node:GraphNode)",
            "WHERE type(semantic) <> 'contains'",
            "RETURN chapter_path, detail_path, semantic_path",
            "LIMIT 200;",
            "",
            "// Compact table view:",
            "// MATCH (d:GraphNode:DIEU)",
            "// WHERE d.source_file IN $source_files",
            "// RETURN d.number AS article, d.title AS title, d.source_file AS source_file",
            "// ORDER BY article;",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.index.exists():
        raise SystemExit(f"Vector index not found: {args.index}\nRun: python scripts/vector_query.py build --limit 50")

    index = json.loads(args.index.read_text(encoding="utf-8"))
    provider = index.get("metadata", {}).get("provider", "jina")
    model = index.get("metadata", {}).get("embedding_model", "jina-embeddings-v3")
    dimensions = int(index.get("metadata", {}).get("dimensions", 768))

    api_key = api_key_for_provider(provider)
    query_vector = embed_one(provider, args.question, model, api_key, dimensions)
    matches = retrieve(index, query_vector, args.top_k, args.question)
    source_files = list(dict.fromkeys(match["source_file"] for match in matches))

    print("Top vector matches:")
    for match in matches:
        print(
            f"- {match['score']:.4f} "
            f"(vec {match.get('vector_score', match['score']):.4f}, key {match.get('keyword_score', 0.0):.4f}) "
            f"| {match['source_file']} | {match['title']}"
        )

    cypher = build_cypher(source_files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(cypher, encoding="utf-8")

    print(f"\nWrote Neo4j visualization query: {args.output}")
    print("\nCypher preview:\n")
    print(cypher)


if __name__ == "__main__":
    main()
