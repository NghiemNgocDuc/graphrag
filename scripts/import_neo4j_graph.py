"""
Import graph JSON produced by build_neo4j_graph.py into Neo4j.

Usage:
    python scripts/import_neo4j_graph.py
    python scripts/import_neo4j_graph.py --clear
    python scripts/import_neo4j_graph.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRAPH = ROOT / "output" / "neo4j_graph.json"
SAFE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ALLOWED_LABELS = {
    "VAN_BAN",
    "CHUONG",
    "MUC",
    "DIEU",
    "KHOAN",
    "DIEM",
    "CHU_THE",
    "HANH_VI",
    "NGHIA_VU",
    "QUYEN",
    "CHE_TAI",
    "DIEU_KIEN",
    "DINH_NGHIA",
    "THOI_HAN",
    "MUC_TIEN",
    "THU_TUC",
}
ALLOWED_RELATIONSHIPS = {
    "contains",
    "cites",
    "amends",
    "repeals",
    "guides",
    "obligates",
    "entitles",
    "prohibits",
    "penalizes",
    "requires_condition",
    "applies_to",
}


def load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


def safe_schema_name(value: str, kind: str) -> str:
    if not SAFE_NAME.match(value):
        raise ValueError(f"Invalid Neo4j {kind}: {value!r}")
    return value


def validate_label(value: str) -> str:
    label = safe_schema_name(value, "label")
    if label not in ALLOWED_LABELS:
        raise ValueError(f"Label is not in the standard ontology: {label!r}")
    return label


def validate_relationship_type(value: str) -> str:
    rel_type = safe_schema_name(value, "relationship type")
    if rel_type not in ALLOWED_RELATIONSHIPS:
        raise ValueError(f"Relationship type is not in the standard ontology: {rel_type!r}")
    return rel_type


def normalize_properties(properties: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in properties.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            normalized[key] = value
        else:
            normalized[key] = json.dumps(value, ensure_ascii=False)
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--username", default=os.getenv("NEO4J_USERNAME", "neo4j"))
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument("--clear", action="store_true", help="Delete all existing nodes and relationships first.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the graph file without connecting to Neo4j.")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv()
    if args.password is None:
        args.password = os.getenv("NEO4J_PASSWORD")
    if not args.password:
        raise SystemExit("Set NEO4J_PASSWORD in .env or pass --password.")
    if not args.graph.exists():
        raise SystemExit(f"Graph file not found: {args.graph}")

    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise SystemExit("Install the neo4j Python package first: python -m pip install neo4j") from exc

    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    nodes = graph.get("nodes", [])
    relationships = graph.get("relationships", [])

    for node in nodes:
        validate_label(str(node.get("label") or ""))
    for relationship in relationships:
        validate_relationship_type(str(relationship.get("type") or ""))

    if args.dry_run:
        print(f"Graph file is valid: {args.graph}")
        print(f"Nodes: {len(nodes)}")
        print(f"Relationships: {len(relationships)}")
        return

    driver = GraphDatabase.driver(args.uri, auth=(args.username, args.password))
    try:
        with driver:
            driver.verify_connectivity()
            with driver.session(database=args.database) as session:
                if args.clear:
                    session.run("MATCH (n) DETACH DELETE n")

                session.run("CREATE CONSTRAINT graph_node_id IF NOT EXISTS FOR (n:GraphNode) REQUIRE n.id IS UNIQUE")

                for node in nodes:
                    node_id = str(node["id"])
                    label = validate_label(str(node.get("label") or ""))
                    properties = normalize_properties(node.get("properties", {}))
                    query = (
                        f"MERGE (n:GraphNode:{label} {{id: $id}}) "
                        "SET n += $properties "
                        "SET n.label = $label"
                    )
                    session.run(query, id=node_id, label=label, properties=properties)

                for relationship in relationships:
                    rel_type = validate_relationship_type(str(relationship.get("type") or ""))
                    properties = normalize_properties(relationship.get("properties", {}))
                    query = (
                        "MATCH (source:GraphNode {id: $source}) "
                        "MATCH (target:GraphNode {id: $target}) "
                        f"MERGE (source)-[r:{rel_type}]->(target) "
                        "SET r += $properties"
                    )
                    session.run(
                        query,
                        source=str(relationship["source"]),
                        target=str(relationship["target"]),
                        properties=properties,
                    )
    except Exception as exc:
        raise SystemExit(
            f"Could not connect/import to Neo4j at {args.uri}. "
            "Start Neo4j and check NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD. "
            f"Original error: {exc}"
        ) from exc

    print(f"Imported {len(nodes)} nodes and {len(relationships)} relationships into {args.uri}")
    print("Visualize with: MATCH p=(n)-[r]->(m) RETURN p LIMIT 100")


if __name__ == "__main__":
    main()
