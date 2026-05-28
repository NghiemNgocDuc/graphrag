# Vietnamese Legal GraphRAG Demo

Microsoft GraphRAG workspace for Vietnamese legal documents.

## Setup

1. Install Python 3.10 or newer if `python --version` does not work.

2. Install dependencies:

```bash
python setup.py
```

3. Add your API key to `.env`:

```text
GRAPHRAG_API_KEY=your_actual_key_here
```

4. Put one or more `.docx` files in `input/`.

5. Convert Word files into article-level `.txt` files:

```bash
python scripts/convert_docx.py
```

6. Build the GraphRAG index:

```bash
python scripts/run_index.py
```

7. Query the index:

```bash
python scripts/query.py
python scripts/query.py --query "Điều kiện thành lập công ty TNHH là gì?"
python scripts/query.py --method global --query "Tổng quan các nghĩa vụ của doanh nghiệp"
```

## Jina Embedding Query Smoke Test

To test retrieval on the prepared article text files, add `JINA_API_KEY` to
`.env`, then run:

```bash
python scripts/vector_query.py build --limit 50
python scripts/vector_query.py query "trách nhiệm của cảnh sát giao thông là gì?"
```

The embedding cache is written to:

```text
output/jina_text_embeddings_all.json
```

## Query Modes

| Mode | Use for |
| --- | --- |
| `local` | Specific article, clause, definition, condition |
| `global` | Overview, comparison, all provisions in a domain |
| `auto` | Default; the script chooses local or global from the question |

## Neo4j Graph Export

You can build a Neo4j-ready graph JSON directly from the article files without
running GraphRAG.

Token-free structural graph:

```bash
python scripts/build_neo4j_graph.py
```

LLM-enriched graph for the currently selected files:

```bash
python scripts/build_neo4j_graph.py --mode llm
```

Using Kilo through its OpenAI-compatible gateway:

```text
GRAPHRAG_API_KEY=your_kilo_api_key_here
LEGAL_GRAPH_LLM_MODEL=kilo-auto/free
LEGAL_GRAPH_API_BASE=https://api.kilo.ai/api/gateway
```

The Neo4j LLM extraction script treats `GRAPHRAG_API_KEY` as the primary API key for Kilo.

Then run:

```bash
python scripts/build_neo4j_graph.py --mode llm
```

You can also pass the model directly:

```bash
python scripts/build_neo4j_graph.py --mode llm --model kilo-auto/free
```

The output is written to:

```text
output/neo4j_graph.json
```

To import into Neo4j, add these values to `.env`:

```text
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password_here
NEO4J_DATABASE=neo4j
```

Then run:

```bash
python scripts/import_neo4j_graph.py
```

To clear the database before import:

```bash
python scripts/import_neo4j_graph.py --clear
```

Visualize in Neo4j Browser:

```cypher
MATCH p=(n)-[r]->(m)
RETURN p
LIMIT 100
```

## Notes

- `settings.yaml` is configured for a Kilo Code OpenAI-compatible endpoint.
- If your provider exposes different model names, update `models.default_chat_model.model` and `models.default_embedding_model.model`.
- The converter splits documents on Vietnamese `Điều` headings and keeps a breadcrumb with `Chương`, `Mục`, and article number.

## Project Structure

```text
legal_graphrag/
  .env
  settings.yaml
  setup.py
  input/
  prompts/
  scripts/
  output/
```
