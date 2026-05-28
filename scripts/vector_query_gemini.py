"""
Build and query a small embedding index over legal article text files.

This is intentionally independent of the full GraphRAG pipeline so retrieval can
be tested before the complete graph/community index is rebuilt.

Usage:
    python scripts/vector_query_gemini.py build --limit 50
    python scripts/vector_query_gemini.py query "Điều kiện kinh doanh vận tải là gì?"
    python scripts/vector_query_gemini.py query --no-answer "trách nhiệm của cảnh sát giao thông"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROVIDER = "jina"
DEFAULT_INDEX = ROOT / "output" / "jina_text_embeddings_all.json"
DEFAULT_JINA_EMBEDDING_MODEL = "jina-embeddings-v3"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHAT_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_CHAT_MODEL = "llama-3.3-70b-versatile"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
JINA_API_BASE = "https://api.jina.ai/v1"
GROQ_API_BASE = "https://api.groq.com/openai/v1"


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def api_key_for_provider(provider: str) -> str:
    load_dotenv()
    env_name = "JINA_API_KEY" if provider == "jina" else "GEMINI_API_KEY"
    key = os.getenv(env_name, "").strip()
    if not key or key.startswith("your_"):
        raise SystemExit(f"Set {env_name} in .env before building/querying {provider} embeddings.")
    return key


def gemini_api_key() -> str:
    return api_key_for_provider("gemini")


def groq_api_key() -> str:
    load_dotenv()
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        raise SystemExit("Set GROQ_API_KEY in .env before using Groq answer generation.")
    return key


def request_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float = 60.0,
) -> dict[str, Any]:
    request_headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "legal-graphrag-demo/1.0",
        **headers,
    }
    try:
        import requests
    except ImportError:
        requests = None

    try:
        if requests is not None:
            response = requests.post(url, headers=request_headers, json=payload, timeout=timeout)
            if response.status_code >= 400:
                raise RuntimeError(f"API request failed with HTTP {response.status_code}: {response.text}")
            return response.json()

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=request_headers, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API request failed with HTTP {exc.code}: {details}") from exc


def with_retries(
    operation: str,
    func: Any,
    max_retries: int = 5,
    retry_delay: float = 2.0,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return func()
        except RuntimeError as exc:
            last_error = exc
            retryable = "HTTP 429" in str(exc) or "HTTP 5" in str(exc)
            if not retryable or attempt == max_retries:
                break
            sleep_seconds = retry_delay * attempt
            print(f"{operation} failed on attempt {attempt}/{max_retries}; retrying in {sleep_seconds:.1f}s")
            time.sleep(sleep_seconds)
    raise RuntimeError(f"{operation} failed after {max_retries} attempts: {last_error}") from last_error


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def article_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("["):
            continue
        return stripped[:180]
    return fallback


def selected_text_files(input_dir: Path, limit: int) -> list[Path]:
    files = sorted(input_dir.glob("*.txt"))
    return files[:limit]


def gemini_embed_one(text: str, model: str, api_key: str, output_dimensionality: int) -> list[float]:
    url = f"{GEMINI_API_BASE}/models/{model}:embedContent"
    payload: dict[str, Any] = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": text}]},
        "output_dimensionality": output_dimensionality,
    }
    response = with_retries(
        "Gemini embedding request",
        lambda: request_json(url, {"x-goog-api-key": api_key}, payload),
    )
    values = response.get("embedding", {}).get("values")
    if not isinstance(values, list):
        raise RuntimeError(f"Gemini embedding response did not contain embedding.values: {response}")
    return [float(value) for value in values]


def gemini_embed_batch(texts: list[str], model: str, api_key: str, output_dimensionality: int) -> list[list[float]]:
    url = f"{GEMINI_API_BASE}/models/{model}:batchEmbedContents"
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "output_dimensionality": output_dimensionality,
            }
            for text in texts
        ]
    }
    response = with_retries(
        "Gemini batch embedding request",
        lambda: request_json(url, {"x-goog-api-key": api_key}, payload, timeout=120.0),
    )
    embeddings = response.get("embeddings")
    if not isinstance(embeddings, list):
        raise RuntimeError(f"Gemini batch embedding response did not contain embeddings: {response}")
    return [[float(value) for value in item["values"]] for item in embeddings]


def jina_embed_batch(
    texts: list[str],
    model: str,
    api_key: str,
    output_dimensionality: int,
    task: str,
) -> list[list[float]]:
    url = f"{JINA_API_BASE}/embeddings"
    payload: dict[str, Any] = {
        "model": model,
        "input": texts,
        "dimensions": output_dimensionality,
        "task": task,
    }
    response = with_retries(
        "Jina embedding request",
        lambda: request_json(url, {"Authorization": f"Bearer {api_key}"}, payload, timeout=120.0),
    )
    data = response.get("data")
    if not isinstance(data, list):
        raise RuntimeError(f"Jina embedding response did not contain data: {response}")
    return [[float(value) for value in item["embedding"]] for item in sorted(data, key=lambda item: item["index"])]


def embed_one(
    provider: str,
    text: str,
    model: str,
    api_key: str,
    output_dimensionality: int,
    task: str = "retrieval.query",
) -> list[float]:
    if provider == "jina":
        return jina_embed_batch([text], model, api_key, output_dimensionality, task)[0]
    return gemini_embed_one(text, model, api_key, output_dimensionality)


def embed_batch(
    provider: str,
    texts: list[str],
    model: str,
    api_key: str,
    output_dimensionality: int,
    task: str = "retrieval.passage",
) -> list[list[float]]:
    if provider == "jina":
        return jina_embed_batch(texts, model, api_key, output_dimensionality, task)
    return gemini_embed_batch(texts, model, api_key, output_dimensionality)


def build_index(args: argparse.Namespace) -> None:
    api_key = api_key_for_provider(args.provider)
    files = selected_text_files(args.input_dir, args.limit)
    if not files:
        raise SystemExit(f"No .txt files found in {args.input_dir}")

    records: list[dict[str, Any]] = []
    for path in files:
        raw_text = path.read_text(encoding="utf-8")
        text = clean_text(raw_text)
        records.append(
            {
                "id": path.stem,
                "source_file": str(path.relative_to(ROOT)),
                "title": article_title(raw_text, path.stem),
                "text": text,
                "embedding_text": text[: args.max_chars],
            }
        )

    print(f"Embedding {len(records)} files with {args.provider}/{args.embedding_model} ({args.dimensions} dimensions)")
    for start in range(0, len(records), args.batch_size):
        batch = records[start : start + args.batch_size]
        texts = [record["embedding_text"] for record in batch]
        try:
            vectors = embed_batch(args.provider, texts, args.embedding_model, api_key, args.dimensions)
        except Exception as exc:
            print(f"Batch embedding failed; falling back to single requests: {exc}")
            vectors = []
            for text in texts:
                vectors.append(
                    embed_one(
                        args.provider,
                        text,
                        args.embedding_model,
                        api_key,
                        args.dimensions,
                        task="retrieval.passage",
                    )
                )
                time.sleep(args.sleep)

        for record, vector in zip(batch, vectors):
            record["embedding"] = vector
        print(f"  embedded {min(start + len(batch), len(records))}/{len(records)}")
        time.sleep(args.sleep)

    index = {
        "metadata": {
            "provider": args.provider,
            "embedding_model": args.embedding_model,
            "dimensions": args.dimensions,
            "count": len(records),
            "source": str(args.input_dir.relative_to(ROOT)) if args.input_dir.is_relative_to(ROOT) else str(args.input_dir),
        },
        "records": records,
    }
    args.index.parent.mkdir(parents=True, exist_ok=True)
    args.index.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.index}")


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def lexical_score(question: str, text: str) -> float:
    normalized_question = question.lower()
    normalized_text = text.lower()
    score = 0.0

    important_phrases = [
        "cảnh sát giao thông",
        "công an nhân dân",
        "quân đội nhân dân",
    ]
    for phrase in important_phrases:
        if phrase in normalized_question and phrase in normalized_text:
            score += 0.25

    quoted_phrases = re.findall(r'"([^"]{3,})"', question)
    phrases = quoted_phrases + [
        phrase.strip()
        for phrase in re.split(r"\blà gì\b|\bnhư thế nào\b|\btrách nhiệm\b|\bquy định\b", normalized_question)
        if len(phrase.strip()) >= 6
    ]
    for phrase in phrases:
        if phrase and phrase.lower() in normalized_text:
            score += 0.12

    terms = [
        term
        for term in re.findall(r"[\wÀ-ỹ]+", normalized_question, flags=re.UNICODE)
        if len(term) >= 3
        and term
        not in {
            "trách",
            "nhiệm",
            "định",
            "được",
            "không",
            "giao",
            "thông",
            "đường",
            "bộ",
            "của",
            "là",
            "gì",
        }
    ]
    for size in (4, 3, 2):
        for index in range(0, max(0, len(terms) - size + 1)):
            ngram = " ".join(terms[index : index + size])
            if ngram in normalized_text:
                score += 0.12 if size >= 3 else 0.06

    if terms:
        matched_terms = sum(1 for term in set(terms) if term in normalized_text)
        score += 0.03 * (matched_terms / len(set(terms)))

    return min(score, 0.4)


def retrieve(
    index: dict[str, Any],
    query_vector: list[float],
    top_k: int,
    question: str | None = None,
) -> list[dict[str, Any]]:
    scored = []
    for record in index["records"]:
        vector_score = cosine_similarity(query_vector, record["embedding"])
        keyword_score = lexical_score(question, record["text"]) if question else 0.0
        scored.append(
            {
                "score": vector_score + keyword_score,
                "vector_score": vector_score,
                "keyword_score": keyword_score,
                **record,
            }
        )
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]


def focused_snippet(text: str, question: str, max_chars: int = 2200) -> str:
    normalized_text = text.lower()
    normalized_question = question.lower()
    anchors = [
        phrase
        for phrase in ["cảnh sát giao thông", "công an nhân dân", "quân đội nhân dân"]
        if phrase in normalized_question
    ]
    anchors.extend(
        term
        for term in re.findall(r"[\wÀ-ỹ]+", normalized_question, flags=re.UNICODE)
        if len(term) >= 5
    )

    positions = [normalized_text.find(anchor) for anchor in anchors if normalized_text.find(anchor) >= 0]
    if not positions:
        return text[:max_chars]

    center = min(positions)
    start = max(0, center - max_chars // 2)
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return prefix + text[start:end] + suffix


def answer_with_gemini(question: str, matches: list[dict[str, Any]], model: str, api_key: str) -> str:
    context_parts = []
    for index, match in enumerate(matches, start=1):
        snippet = focused_snippet(match["text"], question)
        context_parts.append(
            f"[{index}] {match['title']}\nSource: {match['source_file']}\nSimilarity: {match['score']:.4f}\n{snippet}"
        )

    prompt = (
        "Bạn là trợ lý pháp lý. Chỉ trả lời dựa trên các đoạn trích được cung cấp. "
        "Nếu không đủ căn cứ, nói rõ là không tìm thấy căn cứ trong các đoạn trích đã truy xuất. "
        "Trích dẫn nguồn bằng dạng [1], [2].\n\n"
        f"Câu hỏi: {question}\n\n"
        "Đoạn trích:\n"
        + "\n\n".join(context_parts)
    )
    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1200},
    }
    response = with_retries(
        "Gemini answer request",
        lambda: request_json(url, {"x-goog-api-key": api_key}, payload, timeout=120.0),
        max_retries=6,
        retry_delay=5.0,
    )
    try:
        return response["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Gemini answer response was not in the expected shape: {response}") from exc


def build_answer_prompt(question: str, matches: list[dict[str, Any]]) -> str:
    context_parts = []
    for index, match in enumerate(matches, start=1):
        snippet = focused_snippet(match["text"], question)
        context_parts.append(
            f"[{index}] {match['title']}\nSource: {match['source_file']}\nSimilarity: {match['score']:.4f}\n{snippet}"
        )

    return (
        "Bạn là trợ lý pháp lý. Chỉ trả lời dựa trên các đoạn trích được cung cấp. "
        "Nếu không đủ căn cứ, nói rõ là không tìm thấy căn cứ trong các đoạn trích đã truy xuất. "
        "Trích dẫn nguồn bằng dạng [1], [2].\n\n"
        f"Câu hỏi: {question}\n\n"
        "Đoạn trích:\n"
        + "\n\n".join(context_parts)
    )


def answer_with_groq(
    question: str,
    matches: list[dict[str, Any]],
    model: str | None = None,
    api_key: str | None = None,
) -> str:
    model = model or os.getenv("GROQ_CHAT_MODEL") or DEFAULT_GROQ_CHAT_MODEL
    api_key = api_key or groq_api_key()
    url = f"{GROQ_API_BASE}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You answer Vietnamese legal questions using only the supplied context.",
            },
            {"role": "user", "content": build_answer_prompt(question, matches)},
        ],
        "temperature": 0,
        "max_tokens": 1200,
    }
    response = with_retries(
        "Groq answer request",
        lambda: request_json(url, {"Authorization": f"Bearer {api_key}"}, payload, timeout=120.0),
        max_retries=6,
        retry_delay=3.0,
    )
    try:
        return response["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Groq answer response was not in the expected shape: {response}") from exc


def run_query(args: argparse.Namespace) -> None:
    if not args.index.exists():
        raise SystemExit(f"Index not found: {args.index}\nRun: python scripts/vector_query_gemini.py build --limit 50")

    index = json.loads(args.index.read_text(encoding="utf-8"))
    provider = index.get("metadata", {}).get("provider", args.provider)
    api_key = api_key_for_provider(provider)
    embedding_model = index.get("metadata", {}).get("embedding_model", args.embedding_model)
    dimensions = int(index.get("metadata", {}).get("dimensions", args.dimensions))
    query_vector = embed_one(provider, args.question, embedding_model, api_key, dimensions)
    matches = retrieve(index, query_vector, args.top_k, args.question)

    print("\nTop matches:")
    for item in matches:
        print(
            f"- {item['score']:.4f} "
            f"(vec {item.get('vector_score', item['score']):.4f}, key {item.get('keyword_score', 0.0):.4f}) "
            f"| {item['source_file']} | {item['title']}"
        )

    if args.no_answer:
        return

    print("\nAnswer:")
    if args.answer_provider == "gemini":
        print(answer_with_gemini(args.question, matches, args.chat_model, gemini_api_key()))
    else:
        print(answer_with_groq(args.question, matches, os.getenv("GROQ_CHAT_MODEL") or DEFAULT_GROQ_CHAT_MODEL))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--provider", choices=["jina", "gemini"], default=DEFAULT_PROVIDER)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--dimensions", type=int, default=768)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--input-dir", type=Path, default=ROOT / "input")
    build_parser.add_argument("--limit", type=int, default=50)
    build_parser.add_argument("--batch-size", type=int, default=10)
    build_parser.add_argument("--max-chars", type=int, default=4500)
    build_parser.add_argument("--sleep", type=float, default=0.2)
    build_parser.set_defaults(func=build_index)

    query_parser = subparsers.add_parser("query")
    query_parser.add_argument("question")
    query_parser.add_argument("--top-k", type=int, default=5)
    query_parser.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    query_parser.add_argument("--answer-provider", choices=["groq", "gemini"], default="groq")
    query_parser.add_argument("--no-answer", action="store_true")
    query_parser.set_defaults(func=run_query)

    args = parser.parse_args()
    if args.embedding_model is None:
        args.embedding_model = (
            DEFAULT_JINA_EMBEDDING_MODEL if args.provider == "jina" else DEFAULT_GEMINI_EMBEDDING_MODEL
        )
    args.func(args)


if __name__ == "__main__":
    main()
