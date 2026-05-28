"""
Build a Neo4j-ready graph JSON file from article-level legal text files.

Default mode is structural and uses no LLM tokens. Optional LLM mode enriches
the same graph with semantic nodes and relationships.

Usage:
    python scripts/build_neo4j_graph.py
    python scripts/build_neo4j_graph.py --limit 2
    python scripts/build_neo4j_graph.py --mode llm --limit 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "output" / "neo4j_graph.json"
DEFAULT_PROMPT = ROOT / "prompts" / "neo4j_extraction.txt"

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
        from dotenv import load_dotenv as _load_dotenv
    except ImportError:
        return
    _load_dotenv(ROOT / ".env")


def read_legal_text(path: Path, fix_mojibake: bool = True) -> str:
    text = path.read_text(encoding="utf-8")
    return fix_possible_mojibake(text, fix_mojibake)


def fix_possible_mojibake(text: str, fix_mojibake: bool = True) -> str:
    if not fix_mojibake:
        return text
    try:
        from ftfy import fix_text
    except ImportError:
        return text
    return fix_text(text)


def slug(value: str, max_length: int = 80) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.lower()).strip("_")
    if normalized:
        return normalized[:max_length].strip("_")
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"id_{digest}"


def add_node(graph: dict[str, Any], node_id: str, label: str, properties: dict[str, Any]) -> None:
    if label not in ALLOWED_LABELS:
        return
    existing = graph["node_index"].get(node_id)
    if existing:
        existing["properties"].update({k: v for k, v in properties.items() if v not in (None, "")})
        return
    node = {
        "id": node_id,
        "label": label,
        "properties": {k: v for k, v in properties.items() if v not in (None, "")},
    }
    graph["nodes"].append(node)
    graph["node_index"][node_id] = node


def add_relationship(
    graph: dict[str, Any],
    source: str,
    target: str,
    rel_type: str,
    properties: dict[str, Any] | None = None,
) -> None:
    if rel_type not in ALLOWED_RELATIONSHIPS:
        return
    if source not in graph["node_index"] or target not in graph["node_index"]:
        return
    properties = properties or {}
    key = (source, target, rel_type, json.dumps(properties, sort_keys=True, ensure_ascii=False))
    if key in graph["relationship_index"]:
        return
    graph["relationships"].append(
        {
            "source": source,
            "target": target,
            "type": rel_type,
            "properties": properties,
        }
    )
    graph["relationship_index"].add(key)


def read_settings_pattern() -> str | None:
    settings_path = ROOT / "settings.yaml"
    if not settings_path.exists():
        return None
    try:
        import yaml
    except ImportError:
        return None
    with settings_path.open(encoding="utf-8") as settings_file:
        settings = yaml.safe_load(settings_file) or {}
    input_settings = settings.get("input", {})
    pattern = input_settings.get("file_pattern")
    return pattern if isinstance(pattern, str) else None


def selected_files(input_dir: Path, pattern: str | None, limit: int | None) -> list[Path]:
    files = sorted(input_dir.glob("*.txt"))
    if pattern:
        files = [path for path in files if re.match(pattern, path.name)]
    if limit is not None:
        files = files[:limit]
    return files


def extract_article_number(path: Path, text: str) -> str:
    match = re.search(r"_dieu_(\d+)\.txt$", path.name)
    if match:
        return str(int(match.group(1)))
    match = re.search(r"(?:Điều|Äiá»u)\s+(\d+)", text)
    return match.group(1) if match else slug(path.stem)


def extract_breadcrumb(text: str) -> tuple[str | None, str | None]:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    match = re.match(r"^\[(.+?)\s*>\s*(.+?)\]$", first_line)
    if not match:
        return None, None
    return match.group(1).strip(), match.group(2).strip()


def extract_title(article_number: str, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("["):
            continue
        if "." in stripped:
            _, title = stripped.split(".", 1)
            title = title.strip()
            if title:
                return title
        return stripped
    return f"Điều {article_number}"


def extract_clauses(text: str) -> list[tuple[str, str]]:
    clauses: list[tuple[str, str]] = []
    current_number: str | None = None
    current_lines: list[str] = []

    for line in text.splitlines():
        match = re.match(r"^\s*(\d+)\.\s+(.+)", line)
        if match:
            if current_number:
                clauses.append((current_number, " ".join(current_lines).strip()))
            current_number = match.group(1)
            current_lines = [match.group(2).strip()]
        elif current_number and line.strip():
            current_lines.append(line.strip())

    if current_number:
        clauses.append((current_number, " ".join(current_lines).strip()))
    return clauses


def split_legal_points(text: str) -> list[str]:
    parts = re.split(r"(?=\b[a-z]\)\s+)", text)
    cleaned = [part.strip() for part in parts if part.strip()]
    return cleaned if len(cleaned) > 1 else [text]


def extract_definition_name(clause_text: str) -> str | None:
    patterns = [
        r"^(.+?)\s+(?:là|lÃ )\s+",
        r"^(.+?)\s+(?:bao gồm|bao gá»“m)\s*:",
    ]
    for pattern in patterns:
        match = re.search(pattern, clause_text, flags=re.IGNORECASE)
        if match:
            name = match.group(1).strip(" :-")
            return name if 2 <= len(name) <= 120 else None
    return None


def build_structural_graph(files: list[Path], fix_mojibake: bool = True) -> dict[str, Any]:
    graph: dict[str, Any] = {
        "nodes": [],
        "relationships": [],
        "node_index": {},
        "relationship_index": set(),
    }
    law_name = (
        fix_possible_mojibake(files[0].name.split("_dieu_")[0], fix_mojibake)
        if files
        else "legal_document"
    )
    law_id = f"van_ban:{slug(law_name)}"
    add_node(graph, law_id, "VAN_BAN", {"name": law_name})

    for path in files:
        text = read_legal_text(path, fix_mojibake)
        article_number = extract_article_number(path, text)
        chapter_name, breadcrumb_article = extract_breadcrumb(text)
        title = extract_title(article_number, text)

        parent_id = law_id
        if chapter_name:
            chapter_id = f"chuong:{slug(chapter_name)}"
            add_node(graph, chapter_id, "CHUONG", {"name": chapter_name})
            add_relationship(graph, law_id, chapter_id, "contains")
            parent_id = chapter_id

        article_id = f"dieu:{slug(law_name)}:{article_number}"
        add_node(
            graph,
            article_id,
            "DIEU",
            {
                "name": breadcrumb_article or f"Điều {article_number}",
                "number": article_number,
                "title": title,
                "source_file": str(path.relative_to(ROOT)),
                "text": text,
            },
        )
        add_relationship(graph, parent_id, article_id, "contains")

        clauses = extract_clauses(text)
        for clause_number, clause_text in clauses:
            clause_id = f"khoan:{slug(law_name)}:{article_number}:{clause_number}"
            add_node(
                graph,
                clause_id,
                "KHOAN",
                {
                    "name": f"Điều {article_number} khoản {clause_number}",
                    "number": clause_number,
                    "text": clause_text,
                },
            )
            add_relationship(graph, article_id, clause_id, "contains")

            concept_name = extract_definition_name(clause_text)
            if concept_name:
                concept_id = f"dinh_nghia:{slug(concept_name)}"
                add_node(graph, concept_id, "DINH_NGHIA", {"name": concept_name})
                add_relationship(
                    graph,
                    clause_id,
                    concept_id,
                    "contains",
                    {"evidence": clause_text[:500]},
                )

    return graph


def parse_json_response(content: str) -> dict[str, Any]:
    content = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", content, flags=re.DOTALL)
    if fence:
        content = fence.group(1).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    balanced = extract_first_json_object(content)
    if balanced:
        return json.loads(balanced)
    raise json.JSONDecodeError("No valid JSON object found", content, 0)


def extract_first_json_object(content: str) -> str | None:
    start = content.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(content)):
        char = content[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return content[start : index + 1]
    return None


def validate_llm_graph_shape(llm_graph: dict[str, Any]) -> dict[str, Any]:
    nodes = llm_graph.get("nodes", [])
    relationships = llm_graph.get("relationships", [])
    if not isinstance(nodes, list) or not isinstance(relationships, list):
        raise ValueError("LLM JSON must contain list fields: nodes and relationships.")
    return {"nodes": nodes, "relationships": relationships}


def llm_extract_article(
    text: str,
    model: str,
    prompt_path: Path,
    max_retries: int = 6,
    retry_delay: float = 20.0,
    request_timeout: float = 60.0,
    max_tokens: int = 8000,
) -> dict[str, Any]:
    if model.startswith("kilo-"):
        return kilo_extract_article(
            text,
            model,
            prompt_path,
            max_retries=max_retries,
            retry_delay=retry_delay,
            request_timeout=request_timeout,
            max_tokens=max_tokens,
        )

    try:
        from litellm import completion
    except ImportError as exc:
        raise RuntimeError("Install litellm or run setup.py before using --mode llm.") from exc

    prompt_template = prompt_path.read_text(encoding="utf-8")
    prompt = prompt_template.replace("{input_text}", text)
    last_error: Exception | None = None
    completion_kwargs = llm_completion_kwargs(model)

    for attempt in range(1, max_retries + 1):
        try:
            response = completion(
                **completion_kwargs,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens,
                timeout=request_timeout,
            )
            content = response["choices"][0]["message"]["content"]
            return validate_llm_graph_shape(parse_json_response(content))
        except Exception as exc:
            last_error = exc
            if attempt == max_retries:
                break
            sleep_seconds = retry_delay * attempt
            print(f"LLM request failed on attempt {attempt}/{max_retries}; retrying in {sleep_seconds:.0f}s")
            time.sleep(sleep_seconds)

    raise RuntimeError(f"LLM extraction failed after {max_retries} attempts: {last_error}") from last_error


def kilo_extract_article(
    text: str,
    model: str,
    prompt_path: Path,
    max_retries: int = 6,
    retry_delay: float = 20.0,
    request_timeout: float = 60.0,
    max_tokens: int = 8000,
) -> dict[str, Any]:
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("Install httpx before using a Kilo model.") from exc

    api_key = os.getenv("GRAPHRAG_API_KEY", "")
    api_base = legal_graph_api_base()
    if not api_base:
        raise RuntimeError("LEGAL_GRAPH_API_BASE is not set.")

    prompt = build_kilo_prompt(text, prompt_path, model)
    url = f"{api_base.rstrip('/')}/chat/completions"
    output_tokens = min(max_tokens, 1200) if model == "kilo-auto/free" else max_tokens
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return only one minified valid JSON object. "
                    "No reasoning. No markdown. No prose."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": output_tokens,
    }
    if model != "kilo-auto/free":
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Kilo request attempt {attempt}/{max_retries}: {model}", flush=True)
            timeout = httpx.Timeout(request_timeout, connect=10.0, write=10.0, pool=10.0)
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, headers=headers, json=payload)
            print(f"Kilo response status: {response.status_code}", flush=True)
            response.raise_for_status()
            response_data = response.json()
            choice = response_data["choices"][0]
            content = choice["message"].get("content") or ""
            try:
                return validate_llm_graph_shape(parse_json_response(content))
            except json.JSONDecodeError as exc:
                preview = content[:1000].replace("\n", "\\n")
                finish_reason = choice.get("finish_reason") or choice.get("native_finish_reason")
                raise ValueError(
                    f"LLM response was not valid JSON. finish_reason={finish_reason!r}. Preview: {preview}"
                ) from exc
        except Exception as exc:
            last_error = exc
            if attempt == max_retries:
                break
            sleep_seconds = retry_delay * attempt
            print(f"Kilo request failed on attempt {attempt}/{max_retries}; retrying in {sleep_seconds:.0f}s", flush=True)
            time.sleep(sleep_seconds)

    raise RuntimeError(f"Kilo extraction failed after {max_retries} attempts: {last_error}") from last_error


def build_kilo_prompt(text: str, prompt_path: Path, model: str) -> str:
    if model != "kilo-auto/free":
        prompt_template = prompt_path.read_text(encoding="utf-8")
        return prompt_template.replace("{input_text}", text)

    return (
        "Extract a compact semantic legal graph from this Vietnamese legal text.\n"
        "Return ONLY minified JSON with exactly this shape: "
        '{"nodes":[{"id":"ascii_snake_id","label":"CHU_THE","properties":{"name":"exact short phrase"}}],'
        '"relationships":[{"source":"id","target":"id","type":"applies_to","properties":{"confidence":0.8}}]}'
        "\nAllowed labels: CHU_THE,HANH_VI,NGHIA_VU,QUYEN,CHE_TAI,DIEU_KIEN,DINH_NGHIA,THOI_HAN,MUC_TIEN,THU_TUC."
        "\nAllowed relationship types: obligates,entitles,prohibits,penalizes,requires_condition,applies_to,cites."
        "\nLimits: max 5 nodes, max 5 relationships. Prefer broad grouped entities. No VAN_BAN,CHUONG,MUC,DIEU,KHOAN,DIEM."
        "\nIf unsure, return {\"nodes\":[],\"relationships\":[]}."
        "\nText:\n"
        f"{text[:1800]}"
    )


def cache_path_for_article(cache_dir: Path, path: Path) -> Path:
    return cache_dir / f"{path.stem}.json"


def failure_path_for_article(cache_dir: Path, path: Path) -> Path:
    return cache_dir.parent / "llm_failures" / f"{path.stem}.txt"


def cached_llm_extract_article(
    path: Path,
    text: str,
    model: str,
    prompt_path: Path,
    cache_dir: Path,
    max_retries: int,
    retry_delay: float,
    request_timeout: float,
    max_tokens: int,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_path_for_article(cache_dir, path)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    try:
        llm_graph = llm_extract_article_or_chunks(
            path,
            text,
            model,
            prompt_path,
            max_retries=max_retries,
            retry_delay=retry_delay,
            request_timeout=request_timeout,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        failure_path = failure_path_for_article(cache_dir, path)
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        failure_path.write_text(str(exc), encoding="utf-8")
        raise
    cache_path.write_text(json.dumps(llm_graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return llm_graph


def llm_extract_article_or_chunks(
    path: Path,
    text: str,
    model: str,
    prompt_path: Path,
    max_retries: int,
    retry_delay: float,
    request_timeout: float,
    max_tokens: int,
) -> dict[str, Any]:
    if not model.startswith("kilo-") or len(text) <= 1500:
        return llm_extract_article(
            text,
            model,
            prompt_path,
            max_retries=max_retries,
            retry_delay=retry_delay,
            request_timeout=request_timeout,
            max_tokens=max_tokens,
        )

    article_number = extract_article_number(path, text)
    chapter_name, _ = extract_breadcrumb(text)
    title = extract_title(article_number, text)
    clauses = extract_clauses(text)
    if not clauses:
        return llm_extract_article(
            text,
            model,
            prompt_path,
            max_retries=max_retries,
            retry_delay=retry_delay,
            request_timeout=request_timeout,
            max_tokens=max_tokens,
        )

    combined: dict[str, Any] = {"nodes": [], "relationships": []}
    seen_nodes: set[str] = set()
    seen_relationships: set[str] = set()

    chunks: list[tuple[str, str]] = []
    for clause_number, clause_text in clauses:
        point_parts = split_legal_points(clause_text) if len(clause_text) > 700 else [clause_text]
        for point_index, point_text in enumerate(point_parts, start=1):
            chunk_label = f"{clause_number}.{point_index}" if len(point_parts) > 1 else clause_number
            chunks.append((chunk_label, point_text))

    for index, (chunk_label, chunk_body) in enumerate(chunks, start=1):
        clause_number = chunk_label
        clause_text = chunk_body
        chunk_text = "\n".join(
            part
            for part in [
                f"[{chapter_name} > Điều {article_number}]" if chapter_name else f"[Điều {article_number}]",
                f"Điều {article_number}. {title}",
                f"Khoản {clause_number}. {clause_text}",
            ]
            if part
        )
        print(f"  Kilo chunk {index}/{len(chunks)} for {path.name}", flush=True)
        chunk_graph = llm_extract_article(
            chunk_text,
            model,
            prompt_path,
            max_retries=max_retries,
            retry_delay=retry_delay,
            request_timeout=request_timeout,
            max_tokens=min(max_tokens, 1200) if model == "kilo-auto/free" else min(max_tokens, 3000),
        )

        for node in chunk_graph.get("nodes", []):
            node_key = str(node.get("id") or json.dumps(node, sort_keys=True, ensure_ascii=False))
            if node_key in seen_nodes:
                continue
            combined["nodes"].append(node)
            seen_nodes.add(node_key)

        for relationship in chunk_graph.get("relationships", []):
            relationship_key = json.dumps(relationship, sort_keys=True, ensure_ascii=False)
            if relationship_key in seen_relationships:
                continue
            combined["relationships"].append(relationship)
            seen_relationships.add(relationship_key)

    return combined


def load_cached_llm_graph(path: Path, cache_dir: Path) -> dict[str, Any] | None:
    cache_path = cache_path_for_article(cache_dir, path)
    if not cache_path.exists():
        return None
    return json.loads(cache_path.read_text(encoding="utf-8"))


def fallback_semantic_graph(text: str) -> dict[str, Any]:
    graph: dict[str, Any] = {"nodes": [], "relationships": []}
    seen: set[str] = set()

    def add_semantic_node(label: str, name: str, description: str | None = None) -> str:
        node_id = f"{label.lower()}_{slug(name, 48)}"
        if node_id not in seen and label in ALLOWED_LABELS:
            properties = {"name": name}
            if description:
                properties["description"] = description[:200]
            graph["nodes"].append({"id": node_id, "label": label, "properties": properties})
            seen.add(node_id)
        return node_id

    fixed_text = fix_possible_mojibake(text)
    definition_match = re.search(r"^\s*\d+\.\s+(.{3,120}?)\s+là\s+(.{10,220}?)(?:\.|;|$)", fixed_text, re.MULTILINE)
    if definition_match:
        add_semantic_node("DINH_NGHIA", definition_match.group(1).strip(), definition_match.group(2).strip())

    subject_patterns = [
        "người quản lý, sử dụng đường cao tốc",
        "người quản lý, sử dụng đường bộ",
        "Cảnh sát giao thông",
        "chính quyền địa phương",
        "cơ quan quản lý đường bộ",
        "Công an nhân dân",
        "Quân đội nhân dân",
        "phương tiện tham gia giao thông đường bộ",
        "cơ quan nhà nước có thẩm quyền",
    ]
    subject_ids: list[str] = []
    lower_text = fixed_text.lower()
    for subject in subject_patterns:
        if subject.lower() in lower_text:
            subject_ids.append(add_semantic_node("CHU_THE", subject))

    obligation_sentences = re.findall(r"([^.\n;]{0,120}\bphải\b[^.\n;]{5,180})", fixed_text, flags=re.IGNORECASE)
    for sentence in obligation_sentences[:4]:
        obligation_id = add_semantic_node("NGHIA_VU", sentence.strip())
        for subject_id in subject_ids[:3]:
            graph["relationships"].append(
                {
                    "source": subject_id,
                    "target": obligation_id,
                    "type": "obligates",
                    "properties": {"confidence": 0.55, "source": "rule_fallback"},
                }
            )

    condition_sentences = re.findall(r"((?:Khi|Trường hợp|Các trường hợp)[^.\n;]{10,180})", fixed_text)
    for sentence in condition_sentences[:3]:
        add_semantic_node("DIEU_KIEN", sentence.strip())

    for match in re.finditer(r"\b\d+\s*(?:phút|giờ|ngày|tháng|năm)\b", fixed_text, flags=re.IGNORECASE):
        add_semantic_node("THOI_HAN", match.group(0))

    return validate_llm_graph_shape(graph)


def default_llm_model() -> str:
    return os.getenv("LEGAL_GRAPH_LLM_MODEL", "kilo-auto/free")


def legal_graph_api_base() -> str | None:
    return os.getenv("LEGAL_GRAPH_API_BASE") or os.getenv("OPENAI_API_BASE")


def llm_completion_kwargs(model: str) -> dict[str, str]:
    api_key = os.getenv("GRAPHRAG_API_KEY", "")
    api_base = legal_graph_api_base()
    if model.startswith("kilo-"):
        kwargs = {"model": f"openai/{model}", "api_key": api_key}
        if api_base:
            kwargs["api_base"] = api_base
        return kwargs
    if model.startswith("openai/") and api_base:
        return {"model": model, "api_key": api_key, "api_base": api_base}
    return {"model": model}


def validate_llm_environment(model: str) -> None:
    placeholder_values = {
        "",
        "your_groq_api_key_here",
        "your_gemini_api_key_here",
        "your_api_key_here",
    }
    if model.startswith("kilo-") and os.getenv("GRAPHRAG_API_KEY", "") in placeholder_values:
        raise SystemExit("Set GRAPHRAG_API_KEY in .env before running --mode llm with a Kilo model.")
    if model.startswith("kilo-") and not legal_graph_api_base():
        raise SystemExit("Set LEGAL_GRAPH_API_BASE in .env before running --mode llm with a Kilo model.")
    if model.startswith("gemini/") and os.getenv("GEMINI_API_KEY", "") in placeholder_values:
        raise SystemExit("Set GEMINI_API_KEY in .env before running --mode llm with a Gemini model.")


def merge_llm_graph(base_graph: dict[str, Any], llm_graph: dict[str, Any], namespace: str) -> None:
    id_map: dict[str, str] = {}
    for raw_node in llm_graph.get("nodes", []):
        original_id = str(raw_node.get("id") or raw_node.get("properties", {}).get("name") or "")
        if not original_id:
            continue
        label = str(raw_node.get("label") or "")
        properties = raw_node.get("properties") if isinstance(raw_node.get("properties"), dict) else {}
        name = str(properties.get("name") or original_id)
        if label not in ALLOWED_LABELS:
            continue
        node_id = f"{label.lower()}:{namespace}:{slug(original_id or name)}"
        id_map[original_id] = node_id
        add_node(base_graph, node_id, label, {"name": name, **properties})

    for raw_rel in llm_graph.get("relationships", []):
        source = id_map.get(str(raw_rel.get("source", "")))
        target = id_map.get(str(raw_rel.get("target", "")))
        rel_type = str(raw_rel.get("type") or "")
        properties = raw_rel.get("properties") if isinstance(raw_rel.get("properties"), dict) else {}
        if source and target:
            add_relationship(base_graph, source, target, rel_type, properties)


def strip_indexes(graph: dict[str, Any]) -> dict[str, Any]:
    return {
        "nodes": graph["nodes"],
        "relationships": graph["relationships"],
        "metadata": {
            "node_count": len(graph["nodes"]),
            "relationship_count": len(graph["relationships"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=ROOT / "input")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pattern", default=None, help="Regex for input filenames. Defaults to settings.yaml file_pattern.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of selected article files.")
    parser.add_argument("--mode", choices=["structural", "llm"], default="structural")
    parser.add_argument(
        "--model",
        default=None,
        help="LiteLLM model name, for example kilo-auto/free, openai/<model-id>, or gemini/gemini-2.5-flash.",
    )
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--llm-cache-dir", type=Path, default=ROOT / "output" / "llm_graph_cache")
    parser.add_argument("--llm-cache-only", action="store_true", help="Merge cached LLM article graphs without making API calls.")
    parser.add_argument("--llm-max-retries", type=int, default=6)
    parser.add_argument("--llm-retry-delay", type=float, default=20.0)
    parser.add_argument("--llm-timeout", type=float, default=60.0)
    parser.add_argument("--llm-max-tokens", type=int, default=3000)
    parser.add_argument("--strict-llm", action="store_true", help="Abort if an article fails LLM extraction.")
    parser.add_argument("--no-fix-mojibake", action="store_true", help="Keep text exactly as stored in input files.")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv()
    if args.model is None:
        args.model = default_llm_model()

    pattern = args.pattern if args.pattern is not None else read_settings_pattern()
    files = selected_files(args.input_dir, pattern, args.limit)
    if not files:
        raise SystemExit("No input .txt files matched.")

    fix_mojibake = not args.no_fix_mojibake
    graph = build_structural_graph(files, fix_mojibake=fix_mojibake)

    if args.mode == "llm":
        validate_llm_environment(args.model)
        for index, path in enumerate(files, start=1):
            print(f"LLM extracting {index}/{len(files)}: {path.name}", flush=True)
            text = read_legal_text(path, fix_mojibake)
            if args.llm_cache_only:
                llm_graph = load_cached_llm_graph(path, args.llm_cache_dir)
                if llm_graph is None:
                    print(f"  no cached LLM graph, keeping structural graph only", flush=True)
                    continue
            else:
                try:
                    llm_graph = cached_llm_extract_article(
                        path,
                        text,
                        args.model,
                        args.prompt,
                        args.llm_cache_dir,
                        max_retries=args.llm_max_retries,
                        retry_delay=args.llm_retry_delay,
                        request_timeout=args.llm_timeout,
                        max_tokens=args.llm_max_tokens,
                    )
                except Exception as exc:
                    if args.strict_llm:
                        raise
                    print(f"  LLM extraction failed, keeping structural graph only: {exc}", flush=True)
                    if args.model == "kilo-auto/free":
                        llm_graph = fallback_semantic_graph(text)
                        print(
                            f"  Added rule fallback graph: {len(llm_graph['nodes'])} nodes, "
                            f"{len(llm_graph['relationships'])} relationships",
                            flush=True,
                        )
                        merge_llm_graph(graph, llm_graph, namespace=slug(path.stem))
                    continue
            merge_llm_graph(graph, llm_graph, namespace=slug(path.stem))

    output_graph = strip_indexes(graph)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output_graph, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {args.output}")
    print(f"Nodes: {output_graph['metadata']['node_count']}")
    print(f"Relationships: {output_graph['metadata']['relationship_count']}")


if __name__ == "__main__":
    main()
