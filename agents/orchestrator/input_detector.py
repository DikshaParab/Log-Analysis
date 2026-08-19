# agents/orchestrator/input_detector.py

import os
import re
import json
from typing import Dict, Optional, List, Set

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# Environment Configuration
# ═══════════════════════════════════════════════════════════════════════════════

INPUT_FILE_EXTENSIONS = os.getenv("INPUT_FILE_EXTENSIONS")
INPUT_IMAGE_EXTENSIONS = os.getenv("INPUT_IMAGE_EXTENSIONS")
INPUT_TERMINAL_PREFIXES = os.getenv("INPUT_TERMINAL_PREFIXES")
INPUT_MCP_PREFIXES = os.getenv("INPUT_MCP_PREFIXES")
INPUT_LOG_LEVELS = os.getenv("INPUT_LOG_LEVELS")
INPUT_ERROR_KEYWORDS = os.getenv("INPUT_ERROR_KEYWORDS")


def _csv_set(value: str) -> Set[str]:
    return {
        item.strip()
        for item in str(value or "").split(",")
        if item.strip()
    }


def _csv_list(value: str) -> List[str]:
    return [
        item.strip()
        for item in str(value or "").split(",")
        if item.strip()
    ]


FILE_EXTENSIONS = _csv_set(INPUT_FILE_EXTENSIONS)
IMAGE_EXTENSIONS = _csv_set(INPUT_IMAGE_EXTENSIONS)
TERMINAL_PREFIXES = tuple(_csv_list(INPUT_TERMINAL_PREFIXES))
MCP_PREFIXES = tuple(_csv_list(INPUT_MCP_PREFIXES))
LOG_LEVELS = _csv_set(INPUT_LOG_LEVELS)
ERROR_KEYWORDS = _csv_list(INPUT_ERROR_KEYWORDS)


# ═══════════════════════════════════════════════════════════════════════════════
# Regex Patterns
# ═══════════════════════════════════════════════════════════════════════════════

PYTHON_TRACEBACK_RE = re.compile(
    r"Traceback\s*\(\s*most\s+recent\s+call\s+last\s*\)",
    re.IGNORECASE,
)

TIMESTAMP_PATTERNS = [
    (
        re.compile(r"\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}"),
        "iso8601",
    ),
    (
        re.compile(r"\[\d{1,2}/[A-Z][a-z]{2}/\d{4}:\d{2}:\d{2}:\d{2}\s[+\-]\d{4}\]"),
        "apache",
    ),
    (
        re.compile(r"^<\d+>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}"),
        "syslog_rfc5424",
    ),
    (
        re.compile(r"^[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}"),
        "syslog_bsd",
    ),
    (
        re.compile(r"^[IEWF]\d{4}\s+\d{2}:\d{2}:\d{2}\.\d+"),
        "kubernetes",
    ),
    (
        re.compile(r"\d{4}-\d{2}-\d{2}"),
        "date_only",
    ),
]

NL_PATTERNS = [
    r"(?:show|find|get|list|what|which|any)\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?(\w+)\s+(?:errors?|warnings?|issues?|problems?|failures?)",
    r"(?:errors?|warnings?|issues?)\s+(?:from|in)\s+(\S+)",
    r"(?:from|in)\s+(?:the\s+)?(?:past|last)\s+(\d+)\s+(minutes?|hours?|days?|weeks?)",
    r"(?:what|which)\s+(?:caused|triggered)",
    r"(?:are there|any)\s+(?:security|critical|fatal)",
    r"(?:how many|count|total|number of)",
    r"(?:summarize|summary|overview|explain)",
]


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════

def detect_input(query: str) -> Dict:

    query = str(query or "").strip()
    chars = len(query)
    lines = query.count("\n") + 1 if query else 0

    if not query:
        return _build_result(
            input_type="empty",
            log_format="empty",
            sub_format=None,
            confidence="low",
            detection_layer=1,
            chars=chars,
            lines=lines,
            source_hint="empty",
            display_message="Empty input",
        )

    result = _layer1_fast_signals(query, chars, lines)

    if result:
        return result

    result = _layer2_structured_detection(query, chars, lines)

    if result:
        return result

    return _build_result(
        input_type="pasted_log",
        log_format="plain_text",
        sub_format=None,
        confidence="low",
        detection_layer=3,
        chars=chars,
        lines=lines,
        source_hint="pasted_text",
        display_message=f"Unknown text format ({chars} chars, {lines} lines)",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Layer 1 — Fast Signals
# ═══════════════════════════════════════════════════════════════════════════════

def _layer1_fast_signals(query: str, chars: int, lines: int) -> Optional[Dict]:

    lower = query.lower()

    # 1. MCP-style query prefixes
    for prefix in MCP_PREFIXES:
        prefix_lower = prefix.lower()

        if lower.startswith(prefix_lower):
            query_part = query.split(":", 1)[1].strip() if ":" in query else query

            source_hint = _mcp_prefix_to_source(prefix_lower)

            return _build_result(
                input_type="mcp_query",
                log_format=source_hint,
                sub_format=None,
                confidence="high",
                detection_layer=1,
                chars=chars,
                lines=lines,
                source_hint=source_hint,
                display_message=f"MCP query [{source_hint}] → {query_part[:80]}",
                extra={
                    "mcp_source": source_hint,
                    "mcp_query": query_part,
                },
            )

    # 2. Natural Elastic/JSON/Memory phrases
    source_hint = _detect_source_phrase(lower)

    if source_hint:
        return _build_result(
            input_type="mcp_query",
            log_format=source_hint,
            sub_format=None,
            confidence="medium",
            detection_layer=1,
            chars=chars,
            lines=lines,
            source_hint=source_hint,
            display_message=f"MCP-style natural query [{source_hint}] ({chars} chars)",
            extra={
                "mcp_source": source_hint,
                "mcp_query": query,
            },
        )

    # 3. Terminal command
    for prefix in TERMINAL_PREFIXES:
        prefix_lower = prefix.lower()

        if lower.startswith(prefix_lower):
            command = query.split(":", 1)[1].strip() if ":" in query else query

            return _build_result(
                input_type="terminal",
                log_format="terminal_output",
                sub_format=None,
                confidence="high",
                detection_layer=1,
                chars=chars,
                lines=lines,
                source_hint="command",
                display_message=f"Terminal command/output → {command[:80]}",
                extra={
                    "command": command,
                },
            )

    # 4. Image path before generic file path
    image_path = _extract_path_with_extensions(query, IMAGE_EXTENSIONS)

    if image_path:
        ext = _get_extension(image_path)

        return _build_result(
            input_type="image",
            log_format="image",
            sub_format=ext,
            confidence="high",
            detection_layer=1,
            chars=chars,
            lines=lines,
            source_hint="file_path",
            display_message=f"Image file ({ext}) → {os.path.basename(image_path)}",
            extra={
                "path": image_path,
            },
        )

    # 5. File path
    file_path = _extract_path_with_extensions(query, FILE_EXTENSIONS)

    if file_path:
        ext = _get_extension(file_path)

        return _build_result(
            input_type="file",
            log_format=_ext_to_format(ext),
            sub_format=ext,
            confidence="high",
            detection_layer=1,
            chars=chars,
            lines=lines,
            source_hint="file_path",
            display_message=f"File path ({ext}) → {os.path.basename(file_path)}",
            extra={
                "path": file_path,
            },
        )

    # 6. Python traceback
    if PYTHON_TRACEBACK_RE.search(query):
        return _build_result(
            input_type="pasted_log",
            log_format="python_traceback",
            sub_format=None,
            confidence="high",
            detection_layer=1,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"Python traceback ({chars} chars, {lines} lines)",
        )

    # 7. Error keywords
    error_hits = _find_keyword_hits(query, ERROR_KEYWORDS)

    if error_hits:
        return _build_result(
            input_type="pasted_log",
            log_format="error_text",
            sub_format=None,
            confidence="medium",
            detection_layer=1,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"Error-like text: {', '.join(error_hits[:5])} ({chars} chars)",
            extra={
                "error_hits": error_hits,
            },
        )

    # 8. Log levels
    log_level_hits = _find_log_level_hits(query)

    if len(log_level_hits) >= 2 or (len(log_level_hits) >= 1 and lines >= 3):
        return _build_result(
            input_type="pasted_log",
            log_format="log_entries",
            sub_format=None,
            confidence="medium",
            detection_layer=1,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"Log entries with levels: {', '.join(sorted(log_level_hits))} ({chars} chars, {lines} lines)",
            extra={
                "log_level_hits": sorted(log_level_hits),
            },
        )

    # 9. Timestamp patterns
    for pattern, name in TIMESTAMP_PATTERNS:
        if pattern.search(query):
            return _build_result(
                input_type="pasted_log",
                log_format="timestamped_log",
                sub_format=name,
                confidence="medium",
                detection_layer=1,
                chars=chars,
                lines=lines,
                source_hint="pasted_text",
                display_message=f"Timestamped log ({name}) ({chars} chars, {lines} lines)",
            )

    # 10. Natural language query
    for pattern in NL_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            return _build_result(
                input_type="nl_query",
                log_format="natural_language",
                sub_format=None,
                confidence="medium",
                detection_layer=1,
                chars=chars,
                lines=lines,
                source_hint="natural_language",
                display_message=f"Natural language log query ({chars} chars)",
            )

    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Layer 2 — Structured Detection
# ═══════════════════════════════════════════════════════════════════════════════

def _layer2_structured_detection(query: str, chars: int, lines: int) -> Optional[Dict]:
    json_result = _detect_json_format(query, chars, lines)

    if json_result:
        return json_result

    xml_result = _detect_xml_format(query, chars, lines)

    if xml_result:
        return xml_result

    if _looks_like_apache_access(query):
        return _build_result(
            input_type="pasted_log",
            log_format="apache_access",
            sub_format=None,
            confidence="high",
            detection_layer=2,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"Apache access log ({chars} chars, {lines} lines)",
        )

    if _looks_like_apache_error(query):
        return _build_result(
            input_type="pasted_log",
            log_format="apache_error",
            sub_format=None,
            confidence="high",
            detection_layer=2,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"Apache error log ({chars} chars, {lines} lines)",
        )

    for pattern_name in ["syslog_rfc5424", "syslog_bsd"]:
        for pattern, name in TIMESTAMP_PATTERNS:
            first_line = query.strip().split("\n")[0]

            if name == pattern_name and pattern.match(first_line):
                return _build_result(
                    input_type="pasted_log",
                    log_format=name,
                    sub_format=None,
                    confidence="high",
                    detection_layer=2,
                    chars=chars,
                    lines=lines,
                    source_hint="pasted_text",
                    display_message=f"Syslog ({name}) ({chars} chars, {lines} lines)",
                )

    if _looks_like_kubernetes(query):
        return _build_result(
            input_type="pasted_log",
            log_format="kubernetes_log",
            sub_format=None,
            confidence="medium",
            detection_layer=2,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"Kubernetes log ({chars} chars, {lines} lines)",
        )

    if lines >= 2 and _looks_like_csv(query):
        return _build_result(
            input_type="pasted_log",
            log_format="csv",
            sub_format=None,
            confidence="medium",
            detection_layer=2,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"CSV-like data ({chars} chars, {lines} lines)",
        )

    return None


# ═══════════════════════════════════════════════════════════════════════════════
# JSON Detection Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_json_format(query: str, chars: int, lines: int) -> Optional[Dict]:
    sample = query.strip()

    if not (sample.startswith("{") or sample.startswith("[")):
        return None

    if lines >= 2:
        non_empty_lines = [line.strip() for line in query.splitlines() if line.strip()]
        line_starts = [line.startswith("{") for line in non_empty_lines]

        if line_starts and all(line_starts) and len(line_starts) >= 2:
            return _classify_json_schema(query, chars, lines, "ndjson")

    try:
        json.loads(sample)
    except json.JSONDecodeError:
        return None

    return _classify_json_schema(query, chars, lines, "json_log")


def _classify_json_schema(query: str, chars: int, lines: int, base_format: str) -> Dict:
    sample = query.strip().split("\n")[0]

    try:
        data = json.loads(sample) if sample.startswith("{") else {}
    except json.JSONDecodeError:
        data = {}

    keys = set(data.keys()) if isinstance(data, dict) else set()

    if "log" in keys and "stream" in keys:
        return _build_result(
            input_type="pasted_log",
            log_format="json_log",
            sub_format="docker",
            confidence="high",
            detection_layer=2,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"Docker log JSON ({chars} chars, {lines} lines)",
        )

    if "insertId" in keys:
        return _build_result(
            input_type="pasted_log",
            log_format="json_log",
            sub_format="gcp",
            confidence="high",
            detection_layer=2,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"GCP log JSON ({chars} chars, {lines} lines)",
        )

    if "@timestamp" in keys or "@message" in keys:
        return _build_result(
            input_type="pasted_log",
            log_format="json_log",
            sub_format="cloudwatch_elk",
            confidence="high",
            detection_layer=2,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"CloudWatch/ELK JSON log ({chars} chars, {lines} lines)",
        )

    has_log_keys = keys & {
        "level",
        "severity",
        "timestamp",
        "message",
        "logger",
        "trace_id",
        "span_id",
        "service",
    }

    if len(has_log_keys) >= 2:
        return _build_result(
            input_type="pasted_log",
            log_format=base_format,
            sub_format="structured",
            confidence="medium",
            detection_layer=2,
            chars=chars,
            lines=lines,
            source_hint="pasted_text",
            display_message=f"Structured JSON log ({chars} chars, {lines} lines)",
            extra={
                "json_keys": sorted(keys),
            },
        )

    return _build_result(
        input_type="pasted_log",
        log_format=base_format,
        sub_format=None,
        confidence="low",
        detection_layer=2,
        chars=chars,
        lines=lines,
        source_hint="pasted_text",
        display_message=f"JSON data ({chars} chars, {lines} lines)",
        extra={
            "json_keys": sorted(keys),
        },
    )


# ═══════════════════════════════════════════════════════════════════════════════
# XML Detection Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_xml_format(query: str, chars: int, lines: int) -> Optional[Dict]:
    sample = query.strip()

    if not (sample.startswith("<") and ">" in sample):
        return None

    if "<Event " in sample or "<Event>" in sample or "<Events>" in sample:
        if "EventID" in sample or "<System>" in sample:
            return _build_result(
                input_type="pasted_log",
                log_format="xml",
                sub_format="windows_event",
                confidence="high",
                detection_layer=2,
                chars=chars,
                lines=lines,
                source_hint="pasted_text",
                display_message=f"Windows Event Log XML ({chars} chars, {lines} lines)",
            )

    return _build_result(
        input_type="pasted_log",
        log_format="xml",
        sub_format=None,
        confidence="medium",
        detection_layer=2,
        chars=chars,
        lines=lines,
        source_hint="pasted_text",
        display_message=f"XML data ({chars} chars, {lines} lines)",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Format Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _looks_like_apache_access(query: str) -> bool:
    first_line = query.strip().split("\n")[0]

    return bool(
        re.match(r"^\d{1,3}(?:\.\d{1,3}){3}\s+", first_line)
    ) and any(method in first_line for method in ['"GET ', '"POST ', '"PUT ', '"DELETE ', '"PATCH '])


def _looks_like_apache_error(query: str) -> bool:
    first_line = query.strip().split("\n")[0]

    return bool(
        re.match(r"^\[[A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d+", first_line)
    )


def _looks_like_kubernetes(query: str) -> bool:
    first_line = query.strip().split("\n")[0]

    return bool(
        re.match(r"^[IEWF]\d{4}\s+\d{2}:\d{2}:\d{2}", first_line)
    )


def _looks_like_csv(query: str) -> bool:
    line_list = [line for line in query.splitlines()[:5] if line.strip()]

    if len(line_list) < 2:
        return False

    for delimiter in [",", "\t", "|", ";"]:
        counts = [line.count(delimiter) for line in line_list]

        if min(counts) > 0 and max(counts) - min(counts) <= 2:
            return True

    return False


# ═══════════════════════════════════════════════════════════════════════════════
# Utility Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _build_result(
    input_type: str,
    log_format: str,
    sub_format: Optional[str],
    confidence: str,
    detection_layer: int,
    chars: int,
    lines: int,
    source_hint: str,
    display_message: str,
    extra: Optional[Dict] = None,
) -> Dict:
    result = {
        "input_type": input_type,
        "format": log_format,
        "sub_format": sub_format,
        "confidence": confidence,
        "detection_layer": detection_layer,
        "chars": chars,
        "lines": lines,
        "source_hint": source_hint,
        "display_message": display_message,
    }

    if extra:
        result.update(extra)

    return result


def _extract_path_with_extensions(query: str, extensions: Set[str]) -> Optional[str]:
    if not extensions:
        return None

    cleaned = query.strip().strip('"').strip("'")

    prefixes = [
        "file:","path:",
        "log:","image:",
        "analyze:","analyze file:",
        "analyze image:","ocr:","ocr image:",
    ]

    lower = cleaned.lower()

    for prefix in prefixes:
        if lower.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip().strip('"').strip("'")
            break

    for ext in extensions:
        if cleaned.lower().endswith(ext.lower()):
            return cleaned

    ext_pattern = "|".join(re.escape(ext.lstrip(".")) for ext in extensions)

    patterns = [
        rf'["\']([^"\']+\.(?:{ext_pattern}))["\']',
        rf"([A-Za-z]:[\\/][^\n\r]+?\.(?:{ext_pattern}))",
        rf"([/\\][^\n\r]+?\.(?:{ext_pattern}))",
        rf"([^\s]+?\.(?:{ext_pattern}))",
    ]

    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)

        if match:
            return match.group(1).strip().strip('"').strip("'")

    return None


def _get_extension(path: str) -> str:
    _, ext = os.path.splitext(str(path or ""))
    return ext.lower()


def _ext_to_format(ext: str) -> str:
    mapping = {
        ".log": "text_log",".txt": "text_log",
        ".out": "text_log",".err": "text_log",
        ".json": "json_log",
        ".jsonl": "ndjson",".ndjson": "ndjson",
        ".csv": "csv",".tsv": "csv",
        ".xml": "xml",
        ".gz": "compressed",".bz2": "compressed",".xz": "compressed",
        ".syslog": "syslog",
        ".access": "apache_access",".error": "apache_error",
    }

    return mapping.get(ext, "text_log")


def _find_keyword_hits(query: str, keywords: List[str]) -> List[str]:
    query_lower = query.lower()
    hits = []

    for keyword in keywords:
        keyword = str(keyword or "").strip()

        if keyword and keyword.lower() in query_lower:
            hits.append(keyword)

    return hits


def _find_log_level_hits(query: str) -> Set[str]:
    hits = set()

    for level in LOG_LEVELS:
        pattern = rf"\b{re.escape(level)}\b"

        if re.search(pattern, query, re.IGNORECASE):
            hits.add(level.upper())

    return hits


def _mcp_prefix_to_source(prefix: str) -> str:
    prefix = prefix.replace(":", "").strip().lower()

    if prefix in {"elastic", "elasticsearch", "es"}:
        return "elastic"

    if prefix == "json":
        return "json"

    if prefix in {"chromadb", "memory"}:
        return "chromadb"

    return "auto"


def _detect_source_phrase(query_lower: str) -> Optional[str]:
    elastic_phrases = [
        "from elastic","from elasticsearch",
        "elastic logs","elasticsearch logs",
        "elastic cloud","latest errors from elastic",
        "recent errors from elastic",
    ]

    json_phrases = [
        "json logs","local json",
        "from json",
    ]

    memory_phrases = [
        "previous similar","past similar","similar past",
        "from memory","chromadb","chroma db",
    ]

    if any(phrase in query_lower for phrase in elastic_phrases):
        return "elastic"

    if any(phrase in query_lower for phrase in json_phrases):
        return "json"

    if any(phrase in query_lower for phrase in memory_phrases):
        return "chromadb"

    return None