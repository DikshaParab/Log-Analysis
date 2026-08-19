# agents/adk/tools/pipeline_tool.py

"""
ADK Pipeline Tool

Purpose:
    Allows the ADK root agent to call the backend FastAPI pipeline.

Flow:
    root_agent / Gemma
    -> full_pipeline()
    -> adk_server.py /run
    -> backend orchestrator
    -> backend multi-agent pipeline
    -> response returns to root_agent
    -> Gemma formats final browser answer

Important:
    This file does not analyze logs directly.
    It only forwards the query to the backend pipeline.
"""

import os
import json
import re
from typing import Any, Dict, Optional

import httpx
from google.adk.tools import ToolContext

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# Environment Configuration
# Values must be present in .env
# ═══════════════════════════════════════════════════════════════════════════════

LOG_AGENT_API_BASE = os.getenv("LOG_AGENT_API_BASE")
BACKEND_TOOL_TIMEOUT = float(os.getenv("BACKEND_TOOL_TIMEOUT"))


# ═══════════════════════════════════════════════════════════════════════════════
# ToolContext helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_state_get(
    tool_context: Optional[ToolContext],
    key: str,
    default: Any = None,
) -> Any:
    """
    Safely read from ToolContext state.
    """

    try:
        if tool_context and hasattr(tool_context, "state"):
            return tool_context.state.get(key, default)
    except Exception:
        pass

    return default


def _safe_state_set(
    tool_context: Optional[ToolContext],
    key: str,
    value: Any,
) -> None:
    """
    Safely write into ToolContext state.
    """

    try:
        if tool_context and hasattr(tool_context, "state"):
            tool_context.state[key] = value
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# Formatting helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _to_pretty_json(data: Any) -> str:
    """
    Convert any value to readable JSON/text.
    """

    try:
        return json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    except Exception:
        return str(data)


def _extract_session_id_from_query(query: str) -> Optional[str]:
    text = str(query or "")

    match = re.search(
        r"SESSION_ID\s*:\s*([^\n\r]+)",
        text,
        flags=re.IGNORECASE,
    )

    if match:
        session_id = match.group(1).strip()

        if session_id:
            return session_id

    return None


def _clean_query_for_backend(query: str) -> str:

    text = str(query or "").strip()

    if not text:
        return ""

    if "USER_QUERY:" in text.upper():
        parts = re.split(
            r"USER_QUERY\s*:",
            text,
            maxsplit=1,
            flags=re.IGNORECASE,
        )

        if len(parts) == 2:
            return parts[1].strip()

    return text


def _get_session_id(
    query: str,
    tool_context: Optional[ToolContext],
) -> str:
    session_id = _safe_state_get(tool_context, "session_id")

    if session_id:
        return str(session_id)

    embedded_session_id = _extract_session_id_from_query(query)

    if embedded_session_id:
        _safe_state_set(tool_context, "session_id", embedded_session_id)
        _safe_state_set(tool_context, "current_session_id", embedded_session_id)
        return str(embedded_session_id)

    current_session_id = _safe_state_get(tool_context, "current_session_id")

    if current_session_id:
        return str(current_session_id)

    return "missing-session-id"


def _format_backend_result(data: Dict[str, Any]) -> str:

    result_payload = {
        "source": "backend_pipeline",
        "session_id": data.get("session_id"),
        "pipeline_stages": data.get("pipeline_stages", []),
        "confidence": data.get("confidence", 0.0),
        "response": data.get("response", ""),
    }

    return (
        "BACKEND_PIPELINE_RESULT:\n"
        "Use the following backend pipeline result as the grounded source of truth. "
        "Do not invent findings beyond this result.\n\n"
        f"{_to_pretty_json(result_payload)}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Backend caller
# ═══════════════════════════════════════════════════════════════════════════════

async def _call_backend_run(
    query: str,
    tool_context: ToolContext,
    timeout: Optional[float] = None,
) -> str:

    request_timeout = float(timeout or BACKEND_TOOL_TIMEOUT)

    if not LOG_AGENT_API_BASE:
        return (
            "BACKEND_CONFIG_ERROR:\n"
            "LOG_AGENT_API_BASE is missing in .env."
        )

    raw_query = str(query or "").strip()
    backend_query = _clean_query_for_backend(raw_query)
    session_id = _get_session_id(raw_query, tool_context)

    _safe_state_set(tool_context, "session_id", session_id)
    _safe_state_set(tool_context, "current_session_id", session_id)
    _safe_state_set(tool_context, "backend_query_preview", backend_query[:300])
    _safe_state_set(tool_context, "backend_url", LOG_AGENT_API_BASE)

    print("[ADK TOOL] Calling backend /run", flush=True)
    print(f"[ADK TOOL] URL: {LOG_AGENT_API_BASE.rstrip('/')}/run", flush=True)
    print(f"[ADK TOOL] session_id={session_id}", flush=True)
    print(f"[ADK TOOL] query_preview={backend_query[:300]}", flush=True)

    if not backend_query:
        return (
            "BACKEND_PIPELINE_ERROR:\n"
            "No query was provided to the backend pipeline."
        )

    payload = {
        "query": backend_query,
        "session_id": session_id,
    }

    try:
        async with httpx.AsyncClient(timeout=request_timeout) as client:
            response = await client.post(
                f"{LOG_AGENT_API_BASE.rstrip('/')}/run",
                json=payload,
            )

        print(f"[ADK TOOL] Backend status: {response.status_code}", flush=True)
        print(f"[ADK TOOL] Backend response preview: {response.text[:1000]}", flush=True)

        if response.status_code != 200:
            _safe_state_set(tool_context, "last_tool_success", False)
            _safe_state_set(tool_context, "last_error", response.text)

            return (
                "BACKEND_PIPELINE_HTTP_ERROR:\n"
                f"Backend returned HTTP {response.status_code}.\n\n"
                f"{response.text}"
            )

        try:
            data = response.json()
        except Exception:
            data = {
                "response": response.text,
                "session_id": session_id,
                "pipeline_stages": ["backend_pipeline"],
                "confidence": 0.0,
            }

        _safe_state_set(tool_context, "last_tool_success", True)
        _safe_state_set(
            tool_context,
            "last_response_preview",
            str(data.get("response", ""))[:500],
        )

        return _format_backend_result(data)

    except httpx.ConnectError:
        error = (
            f"Could not connect to backend server at {LOG_AGENT_API_BASE}. "
            "Start adk_server.py first."
        )

        _safe_state_set(tool_context, "last_tool_success", False)
        _safe_state_set(tool_context, "last_error", error)

        return f"BACKEND_CONNECTION_ERROR:\n{error}"

    except httpx.TimeoutException:
        error = (
            "Backend pipeline request timed out. "
            "The model or agents may still be processing. "
            "Check adk_server.py terminal logs."
        )

        _safe_state_set(tool_context, "last_tool_success", False)
        _safe_state_set(tool_context, "last_error", error)

        return f"BACKEND_TIMEOUT_ERROR:\n{error}"

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

        _safe_state_set(tool_context, "last_tool_success", False)
        _safe_state_set(tool_context, "last_error", error)

        return f"BACKEND_PIPELINE_TOOL_ERROR:\n{error}"


# ═══════════════════════════════════════════════════════════════════════════════
# ADK tool
# ═══════════════════════════════════════════════════════════════════════════════

async def full_pipeline(
    query: str,
    tool_context: ToolContext,
) -> str:


    query = str(query or "").strip()

    _safe_state_set(tool_context, "selected_tool", "full_pipeline")
    _safe_state_set(tool_context, "full_pipeline_query_preview", query[:300])

    print("[ADK TOOL] full_pipeline called", flush=True)
    print(f"[ADK TOOL] query_preview={query[:300]}", flush=True)

    if not query:
        return (
            "FULL_PIPELINE_ERROR:\n"
            "No query was provided."
        )

    return await _call_backend_run(
        query=query,
        tool_context=tool_context,
    )