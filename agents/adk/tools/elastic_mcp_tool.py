
import os
import json
from typing import Any, Dict, Optional

import httpx
from google.adk.tools import ToolContext

from agents.adk.tools.pipeline_tool import _safe_state_set


try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# Environment Configuration
# ═══════════════════════════════════════════════════════════════════════════════

ELASTIC_MCP_URL = os.getenv("ELASTIC_MCP_BASE_URL")
ELASTIC_MCP_TIMEOUT = os.getenv("ELASTIC_MCP_TIMEOUT")

ELASTIC_MCP_DEFAULT_INDEX = os.getenv("ES_INDEX_PATTERN")
ELASTIC_MCP_DEFAULT_SIZE = os.getenv("MCP_DEFAULT_SIZE")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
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


def _extract_json_from_sse(raw_text: str) -> Any:
    """
    Some MCP streamable HTTP servers may respond as SSE.

    Example:
        event: message
        data: {...}

    This extracts the last JSON data line.
    """

    raw_text = str(raw_text or "").strip()

    if not raw_text:
        return {}

    if raw_text.startswith("{") or raw_text.startswith("["):
        try:
            return json.loads(raw_text)
        except Exception:
            return {"raw_response": raw_text}

    data_lines = []

    for line in raw_text.splitlines():
        line = line.strip()

        if line.startswith("data:"):
            data_lines.append(line.replace("data:", "", 1).strip())

    if data_lines:
        last_data = data_lines[-1]

        try:
            return json.loads(last_data)
        except Exception:
            return {"raw_response": last_data}

    return {"raw_response": raw_text}


async def _call_mcp_tool(
    tool_name: str,
    arguments: Optional[Dict[str, Any]],
    tool_context: ToolContext,
) -> str:

    arguments = arguments or {}

    _safe_state_set(tool_context, "selected_tool", tool_name)
    _safe_state_set(tool_context, "elastic_mcp_url", ELASTIC_MCP_URL)
    _safe_state_set(tool_context, "elastic_mcp_arguments", arguments)

    print("[ADK TOOL] Elastic MCP call started", flush=True)
    print(f"[ADK TOOL] MCP URL: {ELASTIC_MCP_URL}", flush=True)
    print(f"[ADK TOOL] Tool: {tool_name}", flush=True)
    print(f"[ADK TOOL] Arguments: {_to_pretty_json(arguments)[:1000]}", flush=True)

    payload = {
        "jsonrpc": "2.0",
        "id": f"adk-{tool_name}",
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=ELASTIC_MCP_TIMEOUT) as client:
            response = await client.post(
                ELASTIC_MCP_URL,
                json=payload,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
            )

        _safe_state_set(tool_context, "elastic_mcp_status", response.status_code)

        print(f"[ADK TOOL] Elastic MCP status: {response.status_code}", flush=True)
        print(f"[ADK TOOL] Elastic MCP raw response: {response.text[:1000]}", flush=True)

        if response.status_code != 200:
            error = (
                f"Elastic MCP returned HTTP {response.status_code}.\n\n"
                f"{response.text}"
            )

            _safe_state_set(tool_context, "last_tool_success", False)
            _safe_state_set(tool_context, "last_error", error)

            return f"ELASTIC_MCP_HTTP_ERROR:\n{error}"

        data = _extract_json_from_sse(response.text)

        if isinstance(data, dict) and data.get("error"):
            error = data["error"]

            _safe_state_set(tool_context, "last_tool_success", False)
            _safe_state_set(tool_context, "last_error", error)

            return (
                "ELASTIC_MCP_TOOL_ERROR:\n"
                f"Tool: {tool_name}\n"
                f"Error:\n{_to_pretty_json(error)}"
            )

        result = data.get("result", data) if isinstance(data, dict) else data

        _safe_state_set(tool_context, "last_tool_success", True)
        _safe_state_set(
            tool_context,
            "last_response_preview",
            _to_pretty_json(result)[:500],
        )

        return (
            "ELASTIC_MCP_RESULT:\n"
            "Use this Elastic MCP result as grounded evidence. "
            "Do not invent logs, indices, counts, or errors beyond this result.\n\n"
            f"Tool: {tool_name}\n"
            f"Arguments:\n{_to_pretty_json(arguments)}\n\n"
            f"Result:\n{_to_pretty_json(result)}"
        )

    except httpx.ConnectError:
        error = (
            f"Could not connect to Elastic MCP server at {ELASTIC_MCP_URL}. "
            "Start the elastic_mcp server first and verify ELASTIC_MCP_BASE_URL."
        )

        _safe_state_set(tool_context, "last_tool_success", False)
        _safe_state_set(tool_context, "last_error", error)

        return f"ELASTIC_MCP_CONNECTION_ERROR:\n{error}"

    except httpx.TimeoutException:
        error = (
            "Elastic MCP request timed out. "
            "Check whether the Elastic MCP server is running and Elasticsearch is reachable."
        )

        _safe_state_set(tool_context, "last_tool_success", False)
        _safe_state_set(tool_context, "last_error", error)

        return f"ELASTIC_MCP_TIMEOUT_ERROR:\n{error}"

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

        _safe_state_set(tool_context, "last_tool_success", False)
        _safe_state_set(tool_context, "last_error", error)

        return f"ELASTIC_MCP_ADK_TOOL_ERROR:\n{error}"


# ═══════════════════════════════════════════════════════════════════════════════
# ADK Tool Functions
# ═══════════════════════════════════════════════════════════════════════════════

async def es_health_mcp(tool_context: ToolContext) -> str:
    """
    Check Elasticsearch connectivity through the external Elastic MCP server.

    Use when the user asks:
        - check elastic health
        - ping elasticsearch
        - is elastic connected
        - verify elastic cloud connection
    """

    return await _call_mcp_tool(
        tool_name="ping_elasticsearch",
        arguments={},
        tool_context=tool_context,
    )


async def es_list_indices_mcp(tool_context: ToolContext) -> str:
    """
    List Elasticsearch indices through the external Elastic MCP server.

    Use when the user asks:
        - list elastic indices
        - show available elasticsearch indices
        - what indices are available
    """

    return await _call_mcp_tool(
        tool_name="list_elasticsearch_indices",
        arguments={},
        tool_context=tool_context,
    )


async def es_search_mcp(
    query: str,
    tool_context: ToolContext,
    index: str = None,
    size: int = None,
) -> str:
    """
    Search Elasticsearch logs through the external Elastic MCP server.

    Use this for quick Elastic retrieval only.

    Args:
        query: Search query, error keyword, exception name, or log text to search.
        index: Elasticsearch index pattern.
        size: Maximum number of logs to return.
    """

    query = str(query or "").strip()
    index = str(index or ELASTIC_MCP_DEFAULT_INDEX).strip()
    size = int(size or ELASTIC_MCP_DEFAULT_SIZE)

    if not query:
        return "ELASTIC_SEARCH_ERROR:\nNo search query was provided."

    return await _call_mcp_tool(
        tool_name="search_elasticsearch_logs",
        arguments={
            "query": query,
            "index": index,
            "size": size,
        },
        tool_context=tool_context,
    )


async def es_recent_errors_mcp(
    tool_context: ToolContext,
    index: str = None,
    size: int = None,
) -> str:
    """
    Fetch recent error logs from Elasticsearch through Elastic MCP.

    Use when the user asks:
        - show recent errors
        - latest errors from elastic
        - recent elasticsearch failures
    """

    index = str(index or ELASTIC_MCP_DEFAULT_INDEX).strip()
    size = int(size or ELASTIC_MCP_DEFAULT_SIZE)

    return await _call_mcp_tool(
        tool_name="recent_errors",
        arguments={
            "index": index,
            "size": size,
        },
        tool_context=tool_context,
    )


async def es_search_dsl_mcp(
    dsl_query: str,
    tool_context: ToolContext,
    index: str = None,
) -> str:
    """
    Run an Elasticsearch DSL query through Elastic MCP.

    Args:
        dsl_query: JSON string containing Elasticsearch query DSL.
        index: Elasticsearch index pattern.
    """

    index = str(index or ELASTIC_MCP_DEFAULT_INDEX).strip()
    dsl_query = str(dsl_query or "").strip()

    if not dsl_query:
        return "ELASTIC_DSL_SEARCH_ERROR:\nNo DSL query was provided."

    try:
        parsed_dsl = json.loads(dsl_query)
    except Exception:
        return (
            "ELASTIC_DSL_SEARCH_ERROR:\n"
            "dsl_query must be a valid JSON string."
        )

    return await _call_mcp_tool(
        tool_name="search_logs_dsl",
        arguments={
            "index": index,
            "query": parsed_dsl,
        },
        tool_context=tool_context,
    )


async def es_get_mapping_mcp(
    tool_context: ToolContext,
    index: str = None,
) -> str:


    index = str(index or ELASTIC_MCP_DEFAULT_INDEX).strip()

    return await _call_mcp_tool(
        tool_name="get_index_mapping",
        arguments={
            "index": index,
        },
        tool_context=tool_context,
    )