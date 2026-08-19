# agents/adk/tools/server_tool.py

from google.adk.tools import ToolContext
from agents.adk.tools.pipeline_tool import (
    _call_backend_run,
    _safe_state_set,
)


async def call_adk_server(
    query: str,
    tool_context: ToolContext,
) -> str:
    """
    Call the main adk_server.py backend pipeline.

    Use this tool when the root agent needs to explicitly send a query
    to the backend FastAPI pipeline.

    Args:
        query: User query, log text, file path, stack trace, image path, or debugging request.
    """

    query = str(query or "").strip()

    _safe_state_set(tool_context, "selected_tool", "call_adk_server")
    _safe_state_set(tool_context, "server_tool_query_preview", query[:300])

    print("[ADK TOOL] call_adk_server called", flush=True)
    print(f"[ADK TOOL] query={query[:300]}", flush=True)

    if not query:
        return "ADK_SERVER_TOOL_ERROR:\nNo query was provided."

    return await _call_backend_run(
        query=query,
        tool_context=tool_context,
    )