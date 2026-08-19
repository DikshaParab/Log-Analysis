# agents/adk/tools/extractor_tools.py

"""
ADK Extractor Tools

These are individual ADK tools exposed to the root agent.

Important:
    These tools do not manually extract/parse logs inside ADK.
    They forward the request to adk_server.py /run through _call_backend_run().
    The backend orchestrator then routes to the correct backend agent:
        - extractor
        - preprocessor
        - analyzer
        - solver
        - debugger
        - critic
        - memory
"""

import os
from typing import Set

from google.adk.tools import ToolContext

from agents.adk.tools.pipeline_tool import (
    _call_backend_run,
    _safe_state_set,
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# Environment Configuration
# Values must be present in .env
# ═══════════════════════════════════════════════════════════════════════════════

EXTRACTOR_BLOCKED_CASUAL_COMMANDS = os.getenv("EXTRACTOR_BLOCKED_CASUAL_COMMANDS")
EXTRACTOR_TERMINAL_COMMAND_PREFIX = os.getenv("EXTRACTOR_TERMINAL_COMMAND_PREFIX")


def _csv_set(value: str) -> Set[str]:
    """
    Convert comma-separated .env value to a set.
    """

    return {
        item.strip().lower()
        for item in str(value or "").split(",")
        if item.strip()
    }


BLOCKED_CASUAL_COMMANDS = _csv_set(EXTRACTOR_BLOCKED_CASUAL_COMMANDS)


async def extract_file(path: str, tool_context: ToolContext) -> str:
    """
    Extract and analyze logs from a local file path.

    Use this when the user provides a local file path such as:
        D:\\logs\\error.log
        C:\\Users\\Diksha.Parab\\Downloads\\error.txt
        D:\\ADK\\Final\\project_zip\\logs\\mcp_client.log

    Args:
        path: Local file path to a log/text/json/csv/xml file.
    """

    path = str(path or "").strip()

    _safe_state_set(tool_context, "selected_tool", "extract_file")
    _safe_state_set(tool_context, "file_path", path)

    print("[ADK TOOL] extract_file called", flush=True)
    print(f"[ADK TOOL] path={path[:300]}", flush=True)

    if not path:
        return "FILE_EXTRACTION_ERROR:\nNo file path was provided."

    return await _call_backend_run(
        query=path,
        tool_context=tool_context,
    )


async def extract_text(content: str, tool_context: ToolContext) -> str:
    """
    Extract and analyze pasted log text.

    Use this when the user pastes:
        - raw logs
        - stack trace
        - exception text
        - terminal output
        - JSON log content

    Args:
        content: Raw pasted log text.
    """

    content = str(content or "").strip()

    _safe_state_set(tool_context, "selected_tool", "extract_text")
    _safe_state_set(tool_context, "content_preview", content[:300])

    print("[ADK TOOL] extract_text called", flush=True)
    print(f"[ADK TOOL] content_preview={content[:300]}", flush=True)

    if not content:
        return "TEXT_EXTRACTION_ERROR:\nNo log text/content was provided."

    return await _call_backend_run(
        query=content,
        tool_context=tool_context,
    )


async def ocr_image(path: str, tool_context: ToolContext) -> str:

    path = str(path or "").strip()

    _safe_state_set(tool_context, "selected_tool", "ocr_image")
    _safe_state_set(tool_context, "image_path", path)

    print("[ADK TOOL] ocr_image called", flush=True)
    print(f"[ADK TOOL] image_path={path[:300]}", flush=True)

    if not path:
        return "OCR_IMAGE_ERROR:\nNo image path was provided."

    return await _call_backend_run(
        query=path,
        tool_context=tool_context,
    )


async def run_terminal(command: str, tool_context: ToolContext) -> str:

    command = str(command or "").strip()

    _safe_state_set(tool_context, "selected_tool", "run_terminal")
    _safe_state_set(tool_context, "terminal_command_preview", command[:300])

    print("[ADK TOOL] run_terminal called", flush=True)
    print(f"[ADK TOOL] command={command[:300]}", flush=True)

    if not command:
        return "TERMINAL_ANALYSIS_ERROR:\nNo terminal command/output was provided."

    if command.lower() in BLOCKED_CASUAL_COMMANDS:
        return (
            "Hello! I am your log analysis assistant. "
            "Please provide a log file, pasted log text, stack trace, image path, "
            "or terminal error output for analysis."
        )

    command_lower = command.lower()

    if command_lower.startswith("command:") or command_lower.startswith("cmd:"):
        backend_query = command
    else:
        backend_query = f"{EXTRACTOR_TERMINAL_COMMAND_PREFIX}{command}"

    return await _call_backend_run(
        query=backend_query,
        tool_context=tool_context,
    )