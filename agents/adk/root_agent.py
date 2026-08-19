import os
import uuid
import logging
import traceback
from typing import Any, Dict, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from google.adk.agents import LlmAgent
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from google.genai import types as genai_types

try:
    from google.adk.models.lite_llm import LiteLlm
except Exception:
    from google.adk.models import LiteLlm

from agents.adk.instructions import ORCHESTRATOR_INSTRUCTION
from agents.adk.tools import ALL_TOOLS
from agents.adk.tool_parser import parse_tool_call, execute_parsed_tool, format_tool_response

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Environment Configuration — imported from config.py (single source of truth)
# ---------------------------------------------------------------------

from config import (
    ADK_MODEL,
    ADK_MODEL_API_BASE,
    ADK_MODEL_API_KEY,
    ADK_APP_NAME,
    ADK_USER_ID,
    ADK_ROOT_AGENT_NAME,
    ADK_ROOT_AGENT_DESCRIPTION,
    ADK_ROOT_AGENT_CONFIDENCE,
    LLM_HTTP_TIMEOUT,
)


# ---------------------------------------------------------------------
# LiteLLM model builder
# ---------------------------------------------------------------------

def build_litellm_model() -> LiteLlm:
    kwargs: Dict[str, Any] = {
        "model": ADK_MODEL,
        "api_base": ADK_MODEL_API_BASE,
        "api_key": ADK_MODEL_API_KEY,
        # Without this, litellm falls back to its own internal default
        # timeout (commonly 600s), silently ignoring every other timeout
        # configured elsewhere in this project.
        "timeout": LLM_HTTP_TIMEOUT,
    }

    return LiteLlm(**kwargs)

# Build a name → function map for the tool parser
_TOOLS_MAP = {fn.__name__: fn for fn in ALL_TOOLS}

# ---------------------------------------------------------------------
# Tool name → function map (used by the callback)
# ---------------------------------------------------------------------


async def _after_model_callback(callback_context, llm_response) -> Optional[LlmResponse]:
    """
    Intercept Gemma's raw text output after the model generates it.
    """
    try:
        raw_text = ""

        # Method 1: read from llm_response.content.parts (standard ADK path)
        try:
            if llm_response.content and llm_response.content.parts:
                raw_text = " ".join(
                    str(getattr(p, "text", "") or "")
                    for p in llm_response.content.parts
                ).strip()
        except Exception:
            pass

        # Method 2: read from candidates[0].content.parts (newer google-genai)
        if not raw_text:
            try:
                candidates = getattr(llm_response, "candidates", []) or []
                if candidates:
                    cand_content = getattr(candidates[0], "content", None)
                    cand_parts = getattr(cand_content, "parts", []) or []
                    raw_text = " ".join(
                        str(getattr(p, "text", "") or "") for p in cand_parts
                    ).strip()
            except Exception:
                pass

        # Method 3: try raw string conversion as last resort
        if not raw_text:
            try:
                raw_text = str(llm_response).strip()
            except Exception:
                pass

        # Strip Gemma chain-of-thought thinking blocks before any further
        # processing — prevents scratchpad content leaking into tool parsing
        if raw_text:
            import re as _re
            think_match = _re.search(
                r'<\|?think\|?>([\s\S]*?)<\|?/think\|?>',
                raw_text, _re.IGNORECASE
            )
            if think_match:
                after_think = raw_text[think_match.end():].strip()
                if after_think:
                    raw_text = after_think
            raw_text = _re.sub(r'^(\s*---[\s\S]*?---\s*)+', '', raw_text).strip()


        print(f"[TOOL PARSER] raw_text extracted: {raw_text[:120]!r}", flush=True)

        if not raw_text:
            return None

        # Check for Gemma tool call syntax
        parsed = parse_tool_call(raw_text)
        if not parsed:
            return None  # Normal text response — let ADK handle it

        tool_name = parsed["tool_name"]
        print(f"[TOOL PARSER] Intercepted tool call: {tool_name}", flush=True)

        # Execute the actual ADK tool function
        result = await execute_parsed_tool(parsed, _TOOLS_MAP)

        if result is None:
            result = (
                f"Tool '{tool_name}' not found. "
                f"Available tools: {list(_TOOLS_MAP.keys())}"
            )

        tool_response_text = format_tool_response(tool_name, result)

        # Ask Gemma to summarize the tool result in plain English
        summary_prompt = (
            f"{tool_response_text}\n\n"
            f"Based on the above pipeline result, write a clear, professional summary "
            f"for a non-technical user. Include: what was found, the root cause, "
            f"recommended fixes, and next steps. Do not include raw JSON or token markup."
        )

        content = genai_types.Content(
            role="model",
            parts=[genai_types.Part(text=summary_prompt)],
        )

        return LlmResponse(content=content)

    except Exception as exc:
        print(f"[TOOL PARSER] Callback error: {exc}", flush=True)
        print(traceback.format_exc(), flush=True)
        return None

root_agent = LlmAgent(
    name=ADK_ROOT_AGENT_NAME,
    description=ADK_ROOT_AGENT_DESCRIPTION,
    model=build_litellm_model(),
    instruction=ORCHESTRATOR_INSTRUCTION,
    tools=ALL_TOOLS,
    planner=None,
    generate_content_config=genai_types.GenerateContentConfig(
        temperature=0.1,
    ),
    disallow_transfer_to_parent=True,
    after_model_callback=_after_model_callback,
)

# ---------------------------------------------------------------------
# Runner helpers
# ---------------------------------------------------------------------

_runner = None
_session_service = None


def get_root_agent() -> LlmAgent:
    """
    Return the configured ADK root agent.
    """

    return root_agent


def _extract_text_from_event(event: Any) -> str:
    """
    Safely extract text from an ADK event.
    Works across different ADK event shapes.
    """

    try:
        content = getattr(event, "content", None)

        if not content:
            return ""

        parts = getattr(content, "parts", None) or []

        text_parts = []

        for part in parts:
            text = getattr(part, "text", None)

            if text:
                text_parts.append(str(text))

        return "\n".join(text_parts).strip()

    except Exception:
        return ""


def _is_final_event(event: Any) -> bool:
    try:
        is_final_response = getattr(event, "is_final_response", None)

        if callable(is_final_response):
            return bool(is_final_response())
    except Exception:
        pass

    try:
        if bool(getattr(event, "turn_complete", False)):
            return True
    except Exception:
        pass

    try:
        if bool(getattr(event, "partial", False)) is False and _extract_text_from_event(event):
            return True
    except Exception:
        pass

    return False


async def _get_runner():
    """
    Lazily create the ADK runner and session service.
    """

    global _runner, _session_service

    if _runner is not None and _session_service is not None:
        return _runner, _session_service

    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService

    _session_service = InMemorySessionService()

    _runner = Runner(
        agent=root_agent,
        app_name=ADK_APP_NAME,
        session_service=_session_service,
    )

    return _runner, _session_service


async def _ensure_session(
        session_service: Any,
        session_id: str,
        user_id: str,
) -> None:
    session_state = {
        "session_id": session_id,
        "current_session_id": session_id,
        "user_id": user_id,
    }

    try:
        await session_service.create_session(
            app_name=ADK_APP_NAME,
            user_id=user_id,
            session_id=session_id,
            state=session_state,
        )
        return

    except TypeError:
        pass

    except Exception:
        return

    try:
        await session_service.create_session(
            app_name=ADK_APP_NAME,
            user_id=user_id,
            session_id=session_id,
        )

    except Exception:
        pass


def _build_user_message(
        query: str,
        session_id: str,
) -> types.Content:
    query = str(query or "").strip()

    return types.Content(
        role="user",
        parts=[
            types.Part(
                text=(
                    f"SESSION_ID: {session_id}\n\n"
                    f"USER_QUERY:\n{query}"
                )
            )
        ],
    )


async def run_root_agent(
        query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
) -> Dict[str, Any]:
    session_id = str(session_id or uuid.uuid4())
    user_id = str(user_id or ADK_USER_ID)
    query = str(query or "").strip()

    if not query:
        return {
            "response": "Please enter a log, file path, stack trace, Elastic query, or debugging question.",
            "session_id": session_id,
            "pipeline_stages": ["root_agent"],
            "confidence": 0.0,
        }

    try:
        runner, session_service = await _get_runner()

        await _ensure_session(
            session_service=session_service,
            session_id=session_id,
            user_id=user_id,
        )

        message = _build_user_message(
            query=query,
            session_id=session_id,
        )

        final_response = ""
        streamed_text_parts = []

        async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=message,
        ):
            event_text = _extract_text_from_event(event)

            if event_text:
                streamed_text_parts.append(event_text)

            if _is_final_event(event):
                final_response = event_text or "\n".join(streamed_text_parts).strip()

        if not final_response:
            final_response = "\n".join(streamed_text_parts).strip()

        if not final_response:
            final_response = (
                "The root agent completed, but no final response text was returned. "
                "Please check the configured LLM server, ADK tool logs, and backend server logs."
            )

        return {
            "response": final_response,
            "session_id": session_id,
            "pipeline_stages": [
                "root_agent",
                "llm",
                "adk_tools",
            ],
            "confidence": ADK_ROOT_AGENT_CONFIDENCE,
        }

    except Exception as exc:
        error_details = traceback.format_exc()

        configured_model_info = {
            "ADK_MODEL": ADK_MODEL,
            "ADK_MODEL_API_BASE": ADK_MODEL_API_BASE,
            "ADK_APP_NAME": ADK_APP_NAME,
            "ADK_ROOT_AGENT_NAME": ADK_ROOT_AGENT_NAME,
        }

        return {
            "response": (
                "Root agent execution failed.\n\n"
                f"Error: {type(exc).__name__}: {exc}\n\n"
                "Configured values:\n"
                f"{configured_model_info}\n\n"
                "Check:\n"
                "1. Your configured LLM server is running.\n"
                "2. ADK_MODEL and ADK_MODEL_API_BASE are correct in .env.\n"
                "3. adk_server.py is running if backend tools are used.\n"
                "4. Elastic MCP server is running if Elastic MCP tools are used.\n"
                "5. ADK tools are imported correctly.\n\n"
                f"Traceback:\n{error_details}"
            ),
            "session_id": session_id,
            "pipeline_stages": ["root_agent"],
            "confidence": 0.0,
        }