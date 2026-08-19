# utils/llm_tracking.py
"""
Shared utility for tracked LLM calls.

Both BaseAgent subclasses (via self._generate_with_tracking) and standalone
helper classes that hold no BaseAgent reference (LogParser, LogCleaner,
LogChunker, ErrorAnalyzer, FixGenerator, ExplanationGenerator, Planner) can
import and call generate_with_tracking() directly.

Every call logs an "agent_llm_call" event to the audit logger, tagged with
an optional query_id (nested under pipeline_context, consistent with the
rest of the codebase schema).  AuditLogger.log_token_summary(query_id) reads
these events back to produce a per-query token-usage summary.
"""

from typing import Optional


async def generate_with_tracking(
    model,
    prompt: str,
    max_tokens: int,
    action_name: str,
    agent_id: str = "unknown",
    agent_type: str = "unknown",
    query_id: Optional[str] = None,
) -> object:
    """
    Call model.generate() and log a token-usage audit event.

    Returns the raw model response (a plain str from LlamaWrapper/MockLLM, or
    an object with a .text attribute from the orchestrator's HTTP fallback).

    Args:
        model:        Any model object with an async .generate(prompt, max_tokens)
        prompt:       The full prompt string to send.
        max_tokens:   Max tokens the model may generate.
        action_name:  Human-readable label for this call (e.g. "debug_patch",
                      "classify_log", "generate_fix").  Used in the audit event
                      and by log_token_summary's by_action breakdown.
        agent_id:     Agent instance ID for the audit event.
        agent_type:   Agent class/type name for the audit event.
        query_id:     When provided, attached to the event under
                      pipeline_context.query_id so log_token_summary can
                      aggregate across all calls for one query.
    """
    # --- OTEL tracing (best-effort; silently skipped if unavailable) ---
    try:
        from utils.tracing import trace_llm_call
        model_name = getattr(model, "name", "unknown")
        with trace_llm_call(model_name, len(prompt)) as llm_span:
            response = await model.generate(prompt, max_tokens=max_tokens)
            llm_span.set_attribute("llm.max_tokens", max_tokens)
            llm_span.set_attribute("agent.action", action_name)
    except Exception:
        response = await model.generate(prompt, max_tokens=max_tokens)

    # --- Token extraction ---
    if hasattr(response, "usage") and response.usage:
        usage = response.usage
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", input_tokens + output_tokens)
        token_source = "exact"
    else:
        try:
            response_text = response.text if hasattr(response, "text") else str(response)
        except Exception:
            response_text = ""
        input_tokens = len(prompt) // 4
        output_tokens = len(response_text) // 4 if response_text else max_tokens // 2
        total_tokens = input_tokens + output_tokens
        token_source = "estimated"

    # --- Audit logging (best-effort; never raises) ---
    try:
        from utils.audit_logger import get_audit_logger
        event = {
            "event_type": "agent_llm_call",
            "agent_id": agent_id,
            "agent_type": agent_type,
            "action": action_name,
            "model": getattr(model, "name", "unknown"),
            "max_tokens_limit": max_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
           "token_source": token_source,
        }
        if query_id:
            event["pipeline_context"] = {"query_id": query_id}
        get_audit_logger().log_event(event)
    except Exception:
        pass

    return response


def log_llm_call(
    response: object,
    prompt: str,
    max_tokens: int,
    action_name: str,
    model,
    agent_id: str = "unknown",
    agent_type: str = "unknown",
    query_id: Optional[str] = None,
) -> None:
    """
    Log a token-usage audit event for a response that has already been
    generated (e.g. via a custom fallback chain).

    This is the tracking tail of generate_with_tracking(), factored out so
    that the orchestrator's _generate_with_tracking can call _generate_raw()
    (its resilient multi-tier fallback) and then call this to record usage
    without duplicating the token-extraction / audit-logging logic.
    """
    if hasattr(response, "usage") and response.usage:
        usage = response.usage
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", input_tokens + output_tokens)
        token_source = "exact"
    else:
        try:
            response_text = response.text if hasattr(response, "text") else str(response)
        except Exception:
            response_text = ""
        input_tokens = len(prompt) // 4
        output_tokens = len(response_text) // 4 if response_text else max_tokens // 2
        total_tokens = input_tokens + output_tokens
        token_source = "estimated"
    try:
        from utils.audit_logger import get_audit_logger
        event = {
            "event_type": "agent_llm_call",
            "agent_id": agent_id,
            "agent_type": agent_type,
            "action": action_name,
           "model": getattr(model, "name", "unknown"),
            "max_tokens_limit": max_tokens,
           "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "token_source": token_source,
        }
        if query_id:
            event["pipeline_context"] = {"query_id": query_id}
        get_audit_logger().log_event(event)
    except Exception:
        pass