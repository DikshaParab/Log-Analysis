"""
Tool Call Parser Bridge - Parses Gemma/Qwen plain-text tool calls
and manually executes the matching ADK tool.

Handles formats like:
  <|tool_call>call:full_pipeline{query:"..."}<tool_call|>
  <|tool_call>call:extract_file{path:<|"|>...<|"|>}<tool_call|>
"""

import re
import asyncio
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


def parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """
    Parse a plain-text tool call from model output.

    Returns:
        {"tool_name": "...", "args": {...}} or None if no tool call found
    """
    if not text:
        return None

    # Pattern: <|tool_call>call:TOOL_NAME{key:value,...}<tool_call|>
    pattern = r'<\|tool_call\>call:(\w+)\{(.*?)\}<\|tool_call\>'
    match = re.search(pattern, text, re.DOTALL)

    if not match:
        # Also try the alternate closing format <tool_call|> for resilience
        pattern_alt = r'<\|tool_call\>\s*call:(\w+)\s*\{(.*?)\}\s*<tool_call\|>'
        match = re.search(pattern_alt, text, re.DOTALL)

    if not match:
        return None

    tool_name = match.group(1).strip()
    args_text = match.group(2).strip()
    args = {}

    # Parse string params — handles both <|"|>value<|"|> and "value"
    for param in ['query', 'path', 'content', 'command', 'raw_logs', 'clean_logs',
                  'stack_trace', 'solution', 'original_logs', 'log_content',
                  'analysis', 'log_type', 'question', 'source1', 'source2', 'pattern']:

        # Format 1: key:<|"|>value<|"|>
        m = re.search(rf'{param}\s*:\s*<\|"?\|>(.+?)<\|"?\|>', args_text, re.DOTALL)
        if not m:
            # Format 2: key:"value"
            m = re.search(rf'{param}\s*:\s*"([^"]*)"', args_text, re.DOTALL)
        if not m:
            # Format 3: key=value
            m = re.search(rf"{param}\s*=\s*'([^']*)'", args_text, re.DOTALL)
        if m:
            args[param] = m.group(1).strip()

    # Parse numeric/token params
    for param in ['limit', 'level', 'intent', 'language']:
        m = re.search(rf'{param}["\':=\s]+([^"\'}},\s]+)', args_text)
        if m:
            val = m.group(1).strip().strip('"').strip("'")
            args[param] = val

    # Fallback: if nothing parsed but we have content, guess from context
    if not args and args_text.strip():
        stripped = args_text.strip().strip('"').strip("'")
        if stripped and ('\\' in stripped or '/' in stripped or any(
                stripped.endswith(ext) for ext in('.log', '.txt', '.json', '.csv', '.xml'))):
            args['path'] = stripped
        else:
            args['query'] = stripped

    return {
        'tool_name': tool_name,
        'args': args,
    }

def format_tool_response(tool_name: str, result: str, max_chars: int = 5000) -> str:
    """Format a tool result back to the model."""
    if tool_name == 'full_pipeline':
        max_chars = 8000
    return f'<|tool_response>response:{tool_name}{{value:<|"|>{result[:max_chars]}<|"|>}}<tool_response|>'

async def execute_parsed_tool(parsed: Dict, tools_map: Dict) -> Optional[str]:
    """
    Execute a parsed tool call against the tools map.

    Args:
        parsed: {"tool_name": "...", "args": {...}}
        tools_map: {"tool_name": tool_function, ...}

    Returns:
        Tool execution result as string, or None if tool not found
    """
    tool_name = parsed['tool_name']
    args = parsed['args']

    tool_fn = tools_map.get(tool_name)
    if not tool_fn:
        logger.warning(f"[TOOL PARSER] Unknown tool: {tool_name}. Available: {list(tools_map.keys())}")
        return None

    try:
        logger.debug(f"[TOOL PARSER] Executing: {tool_name}({args})")

        class FakeContext:
            state = {}

        ctx = FakeContext()

        import inspect
        try:
            sig = inspect.signature(tool_fn)
            accepts_tool_context = 'tool_context' in sig.parameters
        except Exception:
            accepts_tool_context = False

        # Call the tool function
        if asyncio.iscoroutinefunction(tool_fn):
            result = await tool_fn(tool_context=ctx, **args) if accepts_tool_context else await tool_fn(**args)
        else:
            result = tool_fn(tool_context=ctx, **args) if accepts_tool_context else tool_fn(**args)
        logger.debug(f"[TOOL PARSER] Result length: {len(str(result))}")
        return str(result)

    except Exception as e:
        import traceback
        logger.error(f"[TOOL PARSER] Error executing {tool_name}: {e}\n{traceback.format_exc()}")
        return f"Error executing {tool_name}: {str(e)}"
