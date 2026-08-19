"""
ADK Template UI Server

Run this after backend is running:
    python adk_server.py --host 127.0.0.1 --port 8002
    python adk_template_server.py

Open:
    http://127.0.0.1:8004
"""

import os
import uuid
from pathlib import Path
from typing import Any, Dict, List

# CHANGE 1: removed "import requests", added httpx and dotenv
import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# CHANGE 2: load_dotenv() so ADK_BACKEND_URL is read from .env
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# CHANGE 3: fixed fallback from wrong 8004 to correct 8002
ADK_BACKEND_URL = os.getenv("ADK_BACKEND_URL", "http://127.0.0.1:8002")

app = FastAPI(title="ADK Log Analyzer UI")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# CHANGE 4: was sync def using requests.get (blocked forever, no timeout)
#           now async def using httpx with a 5s timeout so page loads fast
async def get_backend_history() -> List[Dict[str, Any]]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.get(f"{ADK_BACKEND_URL}/history-json")
            res.raise_for_status()
            return res.json().get("history", [])
    except Exception as exc:
        print("[UI] Failed to load backend history:", exc)
        return []  # fails fast — page still loads even if backend is slow


def find_session(history: List[Dict[str, Any]], session_id: str) -> Dict[str, Any] | None:
    for item in history:
        if item.get("session_id") == session_id:
            return item
    return None


# CHANGE 5: added "await" before get_backend_history() since it is now async
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "session_id": str(uuid.uuid4()),
            "history": await get_backend_history(),
            "messages": [],
            "error": None,
        },
    )


# CHANGE 6: added "await" before get_backend_history() since it is now async
@app.get("/c/{session_id}", response_class=HTMLResponse)
async def load_session(request: Request, session_id: str):
    history = await get_backend_history()
    selected = find_session(history, session_id)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "query": "",
            "result": None,
            "session_id": session_id,
            "history": history,
            "messages": selected.get("messages", []) if selected else [],
            "error": None if selected else "Session not found. You can continue with this session id.",
        },
    )


import re
import json

def _clean_tool_tokens(text: str) -> str:
    """Strip raw Gemma tool tokens and thinking blocks if the model didn't summarize them."""
    if not text:
        return text

    # Strip Gemma chain-of-thought thinking blocks
    think_match = re.search(
        r'<\|?think\|?>([\s\S]*?)<\|?/think\|?>',
        text, re.IGNORECASE
    )
    if think_match:
        after_think = text[think_match.end():].strip()
        if after_think:
            text = after_think

    planning_section = re.search(
        r'---\s*\*\*(?:Report Generation Start|Final Report Generation|CRITICAL CONFLICT DETECTED)',
        text, re.IGNORECASE
    )
    if planning_section:
        text = text[planning_section.end():].strip()
        real_start = re.search(r'\n#{1,3}\s+\w', text)
        if real_start:
            text = text[real_start.start():].strip()

    text = re.sub(r'^(\s*---[\s\S]*?---\s*)+', '', text).strip()

    # Extract content from tool_response token
    m = re.search(
        r'<\|tool_response\>response:\w+\{value:<\|"?\|>([\s\S]*?)<\|"?\|>\}<tool_response\|?>',
        text
    )
    if m:
        inner = m.group(1).strip()
        # Try to extract just the response field from JSON
        try:
            parsed = json.loads(inner)
            if isinstance(parsed, dict):
                response_val = (
                    parsed.get("response")
                    or parsed.get("result")
                    or ""
                )
                if response_val:
                    return str(response_val).strip()
        except Exception:
            pass
        return inner

    # Strip bare tool_call tokens
    text = re.sub(r'<\|tool_call\>[\s\S]*?<tool_call\|?>', '', text).strip()

    return text

@app.post("/run")
async def proxy_run(request: Request):
    body = await request.json()

    query = body.get("query", "")
    session_id = body.get("session_id") or str(uuid.uuid4())

    try:
        import asyncio
        from agents.adk.root_agent import run_root_agent

        # 30 minute timeout for large file analyses
        try:
            result = await asyncio.wait_for(
                run_root_agent(query=query, session_id=session_id),
                timeout=600000.0
            )
        except asyncio.TimeoutError:
            return JSONResponse(
                {
                    "response": (
                        "Analysis timed out after 1.5 hr. "
                        "The log file may be too large for a single pass. "
                        "Try splitting it into smaller files or querying a specific section."
                    ),
                    "session_id": session_id,
                },
                status_code=200
            )

        response_text = result.get("response", "No response returned.")
        final_session_id = result.get("session_id", session_id)
        # Clean up any raw tool tokens the model didn't summarize
        response_text = _clean_tool_tokens(response_text)

        # Save to ChromaDB via adk_server so history persists
        try:
            async with httpx.AsyncClient(timeout=120000.0) as client:
                await client.post(
                    f"{ADK_BACKEND_URL}/history/save",
                    json={
                        "query": query,
                        "response": response_text,
                        "session_id": final_session_id,
                    }
                )
        except Exception as save_err:
            print(f"[UI] Failed to save history: {save_err}")

        return JSONResponse({
            "response": response_text,
            "session_id": final_session_id,
        })

    except Exception as e:
        return JSONResponse(
            {"response": f"Root agent failed: {e}", "session_id": session_id},
            status_code=500
        )

# CHANGE 7: was requests.get (sync, no timeout)
#           now httpx async with 5s timeout
@app.get("/history-json")
async def proxy_history_json():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.get(f"{ADK_BACKEND_URL}/history-json")
            res.raise_for_status()
            return res.json()
    except Exception as exc:
        return {"history": [], "error": str(exc)}


# CHANGE 8: was requests.delete (sync, no timeout)
#           now httpx async with 5s timeout
@app.delete("/history/{session_id}")
async def proxy_delete_history(session_id: str):
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.delete(f"{ADK_BACKEND_URL}/history/{session_id}")
            return JSONResponse(res.json(), status_code=res.status_code)
    except Exception as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


# CHANGE 9: was requests.post (sync, no timeout)
#           now httpx async with 5s timeout
@app.post("/history/{session_id}/rename")
async def proxy_rename_history(session_id: str, request: Request):
    try:
        body = await request.json()
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.post(
                f"{ADK_BACKEND_URL}/history/{session_id}/rename",
                json=body,
            )
            return JSONResponse(res.json(), status_code=res.status_code)
    except Exception as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


# CHANGE 10: was requests.get (sync, no timeout)
#            now httpx async with 5s timeout
@app.get("/health")
async def ui_health():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.get(f"{ADK_BACKEND_URL}/health")
            return {"ui": "healthy", "backend": res.json()}
    except Exception as exc:
        return {"ui": "healthy", "backend_error": str(exc)}


if __name__ == "__main__":
    uvicorn.run("adk_template_server:app", host="127.0.0.1", port=8004, reload=False)