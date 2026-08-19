# adk_server.py

"""
ADK Server — FastAPI backend server for the Log Analysis Multi-Agent System.

Purpose:
    This is the backend pipeline server.

Main flow:
    ADK root_agent / tools
    -> POST /run
    -> orchestrator.handle_user_query(...)
    -> backend multi-agent pipeline
    -> save final backend response to ChromaDB
    -> return result to ADK root_agent

Important:
    This server should not manually decide every log-analysis workflow.
    The backend orchestrator and agents should do the actual work.
"""

import os
import sys
import json
import uuid
import asyncio
import argparse
import traceback
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any, List

import uvicorn
import chromadb

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, Field

from communication.a2a_agent_card import LOG_ANALYSIS_AGENT_CARD
from communication.a2a_handler import handle_a2a_analyze, A2AAnalyzeRequest

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except Exception:
    pass

from agents.base_agent import A2AMessage, MessageType

# ═══════════════════════════════════════════════════════════════════════════════
# Paths / Config
# ═══════════════════════════════════════════════════════════════════════════════

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH")

HISTORY_COLLECTION = os.getenv("CHROMA_HISTORY_COLLECTION")

DEFAULT_PIPELINE_STAGES = [
    stage.strip()
    for stage in os.getenv("BACKEND_DEFAULT_PIPELINE_STAGES").split(",")
    if stage.strip()
]

DEFAULT_CONFIDENCE = float(os.getenv("BACKEND_DEFAULT_CONFIDENCE"))
ADK_BACKEND_TITLE = os.getenv("ADK_BACKEND_TITLE")
ADK_BACKEND_VERSION = os.getenv("ADK_BACKEND_VERSION")
ADK_BACKEND_HOST = os.getenv("ADK_BACKEND_HOST")
ADK_BACKEND_PORT = int(os.getenv("ADK_BACKEND_PORT"))
ADK_GRACEFUL_SHUTDOWN_SECONDS = int(os.getenv("ADK_GRACEFUL_SHUTDOWN_SECONDS"))


# ═══════════════════════════════════════════════════════════════════════════════
# ChromaDB
# ═══════════════════════════════════════════════════════════════════════════════

chroma_client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH,
    settings=chromadb.Settings(anonymized_telemetry=False),
)


def make_context_text(text: str, max_len: int = 45) -> str:
    clean = str(text or "").strip().replace("\n", " ")
    clean = " ".join(clean.split())
    return clean[:max_len] + "..." if len(clean) > max_len else clean


def _safe_json_loads(value: Any, default: Any):
    if isinstance(value, (list, dict)):
        return value

    try:
        return json.loads(value or "")
    except Exception:
        return default


def get_chroma_history(limit: int = 10) -> List[Dict[str, Any]]:
    """
    Return one item per session with full messages list.
    Used by frontend history.
    """

    try:
        collection = chroma_client.get_or_create_collection(HISTORY_COLLECTION)
        data = collection.get(include=["documents", "metadatas"])

        history: List[Dict[str, Any]] = []

        ids = data.get("ids", []) or []
        documents = data.get("documents", []) or []
        metadatas = data.get("metadatas", []) or []

        for index, item_id in enumerate(ids):
            metadata = metadatas[index] or {}
            document = documents[index] or ""

            session_id = metadata.get("session_id") or item_id
            messages = _safe_json_loads(metadata.get("messages", "[]"), [])

            if not messages and not metadata.get("response") and not document:
                continue

            context_text = metadata.get("context_text", "").strip()
            context_text_raw = metadata.get("context_text", "").strip()

            if not messages and context_text_raw in ("", "New Chat"):
                continue

            history.append(
                {
                    "id": item_id,
                    "session_id": session_id,
                    "query": metadata.get("query", ""),
                    "response": metadata.get("response", ""),
                    "context_text": context_text,
                    "messages": messages,
                    "created_at": metadata.get("created_at", ""),
                    "updated_at": metadata.get(
                        "updated_at",
                        metadata.get("created_at", ""),
                    ),
                    "custom_title": metadata.get("custom_title", ""),
                }
            )

        history.sort(
            key=lambda x: x.get("updated_at") or x.get("created_at") or "",
            reverse=True,
        )

        return history[:limit]

    except Exception as exc:
        print("[HISTORY] Failed to load ChromaDB history:", exc)
        return []


def save_ai_response_to_chromadb(query: str, response: str, session_id: str) -> None:
    """
    Save every backend user/AI turn under the same session id.

    Important:
        Only this backend server should save final backend pipeline responses.
        The UI server should not duplicate-save.
    """

    try:
        collection = chroma_client.get_or_create_collection(HISTORY_COLLECTION)

        query = str(query or "").strip()
        response = str(response or "").strip()
        session_id = str(session_id or uuid.uuid4()).strip()

        now = datetime.now().isoformat(timespec="seconds")

        existing = collection.get(
            ids=[session_id],
            include=["documents", "metadatas"],
        )

        new_message = {
            "query": query,
            "response": response,
            "created_at": now,
        }

        if existing.get("ids"):
            old_metadata = existing["metadatas"][0] or {}
            old_document = existing["documents"][0] or ""

            messages = _safe_json_loads(old_metadata.get("messages", "[]"), [])
            messages.append(new_message)

            full_text = (
                f"{old_document}\n\n"
                f"User: {query}\n"
                f"AI: {response}"
            ).strip()

            first_query = messages[0].get("query", query) if messages else query

            first_line = str(first_query or response).split("\n")[0].strip()

            collection.update(
                ids=[session_id],
                documents=[full_text],
                metadatas=[
                    {
                        "session_id": session_id,
                        "query": query,
                        "response": response,
                        "context_text": old_metadata.get("context_text") or make_context_text(first_line or first_query),
                        "custom_title": old_metadata.get("custom_title", ""),
                        "messages": json.dumps(messages, ensure_ascii=False),
                        "created_at": old_metadata.get("created_at", now),
                        "updated_at": now,
                    }
                ],
            )

            print("[ChromaDB] Updated session:", session_id)

        else:
            messages = [new_message]
            first_line = (query or response).split("\n")[0].strip()
            full_text = f"User: {query}\nAI: {response}"

            collection.add(
                ids=[session_id],
                documents=[full_text],
                metadatas=[
                    {
                        "session_id": session_id,
                        "query": query,
                        "response": response,
                        "context_text": make_context_text(first_line or query or response),
                        "custom_title": "",
                        "messages": json.dumps(messages, ensure_ascii=False),
                        "created_at": now,
                        "updated_at": now,
                    }
                ],
            )

            print("[ChromaDB] Created session:", session_id)

    except Exception as exc:
        print("[ChromaDB] Save error:", exc)


# ═══════════════════════════════════════════════════════════════════════════════
# Request / Response Models
# ═══════════════════════════════════════════════════════════════════════════════

class RunRequest(BaseModel):
    query: str = Field(..., description="Log entries, file path, Elastic query, or question to analyze")
    session_id: Optional[str] = Field(None, description="Session ID for multi-turn conversations")


class RunResponse(BaseModel):
    response: str = Field(..., description="Analysis results")
    session_id: str = Field(..., description="Session ID for follow-up queries")
    pipeline_stages: List[str] = Field(default_factory=list, description="Stages completed")
    confidence: float = Field(0.0, description="Overall confidence 0.0-1.0")
    agent_used: str = Field("orchestrator", description="Primary agent that handled the query")
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class AgentCardResponse(BaseModel):
    name: str
    description: str
    capabilities: List[str]
    tools: List[Dict[str, Any]]
    model_requirements: List[str]


class HealthResponse(BaseModel):
    status: str = "healthy"
    agents_loaded: int = 0
    models_loaded: int = 0
    uptime_seconds: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# Global runtime objects
# ═══════════════════════════════════════════════════════════════════════════════

orchestrator = None
model_manager = None
communication_bus = None
agents: Dict[str, Any] = {}
startup_time = None


# ═══════════════════════════════════════════════════════════════════════════════
# Lifespan
# ═══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize backend multi-agent system on startup
    and gracefully clean up on shutdown.
    """

    global orchestrator, model_manager, communication_bus, agents, startup_time

    print("[ADK Server] Initializing backend pipeline...")

    try:
        from config import MAX_MEMORY_GB
        from models.manager import ModelManager
        from agentos.communication_bus import CommunicationBus
        from main import SystemBootstrap

        print("[ADK Server] Loading model manager...")
        model_manager = ModelManager(max_memory_gb=MAX_MEMORY_GB)
        await model_manager.initialize()

        print("[ADK Server] Starting communication bus...")
        communication_bus = CommunicationBus()
        await communication_bus.start()

        print("[ADK Server] Loading agents...")
        agents, orchestrator = await SystemBootstrap.create_all_agents(
            model_manager,
            communication_bus,
        )

        if orchestrator:
            await orchestrator.initialize()

        startup_time = datetime.utcnow()

        print(f"[ADK Server] Ready — {len(agents or {})} agents loaded")
        print("[ADK Server] Endpoints: /run, /run_stream, /agents, /tools, /health")

    except Exception:
        print("[ADK Server] Startup failed:")
        print(traceback.format_exc())
        raise

    yield

    print("\n[ADK Server] Shutting down gracefully...")

    try:
        if communication_bus:
            await communication_bus.stop()
            print("[ADK Server] Communication bus stopped")
    except Exception as exc:
        print(f"[ADK Server] Communication bus stop warning: {exc}")

    try:
        if orchestrator and hasattr(orchestrator, "_pending_tasks"):
            for task in list(orchestrator._pending_tasks.values()):
                if not task.done():
                    task.cancel()
            print("[ADK Server] Orchestrator tasks cancelled")
    except Exception as exc:
        print(f"[ADK Server] Orchestrator cleanup warning: {exc}")

    try:
        if model_manager and hasattr(model_manager, "unload_all"):
            await model_manager.unload_all()
            print("[ADK Server] Models unloaded")
        elif model_manager and hasattr(model_manager, "_models"):
            for _, model in list(model_manager._models.items()):
                try:
                    if hasattr(model, "close"):
                        model.close()
                    elif hasattr(model, "unload"):
                        model.unload()
                except Exception:
                    pass
            print("[ADK Server] Models released")
    except Exception as exc:
        print(f"[ADK Server] Model unload warning: {exc}")

    try:
        current = asyncio.current_task()
        tasks = [
            task
            for task in asyncio.all_tasks()
            if task is not current
               and not task.done()
               and not task.get_name().startswith("Task-1")  # skip uvicorn's root task
        ]

        if tasks:
            for task in tasks:
                task.cancel()
            # Wait with a timeout — don't let cleanup hang indefinitely
            done, pending = await asyncio.wait(
                tasks,
                timeout=ADK_GRACEFUL_SHUTDOWN_SECONDS,
                return_when=asyncio.ALL_COMPLETED,
            )

            # Force-cancel anything still pending after timeout
            for task in pending:
                task.cancel()

            print(f"[ADK Server] {len(done)} task(s) cancelled, {len(pending)} forced")

    except asyncio.CancelledError:
        # Expected during Ctrl+C — swallow it cleanly
        pass

    except Exception as exc:
        print(f"[ADK Server] Task cleanup warning: {exc}")

    print("[ADK Server] Shutdown complete ✓")



# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI app
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title=ADK_BACKEND_TITLE,
    description="Backend API for log analysis with specialized agents",
    version=ADK_BACKEND_VERSION,
    lifespan=lifespan,
)

STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ═══════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _get_agent(agent_type: str):
    """
    Get a specific agent by ID or capability name.
    """

    global agents, communication_bus

    if isinstance(agents, dict):
        if agent_type in agents:
            return agents[agent_type]

        for _, agent in agents.items():
            capability = getattr(agent, "capability", None)
            capability_name = getattr(capability, "agent_name", None)
            if capability_name == agent_type:
                return agent

    if communication_bus and hasattr(communication_bus, "agents"):
        if agent_type in communication_bus.agents:
            return communication_bus.agents[agent_type]

        for _, agent in communication_bus.agents.items():
            capability = getattr(agent, "capability", None)
            capability_name = getattr(capability, "agent_name", None)
            if capability_name == agent_type:
                return agent

    return None


async def _run_orchestrator_query(query: str, session_id: str) -> str:
    """
    Call backend orchestrator.

    This function keeps adk_server simple.
    The orchestrator/model/agents do the actual work.
    """

    global orchestrator

    if not orchestrator:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")

    query = str(query or "").strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query is required")


    import asyncio
    try:
        try:
            response = await asyncio.wait_for(
                orchestrator.handle_user_query(query=query, session_id=session_id),
                timeout=180000.0
            )
        except TypeError:
            response = await asyncio.wait_for(
                orchestrator.handle_user_query(query),
                timeout=180000.0
            )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Analysis timed out. The log file may be too large. Try a smaller file")

    except Exception as exc:
        print("[ADK Server] Orchestrator query failed:")
        print(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail={
                "message": f"Analysis failed: {str(exc)}",
                "type": type(exc).__name__,
            },
        )

    return str(response) if response is not None else "Analysis completed but no response was generated."


def _extract_confidence() -> float:
    """
    Extract confidence from orchestrator execution history if available.
    """

    try:
        history = getattr(orchestrator, "execution_history", None) or []
        if history:
            last = history[-1]
            if isinstance(last, dict):
                return float(last.get("confidence", DEFAULT_CONFIDENCE) or DEFAULT_CONFIDENCE)
    except Exception:
        pass

    return DEFAULT_CONFIDENCE


def _extract_pipeline_stages() -> List[str]:
    """
    Extract pipeline stages from orchestrator execution history if available.
    """

    try:
        history = getattr(orchestrator, "execution_history", None) or []
        if history:
            last = history[-1]
            if isinstance(last, dict):
                stages = last.get("pipeline_stages") or last.get("stages")
                if isinstance(stages, list) and stages:
                    return [str(stage) for stage in stages]
    except Exception:
        pass

    return DEFAULT_PIPELINE_STAGES


def _agent_response_to_dict(response):
    """
    Convert A2AMessage response into clean JSON.
    """

    if response is None:
        return {
            "success": False,
            "error": "Agent returned no response",
            "response": None,
            "confidence": 0.0,
        }

    success = response.message_type == MessageType.RESPONSE

    return {
        "success": success,
        "response": response.response,
        "error": response.error,
        "confidence": getattr(response, "confidence", 0.0) or 0.0,
        "sender_id": getattr(response, "sender_id", None),
        "message_type": getattr(response.message_type, "value", str(response.message_type)),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# UI / Health endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request, session_id: str = ""):
    """
    Render backend dashboard if used directly.
    Main browser UI usually uses adk_template_server.py.
    """

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "query": "",
            "result": None,
            "error": None,
            "session_id": session_id,
            "history": get_chroma_history(limit=10),
        },
    )

@app.get("/c/{session_id}", response_class=HTMLResponse)
async def load_session(request: Request, session_id: str):
    """
    Load a specific chat session by ID.
    Mirrors the route in adk_template_server so history links work.
    """
    history = get_chroma_history(limit=50)

    selected = next(
        (item for item in history if item.get("session_id") == session_id),
        None
    )

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "query": "",
            "result": None,
            "error": None if selected else "Session not found. You can continue with this session ID.",
            "session_id": session_id,
            "history": history,
            "messages": selected.get("messages", []) if selected else [],
        },
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    """

    global orchestrator, model_manager, communication_bus, startup_time

    if not orchestrator:
        raise HTTPException(status_code=503, detail="System not initialized")

    model_status = model_manager.get_status() if model_manager else {}

    try:
        bus_status = await communication_bus.get_status() if communication_bus else {}
    except Exception:
        bus_status = {}

    uptime = (datetime.utcnow() - startup_time).total_seconds() if startup_time else 0

    return HealthResponse(
        status="healthy",
        agents_loaded=bus_status.get("registered_agents", len(agents or {})),
        models_loaded=model_status.get("total_loads", 0),
        uptime_seconds=uptime,
    )


@app.get("/agents", response_model=List[AgentCardResponse])
async def list_agents():
    """
    List all registered agents with their ADK cards.
    """

    global communication_bus

    if not communication_bus:
        raise HTTPException(status_code=503, detail="Communication bus not initialized")

    bus_status = await communication_bus.get_status()
    result = []

    for agent_info in bus_status.get("agents", []):
        agent_id = agent_info.get("id")
        agent = communication_bus.agents.get(agent_id)

        if not agent:
            continue

        card = agent.adk_card

        result.append(
            AgentCardResponse(
                name=card.name,
                description=card.description,
                capabilities=card.capabilities,
                tools=card.tools,
                model_requirements=card.model_requirements,
            )
        )

    return result


@app.get("/tools")
async def list_tools():
    """
    List all available tools across all backend agents.
    """

    global communication_bus

    if not communication_bus:
        raise HTTPException(status_code=503, detail="Communication bus not initialized")

    all_tools = []

    for _, agent in communication_bus.agents.items():
        card = agent.adk_card

        for tool in card.tools:
            item = dict(tool)
            item["provided_by"] = card.name
            all_tools.append(item)

    return {
        "tools": all_tools,
        "count": len(all_tools),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main run endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/run", response_model=RunResponse)
async def run_query(request: RunRequest):
    """
    Run the complete backend log analysis pipeline.

    This endpoint is called by:
        - agents/adk/tools/pipeline_tool.py
        - agents/adk/tools/server_tool.py
        - adk_template_server.py indirectly through root_agent
    """

    session_id = str(request.session_id or uuid.uuid4())
    query = str(request.query or "").strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query is required")

    response = await _run_orchestrator_query(
        query=query,
        session_id=session_id,
    )

    return RunResponse(
        response=response,
        session_id=session_id,
        pipeline_stages=_extract_pipeline_stages(),
        confidence=_extract_confidence(),
        agent_used="orchestrator",
    )


@app.post("/run_stream")
async def run_query_stream(request: RunRequest):
    """
    Run analysis and stream response as SSE.
    """

    session_id = str(request.session_id or uuid.uuid4())
    query = str(request.query or "").strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query is required")

    async def generate():
        try:
            yield f"data: {json.dumps({'type': 'start', 'query': query[:100], 'session_id': session_id})}\n\n"

            response = await _run_orchestrator_query(
                query=query,
                session_id=session_id,
            )

            for chunk in response.split("\n"):
                if chunk.strip():
                    yield f"data: {json.dumps({'type': 'content', 'text': chunk})}\n\n"
                    await asyncio.sleep(0.05)

            yield f"data: {json.dumps({'type': 'end', 'status': 'complete', 'session_id': session_id})}\n\n"

        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc), 'session_id': session_id})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ═══════════════════════════════════════════════════════════════════════════════
# History endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/history-json")
async def history_json():
    """
    Return chat history from ChromaDB as JSON.
    Used by the frontend.
    """

    return {"history": get_chroma_history(limit=50)}

@app.post("/history/save")
async def save_history(request: Request):
    """
    Save a query/response pair to ChromaDB history.
    Called by adk_template_server after root_agent completes.
    """
    try:
        body = await request.json()
        query = str(body.get("query", "")).strip()
        response = str(body.get("response", "")).strip()
        session_id = str(body.get("session_id", "")).strip()

        if not session_id or not query:
            return JSONResponse(
                {"status": "error", "message": "query and session_id are required"},
                status_code=400
            )

        save_ai_response_to_chromadb(
            query=query,
            response=response,
            session_id=session_id,
        )

        return JSONResponse({"status": "saved", "session_id": session_id})

    except Exception as exc:
        return JSONResponse(
            {"status": "error", "message": str(exc)},
            status_code=500
        )

@app.delete("/history/{session_id}")
async def delete_history(session_id: str):
    """
    Delete one ChromaDB conversation/session.
    """

    try:
        collection = chroma_client.get_or_create_collection(HISTORY_COLLECTION)
        collection.delete(ids=[session_id])

        return {
            "status": "deleted",
            "session_id": session_id,
        }

    except Exception as exc:
        return {
            "status": "error",
            "message": str(exc),
        }


@app.post("/history/{session_id}/rename")
@app.put("/history/{session_id}/rename")
async def rename_history(session_id: str, request: Request):
    """
    Rename a ChromaDB conversation/session by updating context_text.
    """

    try:
        body = await request.json()
        new_title = str(body.get("title", "")).strip()

        if not new_title:
            raise HTTPException(status_code=400, detail="Title is required")

        collection = chroma_client.get_or_create_collection(HISTORY_COLLECTION)

        existing = collection.get(
            ids=[session_id],
            include=["documents", "metadatas"],
        )

        if not existing.get("ids"):
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {session_id}",
            )

        old_metadata = existing["metadatas"][0] or {}
        old_document = existing["documents"][0] or ""

        now = datetime.now().isoformat(timespec="seconds")

        updated_metadata = {
            **old_metadata,
            "session_id": session_id,
            "context_text": make_context_text(new_title, max_len=40),
            "custom_title": new_title,
            "updated_at": now,
        }

        collection.update(
            ids=[session_id],
            documents=[old_document],
            metadatas=[updated_metadata],
        )

        print(f"[HISTORY] Renamed session {session_id} -> {new_title}")

        return {
            "status": "renamed",
            "session_id": session_id,
            "title": new_title,
            "context_text": updated_metadata["context_text"],
        }

    except HTTPException:
        raise

    except Exception as exc:
        print("[HISTORY] Rename error:", exc)

        raise HTTPException(
            status_code=500,
            detail=f"Rename failed: {str(exc)}",
        )

@app.delete("/history/cleanup/empty")
async def cleanup_empty_sessions():
    """
    Delete all sessions that have no messages and no meaningful title.
    Covers: empty 'New Chat' sessions and numeric/IP-titled sessions with no content.
    """
    import re
    try:
        collection = chroma_client.get_or_create_collection(HISTORY_COLLECTION)
        data = collection.get(include=["documents", "metadatas"])

        ids = data.get("ids", []) or []
        metadatas = data.get("metadatas", []) or []
        documents = data.get("documents", []) or []

        to_delete = []
        for index, item_id in enumerate(ids):
            metadata = metadatas[index] or {}
            document = documents[index] or ""
            messages = _safe_json_loads(metadata.get("messages", "[]"), [])
            context_text = metadata.get("context_text", "").strip()
            has_response = bool(metadata.get("response", "").strip())

            # Delete if: no messages, no response, no document content
            no_content = not messages and not has_response and not document.strip()

            # Delete if: title is "New Chat" or looks like a raw IP/numeric string with no content
            junk_title = context_text in ("", "New Chat") or bool(re.match(r'^[\d\.\-\/\[\]:]+$', context_text))

            if no_content or (junk_title and not messages and not has_response):
                to_delete.append(item_id)

        if to_delete:
            collection.delete(ids=to_delete)

        return {"status": "done", "deleted_count": len(to_delete), "deleted_ids": to_delete}

    except Exception as exc:
        return {"status": "error", "message": str(exc)}


# ═══════════════════════════════════════════════════════════════════════════════
# Individual backend agent endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/agent/extractor")
async def extractor_endpoint(request: dict):
    agent = _get_agent("extractor")

    if agent is None:
        raise HTTPException(status_code=404, detail="Extractor agent not found")

    input_value = (
        request.get("input")
        or request.get("query")
        or request.get("text")
        or request.get("content")
        or request.get("path")
        or request
    )

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": "extract",
            "input": input_value,
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


@app.post("/agent/preprocessor")
async def preprocessor_endpoint(request: dict):
    agent = _get_agent("preprocessor")

    if agent is None:
        raise HTTPException(status_code=404, detail="Preprocessor agent not found")

    raw_logs = (
        request.get("raw_logs")
        or request.get("raw_content")
        or request.get("logs")
        or request.get("input")
        or request.get("query")
        or request.get("text")
        or request
    )

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": "preprocess",
            "input": raw_logs,
            "raw_logs": raw_logs,
            "raw_content": raw_logs,
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


@app.post("/agent/analyzer")
async def analyzer_endpoint(request: dict):
    agent = _get_agent("analyzer")

    if agent is None:
        raise HTTPException(status_code=404, detail="Analyzer agent not found")

    clean_logs = (
        request.get("clean_logs")
        or request.get("logs")
        or request.get("raw_content")
        or request.get("input")
        or request.get("query")
        or request.get("text")
        or request
    )

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": "analyze",
            "input": clean_logs,
            "clean_logs": clean_logs,
            "logs": clean_logs,
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


@app.post("/agent/solver")
async def solver_endpoint(request: dict):
    agent = _get_agent("solver")

    if agent is None:
        raise HTTPException(status_code=404, detail="Solver agent not found")

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": "solve",
            "input": request,
            "analysis": request.get("analysis", request),
            "clean_logs": request.get("clean_logs")
            or request.get("logs")
            or request.get("input")
            or "",
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


@app.post("/agent/debugger")
async def debugger_endpoint(request: dict):
    agent = _get_agent("debugger")

    if agent is None:
        raise HTTPException(status_code=404, detail="Debugger agent not found")

    trace_value = (
        request.get("traceback")
        or request.get("input")
        or request.get("query")
        or request
    )

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": "debug",
            "input": trace_value,
            "traceback": trace_value,
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


@app.post("/agent/critic")
async def critic_endpoint(request: dict):
    agent = _get_agent("critic")

    if agent is None:
        raise HTTPException(status_code=404, detail="Critic agent not found")

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": "validate",
            "input": request,
            "solution": request.get("solution")
            or request.get("response")
            or request.get("input")
            or request,
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


@app.post("/agent/memory")
async def memory_endpoint(request: dict):
    agent = _get_agent("memory")

    if agent is None:
        raise HTTPException(status_code=404, detail="Memory agent not found")

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": request.get("action", "retrieve"),
            "input": request.get("input") or request.get("query") or request,
            **request,
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


# ═══════════════════════════════════════════════════════════════════════════════
# Memory endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/memory/search")
async def memory_search_endpoint(request: dict):
    """
    Search ChromaDB memory through memory agent.
    """

    agent = _get_agent("memory")

    if agent is None:
        raise HTTPException(status_code=404, detail="Memory agent not found")

    query = request.get("query", "")
    limit = request.get("size") or request.get("limit") or 5
    collection = request.get("collection", HISTORY_COLLECTION)

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": "retrieve_similar_cases",
            "query": query,
            "limit": limit,
            "collection": collection,
        },
        context={
            "query": query,
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


@app.post("/memory/store")
async def memory_store_endpoint(request: dict):
    """
    Store analysis into ChromaDB memory through memory agent.
    """

    agent = _get_agent("memory")

    if agent is None:
        raise HTTPException(status_code=404, detail="Memory agent not found")

    log_content = (
        request.get("log_content")
        or request.get("clean_logs")
        or request.get("raw_logs")
        or request.get("logs")
        or ""
    )

    analysis = request.get("analysis") or request.get("results") or {}
    log_type = request.get("log_type", "unknown")

    msg = A2AMessage(
        message_type=MessageType.REQUEST,
        sender_id="adk_server",
        sender_type="external",
        target_id=agent.agent_id,
        task={
            "action": "store_log_analysis",
            "log_content": log_content,
            "analysis": analysis,
            "log_type": log_type,
        },
        context={
            "clean_logs": log_content,
            "log_type": log_type,
            "solution": analysis,
        },
    )

    response = await agent.process(msg)
    return _agent_response_to_dict(response)


# ═══════════════════════════════════════════════════════════════════════════════
# Optional Elastic helper endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/elastic/health")
async def elastic_health():
    """
    Optional backend Elastic health endpoint.

    Uses MCPToolClient instead of directly hardcoding Elasticsearch credentials here.
    """

    try:
        from agentos.mcp_tool_client import MCPToolClient

        client = MCPToolClient()
        result = await client.ping_elasticsearch()

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Elastic MCP health failed: {str(exc)}",
        )


@app.post("/elastic/search")
async def elastic_search(request: dict):
    """
    Optional backend Elastic search endpoint.

    Uses the separate Elastic MCP server through MCPToolClient.
    """

    try:
        from agentos.mcp_tool_client import MCPToolClient

        query = request.get("query", "*")
        size = request.get("size", 10)
        index = request.get("index", os.getenv("ES_INDEX_PATTERN"))

        client = MCPToolClient()
        result = await client.search_elasticsearch_logs(
            query=query,
            size=size,
            index=index,
        )

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Elastic MCP search failed: {str(exc)}",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# A2A Endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/.well-known/agent.json")
async def agent_card():
    """
    Serves the Agent Card so other agents (e.g. SQL Dispute Agent)
    can discover this service's capabilities via A2A.
    """
    return LOG_ANALYSIS_AGENT_CARD


@app.post("/a2a/analyze")
async def a2a_analyze(request: A2AAnalyzeRequest):
    """
    A2A entry point for the Dispute Agent.

    Called when:
      - dispute_agent triggers it automatically after fetching DB data, OR
      - user explicitly selects Log Analysis from the UI (triggered_by='user_explicit')

    Expects: user_query + db_context (transaction, vehicle, toll data)
    Returns: API health verdict, affected endpoints, root cause, recommendations
    """
    return await handle_a2a_analyze(request, orchestrator)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ADK Backend Server for Log Analysis Multi-Agent System"
    )

    parser.add_argument(
        "--host",
        default=ADK_BACKEND_HOST,
        help="Host to bind to",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=ADK_BACKEND_PORT,
        help="Port to listen on",
    )

    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload",
    )

    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║       LOG ANALYSIS MULTI-AGENT SYSTEM — BACKEND SERVER       ║
╚══════════════════════════════════════════════════════════════╝

Starting server at http://{args.host}:{args.port}

Endpoints:
  GET  /health        — Health check
  GET  /agents        — List registered agents
  GET  /tools         — List backend tools
  GET  /history-json  — Chat history
  POST /run           — Run backend pipeline
  POST /run_stream    — Stream backend result
  POST /elastic/search — Optional Elastic MCP search

Docs: http://{args.host}:{args.port}/docs
""")

    try:
        uvicorn.run(
            "adk_server:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            timeout_graceful_shutdown=ADK_GRACEFUL_SHUTDOWN_SECONDS,
        )

    except KeyboardInterrupt:
        print("\n[ADK Server] Interrupted — bye!")