# a2a_handler.py
"""
A2A Endpoint Handler for Log Analysis Agent.

Receives requests from the SQL Dispute Agent via POST /a2a/analyze,
runs the log analysis pipeline with the provided context,
and returns structured observability findings.
"""

import uuid
import logging
from typing import Optional
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ── Request / Response schemas ──────────────────────────────────────────────

class DBContext(BaseModel):
    transaction_id: Optional[str] = None
    vehicle_id: Optional[str] = None
    toll_plaza_id: Optional[str] = None
    timestamp: Optional[str] = None
    raw_records: Optional[list] = []


class A2AAnalyzeRequest(BaseModel):
    user_query: str
    db_context: DBContext
    session_id: Optional[str] = None
    triggered_by: Optional[str] = "dispute_agent"   # "dispute_agent" | "user_explicit"
    correlation_id: Optional[str] = None             # from SQL project's A2A message


class A2AAnalyzeResponse(BaseModel):
    correlation_id: Optional[str]
    session_id: str
    status: str                   # "success" | "error"
    api_health_verdict: str       # "healthy" | "degraded" | "failing" | "unknown"
    affected_endpoints: list
    root_cause: str
    error_summary: str
    recommended_actions: list
    confidence: float
    log_references: list
    error: Optional[str] = None


# ── Handler ──────────────────────────────────────────────────────────────────

async def handle_a2a_analyze(request: A2AAnalyzeRequest, orchestrator) -> JSONResponse:
    """
    Core handler for A2A analyze requests from the Dispute Agent.

    Flow:
      1. Build an enriched query from user_query + db_context
      2. Pass to the existing orchestrator pipeline (same as /run)
      3. Shape the response into the A2A output schema
    """
    session_id = request.session_id or str(uuid.uuid4())

    try:
        # Build enriched query combining user question + DB data
        db = request.db_context
        enriched_query = _build_enriched_query(request.user_query, db)

        logger.info(
            f"[A2A] Received analyze request | triggered_by={request.triggered_by} "
            f"| session={session_id} | correlation={request.correlation_id}"
        )

        # Run through the existing orchestrator pipeline
        result = await orchestrator.handle_user_query(
            query=enriched_query,
            session_id=session_id,
        )

        # Extract findings from orchestrator result
        findings = _extract_findings(result)

        return JSONResponse({
            "correlation_id": request.correlation_id,
            "session_id": session_id,
            "status": "success",
            **findings
        })

    except Exception as e:
        logger.error(f"[A2A] Error processing request: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "correlation_id": request.correlation_id,
                "session_id": session_id,
                "status": "error",
                "api_health_verdict": "unknown",
                "affected_endpoints": [],
                "root_cause": "",
                "error_summary": "",
                "recommended_actions": [],
                "confidence": 0.0,
                "log_references": [],
                "error": str(e)
            }
        )


def _build_enriched_query(user_query: str, db: DBContext) -> str:
    """
    Merges the original user question with structured DB context
    so the log pipeline has full context to search against.
    """
    parts = [f"Dispute Query: {user_query}"]

    if db.transaction_id:
        parts.append(f"Transaction ID: {db.transaction_id}")
    if db.vehicle_id:
        parts.append(f"Vehicle ID: {db.vehicle_id}")
    if db.toll_plaza_id:
        parts.append(f"Toll Plaza ID: {db.toll_plaza_id}")
    if db.timestamp:
        parts.append(f"Event Timestamp: {db.timestamp}")
    if db.raw_records:
        parts.append(f"Related DB Records: {db.raw_records}")

    parts.append(
        "Based on the above, check FASTag API observability logs to determine "
        "if any API was failing or degraded at this time. Identify affected endpoints, "
        "root cause, and whether the issue explains the user's dispute."
    )

    return "\n".join(parts)


def _extract_findings(orchestrator_result) -> dict:
    """
    Pulls structured findings out of the orchestrator's response
    and maps them to the A2A output schema.
    """
    # orchestrator_result may be an A2AMessage or a dict depending on your pipeline
    if hasattr(orchestrator_result, "response") and orchestrator_result.response:
        resp = orchestrator_result.response
    elif isinstance(orchestrator_result, dict):
        resp = orchestrator_result.get("response", {}) or orchestrator_result
    else:
        resp = {}

    return {
        "api_health_verdict": resp.get("api_health_verdict", "unknown"),
        "affected_endpoints": resp.get("affected_endpoints", []),
        "root_cause": resp.get("root_cause", resp.get("summary", "")),
        "error_summary": resp.get("error_summary", resp.get("analysis", "")),
        "recommended_actions": resp.get("recommended_actions", resp.get("fixes", [])),
        "confidence": resp.get("confidence", 0.0),
        "log_references": resp.get("log_references", []),
    }