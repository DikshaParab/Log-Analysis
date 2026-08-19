# a2a_client.py  (goes in SQL project)
"""
A2A Client for calling the Log Analysis Agent from the Dispute Agent.
"""

import uuid
import logging
import httpx
from typing import Optional

logger = logging.getLogger(__name__)

LOG_ANALYSIS_A2A_URL = "http://localhost:8002/a2a/analyze"   # adjust port to match ADK_BACKEND_PORT
LOG_ANALYSIS_AGENT_CARD_URL = "http://localhost:8002/.well-known/agent.json"

TIMEOUT_SECONDS = 60


async def call_log_analysis(
    user_query: str,
    db_context: dict,
    session_id: Optional[str] = None,
    triggered_by: str = "dispute_agent",
) -> dict:
    """
    Send a dispute query + DB context to the Log Analysis Agent via A2A.
    Returns the observability findings dict.
    """
    correlation_id = str(uuid.uuid4())
    payload = {
        "user_query": user_query,
        "db_context": db_context,
        "session_id": session_id or str(uuid.uuid4()),
        "triggered_by": triggered_by,
        "correlation_id": correlation_id,
    }

    logger.info(f"[A2A Client] Calling Log Analysis | correlation={correlation_id}")

    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
        response = await client.post(LOG_ANALYSIS_A2A_URL, json=payload)
        response.raise_for_status()
        return response.json()


async def get_log_analysis_agent_card() -> dict:
    """Fetch the Agent Card from Log Analysis service."""
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(LOG_ANALYSIS_AGENT_CARD_URL)
        response.raise_for_status()
        return response.json()