# agentos/mcp_tool_client.py

"""
MCP Tool Client

Purpose:
    Backend pipeline client for the separate Elastic MCP server.

Flow:
    adk_server.py
    -> backend orchestrator / agents
    -> MCPToolClient
    -> separate elastic_mcp server
    -> http://127.0.0.1:9000/mcp

Important:
    This file does not start the MCP server.
    The Elastic MCP server must already be running separately.

Run Elastic MCP separately:
    cd D:\\ADK\\Final\\elastic_mcp
    python -m server.mcp_server
"""

import os
import json
from typing import Any, Dict, Optional

import httpx

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# Environment Configuration
# Values must be present in .env
# ═══════════════════════════════════════════════════════════════════════════════

ELASTIC_MCP_BASE_URL = os.getenv("ELASTIC_MCP_BASE_URL")
ELASTIC_MCP_TIMEOUT = os.getenv("ELASTIC_MCP_TIMEOUT")

ELASTIC_MCP_DEFAULT_INDEX = os.getenv("ES_INDEX_PATTERN")
ELASTIC_MCP_DEFAULT_SIZE = os.getenv("MCP_DEFAULT_SIZE")

MCP_DEFAULT_SOURCE = os.getenv("MCP_DEFAULT_SOURCE")


class MCPToolClient:
    """
    Client used by backend agents/orchestrator to call the external Elastic MCP server.

    Uses MCP streamable HTTP JSON-RPC style calls:

        POST http://127.0.0.1:9000/mcp

    Expected request body:

        {
            "jsonrpc": "2.0",
            "id": "backend-tool-call",
            "method": "tools/call",
            "params": {
                "name": "<tool_name>",
                "arguments": {...}
            }
        }
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ):
        self.base_url = base_url or ELASTIC_MCP_BASE_URL
        self.timeout = float(timeout or ELASTIC_MCP_TIMEOUT)

        self.default_index = ELASTIC_MCP_DEFAULT_INDEX
        self.default_size = ELASTIC_MCP_DEFAULT_SIZE
        self.default_source = MCP_DEFAULT_SOURCE

    def _pretty(self, value: Any) -> str:
        """
        Convert a value into readable JSON/text.
        """

        try:
            return json.dumps(
                value,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        except Exception:
            return str(value)

    def _extract_json_from_sse(self, text: str) -> Any:
        """
        Some streamable HTTP MCP servers may return SSE-style responses.

        Example:
            event: message
            data: {...}

        This function extracts the last JSON data line.
        """

        raw_text = str(text or "").strip()

        if not raw_text:
            return {}

        if raw_text.startswith("{") or raw_text.startswith("["):
            try:
                return json.loads(raw_text)
            except Exception:
                return {
                    "raw_response": raw_text,
                }

        data_lines = []

        for line in raw_text.splitlines():
            line = line.strip()

            if line.startswith("data:"):
                data_lines.append(
                    line.replace("data:", "", 1).strip()
                )

        if data_lines:
            last_data = data_lines[-1]

            try:
                return json.loads(last_data)
            except Exception:
                return {
                    "raw_response": last_data,
                }

        return {
            "raw_response": raw_text,
        }

    async def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Call a tool on the external Elastic MCP server.

        Args:
            tool_name:
                MCP tool name.

            arguments:
                Tool arguments dictionary.

        Returns:
            Normalized dictionary:
                {
                    "success": true/false,
                    "tool": "...",
                    "arguments": {...},
                    "result": ...
                }
        """

        tool_name = str(tool_name or "").strip()
        arguments = arguments or {}

        if not tool_name:
            return {
                "success": False,
                "tool": "",
                "arguments": arguments,
                "error": "MCP tool name is required.",
            }

        if not self.base_url:
            return {
                "success": False,
                "tool": tool_name,
                "arguments": arguments,
                "error": "ELASTIC_MCP_BASE_URL is missing in .env.",
            }

        payload = {
            "jsonrpc": "2.0",
            "id": f"backend-{tool_name}",
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
            },
        }

        print("[MCPToolClient] Calling external Elastic MCP server", flush=True)
        print(f"[MCPToolClient] URL: {self.base_url}", flush=True)
        print(f"[MCPToolClient] Tool: {tool_name}", flush=True)
        print(f"[MCPToolClient] Arguments: {self._pretty(arguments)[:1000]}", flush=True)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    self.base_url,
                    json=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                )

            print(f"[MCPToolClient] Status: {response.status_code}", flush=True)
            print(f"[MCPToolClient] Response preview: {response.text[:1000]}", flush=True)

            if response.status_code != 200:
                return {
                    "success": False,
                    "tool": tool_name,
                    "arguments": arguments,
                    "error": f"Elastic MCP returned HTTP {response.status_code}",
                    "details": response.text,
                }

            data = self._extract_json_from_sse(response.text)

            if isinstance(data, dict) and data.get("error"):
                return {
                    "success": False,
                    "tool": tool_name,
                    "arguments": arguments,
                    "error": data.get("error"),
                    "raw": data,
                }

            result = data.get("result", data) if isinstance(data, dict) else data

            return {
                "success": True,
                "tool": tool_name,
                "arguments": arguments,
                "result": result,
            }

        except httpx.ConnectError:
            return {
                "success": False,
                "tool": tool_name,
                "arguments": arguments,
                "error": (
                    f"Could not connect to Elastic MCP server at {self.base_url}. "
                    "Start the elastic_mcp server first."
                ),
            }

        except httpx.TimeoutException:
            return {
                "success": False,
                "tool": tool_name,
                "arguments": arguments,
                "error": (
                    "Elastic MCP request timed out. "
                    "Check Elastic MCP server and Elasticsearch connectivity."
                ),
            }

        except Exception as exc:
            return {
                "success": False,
                "tool": tool_name,
                "arguments": arguments,
                "error": f"{type(exc).__name__}: {exc}",
            }

    async def ping_elasticsearch(self) -> Dict[str, Any]:
        """
        Check Elasticsearch connection through Elastic MCP.
        """

        return await self.call_tool(
            tool_name="ping_elasticsearch",
            arguments={},
        )

    async def list_elasticsearch_indices(self) -> Dict[str, Any]:
        """
        List Elasticsearch indices through Elastic MCP.
        """

        return await self.call_tool(
            tool_name="list_elasticsearch_indices",
            arguments={},
        )

    async def retrieve_logs_auto(
        self,
        query: str,
        source: Optional[str] = None,
        size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Retrieve logs automatically from Elastic, JSON, or ChromaDB.

        Args:
            query: Search query.
            source: auto | elastic | json | chromadb
            size: Number of results.
        """

        query = str(query or "").strip()
        source = str(source or self.default_source).strip()
        size = int(size or self.default_size)

        return await self.call_tool(
            tool_name="retrieve_logs_auto",
            arguments={
                "query": query,
                "source": source,
                "size": size,
            },
        )

    async def search_elasticsearch_logs(
        self,
        query: str,
        size: Optional[int] = None,
        index: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search Elasticsearch logs through Elastic MCP.
        """

        query = str(query or "").strip()
        index = str(index or self.default_index).strip()
        size = int(size or self.default_size)

        return await self.call_tool(
            tool_name="search_elasticsearch_logs",
            arguments={
                "query": query,
                "index": index,
                "size": size,
            },
        )

    async def recent_errors(
        self,
        index: Optional[str] = None,
        size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Get recent error logs through Elastic MCP.
        """

        index = str(index or self.default_index).strip()
        size = int(size or self.default_size)

        return await self.call_tool(
            tool_name="recent_errors",
            arguments={
                "index": index,
                "size": size,
            },
        )

    async def search_logs_dsl(
        self,
        query: Dict[str, Any],
        index: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search Elasticsearch using Query DSL through Elastic MCP.
        """

        index = str(index or self.default_index).strip()

        return await self.call_tool(
            tool_name="search_logs_dsl",
            arguments={
                "index": index,
                "query": query,
            },
        )

    async def get_index_mapping(
        self,
        index: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get Elasticsearch index mapping through Elastic MCP.
        """

        index = str(index or self.default_index).strip()

        return await self.call_tool(
            tool_name="get_index_mapping",
            arguments={
                "index": index,
            },
        )

    async def search_json_logs(
        self,
        query: str,
        size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Search local JSON logs through Elastic MCP.
        """

        query = str(query or "").strip()
        size = int(size or self.default_size)

        return await self.call_tool(
            tool_name="search_json_logs",
            arguments={
                "query": query,
                "size": size,
            },
        )

    async def search_chromadb_logs(
        self,
        query: str,
        size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Search ChromaDB logs/memory through Elastic MCP.
        """

        query = str(query or "").strip()
        size = int(size or self.default_size)

        return await self.call_tool(
            tool_name="search_chromadb_logs",
            arguments={
                "query": query,
                "size": size,
            },
        )