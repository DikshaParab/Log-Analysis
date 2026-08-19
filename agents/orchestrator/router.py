
import os
import json
from typing import Dict, Optional, List, Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# Environment Configuration
# ═══════════════════════════════════════════════════════════════════════════════

ROUTER_ACTION_AGENT_TYPE_MAP = json.loads(os.getenv("ROUTER_ACTION_AGENT_TYPE_MAP"))
ROUTER_ACTION_CAPABILITIES = json.loads(os.getenv("ROUTER_ACTION_CAPABILITIES"))


class AgentRouter:

    def __init__(self, comm_bus):
        self.comm_bus = comm_bus
        self.agent_cache: Dict[str, str] = {}

        self.action_agent_type_map: Dict[str, str] = ROUTER_ACTION_AGENT_TYPE_MAP
        self.action_capabilities: Dict[str, List[str]] = ROUTER_ACTION_CAPABILITIES

    def get_agent_type_for_action(self, action: str) -> Optional[str]:
        action = str(action or "").strip().lower()

        if not action:
            return None

        return self.action_agent_type_map.get(action)

    def get_capabilities_for_action(self, action: str) -> List[str]:
        action = str(action or "").strip().lower()

        if not action:
            return []

        capabilities = self.action_capabilities.get(action, [])

        if isinstance(capabilities, list):
            return capabilities

        return []

    async def find_agent_for_task(self, task: Dict[str, Any]) -> Optional[str]:
        task = task or {}
        action = str(task.get("action", "") or "").strip().lower()

        if not action:
            return None

        cached_id = self.agent_cache.get(action)

        if cached_id and await self._is_agent_available(cached_id):
            return cached_id

        agent_type = self.get_agent_type_for_action(action)

        if not agent_type:
            return None

        agent_id = await self._find_agent_by_type_or_capability(
            agent_type=agent_type,
            action=action,
        )

        if agent_id:
            self.agent_cache[action] = agent_id

        return agent_id

    async def find_agents_for_pipeline(self, actions: List[str]) -> Dict[str, str]:
        """
        Find agents for an entire pipeline.

        Returns:
            {
                "extract": "extractor_v1",
                "analyze": "analyzer_v1"
            }
        """

        mapping: Dict[str, str] = {}

        for action in actions or []:
            action = str(action or "").strip().lower()

            if not action:
                continue

            agent_id = await self.find_agent_for_task({"action": action})

            if agent_id:
                mapping[action] = agent_id

        return mapping

    async def _find_agent_by_type_or_capability(
        self,
        agent_type: str,
        action: str,
    ) -> Optional[str]:
        if not self.comm_bus:
            return None

        try:
            agent_id = await self.comm_bus.find_agent_by_type(agent_type)

            if agent_id:
                return agent_id

        except Exception:
            pass

        required_capabilities = self.get_capabilities_for_action(action)

        if not required_capabilities:
            return None
        return await self._find_agent_by_capabilities(required_capabilities)

    async def _find_agent_by_capabilities(
        self,
        required_capabilities: List[str],
    ) -> Optional[str]:
        try:
            status = await self.comm_bus.get_status()
            agents = status.get("agents", [])

            for agent_info in agents:
                agent_id = agent_info.get("id")

                if not agent_id:
                    continue

                if agent_info.get("state") in ["error", "unregistered"]:
                    continue

                agent_obj = getattr(self.comm_bus, "agents", {}).get(agent_id)

                if not agent_obj:
                    continue

                capability = getattr(agent_obj, "capability", None)
                capabilities = getattr(capability, "capabilities", []) or []

                if any(cap in capabilities for cap in required_capabilities):
                    return agent_id

        except Exception:
            pass
        return None

    async def _is_agent_available(self, agent_id: str) -> bool:
        if not agent_id or not self.comm_bus:
            return False

        try:
            status = await self.comm_bus.get_status()
            agents = status.get("agents", [])

            for agent in agents:
                if agent.get("id") == agent_id:
                    return agent.get("state") not in ["error", "unregistered"]

        except Exception:
            pass
        return False

    def clear_cache(self):
        self.agent_cache.clear()

    def get_routing_stats(self) -> Dict[str, Any]:
        return {
            "cached_routes": len(self.agent_cache),
            "cached_actions": list(self.agent_cache.keys()),
            "known_actions": list(self.action_agent_type_map.keys()),
        }