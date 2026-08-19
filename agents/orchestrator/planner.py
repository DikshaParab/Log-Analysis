# agents/orchestrator/planner.py

import os
import json
import re
import copy
from typing import Dict, List, Any, Optional

# from v1.project_zip.agents.orchestrator import planner

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

# ═══════════════════════════════════════════════════════════════════════════════
# Environment Configuration
# ═══════════════════════════════════════════════════════════════════════════════

PLANNER_LLM_MAX_TOKENS = int(os.getenv("PLANNER_LLM_MAX_TOKENS"))
PLANNER_STAGE_MIN_SECONDS = int(os.getenv("PLANNER_STAGE_MIN_SECONDS"))
PLANNER_STAGE_MAX_SECONDS = int(os.getenv("PLANNER_STAGE_MAX_SECONDS"))


class TaskPlanner:
    PIPELINE_STAGES = [
        "extract",
        "preprocess",
        "analyze",
        "solve",
        "debug",
        "validate",
    ]

    TEXT_FILE_EXTENSIONS = [
        ".log",
        ".txt",
        ".json",
        ".csv",
        ".xml",
    ]

    IMAGE_FILE_EXTENSIONS = [
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp",
        ".tiff",
    ]

    MCP_PREFIXES = [
        "mcp:",
        "elastic:",
        "elasticsearch:",
        "es:",
        "json:",
        "chromadb:",
        "memory:",
    ]

    TASK_TEMPLATES = {
        "analyze_log_file": {
            "subtasks": [
                {"action": "extract", "source_type": "file"},
                {"action": "preprocess", "options": {"clean": True, "parse": True}},
                {"action": "analyze"},
                {"action": "solve"},
                {"action": "validate"},
            ]
        },
        "analyze_image_log": {
            "subtasks": [
                {"action": "extract", "source_type": "image"},
                {"action": "preprocess", "options": {"ocr": True, "clean": True}},
                {"action": "analyze"},
                {"action": "solve"},
                {"action": "validate"},
            ]
        },
        "analyze_pasted_log": {
            "subtasks": [
                {"action": "extract", "source_type": "text"},
                {"action": "preprocess", "options": {"clean": True, "parse": True}},
                {"action": "analyze"},
                {"action": "solve"},
                {"action": "validate"},
            ]
        },
        "analyze_terminal_output": {
            "subtasks": [
                {"action": "extract", "source_type": "terminal"},
                {"action": "preprocess", "options": {"clean": True, "parse": True}},
                {"action": "analyze"},
                {"action": "solve"},
                {"action": "validate"},
            ]
        },
        "mcp_retrieval_analysis": {
            "subtasks": [
                {"action": "extract", "source_type": "mcp"},
                {"action": "preprocess", "options": {"clean": True, "parse": True}},
                {"action": "analyze"},
                {"action": "solve"},
                {"action": "validate"},
            ]
        },
        "debug_error": {
            "subtasks": [
                {"action": "extract", "source_type": "text"},
                {"action": "preprocess", "options": {"clean": True, "parse": True}},
                {"action": "analyze"},
                {"action": "solve"},
                {"action": "debug"},
                {"action": "validate"},
            ]
        },
        "explain_error": {
            "subtasks": [
                {"action": "extract", "source_type": "text"},
                {"action": "preprocess", "options": {"clean": True, "parse": True}},
                {"action": "analyze"},
                {"action": "solve", "intent": "explanation"},
                {"action": "validate"},
            ]
        },
        "nl_query": {
            "subtasks": [
                {"action": "analyze", "intent": "nl_query"},
                {"action": "solve", "intent": "nl_query"},
                {"action": "validate"},
            ]
        },
    }

    async def decompose(self, query: str, model=None, query_id: Optional[str] = None) -> Dict[str, Any]:

        query = str(query or "").strip()

        query_type = self._detect_query_type(query)
        plan = self._get_template_plan(query_type, query)

        skip_llm_types = {
            "analyze_log_file",
            "analyze_image_log",
            "analyze_pasted_log",
            "analyze_terminal_output",
            "mcp_retrieval_analysis",
        }

        if model and query_type not in skip_llm_types:
            plan = await self._enhance_plan(plan, query, model, query_id=query_id)

        return plan

    def _detect_query_type(self, query: str) -> str:

        query = str(query or "").strip()
        query_lower = query.lower()

        if not query:
            return "nl_query"

        if self._is_mcp_query(query_lower):
            return "mcp_retrieval_analysis"

        if query_lower.startswith("command:") or query_lower.startswith("cmd:"):
            return "analyze_terminal_output"

        # Check stack-trace patterns BEFORE file-path detection. Pasted
        # tracebacks often mention a source file (e.g. 'File "x.py", line 48')
        # inside the text — that's evidence the user pasted an error, not a
        # request to read that file from disk. Checking this first prevents
        # such pastes from being misrouted into the file-read pipeline.
        if self._looks_like_stack_trace(query):
            return "debug_error"

        if self._contains_file_path(query, self.TEXT_FILE_EXTENSIONS):
            return "analyze_log_file"

        if self._contains_file_path(query, self.IMAGE_FILE_EXTENSIONS):
            return "analyze_image_log"

        if self._looks_like_pasted_log(query):
            return "analyze_pasted_log"

        if any(word in query_lower for word in ["debug", "fix", "patch", "code change"]):
            return "debug_error"

        if any(word in query_lower for word in ["explain", "why", "understand", "meaning"]):
            return "explain_error"

        if self._looks_like_log_analysis_request(query_lower):
            return "analyze_pasted_log"

        if self._looks_like_nl_query(query_lower):
            return "nl_query"

        return "analyze_pasted_log"

    def _get_template_plan(self, query_type: str, query: str) -> Dict[str, Any]:
        """
        Get a template-based execution plan.
        """

        template = self.TASK_TEMPLATES.get(
            query_type,
            self.TASK_TEMPLATES["analyze_pasted_log"],
        )

        subtasks = copy.deepcopy(template["subtasks"])

        plan = {
            "original_query": query,
            "query_type": query_type,
            "subtasks": subtasks,
            "estimated_time": self._estimate_time(len(subtasks)),
            "requires_human": False,
        }

        for subtask in plan["subtasks"]:
            subtask["context"] = {"query": query}

        if query_type == "analyze_pasted_log":
            self._attach_content_to_extract_task(plan, query)

        if query_type == "analyze_terminal_output":
            command = self._extract_terminal_command(query)
            self._attach_terminal_command_to_extract_task(plan, command)

        if query_type in {"analyze_log_file", "analyze_image_log"}:
            file_path = self._extract_file_path(query)

            if file_path:
                plan["file_path"] = file_path
                self._attach_file_path_to_extract_task(plan, file_path)

        if query_type == "mcp_retrieval_analysis":
            source, mcp_query = self._extract_mcp_source_and_query(query)
            plan["mcp_source"] = source
            plan["mcp_query"] = mcp_query
            self._attach_mcp_to_extract_task(plan, source, mcp_query)

        return plan

    async def _enhance_plan(
            self,
            plan: Dict[str, Any],
            query: str,
            model, query_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Use the model to enhance the execution plan.

        The model is allowed to improve routing, but the final plan is validated
        before it is returned.
        """

        prompt = f"""
    You are a task planner for a log analysis multi-agent system.

    User Query:
    {query}

    Current Plan:
    {json.dumps(plan.get("subtasks", []), indent=2, ensure_ascii=False)}

    Available pipeline stages:
    {", ".join(self.PIPELINE_STAGES)}

    Improve the plan only if needed.

    Rules:
    1. Use only these actions: {", ".join(self.PIPELINE_STAGES)}.
    2. Do not invent agent names.
    3. Do not solve the issue.
    4. Do not invent logs, files, Elasticsearch indices, or root causes.
    5. Keep extract first if the query contains logs, file paths, images, terminal output, or MCP retrieval.
    6. Keep validate last for analysis/debugging requests.
    7. Return only valid JSON.

    Return format:
    {{
      "subtasks": [
        {{
          "action": "extract",
          "source_type": "text|file|image|terminal|mcp",
          "options": {{}},
          "priority": "high|normal|low"
        }}
      ]
    }}
    """.strip()

        try:
            response = await self._call_model(model, prompt, query_id=query_id)

            text = self._response_to_text(response)
            enhanced = self._extract_json(text)

            if not enhanced or "subtasks" not in enhanced:
                return plan

            validated_subtasks = self._validate_subtasks(
                enhanced.get("subtasks", []),
                original_plan=plan,
            )

            if validated_subtasks:
                plan["subtasks"] = validated_subtasks
                plan["estimated_time"] = self._estimate_time(len(validated_subtasks))

        except Exception:
            return plan

        return plan

    async def _call_model(self, model, prompt: str, query_id: Optional[str]) -> Dict[str, Any]:
        """
        Call whichever model wrapper is passed by the orchestrator, logging token usage via generate_with_tracking.
        """
        from utils.llm_tracking import generate_with_tracking, log_llm_call

        if hasattr(model, "generate"):
            return await generate_with_tracking(
                model, prompt, max_tokens=PLANNER_LLM_MAX_TOKENS, action_name="plan_decompose",
                agent_id="planner", agent_type="planner", query_id=query_id
            )

        # Fallback paths for non-standard model wrappers
        if hasattr(model, "ainvoke"):
            response = await model.ainvoke(prompt)
            log_llm_call(
                response=response, prompt=prompt, max_tokens=PLANNER_LLM_MAX_TOKENS,
                action_name="plan_decompose", agent_id="planner", agent_type="planner",
                query_id=query_id, )

        if callable(model):
            result = model(prompt)

            if hasattr(result, "__await__"):
                result = await result

            log_llm_call(
                response=result, prompt=prompt, max_tokens=PLANNER_LLM_MAX_TOKENS,
                action_name="plan_decompose", agent_id="planner", agent_type="planner",
                query_id=query_id,
            )
            return result

        return ""

    def _response_to_text(self, response: Any) -> str:
        """
        Convert model response to text.
        """

        if response is None:
            return ""

        if hasattr(response, "text"):
            return str(response.text or "")

        if isinstance(response, dict):
            for key in ["text", "response", "content", "output"]:
                if key in response:
                    return str(response[key] or "")

        return str(response)

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Extract first valid JSON object from model text.
        """

        text = str(text or "").strip()

        if not text:
            return None

        try:
            return json.loads(text)
        except Exception:
            pass

        match = re.search(r"\{.*\}", text, re.DOTALL)

        if not match:
            return None

        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    def _validate_subtasks(
            self,
            subtasks: List[Dict[str, Any]],
            original_plan: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Validate LLM-enhanced subtasks before using them.
        """

        if not isinstance(subtasks, list):
            return []

        valid_subtasks = []

        allowed_actions = set(self.PIPELINE_STAGES)

        for subtask in subtasks:
            if not isinstance(subtask, dict):
                continue

            action = str(subtask.get("action", "")).strip().lower()

            if action not in allowed_actions:
                continue

            cleaned = dict(subtask)
            cleaned["action"] = action

            if "context" not in cleaned:
                cleaned["context"] = {
                    "query": original_plan.get("original_query", ""),
                }

            valid_subtasks.append(cleaned)

        if not valid_subtasks:
            return []

        original_first = original_plan.get("subtasks", [{}])[0] if original_plan.get("subtasks") else {}

        for subtask in valid_subtasks:
            if subtask.get("action") == "extract":
                for key in [
                    "file_path",
                    "content",
                    "command",
                    "source_type",
                    "mcp_source",
                    "mcp_query",
                ]:
                    if key in original_first and key not in subtask:
                        subtask[key] = original_first[key]

        return valid_subtasks

    def _estimate_time(self, stage_count: int) -> str:
        """
        Estimate execution time based on stage count.
        """

        min_seconds = stage_count * PLANNER_STAGE_MIN_SECONDS
        max_seconds = stage_count * PLANNER_STAGE_MAX_SECONDS

        return f"{min_seconds}-{max_seconds} seconds"

    def _is_mcp_query(self, query_lower: str) -> bool:
        """
        Detect MCP/Elastic/JSON/ChromaDB retrieval requests.
        """

        if any(query_lower.startswith(prefix) for prefix in self.MCP_PREFIXES):
            return True

        elastic_phrases = [
            "from elastic",
            "from elasticsearch",
            "elastic logs",
            "elasticsearch logs",
            "elastic cloud",
            "latest errors from elastic",
            "recent errors from elastic",
        ]

        json_phrases = [
            "json logs",
            "local json",
            "from json",
        ]

        memory_phrases = [
            "previous similar",
            "past similar",
            "similar past",
            "from memory",
            "chromadb",
            "chroma db",
        ]

        return any(phrase in query_lower for phrase in elastic_phrases + json_phrases + memory_phrases)

    def _looks_like_nl_query(self, query_lower: str) -> bool:
        """
        Detect natural language question that needs session/memory context.
        """

        indicators = [
            "show me",
            "find all",
            "list",
            "what caused",
            "which errors",
            "how many",
            "are there any",
            "from the last",
            "in the past",
            "from yesterday",
            "from today",
            "security issues",
            "critical errors",
            "summarize",
            "summary",
            "what was the root cause",
        ]

        return any(indicator in query_lower for indicator in indicators)

    def _looks_like_log_analysis_request(self, query_lower: str) -> bool:
        """
        Detect log-analysis-style instruction.
        """

        indicators = [
            "analyze",
            "analysis",
            "check",
            "look into",
            "inspect",
            "find root cause",
            "root cause",
            "fix this",
            "debug this",
            "error",
            "exception",
            "failed",
            "failure",
            "warning",
            "critical",
            "fatal",
            "timeout",
            "connection refused",
            "permission denied",
        ]

        return any(indicator in query_lower for indicator in indicators)

    def _looks_like_pasted_log(self, query: str) -> bool:
        """
        Detect pasted log text.
        """

        if re.search(r"\d{4}-\d{2}-\d{2}", query):
            return True

        if re.search(r"\d{2}:\d{2}:\d{2}", query):
            return True

        if any(level in query for level in ["ERROR", "WARN", "WARNING", "INFO", "DEBUG", "FATAL", "CRITICAL"]):
            return True

        if "Traceback" in query or "Exception" in query:
            return True

        return False

    def _looks_like_stack_trace(self, query: str) -> bool:
        """
        Detect stack traces.
        """

        stack_patterns = [
            "traceback (most recent call last)",
            "exception in thread",
            "at com.",
            "at org.",
            "at java.",
            "syntaxerror",
            "typeerror",
            "valueerror",
            "keyerror",
            "attributeerror",
            "modulenotfounderror",
            "importerror",
            "referenceerror",
            "runtimeerror",
            "panic:",
        ]

        query_lower = query.lower()

        if any(pattern in query_lower for pattern in stack_patterns):
            return True

        if re.search(r'File\s+"[^"]+",\s+line\s+\d+', query):
            return True

        if re.search(r"\w+\.\w+:\d+", query):
            return True

        return False

    def _contains_file_path(self, query: str, extensions: List[str]) -> bool:
        """
        Check if the query contains a path or filename with supported extension.
        """

        query_lower = query.lower()

        return any(ext in query_lower for ext in extensions)

    def _extract_file_path(self, query: str) -> Optional[str]:
        """
        Extract file path from query.
        """

        supported_exts = self.TEXT_FILE_EXTENSIONS + self.IMAGE_FILE_EXTENSIONS
        ext_pattern = "|".join(re.escape(ext.lstrip(".")) for ext in supported_exts)

        patterns = [
            rf'(?:file|path|log|image)[:\s]+["\']?(.+?\.(?:{ext_pattern}))["\']?$',
            rf'["\']([^"\']+\.(?:{ext_pattern}))["\']',
            rf'([A-Za-z]:[\\/][^\n\r]+?\.(?:{ext_pattern}))',
            rf'([/\\][^\n\r]+?\.(?:{ext_pattern}))',
            rf'([^\s]+?\.(?:{ext_pattern}))',
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)

            if match:
                return match.group(1).strip().strip('"').strip("'")

        return None

    def _extract_terminal_command(self, query: str) -> str:
        """
        Extract terminal command from command:/cmd: query.
        """

        text = str(query or "").strip()

        if ":" in text:
            return text.split(":", 1)[1].strip()

        return text

    def _extract_mcp_source_and_query(self, query: str) -> tuple[str, str]:
        """
        Extract MCP source and actual search query.
        """

        query = str(query or "").strip()
        query_lower = query.lower()

        if ":" in query and any(query_lower.startswith(prefix) for prefix in self.MCP_PREFIXES):
            prefix, value = query.split(":", 1)
            prefix = prefix.strip().lower()
            value = value.strip()

            if prefix in {"elastic", "elasticsearch", "es"}:
                return "elastic", value

            if prefix == "json":
                return "json", value

            if prefix in {"chromadb", "memory"}:
                return "chromadb", value

            return "auto", value

        if "elastic" in query_lower or "elasticsearch" in query_lower:
            return "elastic", query

        if "json" in query_lower:
            return "json", query

        if "memory" in query_lower or "chromadb" in query_lower or "chroma db" in query_lower:
            return "chromadb", query

        return "auto", query

    def _attach_content_to_extract_task(
            self,
            plan: Dict[str, Any],
            content: str,
    ) -> None:
        """
        Attach pasted content to extract stage.
        """

        for subtask in plan["subtasks"]:
            if subtask.get("action") == "extract":
                subtask["content"] = content
                subtask["source_type"] = "text"
                return

    def _attach_terminal_command_to_extract_task(
            self,
            plan: Dict[str, Any],
            command: str,
    ) -> None:
        """
        Attach terminal command to extract stage.
        """

        for subtask in plan["subtasks"]:
            if subtask.get("action") == "extract":
                subtask["command"] = command
                subtask["source_type"] = "terminal"
                return

    def _attach_file_path_to_extract_task(
            self,
            plan: Dict[str, Any],
            file_path: str,
    ) -> None:
        """
        Attach file path to extract stage.
        """

        for subtask in plan["subtasks"]:
            if subtask.get("action") == "extract":
                subtask["file_path"] = file_path

                if any(file_path.lower().endswith(ext) for ext in self.IMAGE_FILE_EXTENSIONS):
                    subtask["source_type"] = "image"
                else:
                    subtask["source_type"] = "file"

                return

    def _attach_mcp_to_extract_task(
            self,
            plan: Dict[str, Any],
            source: str,
            query: str,
    ) -> None:
        """
        Attach MCP retrieval details to extract stage.
        """

        for subtask in plan["subtasks"]:
            if subtask.get("action") == "extract":
                subtask["source_type"] = "mcp"
                subtask["mcp_source"] = source
                subtask["mcp_query"] = query
                return

    def get_pipeline_stages(self) -> List[str]:
        """
        Get all available pipeline stages.
        """

        return self.PIPELINE_STAGES.copy()