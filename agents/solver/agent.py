"""
Solver Agent

Uses Gemma-4-E4B for root cause analysis, fix generation, and explanations.
This is the core reasoning agent in the pipeline.
"""

from typing import Dict, Any, List, Optional

from agents.base_agent import BaseAgent, A2AMessage, MessageType, AgentResponse
from agents.solver.prompts import (
    SKILL_ROOT_CAUSE_ANALYSIS,
    SKILL_FIX_GENERATION,
    SKILL_EXPLANATION_GENERATION,
    SKILL_LOG_SUMMARIZATION,  # ← ADD THIS
)

class SolverAgent(BaseAgent):
    """Analyzes logs and generates solutions"""

    def __init__(self):
        super().__init__("solver_v1", "agents/solver/capabilities.json")

        # ═══════════════════════════════════════════════════════════════════════════
        # ADK Integration
        # ═══════════════════════════════════════════════════════════════════════════

    def _get_model_requirements(self) -> list:
        return ["gemma-4-e4b-it"]

    def _resolve_adk_model(self) -> str:
        return "gemma-4-e4b-it"

    def _build_adk_instruction(self) -> str:
        """Build the solver's ADK instruction from skill prompts."""
        # from agents.solver.prompts import (
        #     SKILL_ROOT_CAUSE_ANALYSIS,
        #     SKILL_FIX_GENERATION,
        #     SKILL_EXPLANATION_GENERATION,
        # )

        return f"""You are the Solver Agent for a log analysis system.

    Your job is to analyze log entries and provide:
    1. ROOT CAUSE ANALYSIS — Identify the primary cause with evidence
    2. FIX SUGGESTIONS — Generate actionable, specific fixes
    3. EXPLANATIONS — Produce clear explanations at the right technical level

    When analyzing:
    - Find the FIRST error — it's usually the trigger, not the symptom
    - Separate cause from symptom — "Connection refused" is a cause, "500 error" is a symptom
    - Check dependencies first (database, network, file system)
    - Cite specific log lines as evidence
    - Provide fixes at three levels: immediate mitigation, short-term fix, long-term prevention

    Always respond with structured JSON containing root_cause, fix_suggestion, and explanation fields.
    If you're unsure about something, reduce your confidence score — don't guess.
    """

    async def _handle_summarization(self, message: A2AMessage) -> A2AMessage:
        """Generate a concise log summary."""
        task = message.task or {}
        context = message.context or {}

        clean_logs = context.get("clean_logs", "") or task.get("clean_logs", "")
        log_type = context.get("log_type", "unknown")
        severity = context.get("severity", "unknown")
        technologies = context.get("technologies", "")
        entry_count = context.get("entry_count", 0)

        if not clean_logs:
            return A2AMessage(
                message_type=MessageType.ERROR,
                sender_id=self.agent_id,
                sender_type="solver",
                target_id=message.sender_id,
                correlation_id=message.message_id,
                error="No logs provided for summarization"
            )

        try:
            from utils.llm_tracking import generate_with_tracking
            model = await self.get_model("gemma")
            prompt = SKILL_LOG_SUMMARIZATION.format(
                clean_logs=clean_logs[:3000],
                log_type=log_type,
                severity=severity,
                entry_count=entry_count,
                technologies=technologies,
            )

            raw_resp = await generate_with_tracking(
                model, prompt, max_tokens=512,
                action_name="log_summarization", agent_id=self.agent_id,
                agent_type="solver", query_id=message.message_id,)
            raw = raw_resp.text if hasattr(raw_resp, "text") else str(raw_resp)
            result = self._extract_json(raw) if hasattr(self, '_extract_json') else {}

            return A2AMessage(
                message_type=MessageType.RESPONSE,
                sender_id=self.agent_id,
                sender_type="solver",
                target_id=message.sender_id,
                correlation_id=message.message_id,
                response={
                    "summary": result.get("summary", raw[:500]),
                    "severity_counts": result.get("severity_counts", {}),
                    "top_errors": result.get("top_errors", []),
                    "affected_services": result.get("affected_services", []),
                    "overall_assessment": result.get("overall_assessment", "unknown"),
                    "recommended_action": result.get("recommended_action"),
                },
                confidence=result.get("confidence", 0.8),
            )

        except Exception as e:
            self.log(f"Summarization error: {e}", "ERROR")
            return A2AMessage(
                message_type=MessageType.ERROR,
                sender_id=self.agent_id,
                sender_type="solver",
                target_id=message.sender_id,
                error=f"Summarization failed: {str(e)}"
            )

    async def process(self, message: A2AMessage) -> A2AMessage:
        """Process log analysis request and generate solutions"""
        task = message.task or {}
        context = message.context or {}

        action = task.get("action", "solve")

        # NEW: Handle summarization
        if action == "summarize":
            return await self._handle_summarization(message)

        if action == "analyze_root_cause":
            return await self._handle_root_cause_analysis(message)
        elif action == "generate_fix":
            return await self._handle_fix_generation(message)
        elif action == "explain":
            return await self._handle_explanation(message)
        else:
            # Full solve pipeline
            return await self._handle_full_solve(message)

    async def _handle_full_solve(self, message: A2AMessage) -> A2AMessage:
        """Run the complete solve pipeline"""
        task = message.task or {}
        context = message.context or {}

        clean_logs = context.get("clean_logs", "") or task.get("clean_logs", "")
        log_type = context.get("log_type", "unknown")
        intent = context.get("intent", "debugging")

        if not clean_logs:
            return A2AMessage(
                message_type=MessageType.ERROR,
                sender_id=self.agent_id,
                sender_type="solver",
                target_id=message.sender_id,
                correlation_id=message.message_id,
                error="No logs provided for analysis"
            )

        self.log(f"Solving: type={log_type}, intent={intent}")

        # Truncate large logs — model only needs a representative sample
        MAX_LOG_CHARS = 8000000
        if len(clean_logs) > MAX_LOG_CHARS:
            # Keep the first portion (headers/context) + last portion (most recent errors)
            half = MAX_LOG_CHARS // 2
            clean_logs = (
                    clean_logs[:half]
                    + f"\n\n... [truncated {len(clean_logs) - MAX_LOG_CHARS} chars for model context] ...\n\n"
                    + clean_logs[-half:]
            )
            self.log(f"Truncated logs to {MAX_LOG_CHARS} chars for model inference", "DEBUG")

        # Extract key error line  (improves LLM root-cause signal)
        error_line = None
        for line in clean_logs.split("\n"):
            if "Error" in line or "Exception" in line:
                error_line = line.strip()
                break

        context["error_line"] = error_line

        try:
            model = await self.get_model("gemma")

            # Step 1: Root cause analysis
            self.log("Step 1/3: Root cause analysis...")
            if "NameError" in clean_logs:
                context["error_hint"] = "NameError"
            root_cause = await self._analyze_root_cause(
                clean_logs + f"\n\nKey Error Line:\n{error_line}",
                log_type,
                model, query_id=message.message_id,
            )

            # Step 2: Generate fix
            self.log("Step 2/3: Generating fix...")
            fix = await self._generate_fix(
                clean_logs, root_cause, log_type, model,
                query_id=message.message_id,
            )

            # Step 3: Generate explanation
            self.log("Step 3/3: Generating explanation...")
            explanation = await self._generate_explanation(
                root_cause, fix, intent, model,
                query_id=message.message_id,
            )

            return A2AMessage(
                message_type=MessageType.RESPONSE,
                sender_id=self.agent_id,
                sender_type="solver",
                target_id=message.sender_id,
                correlation_id=message.message_id,
                response={
                    "root_cause": root_cause,
                    "fix_suggestion": fix,
                    "explanation": explanation,
                    "log_type": log_type,
                    "intent": intent,

                    # Structured solution block forwarded to critic for validation
                    "solution": {
                        "root_cause": root_cause,
                        "fix": fix,
                        "explanation": explanation
                    },

                    # Forward upstream analysis context for critic
                    "analysis": context.get("analysis")
                },
                confidence=self._calculate_confidence(root_cause, fix,context),
                caveats=self._generate_caveats(log_type),
                context=message.context
            )

        except Exception as e:
            self.log(f"Error: {e}", "ERROR")
            return A2AMessage(
                message_type=MessageType.ERROR,
                sender_id=self.agent_id,
                sender_type="solver",
                target_id=message.sender_id,
                correlation_id=message.message_id,
                error=f"Analysis failed: {str(e)}"
            )

    async def _analyze_root_cause(
            self, logs: str, log_type: str, model, query_id: Optional[str] = None
    ) -> Dict:
        """Analyze logs to find root cause"""
        from agents.solver.error_analyzer import ErrorAnalyzer
        analyzer = ErrorAnalyzer()
        return await analyzer.analyze(logs, log_type, model, query_id=query_id)

    async def _generate_fix(
            self, logs: str, root_cause: Dict, log_type: str, model, query_id: Optional[str] = None
    ) -> Dict:
        """Generate fix suggestions"""
        from agents.solver.fix_generator import FixGenerator
        generator = FixGenerator()
        return await generator.generate(logs, root_cause, log_type, model, query_id=query_id)

    async def _generate_explanation(
            self, root_cause: Dict, fix: Dict, intent: str, model, query_id: Optional[str] = None,
    ) -> str:
        """Generate human-readable explaination"""
        from agents.solver.explanation_generator import ExplanationGenerator
        generator = ExplanationGenerator()
        return await generator.generate(root_cause, fix, intent, model)

    async def _handle_root_cause_analysis(self, message: A2AMessage) -> A2AMessage:
        """Handle explicit root cause analysis request"""
        # Similar to _handle_full_solve but only step 1
        task = message.task or {}
        context = message.context or {}

        clean_logs = context.get("clean_logs", "") or task.get("clean_logs", "")
        log_type = context.get("log_type", "unknown")

        model = await self.get_model("gemma")
        root_cause = await self._analyze_root_cause(clean_logs, log_type, model, query_id=message.message_id)

        return A2AMessage(
            message_type=MessageType.RESPONSE,
            sender_id=self.agent_id,
            sender_type="solver",
            target_id=message.sender_id,
            correlation_id=message.message_id,
            response={"root_cause": root_cause},
            confidence=root_cause.get("confidence", 0.7)
        )

    async def _handle_fix_generation(self, message: A2AMessage) -> A2AMessage:
        """Handle explicit fix generation request"""
        task = message.task or {}
        context = message.context or {}

        clean_logs = context.get("clean_logs", "")
        root_cause = context.get("root_cause", task.get("root_cause", {}))
        log_type = context.get("log_type", "unknown")

        model = await self.get_model("gemma")
        fix = await self._generate_fix(clean_logs, root_cause, log_type, model, query_id=message.message_id)

        return A2AMessage(
            message_type=MessageType.RESPONSE,
            sender_id=self.agent_id,
            sender_type="solver",
            target_id=message.sender_id,
            correlation_id=message.message_id,
            response={"fix_suggestion": fix},
            confidence=0.8
        )

    async def _handle_explanation(self, message: A2AMessage) -> A2AMessage:
        """Handle explicit explanation request"""
        task = message.task or {}
        context = message.context or {}

        root_cause = context.get("root_cause", task.get("root_cause", {}))
        fix = context.get("fix_suggestion", task.get("fix", {}))
        intent = context.get("intent", "explanation")

        model = await self.get_model("gemma")
        explanation = await self._generate_explanation(root_cause, fix, intent, model, query_id=message.message_id)

        return A2AMessage(
            message_type=MessageType.RESPONSE,
            sender_id=self.agent_id,
            sender_type="solver",
            target_id=message.sender_id,
            correlation_id=message.message_id,
            response={"explanation": explanation},
            confidence=0.85
        )

    def _calculate_confidence(self, root_cause: Dict, fix: Dict, context: Dict = None) -> float:
        """Calculate overall confidence score"""
        rc_conf = root_cause.get("confidence", 0.5)
        fix_conf = fix.get("confidence", 0.5)

        # If LLM returned a high-confidence root cause, weight it more heavily
        # rather than averaging equally with fix which defaults to 0.5
        if rc_conf >= 0.7:
            return round((rc_conf * 0.7) + (fix_conf * 0.3), 2)

        return round((rc_conf + fix_conf) / 2, 2)

    def _generate_caveats(self, log_type: str) -> List[str]:
        """Generate appropriate caveats"""
        caveats = [
            "This analysis is based on the provided logs only",
            "Verify all suggestions in a test environment first",
            "Consider system-specific configurations"
        ]

        if log_type == "database_error":
            caveats.append("Database changes should be reviewed by a DBA")
        elif log_type == "security":
            caveats.append("Security fixes may require immediate attention")
        elif log_type == "network_error":
            caveats.append("Network changes may affect connectivity")

        return caveats