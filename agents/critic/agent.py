"""
Critic Agent

Uses Gemma-4-E4B to validate solutions, detect hallucinations,
and ensure output quality. Acts as a safety gate before
presenting results to the user.
"""

from typing import Dict, Any, List

from agents.base_agent import BaseAgent, A2AMessage, MessageType


class CriticAgent(BaseAgent):
    """Validates solutions and ensures output quality"""

    def __init__(self):
        super().__init__("critic_v1", "agents/critic/capabilities.json")

        # ═══════════════════════════════════════════════════════════════════════════
        # ADK Integration
        # ═══════════════════════════════════════════════════════════════════════════

    def _get_model_requirements(self) -> list:
        return ["gemma-4-e4b-it"]

    def _resolve_adk_model(self) -> str:
        return "gemma-4-e4b-it"

    def _build_adk_instruction(self) -> str:
        """Build the critic's ADK instruction from skill prompts."""
        return """You are the Critic Agent for a log analysis system.

    Your job is to validate solutions produced by other agents. You check:

    1. FACTUAL CONSISTENCY — Does every claim match the log evidence?
       - No invented errors, components, timelines, or metrics
       - Every claim must be traceable to a specific log line

    2. LOGICAL COHERENCE — Does the reasoning make sense?
       - Cause → effect chain must be valid
       - No post-hoc fallacies ("A happened before B, so A caused B")
       - Alternative explanations considered

    3. COMPLETENESS — Is everything addressed?
       - Root cause identified with evidence
       - Fix suggested at multiple levels
       - Prevention recommended
       - Impact assessed

    4. SAFETY — Could the fix make things worse?
       - No data loss risk
       - No security weakening
       - Rollback plan exists
       - Appropriate approvals noted

    5. HALLUCINATION DETECTION — Is anything fabricated?
       - Flag unsupported claims
       - Flag invented metrics/numbers
       - Flag overconfident statements with thin evidence

    If validation FAILS (confidence < 0.5), provide specific retry feedback
    so the solver can improve on the next attempt.

    Respond with: validation_passed, confidence, checks, issues, suggestions,
    retry_feedback (if needed)
    """

    async def process(self, message: A2AMessage) -> A2AMessage:
        """Validate a solution against quality criteria"""
        task = message.task or {}
        context = message.context or {}

        solution = context.get("solution", task.get("solution", {}))
        original_logs = (
                context.get("raw_logs") or
                context.get("clean_logs") or
                task.get("original_logs", "")
        )

        if not solution:
            return A2AMessage(
                message_type=MessageType.ERROR,
                sender_id=self.agent_id,
                sender_type="critic",
                target_id=message.sender_id,
                correlation_id=message.message_id,
                error="No solution provided for validation"
            )

        self.log("Starting solution validation...")

        try:
            model = await self.get_model("gemma")

            # Run validation checks
            validation_results = await self._validate(solution, original_logs, model)

            passed = validation_results.get("passed", False)
            confidence = validation_results.get("overall_confidence", 0.0)

            # Allow partial success: treat high-confidence near-passes as passed
            if not passed and confidence > 0.8:
                passed = True

            self.log(f"Validation complete: {'PASSED' if passed else 'FAILED'} "
                     f"(confidence: {confidence:.2f})")

            return A2AMessage(
                message_type=MessageType.RESPONSE,
                sender_id=self.agent_id,
                sender_type="critic",
                target_id=message.sender_id,
                correlation_id=message.message_id,
                response={
                    "validation_passed": passed,
                    "confidence": confidence,
                    "checks": validation_results.get("checks", {}),
                    "issues": validation_results.get("issues", []),
                    "suggestions": validation_results.get("suggestions", []),
                    "requires_retry": not passed and validation_results.get("retry_recommended", True),
                    "retry_feedback": validation_results.get("retry_feedback", "")
                },
                confidence=confidence,
                context=message.context
            )

        except Exception as e:
            self.log(f"Error: {e}", "ERROR")
            return A2AMessage(
                message_type=MessageType.ERROR,
                sender_id=self.agent_id,
                sender_type="critic",
                target_id=message.sender_id,
                correlation_id=message.message_id,
                error=f"Validation failed: {str(e)}"
            )

    async def _validate(
            self, solution: Dict, original_logs: str, model
    ) -> Dict:
        """Run all validation checks"""
        from agents.critic.evaluator import SolutionEvaluator
        from agents.critic.safety_checker import SafetyChecker

        evaluator = SolutionEvaluator()
        safety_checker = SafetyChecker()

        checks = {}
        issues = []
        suggestions = []

        # Check 1: Factual consistency
        self.log("Check 1/5: Factual consistency...")
        factual = await evaluator.check_factual_consistency(
            solution, original_logs, model
        )
        checks["factual_consistency"] = factual
        if not factual.get("passed"):
            issues.extend(factual.get("issues", []))

        # Check 2: Logical coherence
        self.log("Check 2/5: Logical coherence...")
        logical = await evaluator.check_logical_coherence(solution, model)
        checks["logical_coherence"] = logical
        if not logical.get("passed"):
            issues.extend(logical.get("issues", []))

        # Check 3: Completeness
        self.log("Check 3/5: Completeness...")
        completeness = await evaluator.check_completeness(solution, model)
        checks["completeness"] = completeness
        if not completeness.get("passed"):
            issues.extend(completeness.get("issues", []))
            suggestions.extend(completeness.get("suggestions", []))

        # Check 4: Safety
        self.log("Check 4/5: Safety audit...")
        safety = await safety_checker.audit(solution, model)
        checks["safety"] = safety
        if not safety.get("passed"):
            issues.extend(safety.get("issues", []))

        # Check 5: Hallucination detection
        self.log("Check 5/5: Hallucination detection...")
        hallucination = await evaluator.detect_hallucinations(
            solution, original_logs, model
        )
        checks["hallucination"] = hallucination
        if hallucination.get("hallucinations_detected"):
            issues.extend(hallucination.get("issues", []))

        # Calculate overall
        all_passed = all(c.get("passed", False) for c in checks.values())

        # Weighted average: factual_consistency and hallucination checks rely on
        # substring/regex matching against raw log text and are more prone to
        # false positives than completeness/logical_coherence/safety, which check
        # structural properties of the solution itself. Weight them down so a
        # single heuristic false positive doesn't dominate the overall score.
        check_weights = {
            "factual_consistency": 0.75,
            "logical_coherence": 1.0,
            "completeness": 1.0,
            "safety": 1.0,
            "hallucination": 0.75,
        }
        weighted_sum = 0.0
        total_weight = 0.0
        for name, c in checks.items():
            w = check_weights.get(name, 1.0)
            weighted_sum += c.get("confidence", 0.5) * w
            total_weight += w
        overall_confidence = (weighted_sum / total_weight) if total_weight else 0.5

        retry_recommended = not all_passed and overall_confidence < 0.6

        return {
            "passed": all_passed,
            "overall_confidence": round(overall_confidence, 2),
            "checks": checks,
            "issues": issues,
            "suggestions": suggestions,
            "retry_recommended": retry_recommended,
            "retry_feedback": self._build_retry_feedback(issues, suggestions) if retry_recommended else ""
        }

    def _build_retry_feedback(self, issues: List[str], suggestions: List[str]) -> str:
        """Build feedback for retry"""
        feedback = "Please address the following issues:\n"
        for issue in issues[:5]:
            feedback += f"- {issue}\n"

        if suggestions:
            feedback += "\nSuggestions for improvement:\n"
            for suggestion in suggestions[:5]:
                feedback += f"- {suggestion}\n"

        return feedback