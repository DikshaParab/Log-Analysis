# a2a_agent_card.py

from config import ADK_BACKEND_HOST, ADK_BACKEND_PORT

LOG_ANALYSIS_AGENT_CARD = {
    "schema_version": "1.0",
    "agent_id": "log-analysis-agent",
    "name": "FASTag Log Analysis Agent",
    "description": (
        "A multi-agent system for end-to-end log analysis of FASTag API observability. "
        "Extracts, preprocesses, classifies, solves, debugs, validates, and memorizes "
        "log analysis results. Can be triggered by the Dispute Agent or directly by the user."
    ),
    "version": "1.0.0",
    "provider": {
        "name": "Log Analysis System",
        "url": f"http://{ADK_BACKEND_HOST}:{ADK_BACKEND_PORT}"
    },
    "url": f"http://{ADK_BACKEND_HOST}:{ADK_BACKEND_PORT}",
    "capabilities": {
        "streaming": False,
        "push_notifications": False,
        "state_management": False
    },

    "skills": [

        # ── 1. ORCHESTRATOR ───────────────────────────────────────────────
        {
            "skill_id": "orchestration",
            "agent_id": "orchestrator_v1",
            "name": "Pipeline Orchestration",
            "domain": "coordination",
            "description": (
                "Decomposes user queries into subtasks, discovers capable agents, "
                "coordinates the full pipeline, aggregates results, handles edge cases, "
                "detects loops, and requests human input when needed."
            ),
            "capabilities": [
                "decompose_user_query",
                "discover_capable_agents",
                "coordinate_agent_pipeline",
                "handle_out_of_scope_queries",
                "manage_execution_flow",
                "aggregate_results",
                "handle_edge_cases",
                "request_human_input",
                "detect_loops"
            ],
            "limitations": [
                "Cannot perform specialized agent tasks directly",
                "Cannot generate log analyses",
                "Cannot debug code",
                "Cannot access external systems",
                "Maximum 3 retry attempts per task"
            ],
            "preconditions": ["agents_registered", "communication_bus_active"],
            "confidence_threshold": 0.5
        },

        # ── 2. EXTRACTOR ──────────────────────────────────────────────────
        {
            "skill_id": "log-extraction",
            "agent_id": "extractor_v1",
            "name": "Multi-Source Log Extraction",
            "domain": "data_extraction",
            "description": (
                "Extracts raw logs from files (text, JSON, CSV, XML, syslog, Apache), "
                "images via OCR, terminal output, and pasted text."
            ),
            "capabilities": [
                "extract_from_text_file",
                "extract_from_log_file",
                "extract_from_json",
                "extract_from_csv",
                "extract_from_xml",
                "extract_from_image",
                "extract_from_terminal",
                "extract_from_syslog",
                "extract_from_apache_log",
                "extract_from_pasted_text"
            ],
            "limitations": [
                "Cannot handle proprietary binary formats",
                "Cannot fix corrupted images",
                "Cannot extract from encrypted files",
                "Cannot handle password-protected archives",
                "MAX_FILE_SIZE: 100MB",
                "SUPPORTED_IMAGE_FORMATS: png, jpg, jpeg, bmp, tiff"
            ],
            "preconditions": ["source_path_exists", "source_format_supported"],
            "confidence_threshold": 0.7
        },

        # ── 3. PREPROCESSOR ───────────────────────────────────────────────
        {
            "skill_id": "log-preprocessing",
            "agent_id": "preprocessor_v1",
            "name": "Log Cleaning & Structuring",
            "domain": "log_processing",
            "description": (
                "Cleans, parses, normalizes, and structures raw logs. "
                "Handles timestamp normalization, IP normalization, noise removal, "
                "format detection, and chunking of large inputs."
            ),
            "capabilities": [
                "clean_logs",
                "remove_noise",
                "parse_logs",
                "normalize_timestamps",
                "normalize_ip_addresses",
                "chunk_large_inputs",
                "structure_unstructured_logs",
                "detect_log_format"
            ],
            "limitations": [
                "Cannot interpret log semantics",
                "Cannot classify error types",
                "Cannot generate solutions",
                "MAX_CHUNK_SIZE: 4000 tokens",
                "May lose cross-chunk context"
            ],
            "preconditions": ["raw_logs_present"],
            "confidence_threshold": 0.6
        },

        # ── 4. ANALYZER ───────────────────────────────────────────────────
        {
            "skill_id": "log-analysis",
            "agent_id": "analyzer_v1",
            "name": "Log Classification & Intent Detection",
            "domain": "log_analysis",
            "description": (
                "Classifies log types, detects user intent, scores confidence, "
                "identifies severity levels, and detects recurring patterns in logs."
            ),
            "capabilities": [
                "classify_logs",
                "detect_intent",
                "confidence_scoring",
                "identify_severity",
                "detect_patterns"
            ],
            "limitations": [
                "Cannot generate fixes",
                "Cannot debug code",
                "Cannot access external data"
            ],
            "preconditions": ["clean_logs_present"],
            "confidence_threshold": 0.6
        },

        # ── 5. SOLVER ─────────────────────────────────────────────────────
        {
            "skill_id": "problem-solving",
            "agent_id": "solver_v1",
            "name": "Root Cause Analysis & Fix Generation",
            "domain": "problem_solving",
            "description": (
                "Performs root cause analysis, generates fix suggestions, explains errors, "
                "identifies error patterns, and provides troubleshooting steps and prevention measures. "
                "Key agent for FASTag API observability — determines whether a specific API "
                "is failing or degraded based on log patterns."
            ),
            "capabilities": [
                "root_cause_analysis",
                "generate_fix_suggestions",
                "explain_errors",
                "identify_error_patterns",
                "suggest_prevention_measures",
                "analyze_log_patterns",
                "provide_troubleshooting_steps"
            ],
            "limitations": [
                "Cannot execute fixes on production systems",
                "Cannot modify code directly",
                "Cannot access external knowledge bases",
                "May not have context for proprietary systems",
                "Requires human verification for critical fixes"
            ],
            "preconditions": ["log_analysis_complete", "log_type_identified"],
            "confidence_threshold": 0.6
        },

        # ── 6. DEBUGGER ───────────────────────────────────────────────────
        {
            "skill_id": "code-debugging",
            "agent_id": "debugger_v1",
            "name": "Stack Trace Parsing & Patch Generation",
            "domain": "code_analysis",
            "description": (
                "Parses stack traces, identifies error locations, analyzes code context, "
                "generates code patches, detects anti-patterns, and supports multi-language debugging."
            ),
            "capabilities": [
                "parse_stack_trace",
                "identify_error_location",
                "extract_error_context",
                "analyze_code_context",
                "generate_code_patch",
                "validate_patch_syntax",
                "explain_code_changes",
                "detect_anti_patterns",
                "proactive_code_analysis",
                "multi_language_debugging",
                "retry_patch_generation"
            ],
            "limitations": [
                "Cannot execute patches or run tests",
                "Cannot access files on disk — source must be provided in the message",
                "Cannot analyze binary or compiled code",
                "Patch quality depends on LLM model quality and source code availability",
                "MAX_CODE_SIZE: 10000 lines (3000 chars sent to LLM due to context window)"
            ],
            "preconditions": ["stack_trace_or_source_code_present"],
            "confidence_threshold": 0.5
        },

        # ── 7. CRITIC ─────────────────────────────────────────────────────
        {
            "skill_id": "quality-assurance",
            "agent_id": "critic_v1",
            "name": "Solution Validation & Safety Audit",
            "domain": "quality_assurance",
            "description": (
                "Validates generated solutions for quality, detects hallucinations, "
                "checks factual consistency, validates logical coherence, assesses completeness, "
                "performs safety audits, and provides retry feedback."
            ),
            "capabilities": [
                "validate_solution_quality",
                "detect_hallucinations",
                "check_factual_consistency",
                "validate_logical_coherence",
                "assess_completeness",
                "safety_audit",
                "confidence_scoring",
                "provide_feedback_for_retry"
            ],
            "limitations": [
                "Cannot validate against external ground truth",
                "Cannot execute solutions to test them",
                "May not catch all edge cases",
                "Requires sufficient context for validation"
            ],
            "preconditions": ["solution_generated", "original_logs_available"],
            "confidence_threshold": 0.5
        },

        # ── 8. MEMORY ─────────────────────────────────────────────────────
        {
            "skill_id": "knowledge-management",
            "agent_id": "memory_v1",
            "name": "Log Analysis Memory & Retrieval",
            "domain": "knowledge_management",
            "description": (
                "Stores log analysis results, retrieves similar past cases, "
                "searches by error pattern, indexes log entries, and provides "
                "context from past analyses to improve current results."
            ),
            "capabilities": [
                "store_log_analysis",
                "retrieve_similar_cases",
                "search_by_error_pattern",
                "retrieve_past_solutions",
                "index_log_entries",
                "find_related_errors",
                "provide_context_for_retry"
            ],
            "limitations": [
                "Cannot generate new solutions",
                "Limited to stored data",
                "Storage capacity depends on ChromaDB",
                "May not find exact matches for unique errors"
            ],
            "preconditions": [],
            "confidence_threshold": 0.4
        }
    ],

    "primary_endpoint": f"http://{ADK_BACKEND_HOST}:{ADK_BACKEND_PORT}/a2a/analyze",
    "agent_card_endpoint": f"http://{ADK_BACKEND_HOST}:{ADK_BACKEND_PORT}/.well-known/agent.json",
    "authentication": {
        "schemes": ["none"]
    }
}