from agents.adk.tools.pipeline_tool import full_pipeline
from agents.adk.tools.server_tool import call_adk_server
from agents.adk.tools.extractor_tools import extract_file, extract_text, ocr_image, run_terminal
from agents.adk.tools.preprocessor_tool import preprocess_logs, filter_logs
from agents.adk.tools.analyzer_tool import analyze_logs
from agents.adk.tools.solver_tool import solve_error, explain_error, summarize_logs
from agents.adk.tools.debugger_tool import debug_trace
from agents.adk.tools.critic_tool import validate_solution
from agents.adk.tools.memory_tool import search_memory, store_analysis, trend_analysis
from agents.adk.tools.elastic_mcp_tool import (
    es_health_mcp, es_list_indices_mcp, es_search_mcp,
    es_recent_errors_mcp, es_search_dsl_mcp, es_get_mapping_mcp,
)

ALL_TOOLS = [
    full_pipeline, call_adk_server,
    extract_file, extract_text, ocr_image, run_terminal,
    preprocess_logs, filter_logs,
    analyze_logs,
    solve_error, explain_error, summarize_logs,
    debug_trace,
    validate_solution,
    search_memory, store_analysis, trend_analysis,
    es_health_mcp, es_list_indices_mcp, es_search_mcp,
    es_recent_errors_mcp, es_search_dsl_mcp, es_get_mapping_mcp,
]