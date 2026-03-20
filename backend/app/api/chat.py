"""
Chat API endpoints for Talk to Data functionality
"""
import logging
import re
import os
import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.orm import Session
from app.core.database import get_db, get_kb_db
from app.core.config import settings
from app.services.memory_service import get_memory_service, MemoryService
from app.services.llm_cache import get_llm_cache

# Setup dedicated logger for SQL validation debugging
_log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'logs')
os.makedirs(_log_dir, exist_ok=True)

_log_file = os.path.join(_log_dir, f'sql_validator_debug_{datetime.now().strftime("%Y%m%d")}.log')
_validator_file_handler = logging.FileHandler(_log_file, mode='a', encoding='utf-8')
_validator_file_handler.setLevel(logging.DEBUG)

_formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
_validator_file_handler.setFormatter(_formatter)

# Create validator logger
_validator_logger = logging.getLogger('sql_validator_debug')
_validator_logger.setLevel(logging.DEBUG)
_validator_logger.handlers.clear()  # Remove existing handlers
_validator_logger.addHandler(_validator_file_handler)
if settings.DEBUG:
    _validator_logger.addHandler(logging.StreamHandler())

_logger = logging.getLogger(__name__)


def _mask_sql_for_log(sql: str) -> str:
    """Mask string literals in SQL before writing to logs (prevents PII leakage)."""
    if not sql or not settings.DATA_MASKING_ENABLED:
        return sql or ""
    from app.services.data_masking_service import get_masking_service
    return get_masking_service().mask_sql_literals(sql)


def _get_biu_spoc_message() -> str:
    """Generate BIU SPOC contact message for column/field errors"""
    return (
        f"\n\n📞 **Need Custom Query Support?**\n"
        f"If the requested column or field is not available in the current database schema, "
        f"please reach out to our BIU (Business Intelligence Unit) team to build a custom query:\n\n"
        f"**Contact Details:**\n"
        f"- **SPOC:** {settings.BIU_SPOC_NAME}\n"
        f"- **Email:** {settings.BIU_SPOC_EMAIL}\n"
        f"- **Phone:** {settings.BIU_SPOC_PHONE} ({settings.BIU_SPOC_EXTENSION})\n\n"
        f"The BIU team can help you create custom queries with the specific fields you need."
    )


# SQL keywords and short aliases to exclude from semantic mismatch column extraction
_SQL_KEYWORDS = {
    "SELECT", "FROM", "WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "CROSS",
    "FULL", "ON", "AND", "OR", "NOT", "IN", "IS", "NULL", "AS", "BY", "GROUP",
    "ORDER", "HAVING", "BETWEEN", "LIKE", "EXISTS", "CASE", "WHEN", "THEN", "ELSE",
    "END", "DISTINCT", "TOP", "ASC", "DESC", "WITH", "UNION", "ALL", "SET",
    "COUNT", "SUM", "AVG", "MIN", "MAX", "CAST", "CONVERT", "ISNULL", "COALESCE",
    "OVER", "PARTITION", "ROW_NUMBER", "RANK", "DENSE_RANK", "LAG", "LEAD",
    "ROWS", "RANGE", "UNBOUNDED", "PRECEDING", "FOLLOWING", "CURRENT", "ROW",
    "INTO", "VALUES", "UPDATE", "DELETE", "INSERT", "CREATE", "ALTER", "DROP",
    "TABLE", "INDEX", "VIEW", "TRIGGER", "FUNCTION", "PROCEDURE",
    "BEGIN", "COMMIT", "ROLLBACK", "DECLARE", "EXEC", "EXECUTE",
    "IF", "WHILE", "RETURN", "PRINT", "GO", "USE",
    "DBO",  # schema prefix
}


def _extract_meaningful_sql_columns(sql: str) -> str:
    """
    Extract only meaningful table and column names from SQL, excluding SQL keywords,
    string literals, numeric literals, and short aliases.
    Returns a comma-separated string of unique identifiers.
    """
    import re
    # Strip string literals (both single-quoted values like 'Kolkata Park Street')
    sql_clean = re.sub(r"'[^']*'", "", sql)
    # Strip numeric literals
    sql_clean = re.sub(r"\b\d+\.?\d*\b", "", sql_clean)

    token_pattern = r'\b([A-Z_][A-Z0-9_]*)\b'
    tokens = re.findall(token_pattern, sql_clean.upper())

    meaningful = set()
    for token in tokens:
        # Skip SQL keywords
        if token in _SQL_KEYWORDS:
            continue
        # Skip very short tokens (1-2 chars are almost always aliases like LA, B, P)
        if len(token) <= 2:
            continue
        meaningful.add(token)

    return ', '.join(sorted(meaningful))


def _check_semantic_mismatch(original_question: str, corrected_sql: str) -> bool:
    """
    Use LLM to check if the corrected SQL uses columns that don't semantically match the user's question.
    Returns True if there's a semantic mismatch (should show BIU SPOC message).
    
    This is generic and works for any domain - uses LLM to understand semantic meaning.
    """
    try:
        from app.core.llm_factory import get_llm
        from langchain_core.messages import HumanMessage, SystemMessage
        
        # Extract only meaningful column/table names (no SQL keywords, no aliases, no literals)
        sql_columns_str = _extract_meaningful_sql_columns(corrected_sql)
        
        if not sql_columns_str:
            return False
        
        # Initialize LLM using factory
        llm = get_llm(temperature=0.0)
        
        from app.services.prompt_loader import get_prompt_loader
        prompt_loader = get_prompt_loader()
        
        system_prompt = prompt_loader.get_prompt("semantic_analysis", "system_prompt")
        
        user_prompt = prompt_loader.get_prompt(
            "semantic_analysis",
            "user_prompt_template",
            original_question=original_question,
            sql_columns_str=sql_columns_str
        )
        
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])
        
        answer = response.content.strip().upper() if hasattr(response, 'content') else str(response).strip().upper()
        
        # Check if LLM detected a mismatch
        is_mismatch = answer.startswith('NO')
        
        if is_mismatch:
            _logger.warning(f"⚠️ Semantic mismatch detected by LLM: Question asks for '{original_question}' but SQL uses columns: {sql_columns_str}")
        else:
            _logger.info(f"✅ Semantic check passed. Columns: {sql_columns_str}")
        
        return is_mismatch
        
    except Exception as e:
        _logger.warning(f"⚠️ Could not check semantic mismatch using LLM: {e}. Assuming no mismatch.")
        # If LLM check fails, don't block - assume no mismatch
        return False


def _simplify_query_remove_unnecessary_join(sql: str, question: str) -> Optional[str]:
    """
    Simplify SQL by removing unnecessary joins when a table already has the needed columns.
    Generic - works for any tables, not hardcoded to specific table names.
    """
    sql_upper = sql.upper()
    
    # Extract tables from SQL
    from app.services.schema_helper import get_tables_from_sql
    tables = get_tables_from_sql(sql)
    
    # Only simplify if query has a JOIN (2+ tables)
    if len(tables) < 2:
        return None
    
    # Check if query returns 0 rows and has a JOIN - might be unnecessary join
    # This is a generic check - we'll let the validator/LLM handle specific cases
    if "JOIN" in sql_upper:
            _logger.info("Attempting to simplify query by removing unnecessary join...")
            
            # Extract SELECT columns
            select_match = re.search(r"SELECT\s+(.+?)\s+FROM", sql, re.IGNORECASE | re.DOTALL)
            if not select_match:
                return None
            
            # Get the first table (main table) from FROM clause
            from_match = re.search(r"FROM\s+(\w+)(?:\s+\w+)?", sql, re.IGNORECASE)
            if not from_match:
                return None
            
            main_table = from_match.group(1)
            
            select_clause = select_match.group(1)
            # Extract columns, keeping only those from main table
            select_cols = re.split(r",", select_clause)
            simplified_select = []
            for col in select_cols:
                col = col.strip()
                # Keep columns that don't reference joined tables (no table prefix or main table prefix)
                if not re.search(r"\w+\.", col, re.IGNORECASE) or re.search(rf"\b{main_table}\.", col, re.IGNORECASE):
                    # Remove table prefix if present
                    col = re.sub(rf"\b{main_table}\.", "", col, flags=re.IGNORECASE)
                    simplified_select.append(col)
            
            if not simplified_select:
                return None
            
            # Build simplified SQL using main table
            simplified_sql = f"SELECT {', '.join(simplified_select)} FROM {main_table}"
            
            # Extract WHERE conditions
            where_match = re.search(r"WHERE\s+(.+?)(?:\s+ORDER\s+BY|\s*$)", sql, re.IGNORECASE | re.DOTALL)
            if where_match:
                where_clause = where_match.group(1)
                
                # Split conditions by AND/OR
                conditions = re.split(r"\s+AND\s+", where_clause, flags=re.IGNORECASE)
                simplified_conditions = []
                for condition in conditions:
                    condition = condition.strip()
                    # Keep conditions that reference main table or have no table prefix
                    if not re.search(r"\w+\.", condition, re.IGNORECASE) or re.search(rf"\b{main_table}\.", condition, re.IGNORECASE):
                        # Remove table prefix if present
                        condition = re.sub(rf"\b{main_table}\.", "", condition, flags=re.IGNORECASE)
                        simplified_conditions.append(condition)
                
                if simplified_conditions:
                    simplified_sql += f" WHERE {' AND '.join(simplified_conditions)}"
            
            # Add ORDER BY if present
            order_match = re.search(r"ORDER\s+BY\s+(.+?)(?:\s*$)", sql, re.IGNORECASE | re.DOTALL)
            if order_match:
                order_clause = order_match.group(1).strip()
                # Remove table prefixes from ORDER BY
                order_clause = re.sub(rf"\b{main_table}\.", "", order_clause, flags=re.IGNORECASE)
                # Remove any other table references (joined tables)
                order_clause = re.sub(r"\b\w+\.", "", order_clause, flags=re.IGNORECASE)
                simplified_sql += f" ORDER BY {order_clause}"
            
            _logger.info(f"Simplified SQL generated: {simplified_sql}")
            return simplified_sql
    else:
        _logger.debug("Query does not have a JOIN - no simplification needed")
    
    return None


from app.services.sql_agent import SQLAgentService
from app.services.predefined_queries_db import get_predefined_query_by_key, get_all_predefined_queries
from app.services.orchestrator_agent import OrchestratorAgent
from app.services.sql_maker_agent import SQLMakerAgent
from app.services.followup_agent import FollowUpAgentService
from app.services.sql_validator_agent import SQLValidatorAgent
from app.services.insight_agent import InsightAgent
from app.core.config import settings


def _apply_followup_to_sql(sql: str, followup_answers: dict) -> str:
    """
    Apply follow-up clarifications directly to an already-generated SQL query.

    Handles the common follow-up types:
      * date_selection  – swap a date column in the SQL for the user's chosen column.
      * confirmation    – "yes" means execute as-is, "no" already handled upstream.
      * choice / text   – attempt column-name swap or WHERE-value injection.

    Returns the (possibly modified) SQL string.
    """
    if not followup_answers or not sql:
        return sql

    adjusted = sql
    for question_text, answer in followup_answers.items():
        answer_str = str(answer).strip()
        q_lower = question_text.lower()

        # ── Confirmation (freshness, proceed?) ─────────────────────────
        # "yes" → execute as-is; "no" is caught earlier.
        if answer_str.lower() in ("yes", "proceed"):
            continue

        # ── Date column selection ──────────────────────────────────────
        # The answer is a column name like "OPENING_DATE" or "snapshot_date".
        # Try to find the date column currently used in the SQL and replace it.
        if "date" in q_lower or "column" in q_lower:
            # Extract plausible current date columns from the SQL
            # Look for common date-filter patterns:  alias.col {=|>=|<=|>|<|BETWEEN} ...
            date_pattern = re.compile(
                r"""
                (\b\w+\.)?              # optional table alias
                (\w+(?:_date|_dt|_timestamp|date)\w*)  # date-looking column name
                \s*(?:[><=!]+|BETWEEN|IN)\s*
                """,
                re.IGNORECASE | re.VERBOSE,
            )
            matches = list(date_pattern.finditer(adjusted))
            if matches:
                # Replace first date-column match with the user's chosen column
                m = matches[0]
                old_col = m.group(2)
                if old_col.lower() != answer_str.lower():
                    # Preserve alias prefix if present
                    prefix = m.group(1) or ""
                    adjusted = adjusted.replace(
                        f"{prefix}{old_col}", f"{prefix}{answer_str}", 1
                    )
                    _logger.info(
                        f"[FOLLOWUP] Swapped date column: {old_col} → {answer_str}"
                    )
            else:
                # Fallback: look for exact column name occurrences (case-insensitive) after FROM/WHERE/JOIN
                # and try to replace date-like column names
                date_cols_in_sql = re.findall(
                    r'\b(\w*(?:date|_dt|timestamp)\w*)\b', adjusted, re.IGNORECASE
                )
                if date_cols_in_sql:
                    old_col = date_cols_in_sql[0]
                    if old_col.lower() != answer_str.lower():
                        adjusted = re.sub(
                            r'\b' + re.escape(old_col) + r'\b',
                            answer_str,
                            adjusted,
                            count=0,  # replace all occurrences of this column
                            flags=re.IGNORECASE,
                        )
                        _logger.info(
                            f"[FOLLOWUP] Swapped date column (fallback): {old_col} → {answer_str}"
                        )
            continue

        # ── Generic choice / text: best-effort value injection ──────────
        # If the answer looks like a column name (no spaces, alphanumeric+underscore),
        # try column swap.  Otherwise it may be a filter value — not modifying SQL for
        # free-text since that risks injection; let the normal pipeline handle that.
        if re.match(r'^[A-Za-z_]\w*$', answer_str):
            _logger.debug(f"[FOLLOWUP] Non-date answer '{answer_str}' — no SQL modification (safe pass-through)")
        else:
            _logger.debug(f"[FOLLOWUP] Skipping free-text answer for safety: {answer_str[:50]}")

    return adjusted

router = APIRouter()

# SQL Agent singleton (lazy initialization)
_sql_agent = None
_orchestrator = None
_sql_maker = None
_multi_agent = None
_followup_agent = None


def get_sql_agent():
    """Get or create SQL agent instance (lazy initialization)"""
    global _sql_agent
    if _sql_agent is None:
        # Build SQL Server connection string for LangChain
        # Use KB database for SQL agent (dimension tables are in KB DB)
        from app.core.database import get_kb_db_url
        db_url = get_kb_db_url()
        _sql_agent = SQLAgentService(db_url)
    return _sql_agent


def _get_orchestrator(db_url: str) -> OrchestratorAgent:
    global _orchestrator
    if _orchestrator is None or getattr(_orchestrator, "db_url", None) != db_url:
        _orchestrator = OrchestratorAgent(db_url)
    return _orchestrator


def _get_sql_maker(db_url: str) -> SQLMakerAgent:
    global _sql_maker
    if _sql_maker is None or getattr(_sql_maker, "db_url", None) != db_url:
        _sql_maker = SQLMakerAgent(db_url)
    return _sql_maker


def _get_multi_agent(db_url: str):
    global _multi_agent
    if _multi_agent is None or getattr(_multi_agent, "db_url", None) != db_url:
        from app.services.multi_agent_sql import MultiAgentSQLService
        _multi_agent = MultiAgentSQLService(db_url)
    return _multi_agent


def _get_followup_agent() -> FollowUpAgentService:
    global _followup_agent
    if _followup_agent is None:
        _followup_agent = FollowUpAgentService()
    return _followup_agent


_insight_agent = None


def _get_insight_agent() -> InsightAgent:
    global _insight_agent
    if _insight_agent is None:
        _insight_agent = InsightAgent()
    return _insight_agent


class ChatRequest(BaseModel):
    question: str
    query_key: Optional[str] = None  # If provided, directly use this predefined query (no matching needed)
    use_predefined: bool = True  # Use predefined queries for 100% accuracy
    previous_sql_query: Optional[str] = None  # Context for meta follow-ups like "from which table was this data?"
    followup_answers: Optional[dict] = None  # Follow-up answers from UI (if any)
    skip_followups: bool = False  # If true, do not ask follow-ups again
    mode: Optional[str] = "report"  # "conversation" or "report"
    session_id: Optional[str] = None  # Session ID for conversation memory
    user_id: Optional[str] = None  # User ID for tracking


class TokenUsage(BaseModel):
    """Token usage information for a response"""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class ChatResponse(BaseModel):
    answer: str  # Brief textual summary
    sql_query: Optional[str] = None  # The actual SQL query
    data: Optional[list] = None  # Table data (list of dicts)
    row_count: Optional[int] = None  # Number of rows returned
    is_predefined: bool = False
    question_key: Optional[str] = None
    success: bool = True
    error: Optional[str] = None
    is_conversational: Optional[bool] = False  # True if this is a conversational response (no SQL)
    agent_used: Optional[str] = None  # e.g., predefined|orchestrator|sqlmaker|multi_agent|conversational
    route_reason: Optional[str] = None  # LLM router reason / debug hint
    needs_followup: Optional[bool] = False
    followup_questions: Optional[list] = None
    followup_analysis: Optional[str] = None
    insights: Optional[dict] = None  # Visualization recommendations and business insights
    token_usage: Optional[TokenUsage] = None  # Token usage for this response
    session_id: Optional[str] = None  # Session ID for conversation tracking


@router.post("/query", response_model=ChatResponse)
async def chat_query(
    request: ChatRequest, 
    db: Session = Depends(get_db),  # Main DB for predefined queries lookup and memory
    kb_db: Session = Depends(get_kb_db)  # KB DB for SQL execution on dimension tables
):
    """
    Process a natural language query and return results
    """
    try:
        from app.core.database import get_kb_db_url
        db_url = get_kb_db_url()

        mode = (request.mode or "report").lower()
        if mode not in ("conversation", "report"):
            mode = "report"
        
        # Initialize memory service and generate session_id if not provided
        # memory_service = get_memory_service(db)
        session_id = request.session_id or str(uuid.uuid4())
        user_id = request.user_id
        
        # Get conversation history for context
        # memory_context = memory_service.get_context_for_agents(session_id)
        conversation_history = "" # memory_context.get("formatted_history", "")
        
        # Use last SQL from memory if not provided in request
        previous_sql_query = request.previous_sql_query # or memory_context.get("last_sql_query")
        
        # Store user message in memory
        # memory_service.store_message(
        #     session_id=session_id,
        #     role="user",
        #     content=request.question,
        #     user_id=user_id
        # )

        # If user is responding to follow-up questions, treat this as a confirmed report/data query.
        if request.followup_answers:
            # If user explicitly cancelled via any confirmation question
            for v in request.followup_answers.values():
                if isinstance(v, str) and v.lower().strip() == "no":
                    return ChatResponse(
                        answer="Cancelled. No query was executed.",
                        sql_query=None,
                        data=[],
                        row_count=0,
                        is_predefined=False,
                        success=True,
                        is_conversational=True,
                        agent_used="followup",
                        route_reason="user_cancelled",
                    )

            # Keep the original question UNCHANGED — follow-up answers are injected directly into
            # SQLMaker as a separate structured parameter (see generate_sql(followup_answers=...)).
            # Mutating the question text here corrupts routing, SQL reuse decisions, and caching.
            if hasattr(request, "model_copy"):
                request = request.model_copy(update={"skip_followups": True})
            else:
                request = request.copy(update={"skip_followups": True})

        # In conversation mode, use the orchestrator to decide the correct route.
        # Meta/schema/freshness questions → conversational agent (rich context, no SQL).
        # Data/filter/compute questions   → SQL pipeline (actually run the query).
        _conversation_decision = None  # Stores pre-decided route when falling through to SQL pipeline
        if mode == "conversation":
            orchestrator = _get_orchestrator(db_url)
            conv_decision = await orchestrator.decide(
                db=db,
                question=request.question,
                query_key=None,
                use_predefined=False,
                previous_sql_query=previous_sql_query,
                conversation_history=conversation_history,
            )
            if conv_decision.get("route") != "report_sql":
                # Meta/schema/freshness question → answer from rich context without running SQL
                result = await orchestrator.conversational.handle_query(
                    request.question,
                    previous_sql_query=previous_sql_query,
                    conversation_history=conversation_history,
                )
                answer = result.get("answer", "I'm here to help you with conversational questions.")
                token_usage = result.get("token_usage", {})
                return ChatResponse(
                    answer=answer,
                    sql_query=None,
                    data=[],
                    row_count=0,
                    is_predefined=False,
                    success=True,
                    is_conversational=True,
                    agent_used="conversational",
                    route_reason=conv_decision.get("reason", "conversation_mode"),
                    token_usage=TokenUsage(**token_usage) if token_usage else None,
                    session_id=session_id,
                )
            # Data question in conversation mode → run SQL pipeline without follow-up interruptions
            _conversation_decision = conv_decision
            if hasattr(request, "model_copy"):
                request = request.model_copy(update={"skip_followups": True, "use_predefined": False})
            else:
                request = request.copy(update={"skip_followups": True, "use_predefined": False})
            _logger.info(f"Conversation mode routed to SQL pipeline: {conv_decision.get('reason')}")

        # Orchestrator decides route: predefined vs report_sql vs conversational (only for report mode)
        orchestrator = _get_orchestrator(db_url)
        _cache = get_llm_cache()

        # Check routing cache first (skip LLM call for repeated questions)
        # _conversation_decision is already set when falling through from conversation mode SQL path
        if _conversation_decision is not None:
            decision = _conversation_decision
        else:
            _cached_route = _cache.get_route(request.question)
            if _cached_route and not request.query_key:
                decision = dict(_cached_route)  # shallow copy
                _logger.info(f"Using cached route: {decision.get('route')}")
                # Re-resolve semantic context (lightweight, no LLM call)
                try:
                    from app.services.orchestrator_agent import get_semantic_layer_service
                    sls = get_semantic_layer_service()
                    if sls and settings.SEMANTIC_LAYER_ENABLED:
                        sc = sls.resolve_query(request.question)
                        decision["semantic_context"] = sc
                except Exception:
                    pass
            else:
                decision = await orchestrator.decide(
                    db=db,
                    question=request.question,
                    query_key=request.query_key,
                    use_predefined=request.use_predefined,
                    previous_sql_query=previous_sql_query,
                    conversation_history=conversation_history,
                )
                # Cache the routing decision for next time
                _cache.put_route(request.question, decision)

        # In report mode, if router thinks it's conversational:
        # - Meta/freshness/schema questions → answer via conversational agent (don't block)
        # - Pure chat (greetings, capability questions) → suggest switching mode
        if decision.get("route") == "conversational" and mode == "report":
            _META_KEYWORDS = {
                'refresh', 'refreshed', 'fresh', 'stale', 'last updated', 'when was',
                'from which table', 'which table', 'what table', 'what sql', 'what query',
                'source table', 'schema', 'what does', 'data age', 'as of', 'snapshot',
                'last loaded', 'how old', 'how fresh', 'data date', 'loaded', 'explain',
            }
            _q_low = request.question.lower()
            _is_meta = any(kw in _q_low for kw in _META_KEYWORDS)
            if _is_meta:
                # Answer meta/freshness questions directly even in report mode
                result = await orchestrator.conversational.handle_query(
                    request.question,
                    previous_sql_query=previous_sql_query,
                    conversation_history=conversation_history,
                )
                answer = result.get("answer", "")
                token_usage = result.get("token_usage", {})
                return ChatResponse(
                    answer=answer,
                    sql_query=None,
                    data=[],
                    row_count=0,
                    is_predefined=False,
                    success=True,
                    is_conversational=True,
                    agent_used="conversational",
                    route_reason=decision.get("reason"),
                    token_usage=TokenUsage(**token_usage) if token_usage else None,
                    session_id=session_id,
                )
            # Pure chat question in report mode → suggest switching
            return ChatResponse(
                answer="This looks like a conversational question. Please switch to Conversation mode for chat-style help. Report mode only generates SQL reports.",
                sql_query=None,
                data=[],
                row_count=0,
                is_predefined=False,
                success=False,
                is_conversational=True,
                agent_used="routing",
                route_reason="report_mode_conversational_reroute",
            )

        # 1) Predefined execution (direct SQLAlchemy)
        if decision.get("route") == "predefined":
            predefined_key = decision.get("predefined_key")
            predefined = get_predefined_query_by_key(db, predefined_key)
            if not predefined:
                return ChatResponse(
                    answer="Predefined query not found or inactive.",
                    sql_query=None,
                    data=[],
                    row_count=0,
                    is_predefined=False,
                    success=False,
                    error="Predefined query not found",
                    agent_used="predefined",
                    route_reason="matched_predefined",
                )

            try:
                from sqlalchemy import text
                # Predefined queries execute against KB database (dimension tables)
                result = kb_db.execute(text(predefined["sql"]))
                rows = result.fetchall()
                columns = result.keys()
                data = [dict(zip(columns, row)) for row in rows]
                row_count = len(data)
                answer = f"Found {row_count} record(s) matching the criteria." if row_count else "No records found matching the criteria."
                
                # Generate insights for predefined queries (only in report mode)
                insights = None
                if settings.INSIGHT_ENABLED and mode == "report" and len(data) > settings.INSIGHT_MIN_ROWS:
                    try:
                        _logger.info(f"Generating insights for predefined query with {len(data)} rows...")
                        insight_agent = _get_insight_agent()
                        insights = await insight_agent.analyze(
                            data=data,
                            sql_query=predefined["sql"].strip(),
                            question=request.question,
                            schema_info=None,
                            db=kb_db,
                        )
                        _logger.info(f"Insights generated successfully for predefined query")
                    except Exception as e:
                        _logger.error(f"Failed to generate insights for predefined query: {str(e)}")
                        insights = None
                
                # Store assistant response in memory (predefined queries don't have LLM token usage)
                # memory_service.store_message(
                #     session_id=session_id,
                #     role="assistant",
                #     content=answer,
                #     user_id=user_id,
                #     sql_query=predefined["sql"].strip(),
                #     row_count=row_count,
                #     agent_used="predefined",
                #     is_conversational=False
                # )
                
                return ChatResponse(
                    answer=answer,
                    sql_query=predefined["sql"].strip(),
                    data=data,
                    row_count=row_count,
                    is_predefined=True,
                    question_key=predefined_key,
                    success=True,
                    agent_used="predefined",
                    route_reason="matched_predefined",
                    insights=insights,
                    session_id=session_id,
                )
            except Exception as e:
                return ChatResponse(
                    answer=f"Error executing predefined query: {str(e)}",
                    sql_query=predefined["sql"].strip(),
                    data=[],
                    row_count=0,
                    is_predefined=True,
                    question_key=predefined_key,
                    success=False,
                    error=str(e),
                    agent_used="predefined",
                    route_reason="matched_predefined",
                )

        # 2) Conversational (no SQL)
        if decision.get("route") == "conversational":
            result = await orchestrator.conversational.handle_query(
                request.question,
                previous_sql_query=previous_sql_query,
                conversation_history=conversation_history,
            )
            answer = result.get("answer", "I'm here to help you query your data!")
            token_usage = result.get("token_usage", {})
            
            # Store assistant response in memory with token usage
            # memory_service.store_message(
            #     session_id=session_id,
            #     role="assistant",
            #     content=answer,
            #     user_id=user_id,
            #     agent_used="conversational",
            #     is_conversational=True,
            #     prompt_tokens=token_usage.get("prompt_tokens") if token_usage else None,
            #     completion_tokens=token_usage.get("completion_tokens") if token_usage else None,
            #     total_tokens=token_usage.get("total_tokens") if token_usage else None
            # )
            
            return ChatResponse(
                answer=answer,
                sql_query=None,
                data=[],
                row_count=0,
                is_predefined=False,
                success=True,
                is_conversational=True,
                agent_used="conversational",
                route_reason=decision.get("reason"),
                token_usage=TokenUsage(**token_usage) if token_usage else None,
                session_id=session_id,
            )

        # 3) Report/Data query -> SQLMaker (LLM generates SQL) + execute
        _validator_logger.info("=" * 80)
        _validator_logger.info(f"🔍 NEW QUERY REQUEST: {request.question}")
        _validator_logger.info("=" * 80)
        
        sql_agent = get_sql_agent()
        sql_query = None
        token_usage = {}  # Track token usage across agents

        # ── Fast path: follow-up answers + existing SQL ──────────────────
        # When the user answered follow-up questions, the SQL was ALREADY generated
        # before the follow-up was triggered.  Apply clarifications directly to that
        # SQL and skip the full SQLMaker pipeline (which would re-generate from scratch
        # and produce a completely different query).
        if request.followup_answers and previous_sql_query and previous_sql_query.strip():
            adjusted_sql = _apply_followup_to_sql(previous_sql_query, request.followup_answers)
            _validator_logger.info(
                f"[FOLLOWUP FAST-PATH] Applied {len(request.followup_answers)} clarification(s) to existing SQL"
            )
            _validator_logger.info(f"  Original: {_mask_sql_for_log(previous_sql_query[:200])}")
            _validator_logger.info(f"  Adjusted: {_mask_sql_for_log(adjusted_sql[:200])}")
            sql_query = adjusted_sql
            used_agent = "followup_direct"
        else:
            # ── Normal path: generate SQL via SQLMaker ──────────────────────
            # Try SQL cache first — skip LLM entirely for repeated questions.
            _semantic_ctx = decision.get("semantic_context")
            _sem_str = _semantic_ctx.to_prompt_section(max_chars=500) if _semantic_ctx and hasattr(_semantic_ctx, 'to_prompt_section') else ""
            _cached_sql = _cache.get_sql(request.question, _sem_str)

            if _cached_sql:
                sql_query = _cached_sql
                used_agent = "sqlmaker_cached"
                token_usage = {}
                _validator_logger.info(f"[CACHE HIT] Reusing cached SQL: {sql_query[:120]}…")
            else:
                # Try SQLMaker first
                _validator_logger.info("📝 Step 1: Calling SQLMaker Agent...")
                sql_maker = _get_sql_maker(db_url)
                maker_res = await sql_maker.generate_sql(
                    request.question,
                    previous_sql_query=previous_sql_query,  # Pass previous SQL query from memory
                    conversation_history=conversation_history,  # Pass conversation history
                    semantic_context=decision.get("semantic_context"),  # Pass Tier 2 semantic layer context
                    followup_answers=request.followup_answers or None,  # Pass clarifications for direct injection
                )
                used_agent = "sqlmaker"
                token_usage = maker_res.get("token_usage", {})

                if maker_res.get("success"):
                    sql_query = maker_res.get("sql_query")
                    _validator_logger.info(f"✅ SQLMaker generated SQL (attempt {maker_res.get('attempt', 1)}):")
                    _validator_logger.info(f"SQL: {_mask_sql_for_log(sql_query)}")
                    if maker_res.get("attempt") == 2:
                        used_agent = "sqlmaker_repair"
                    # Cache the successful SQL for future identical questions
                    _cache.put_sql(request.question, sql_query, _sem_str)
                else:
                    _validator_logger.warning(f"❌ SQLMaker failed: {maker_res.get('error', 'Unknown error')}")
                    # Fallback to existing multi-agent system for robustness
                    multi_agent = _get_multi_agent(db_url)
                    fallback_res = multi_agent.execute_query(request.question)
                    sql_query = fallback_res.get("sql_query")
                    used_agent = "multi_agent"
                    if sql_query:
                        _validator_logger.info(f"✅ Multi-agent fallback generated SQL: {_mask_sql_for_log(sql_query)}")

        if not sql_query:
            _validator_logger.error("❌ No SQL query generated by any agent")
            return ChatResponse(
                answer="I couldn't turn this into a report query. Please switch to Conversation mode for chat-style questions.",
                sql_query=None,
                data=[],
                row_count=0,
                is_predefined=False,
                success=False,
                error="Unable to generate SQL",
                is_conversational=True,
                agent_used=used_agent,
                route_reason="report_mode_no_sql_generated",
                session_id=session_id,
            )

        cleaned_sql = sql_agent._clean_sql_string(sql_query) if hasattr(sql_agent, "_clean_sql_string") else sql_query
        _validator_logger.info(f"📝 Step 2: Cleaned SQL: {_mask_sql_for_log(cleaned_sql)}")
        
        if not sql_agent.validate_sql(cleaned_sql):
            _validator_logger.error("❌ SQL validation failed - unsafe operations detected")
            return ChatResponse(
                answer="Generated SQL query contains unsafe operations and was blocked for security.",
                sql_query=cleaned_sql,
                data=[],
                row_count=0,
                is_predefined=False,
                success=False,
                error="Unsafe SQL query detected",
                agent_used=used_agent,
                route_reason=decision.get("reason"),
            )
        
        _validator_logger.info("✅ SQL passed safety validation")
        
        # SQL Validator Agent: Will be initialized only if SQLMaker's SQL fails during execution (fallback)
        # Do NOT call validator here - let SQLMaker's SQL execute first

        # FollowUp Agent (before execution)
        if not request.skip_followups:
            _validator_logger.info("📝 Step 3: Checking FollowUp Agent...")
            followup_agent = _get_followup_agent()
            # Use KB DB for followup analysis (dimension tables are in KB DB)
            # Pass semantic context so FollowUp Agent is aware of correct column names, joins, and rules
            followup = await followup_agent.analyze(
                db=kb_db,
                question=request.question,
                sql_query=cleaned_sql,
                semantic_context=decision.get("semantic_context"),
            )
            if followup.get("needs_followup"):
                _validator_logger.info("⚠️ FollowUp Agent requested clarification - returning early")
                return ChatResponse(
                    answer="I need a quick clarification before running this report.",
                    sql_query=cleaned_sql,
                    data=[],
                    row_count=0,
                    is_predefined=False,
                    success=True,
                    is_conversational=True,
                    agent_used="followup",
                    route_reason="date_or_freshness_clarification",
                    needs_followup=True,
                    followup_questions=followup.get("followup_questions", []),
                    followup_analysis=followup.get("analysis", ""),
                )
            _validator_logger.info("✅ FollowUp Agent - no clarification needed")

        _validator_logger.info("📝 Step 4: Executing SQL query...")
        try:
            from sqlalchemy import text
            # Execute SQL against KB database (dimension tables are in KB DB)
            db_result = kb_db.execute(text(cleaned_sql))
            _validator_logger.info("✅ SQL execution successful!")
            rows = db_result.fetchall()
            columns = db_result.keys()
            data = [dict(zip(columns, row)) for row in rows]
            row_count = len(data)

            # If query returns 0 rows and uses unnecessary joins, try simplified version
            if row_count == 0 and "JOIN" in cleaned_sql.upper():
                # Check if we can simplify by removing unnecessary join
                # Generic check - works for any tables
                    _logger.info("Query returned 0 rows with join, attempting simplified version...")
                    simplified_sql = _simplify_query_remove_unnecessary_join(cleaned_sql, request.question)
                    if simplified_sql and simplified_sql != cleaned_sql:
                        # Validate simplified SQL is safe
                        if sql_agent.validate_sql(simplified_sql):
                            try:
                                _logger.info(f"Trying simplified SQL: {simplified_sql}")
                                db_result = kb_db.execute(text(simplified_sql))
                                rows = db_result.fetchall()
                                columns = db_result.keys()
                                data = [dict(zip(columns, row)) for row in rows]    
                                row_count = len(data)
                                if row_count > 0:
                                    cleaned_sql = simplified_sql
                                    used_agent = f"{used_agent}"
                                    _logger.info(f"✅ Simplified query returned {row_count} rows")
                                else:
                                    _logger.warning(f"Simplified query also returned 0 rows")
                            except Exception as e:
                                _logger.error(f"Simplified query execution failed: {e}", exc_info=True)
                        else:
                            _logger.warning(f"Simplified SQL failed safety validation")
                    else:
                        _logger.warning(f"Could not generate simplified SQL. simplified_sql={simplified_sql is not None}, different={simplified_sql != cleaned_sql if simplified_sql else False}")
                        # Note: If execution fails, validator will be called in exception handler

            ql = request.question.lower()
            if row_count == 0:
                answer_text = "No records found matching your query."
            elif "how many" in ql or "count" in ql:
                answer_text = f"Found {row_count} record(s)."
            else:
                answer_text = f"Found {row_count} record(s)."

            # Generate insights if enabled and row count exceeds threshold (only in report mode)
            insights = None
            if settings.INSIGHT_ENABLED and mode == "report" and len(data) > settings.INSIGHT_MIN_ROWS:
                # Check insight cache first
                _cached_insight = _cache.get_insight(cleaned_sql, row_count)
                if _cached_insight:
                    insights = _cached_insight
                    _logger.info(f"[CACHE HIT] Using cached insights for SQL")
                else:
                    try:
                        _logger.info(f"Generating insights for {len(data)} rows...")
                        insight_agent = _get_insight_agent()
                        insights = await insight_agent.analyze(
                            data=data,
                            sql_query=cleaned_sql,
                            question=request.question,
                            schema_info=None,
                            db=kb_db,
                        )
                        _logger.info(f"Insights generated successfully")
                        # Cache insights for future identical queries
                        if insights:
                            _cache.put_insight(cleaned_sql, row_count, insights)
                    except Exception as e:
                        _logger.error(f"Failed to generate insights: {str(e)}")
                        insights = None
            else:
                _logger.debug(f"Skipping insight generation: enabled={settings.INSIGHT_ENABLED}, mode={mode}, row_count={row_count}, threshold={settings.INSIGHT_MIN_ROWS}")

            # Store assistant response in memory with token usage
            # memory_service.store_message(
            #     session_id=session_id,
            #     role="assistant",
            #     content=answer_text,
            #     user_id=user_id,
            #     sql_query=cleaned_sql,
            #     row_count=row_count,
            #     agent_used=used_agent,
            #     is_conversational=False,
            #     prompt_tokens=token_usage.get("prompt_tokens") if token_usage else None,
            #     completion_tokens=token_usage.get("completion_tokens") if token_usage else None,
            #     total_tokens=token_usage.get("total_tokens") if token_usage else None
            # )
            
            return ChatResponse(
                answer=answer_text,
                sql_query=cleaned_sql,
                data=data,
                row_count=row_count,
                is_predefined=False,
                success=True,
                agent_used=used_agent,
                route_reason=decision.get("reason"),
                insights=insights,
                token_usage=TokenUsage(**token_usage) if token_usage else None,
                session_id=session_id,
            )
        except Exception as e:
            error_str = str(e)
            _validator_logger.error("=" * 80)
            _validator_logger.error(f"❌ SQL EXECUTION FAILED!")
            _validator_logger.error(f"Error: {error_str}")
            _validator_logger.error("=" * 80)
            _logger.error(f"SQL execution error caught: {error_str}")
            
            # Check if error is due to invalid column names, table names, or syntax errors
            # 42S22 = Invalid column name, 42S02 = Invalid object name (table/view)
            is_column_error = "Invalid column" in error_str or "column" in error_str.lower() or "42S22" in error_str
            is_table_error = "Invalid object name" in error_str or "table" in error_str.lower() or "42S02" in error_str
            is_syntax_error = "syntax" in error_str.lower() or "incorrect syntax" in error_str.lower()
            
            _validator_logger.info(f"🔍 Error Classification:")
            _validator_logger.info(f"  - Column Error: {is_column_error}")
            _validator_logger.info(f"  - Table Error: {is_table_error}")
            _validator_logger.info(f"  - Syntax Error: {is_syntax_error}")
            _logger.info(f"Error classification - Column: {is_column_error}, Table: {is_table_error}, Syntax: {is_syntax_error}")
            
            # SQL Validator Agent: Use as fallback when SQLMaker's SQL fails during execution
            # ALWAYS attempt correction for ANY SQL execution error (not just column/table/syntax)
            # This ensures validator handles all SQLMaker errors
            should_use_validator = is_column_error or is_table_error or is_syntax_error
            
            # Also check for other common SQL errors that should trigger validator
            if not should_use_validator:
                # Check for other SQL errors that might need correction
                other_sql_errors = [
                    "Invalid object", "object name", "does not exist", 
                    "ambiguous", "cannot resolve", "unknown", "not found"
                ]
                for error_keyword in other_sql_errors:
                    if error_keyword.lower() in error_str.lower():
                        should_use_validator = True
                        _validator_logger.info(f"✅ Detected other SQL error keyword '{error_keyword}', will use validator")
                        _logger.info(f"Detected other SQL error keyword '{error_keyword}', will use validator")
                        break
            
            _validator_logger.info(f"📝 Step 5: Should use validator? {should_use_validator}")
            
            if should_use_validator:
                try:
                    _validator_logger.info("=" * 80)
                    _validator_logger.info("🔧 CALLING SQL VALIDATOR AGENT")
                    _validator_logger.info("=" * 80)
                    _logger.info(f"SQLMaker query failed. Attempting correction using SQL Validator Agent: {error_str}")
                    
                    # Initialize validator (lazy - only when needed as fallback)
                    _validator_logger.info("📝 Initializing SQL Validator Agent...")
                    # Use KB DB for validator (dimension tables are in KB DB)
                    validator = SQLValidatorAgent(db=kb_db)
                    
                    # Get schema info directly from database instead of sql_agent (which may not be initialized)
                    # The validator can get schema info itself, but we can provide it if available
                    schema_info = None
                    try:
                        # Try to get schema info from sql_agent if it's already initialized
                        if hasattr(sql_agent, "get_schema_info") and hasattr(sql_agent, "_schema_cache") and sql_agent._schema_cache:
                            schema_info = sql_agent._schema_cache
                            _validator_logger.info(f"✅ Using cached schema info from sql_agent (length: {len(schema_info)})")
                        else:
                            _validator_logger.info("⚠️ Schema info not available from sql_agent - validator will get it directly from database")
                    except Exception as schema_error:
                        _validator_logger.warning(f"⚠️ Could not get schema info from sql_agent: {schema_error}. Validator will get it directly.")
                    
                    _validator_logger.info(f"✅ Validator initialized. Schema info provided: {schema_info is not None}")
                    
                    # Try to correct the SQL
                    _validator_logger.info(f"📝 Calling validator.validate_and_correct()...")
                    _validator_logger.info(f"  - Original SQL: {_mask_sql_for_log(cleaned_sql)}")
                    _validator_logger.info(f"  - Original Question: {request.question}")
                    _validator_logger.info(f"  - Error Message: {error_str[:500]}")
                    
                    correction_result = await validator.validate_and_correct(
                        sql_query=cleaned_sql,
                        original_question=request.question,
                        schema_info=schema_info,
                        error_message=error_str
                    )
                    
                    _validator_logger.info(f"📝 Validator returned:")
                    _validator_logger.info(f"  - Valid: {correction_result.get('valid')}")
                    _validator_logger.info(f"  - Has corrected_sql: {bool(correction_result.get('corrected_sql'))}")
                    _validator_logger.info(f"  - Error: {correction_result.get('error')}")
                    _validator_logger.info(f"  - Attempts: {correction_result.get('attempts')}")
                
                    if correction_result.get("corrected_sql"):
                        corrected_sql = correction_result["corrected_sql"]
                        _validator_logger.info(f"✅ Validator provided corrected SQL:")
                        _validator_logger.info(f"SQL: {_mask_sql_for_log(corrected_sql)}")
                        
                        # Check for semantic mismatch - if corrected SQL doesn't match user's intent
                        _validator_logger.info("📝 Checking for semantic mismatch between question and corrected SQL...")
                        if _check_semantic_mismatch(request.question, corrected_sql):
                            _validator_logger.warning("⚠️ Semantic mismatch detected - corrected SQL doesn't match user's intent")
                            _logger.warning("Semantic mismatch: Validator corrected SQL but it doesn't match user's question")
                            # Don't use the corrected SQL - fall through to show BIU SPOC message
                        else:
                            _validator_logger.info("✅ No semantic mismatch detected")
                            # Validate corrected SQL is safe
                            _validator_logger.info("📝 Validating corrected SQL for safety...")
                            if sql_agent.validate_sql(corrected_sql):
                                _validator_logger.info("✅ Corrected SQL passed safety validation")
                                try:
                                    # Retry with corrected SQL
                                    _validator_logger.info("📝 Retrying execution with corrected SQL...")
                                    _logger.info(f"✅ Validator provided corrected SQL. Retrying execution...")
                                    db_result = kb_db.execute(text(corrected_sql))
                                    _validator_logger.info("✅ Corrected SQL execution successful!")
                                    rows = db_result.fetchall()
                                    columns = db_result.keys()
                                    data = [dict(zip(columns, row)) for row in rows]
                                    row_count = len(data)
                                    
                                    ql = request.question.lower()
                                    if row_count == 0:
                                        answer_text = "No records found matching your query."
                                    elif "how many" in ql or "count" in ql:
                                        answer_text = f"Found {row_count} record(s)."
                                    else:
                                        answer_text = f"Found {row_count} record(s)."
                                    
                                    # Generate insights for validator-corrected queries (only in report mode)
                                    insights = None
                                    if mode == "report" and len(data) > settings.INSIGHT_MIN_ROWS:
                                        try:
                                            _logger.info(f"Generating insights for validator-corrected query with {len(data)} rows...")
                                            insight_agent = _get_insight_agent()
                                            insights = await insight_agent.analyze(
                                                data=data,
                                                sql_query=corrected_sql,
                                                question=request.question,
                                                schema_info=None,
                                                db=kb_db,
                                            )
                                            _logger.info(f"Insights generated successfully for validator-corrected query")
                                        except Exception as e:
                                            _logger.error(f"Failed to generate insights for validator-corrected query: {str(e)}")
                                            insights = None
                                    
                                    # Store assistant response in memory for validator-corrected query
                                    # memory_service.store_message(
                                    #     session_id=session_id,
                                    #     role="assistant",
                                    #     content=answer_text,
                                    #     user_id=user_id,
                                    #     sql_query=corrected_sql,
                                    #     row_count=row_count,
                                    #     agent_used=f"{used_agent}_validator_corrected",
                                    #     is_conversational=False,
                                    #     prompt_tokens=token_usage.get("prompt_tokens") if token_usage else None,
                                    #     completion_tokens=token_usage.get("completion_tokens") if token_usage else None,
                                    #     total_tokens=token_usage.get("total_tokens") if token_usage else None
                                    # )
                                    
                                    return ChatResponse(
                                        answer=answer_text,
                                        sql_query=corrected_sql,
                                        data=data,
                                        row_count=row_count,
                                        is_predefined=False,
                                        success=True,
                                        agent_used=f"{used_agent}_validator_corrected",
                                        route_reason=decision.get("reason"),
                                        insights=insights,
                                        token_usage=TokenUsage(**token_usage) if token_usage else None,
                                        session_id=session_id,
                                    )
                                except Exception as retry_error:
                                    _validator_logger.error(f"❌ Corrected SQL execution also failed: {retry_error}")
                                    _logger.error(f"Validator-corrected SQL also failed: {retry_error}")
                                    # Fall through to return original error
                            else:
                                _validator_logger.warning("⚠️ Validator-corrected SQL contains unsafe operations")
                                _logger.warning("Validator-corrected SQL contains unsafe operations")
                    else:
                        _validator_logger.warning("⚠️ Validator could not generate corrected SQL")
                        _logger.warning("Validator could not generate corrected SQL")
                except Exception as validator_error:
                    _validator_logger.error(f"❌ Exception in validator correction: {validator_error}", exc_info=True)
                    _logger.error(f"Error in validator correction: {validator_error}", exc_info=True)
                    # Even if validator fails, log it but continue to return error
            else:
                _validator_logger.warning(f"⚠️ SQL error detected but validator NOT triggered")
                _validator_logger.warning(f"Error: {error_str[:200]}")
                _logger.warning(f"SQL error detected but validator not triggered. Error: {error_str[:200]}")
            
            # If correction failed or validator wasn't triggered, return error
            # Check if it's still column/field related for BIU SPOC message
            is_column_error = "column" in error_str.lower() or "field" in error_str.lower() or "42S22" in error_str
            is_table_error_final = "Invalid object name" in error_str or "table" in error_str.lower() or "42S02" in error_str
            
            answer_text = f"Error executing SQL query: {error_str}"
            if is_column_error or is_table_error_final:
                answer_text += _get_biu_spoc_message()
            
            return ChatResponse(
                answer=answer_text,
                sql_query=cleaned_sql,
                data=[],
                row_count=0,
                is_predefined=False,
                success=False,
                error=error_str,
                agent_used=used_agent,
                route_reason=decision.get("reason"),
            )
    
    except Exception as e:
        # Catch any other unexpected errors
        return ChatResponse(
            answer=f"Unexpected error: {str(e)}",  # Brief textual summary
            sql_query=None,  # Always include SQL query field
            data=[],  # Always a list, not None
            row_count=0,  # Always an integer
            is_predefined=False,
            success=False,
            error=str(e)
        )


@router.get("/schema")
async def get_schema():
    """Get database schema information"""
    try:
        agent = get_sql_agent()
        schema_info = agent.get_schema_info()
        return {"schema": schema_info}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/test-llm")
async def test_llm():
    """Test LLM connection"""
    try:
        from app.core.llm_factory import get_llm
        from app.core.config import settings
        
        llm = get_llm(temperature=0.0)
        
        # Simple test
        response = llm.invoke("Say 'Hello' in one word")
        
        return {
            "status": "success",
            "message": f"{settings.LLM_PROVIDER} is working",
            "provider": settings.LLM_PROVIDER,
            "test_response": response.content if hasattr(response, 'content') else str(response)
        }
    except ImportError as e:
        return {
            "status": "error",
            "message": "Required modules not available",
            "error": str(e),
            "solution": "Run: pip install -r requirements.txt"
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"LLM connection failed for {settings.LLM_PROVIDER}",
            "error": str(e)
        }


@router.get("/predefined")
async def list_predefined_queries(db: Session = Depends(get_db)):
    """List all predefined queries from database"""
    try:
        queries = get_all_predefined_queries(db)
        return {
            "queries": [
                {
                    "key": q["key"],
                    "question": q["question"],
                    "description": q["description"]
                }
                for q in queries
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading queries: {str(e)}")


# Memory/Session Management Endpoints

class SessionRequest(BaseModel):
    session_id: str


class ConversationHistoryResponse(BaseModel):
    session_id: str
    messages: list
    message_count: int


@router.get("/session/{session_id}/history")
async def get_session_history(
    session_id: str,
    limit: Optional[int] = None,
    include_deleted: bool = False,
    db: Session = Depends(get_db)
):
    """
    Get conversation history for a specific session
    
    Args:
        session_id: Unique session identifier
        limit: Maximum number of messages to return
        include_deleted: If true, include soft-deleted messages
    """
    try:
        # memory_service = get_memory_service(db)
        # history = memory_service.get_conversation_history(
        #     session_id, 
        #     limit=limit,
        #     include_deleted=include_deleted
        # )
        history = []
        return {
            "session_id": session_id,
            "messages": history,
            "message_count": len(history)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving session history: {str(e)}")


@router.delete("/session/{session_id}/history")
async def clear_session_history(
    session_id: str,
    hard_delete: bool = False,
    db: Session = Depends(get_db)
):
    """
    Clear conversation history for a specific session (soft delete by default)
    
    Args:
        session_id: Unique session identifier
        hard_delete: If true, permanently delete records; otherwise soft delete
    """
    try:
        # memory_service = get_memory_service(db)
        # count = memory_service.clear_session_history(session_id, hard_delete=hard_delete)
        count = 0
        return {
            "success": True,
            "message": f"Memory is currently disabled. {'Hard' if hard_delete else 'Soft'} deleted {count} messages for session {session_id}",
            "deleted_count": count,
            "hard_delete": hard_delete
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing session history: {str(e)}")


@router.post("/session/{session_id}/restore")
async def restore_session_history(
    session_id: str,
    db: Session = Depends(get_db)
):
    """
    Restore soft-deleted conversation history for a session
    """
    try:
        # memory_service = get_memory_service(db)
        # count = memory_service.restore_session_history(session_id)
        count = 0
        return {
            "success": True,
            "message": f"Memory is currently disabled. Restored {count} messages for session {session_id}",
            "restored_count": count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error restoring session history: {str(e)}")


@router.get("/session/{session_id}/last-sql")
async def get_last_sql_query(
    session_id: str,
    db: Session = Depends(get_db)
):
    """
    Get the last SQL query from a session's conversation history
    """
    try:
        # memory_service = get_memory_service(db)
        # last_sql = memory_service.get_last_sql_query(session_id)
        last_sql = None
        return {
            "session_id": session_id,
            "last_sql_query": last_sql
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving last SQL: {str(e)}")


@router.get("/session/{session_id}/token-usage")
async def get_session_token_usage(
    session_id: str,
    include_deleted: bool = False,
    db: Session = Depends(get_db)
):
    """
    Get total token usage for a session
    
    Args:
        session_id: Unique session identifier
        include_deleted: If true, include soft-deleted messages in calculation
    """
    try:
        # memory_service = get_memory_service(db)
        # usage = memory_service.get_session_token_usage(session_id, include_deleted=include_deleted)
        usage = {"total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}
        return usage
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving token usage: {str(e)}")


@router.post("/session/cleanup-expired")
async def cleanup_expired_sessions(
    hard_delete: bool = False,
    db: Session = Depends(get_db)
):
    """
    Clean up expired conversation sessions (older than timeout).
    Should be called periodically by a background task.
    
    Args:
        hard_delete: If true, permanently delete records; otherwise soft delete
    """
    try:
        memory_service = get_memory_service(db)
        count = memory_service.cleanup_expired_sessions(hard_delete=hard_delete)
        return {
            "success": True,
            "message": f"{'Hard' if hard_delete else 'Soft'} deleted {count} expired messages",
            "deleted_count": count,
            "hard_delete": hard_delete
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error cleaning up sessions: {str(e)}")


@router.post("/session/purge-deleted")
async def purge_deleted_messages(
    older_than_days: int = 30,
    db: Session = Depends(get_db)
):
    """
    Permanently delete soft-deleted messages older than specified days.
    Use for data retention compliance.
    
    Args:
        older_than_days: Delete soft-deleted messages older than this many days
    """
    try:
        memory_service = get_memory_service(db)
        count = memory_service.purge_deleted_messages(older_than_days=older_than_days)
        return {
            "success": True,
            "message": f"Purged {count} soft-deleted messages older than {older_than_days} days",
            "purged_count": count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error purging deleted messages: {str(e)}")
