"""
Orchestrator Agent

Routes each user query to:
- predefined query execution (100% accuracy, direct SQLAlchemy execution)
- SQLMaker agent (LLM generates SQL for report/data queries)
- conversational agent (LLM answers non-data questions; no SQL)
"""

from typing import Optional, Dict, Any
from sqlalchemy.orm import Session

from app.services.predefined_queries_db import match_question_to_predefined
from app.services.conversational_agent import ConversationalAgent
from app.services.prompt_loader import get_prompt_loader
from app.core.config import settings
import json
import logging

_logger = logging.getLogger(__name__)

# Singleton semantic layer service (initialized once at startup via main.py)
_semantic_layer_service = None


def get_semantic_layer_service():
    """Get the singleton SemanticLayerService instance."""
    global _semantic_layer_service
    return _semantic_layer_service


def set_semantic_layer_service(service):
    """Set the singleton SemanticLayerService instance (called from main.py startup)."""
    global _semantic_layer_service
    _semantic_layer_service = service


class OrchestratorAgent:
    def __init__(self, db_url: str):
        self.db_url = db_url
        self._conversational = ConversationalAgent(db_url)
        self._llm = None
        self._initialized = False
        self._prompt_loader = get_prompt_loader()

    def _ensure_initialized(self):
        if self._initialized:
            return
        try:
            from app.core.llm_factory import get_llm
            self._llm = get_llm(temperature=0.0)
        except Exception:
            self._llm = None
        self._initialized = True

    async def _llm_route(self, question: str, previous_sql_query: Optional[str], conversation_history: Optional[str] = None) -> Dict[str, Any]:
        """
        LLM-based router to decide between:
          - conversational (explanations, schema questions, follow-ups about prior results)
          - report_sql (needs SQL to be generated and executed)
        Returns dict with {route, reason}
        """
        self._ensure_initialized()
        if not self._llm:
            # Safe fallback: use existing conversational keyword detector; otherwise treat as report/data.
            if self._conversational.is_conversational_query(question):
                return {"route": "conversational", "reason": "fallback_keyword"}
            return {"route": "report_sql", "reason": "fallback_default"}

        # Load prompt from external file
        sys_prompt = self._prompt_loader.get_prompt("orchestrator", "system_prompt")

        prev_sql = (previous_sql_query or "").strip()
        conv_history = (conversation_history or "").strip()
        
        user_prompt = json.dumps(
            {
                "question": question,
                "has_previous_sql_query": bool(prev_sql),
                "previous_sql_query_preview": prev_sql[:500] if prev_sql else "",
                "has_conversation_history": bool(conv_history),
                "conversation_history_preview": conv_history[:1000] if conv_history else "",
            },
            ensure_ascii=False,
        )

        from langchain_core.messages import SystemMessage, HumanMessage
        resp = await self._llm.ainvoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
        txt = resp.content if hasattr(resp, "content") else str(resp)

        # Best-effort JSON parse
        try:
            parsed = json.loads(txt)
        except Exception:
            # Try to extract JSON object from text
            import re
            m = re.search(r"\{[\s\S]*\}", txt)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = {}
            else:
                parsed = {}

        route = parsed.get("route")
        reason = parsed.get("reason", "llm_router")
        if route not in ("conversational", "report_sql"):
            # Conservative fallback
            route = "conversational" if prev_sql else "report_sql"
            reason = "llm_parse_fallback"
        return {"route": route, "reason": reason}

    async def decide(
        self,
        *,
        db: Session,
        question: str,
        query_key: Optional[str] = None,
        use_predefined: bool = True,
        previous_sql_query: Optional[str] = None,
        conversation_history: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Returns:
          { "route": "predefined", "predefined_key": str }
          { "route": "report_sql" }
          { "route": "conversational" }
        """

        if use_predefined:
            predefined_key = query_key or match_question_to_predefined(db, question)
            if predefined_key:
                return {"route": "predefined", "predefined_key": predefined_key}

        # Resolve semantic layer context (Tier 2 deterministic resolver)
        semantic_context = None
        try:
            sls = get_semantic_layer_service()
            if sls and settings.SEMANTIC_LAYER_ENABLED:
                semantic_context = sls.resolve_query(question)
                _logger.debug(
                    f"Orchestrator: Semantic layer resolved {len(semantic_context.metrics)} metrics, "
                    f"{len(semantic_context.joins)} joins for query"
                )
        except Exception as e:
            _logger.warning(f"Semantic layer resolution failed: {e}")

        # ── Fast deterministic routing (skip LLM when intent is obvious) ──
        deterministic = self._deterministic_route(question, semantic_context)
        if deterministic is not None:
            route_result = deterministic
            _logger.info(f"Orchestrator: deterministic route → {route_result['route']} ({route_result['reason']})")
        else:
            # Ambiguous — fall back to LLM routing
            route_result = await self._llm_route(question, previous_sql_query, conversation_history)

        # Attach semantic context to route result so downstream agents can use it
        if semantic_context:
            route_result["semantic_context"] = semantic_context

        return route_result

    # ──────────────────────────────────────────────────────────────────────
    # Deterministic routing — avoids an LLM call for ~70-80% of queries
    # ──────────────────────────────────────────────────────────────────────

    # Data-oriented keywords → strong signal for report_sql
    _REPORT_KEYWORDS = {
        "show", "list", "display", "get", "fetch", "retrieve",
        "total", "count", "sum", "average", "avg", "min", "max",
        "trend", "compare", "comparison", "distribution",
        "top", "bottom", "highest", "lowest", "rank",
        "how many", "what is the", "what are the",
        "percentage", "ratio", "rate",
        "monthly", "quarterly", "yearly", "daily", "weekly",
        "branch", "customer", "loan", "product", "npa", "dpd",
        "overdue", "outstanding", "exposure", "provision",
        "write-off", "writeoff", "write off",
        "give me", "find", "report", "breakdown",
    }

    # Conversational keywords → strong signal for conversational
    _CONVERSATIONAL_KEYWORDS = {
        "hello", "hi", "hey", "good morning", "good afternoon",
        "good evening", "thank", "thanks", "bye", "goodbye",
        "what can you", "help me", "how to use", "how do i",
        "capabilities", "features", "who are you", "what are you",
        "what tables", "which tables", "list tables", "show tables",
        "what columns", "which columns", "schema", "explain",
        "database structure", "table structure",
    }

    def _deterministic_route(
        self,
        question: str,
        semantic_context: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Return ``{"route": ..., "reason": ...}`` if the intent is obvious,
        or ``None`` to fall through to LLM routing.
        """
        q = question.lower().strip()

        # ── Check conversational signals first ────────────────────────────
        for kw in self._CONVERSATIONAL_KEYWORDS:
            if kw in q:
                return {"route": "conversational", "reason": "deterministic_keyword"}

        # ── Check report/data signals ─────────────────────────────────────
        report_hits = sum(1 for kw in self._REPORT_KEYWORDS if kw in q)

        # If semantic layer resolved metrics or joins, it's almost certainly a data query
        has_semantic_hits = (
            semantic_context is not None
            and hasattr(semantic_context, "metrics")
            and len(semantic_context.metrics) > 0
        )

        if report_hits >= 2 or has_semantic_hits:
            return {"route": "report_sql", "reason": "deterministic_keyword"}

        # Single report keyword + question mark → still likely report
        if report_hits == 1 and "?" in q:
            return {"route": "report_sql", "reason": "deterministic_keyword"}

        # Ambiguous — let LLM decide
        return None

    @property
    def conversational(self) -> ConversationalAgent:
        return self._conversational


