"""
Conversational Agent for handling non-SQL queries
Uses LLM to generate natural, contextual responses for conversational queries
"""
from typing import Dict, Any, Optional
from app.core.config import settings
from app.services.prompt_loader import get_prompt_loader
import logging
import re
import datetime as _dt

from sqlalchemy import text, bindparam
from sqlalchemy import create_engine

_logger = logging.getLogger(__name__)


class ConversationalAgent:
    """
    Handles conversational queries that don't require SQL generation
    Uses LLM to generate natural, contextual responses
    Examples: greetings, capability questions, schema inquiries
    """
    
    def __init__(self, db_url: str = None):
        self.db_url = db_url
        self._llm = None
        self._sql_agent = None
        self._engine = None
        self._knowledge_base = None  # Vector knowledge base for rich context
        self._initialized = False
        self._prompt_loader = get_prompt_loader()
    
    def _ensure_initialized(self):
        """Lazy initialization of LLM and schema access"""
        if self._initialized:
            return
        
        try:
            # Initialize LLM for conversational responses using factory
            from app.core.llm_factory import get_llm
            
            self._llm = get_llm(temperature=0.7)  # Slightly higher for more natural conversation
            _logger.info(f"✅ Conversational LLM initialized (provider: {settings.LLM_PROVIDER})")
            
            # For schema-related questions, we need access to schema info
            # Use lightweight SQLAlchemy engine for direct queries (don't require SQLAgentService)
            if self.db_url:
                try:
                    self._engine = create_engine(self.db_url, pool_pre_ping=True)
                    _logger.info("✅ SQLAlchemy engine initialized for conversational agent")
                except Exception as e:
                    _logger.warning(f"Could not create SQLAlchemy engine for conversational agent: {e}")
                    self._engine = None
                
                # SQLAgentService is optional - only initialize if needed (lazy)
                # Don't initialize here to avoid SQLDatabase initialization errors
                self._sql_agent = None
                _logger.info("✅ Schema access will be available via direct queries (SQLAgentService lazy-loaded if needed)")
            
            # Initialize vector knowledge base for rich business context
            try:
                from app.services.vector_knowledge_base import get_vector_knowledge_base
                self._knowledge_base = get_vector_knowledge_base()
                _logger.info("✅ Knowledge base access initialized for conversational agent")
            except Exception as e:
                _logger.debug(f"Vector KB not available for conversational agent: {e}. Continuing without it.")
                self._knowledge_base = None
            
            self._initialized = True
        except Exception as e:
            _logger.error(f"Failed to initialize conversational agent: {str(e)}")
            self._llm = None
            self._sql_agent = None
            self._initialized = True
    
    def is_conversational_query(self, question: str) -> bool:
        """
        Detect if a query is conversational (doesn't need SQL generation)
        """
        question_lower = question.lower().strip()
        
        # Greetings and casual conversation
        greetings = ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening']
        if any(question_lower.startswith(g) for g in greetings):
            return True
        
        # Questions about capabilities
        capability_keywords = [
            'what can you do', 'what do you do', 'help', 'capabilities', 
            'features', 'what are you', 'who are you', 'introduction'
        ]
        if any(keyword in question_lower for keyword in capability_keywords):
            return True
        
        # Questions about schema/tables (informational, not SQL generation)
        schema_keywords = [
            'what tables', 'which tables', 'list tables', 'show tables',
            'how many tables', 'how many table',
            'what columns', 'which columns', 'list columns', 'show columns',
            'how many columns', 'how many column',
            'tables have', 'table has', 'tables with', 'table with',
            'columns in', 'column in', 'fields in', 'field in',
            'schema', 'database structure', 'table structure',
            'kyc related', 'kyc field', 'kyc column'
        ]
        if any(keyword in question_lower for keyword in schema_keywords):
            return True
        
        # Questions about the system
        system_keywords = [
            'how does this work', 'how to use', 'how do i', 'tutorial',
            'guide', 'instructions', 'explain'
        ]
        if any(keyword in question_lower for keyword in system_keywords):
            return True
        
        return False
    
    async def handle_query(self, question: str, previous_sql_query: Optional[str] = None, conversation_history: Optional[str] = None) -> Dict[str, Any]:
        """
        Handle conversational query using LLM to generate natural response
        
        Args:
            question: The user's question
            previous_sql_query: The previous SQL query for context
            conversation_history: Formatted conversation history string for context
        """
        self._ensure_initialized()
        
        if not self._llm:
            # Fallback if LLM not available
            return {
                "success": True,
                "answer": "I'm here to help you query your data using natural language. Please ask me questions about your data, or use predefined queries from the sidebar.",
                "sql_query": None,
                "is_conversational": True
            }
        
        # Get schema information and knowledge base context if needed
        schema_context = ""
        knowledge_context = ""
        question_lower = question.lower().strip()
        
        # Check if this is a data/schema/column meaning question
        is_data_question = any(keyword in question_lower for keyword in [
            'table', 'column', 'schema', 'field', 'kyc', 'structure',
            'what does', 'what is', 'what are', 'meaning', 'mean', 'represents',
            'contains', 'data', 'values', 'valid', 'pattern'
        ])
        
        # For schema-related questions, include schema info
        # Use direct database queries instead of SQLAgentService to avoid initialization errors
        if is_data_question:
            try:
                # Get schema info directly from database (lightweight, no SQLAgentService needed)
                schema_context = self._get_schema_info_direct()
            except Exception as e:
                _logger.warning(f"Could not get schema info: {str(e)}")
                schema_context = ""
            
            # Get rich business context from knowledge base
            if self._knowledge_base:
                try:
                    # Check if KB is initialized
                    if (hasattr(self._knowledge_base, '_initialized') and 
                        self._knowledge_base._initialized and
                        hasattr(self._knowledge_base, 'collection') and
                        self._knowledge_base.collection is not None):
                        
                        # Get relevant knowledge for answering the question
                        knowledge_context = self._knowledge_base.get_relevant_knowledge(
                            question=question,
                            table_names=None,  # Don't filter by table - get all relevant knowledge
                            knowledge_types=['table_schema', 'column_definition', 'data_patterns'],
                            max_results=8,  # Get top 8 most relevant chunks
                            min_relevance_score=None  # Return all results, sorted by relevance
                        )
                        _logger.debug(f"Retrieved knowledge context for conversational agent: {len(knowledge_context)} chars")
                except Exception as e:
                    _logger.debug(f"Could not retrieve knowledge from KB: {e}")
                    knowledge_context = ""
        
        # Build prompt for LLM from external file
        system_prompt = self._prompt_loader.get_prompt("conversational_agent", "system_prompt")
        
        # Add follow-up guidance
        system_prompt += self._prompt_loader.get_prompt("conversational_agent", "followup_guidance")
        
        prior_sql_context = ""
        source_tables_context = ""
        freshness_context = ""
        conversation_context = ""
        
        # Add conversation history for context
        if conversation_history:
            conversation_context = f"\n\nPrevious Conversation History:\n{conversation_history[:2000]}"
        
        if previous_sql_query:
            prior_sql_context = f"\n\nPrevious SQL (for context):\n{previous_sql_query}"
            try:
                tables = self._extract_tables_from_sql(previous_sql_query)
                if tables:
                    source_tables_context = "\n\nSource tables used in the previous SQL:\n" + "\n".join(
                        [f"- {t}" for t in tables]
                    )
                    # Compute real freshness signals (max date/timestamp + lag) and pass to LLM
                    freshness = self._compute_freshness(tables)
                    if freshness:
                        freshness_context = (
                            "\n\nFreshness metadata (computed from database):\n"
                            + "\n".join(
                                [
                                    f"- {t}: max({meta.get('column')})={meta.get('max_value')} (lag_days={meta.get('lag_days')})"
                                    for t, meta in freshness.items()
                                ]
                            )
                        )
            except Exception:
                # Non-fatal; still pass previous SQL to LLM
                source_tables_context = ""
                freshness_context = ""

        # If the question is about data freshness/refresh but we have no previous SQL to derive tables
        # from, run a global freshness check against all known fact tables.
        if not freshness_context and self._is_freshness_question(question_lower):
            freshness_context = self._get_global_freshness_context()
            # If the DB-driven freshness check failed (engine unavailable or no FACT tables found),
            # try a direct hard-coded query against the primary snapshot table as last resort.
            if not freshness_context:
                direct = self._get_direct_freshness_answer()
                if direct:
                    return {
                        "success": True,
                        "answer": direct,
                        "sql_query": None,
                        "is_conversational": True,
                        "token_usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
                    }

        user_prompt = self._prompt_loader.get_prompt(
            "conversational_agent",
            "user_prompt_template",
            question=question,
            schema_context=schema_context,
            knowledge_context=knowledge_context,  # Add knowledge base context
            prior_sql_context=prior_sql_context,
            source_tables_context=source_tables_context,
            freshness_context=freshness_context,
            conversation_context=conversation_context  # Add conversation history context
        )
        
        try:
            # Use LLM to generate response
            from langchain_core.messages import HumanMessage, SystemMessage
            
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]
            
            response = await self._llm.ainvoke(messages)
            answer = response.content if hasattr(response, 'content') else str(response)
            
            # Extract token usage from response
            token_usage = self._extract_token_usage(response)
            
            _logger.info(f"✅ Conversational LLM response generated for: {question[:50]} (tokens: {token_usage.get('total_tokens', 'N/A')})")
            
            return {
                "success": True,
                "answer": answer,
                "sql_query": None,
                "is_conversational": True,
                "token_usage": token_usage
            }
        except Exception as e:
            _logger.error(f"Error generating conversational response: {str(e)}")
            # Fallback response
            return {
                "success": True,
                "answer": f"I understand you're asking: '{question}'. I'm designed to help you query your database using natural language. If you're looking for data, try asking questions like 'List customers by state' or 'How many accounts are active?'. You can also browse predefined queries from the sidebar for guaranteed accurate results!",
                "sql_query": None,
                "is_conversational": True,
                "token_usage": None
            }
    
    def _extract_token_usage(self, response) -> Dict[str, Any]:
        """
        Extract token usage information from LLM response.
        
        Args:
            response: LLM response object
            
        Returns:
            Dictionary with prompt_tokens, completion_tokens, total_tokens
        """
        try:
            # Try to get token usage from response metadata
            if hasattr(response, 'response_metadata'):
                metadata = response.response_metadata
                if 'token_usage' in metadata:
                    usage = metadata['token_usage']
                    return {
                        "prompt_tokens": usage.get('prompt_tokens'),
                        "completion_tokens": usage.get('completion_tokens'),
                        "total_tokens": usage.get('total_tokens')
                    }
                # Azure OpenAI format
                if 'usage' in metadata:
                    usage = metadata['usage']
                    return {
                        "prompt_tokens": usage.get('prompt_tokens'),
                        "completion_tokens": usage.get('completion_tokens'),
                        "total_tokens": usage.get('total_tokens')
                    }
            
            # Try usage_metadata (newer LangChain versions)
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage = response.usage_metadata
                return {
                    "prompt_tokens": usage.get('input_tokens') or usage.get('prompt_tokens'),
                    "completion_tokens": usage.get('output_tokens') or usage.get('completion_tokens'),
                    "total_tokens": usage.get('total_tokens')
                }
            
            return {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
        except Exception as e:
            _logger.debug(f"Could not extract token usage: {e}")
            return {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}

    def _get_direct_freshness_answer(self) -> Optional[str]:
        """
        Last-resort direct freshness check when the dynamic FACT-table scan fails.
        Tries known primary fact/snapshot tables in priority order and returns a
        pre-formatted plain-English answer without involving the LLM.
        """
        if not self._engine:
            return None

        # Priority-ordered list of (table, date_column) to try
        candidates = [
            ("FACT_LOAN_DAILY_SNAPSHOT", "snapshot_date"),
            ("FACT_LOAN_DAILY_SNAPSHOT", "load_timestamp"),
            ("FACT_LOAN_APPLICATION", "application_date"),
            ("FACT_PROVISIONING_SNAPSHOT", "snapshot_date"),
            ("FACT_DPD_HISTORY", "snapshot_date"),
            ("FACT_PAYMENT_TRANSACTION", "transaction_date"),
        ]

        today = _dt.date.today()
        lines = []
        try:
            with self._engine.connect() as conn:
                for table, col in candidates:
                    try:
                        val = conn.execute(
                            text(f"SELECT MAX([{col}]) FROM dbo.[{table}]")
                        ).scalar()
                        if val is not None:
                            try:
                                max_date = val.date() if hasattr(val, "date") else val
                                lag = (today - max_date).days if isinstance(max_date, _dt.date) else "?"
                            except Exception:
                                lag = "?"
                            lines.append(f"- **{table}**: last refreshed on **{val}** ({lag} days ago)")
                    except Exception:
                        continue
        except Exception as e:
            _logger.warning(f"Direct freshness answer failed: {e}")
            return None

        if not lines:
            return None
        return "Here is the data freshness status:\n" + "\n".join(lines)

    def _is_freshness_question(self, question_lower: str) -> bool:
        """Return True if the question is asking about data freshness / last refresh date."""
        freshness_keywords = [
            'refresh', 'refreshed', 'last updated', 'last update', 'data age',
            'how old', 'how fresh', 'when was', 'stale', 'latest data',
            'data date', 'as of', 'last loaded', 'data loaded', 'snapshot date',
        ]
        return any(kw in question_lower for kw in freshness_keywords)

    def _get_global_freshness_context(self) -> str:
        """
        Query all FACT tables in the database for their most-recent date column value.
        Used as fallback when no previous_sql_query is available to derive tables from.
        Returns a formatted freshness context string.
        """
        if not self._engine:
            return ""
        try:
            # Discover FACT tables (the ones that hold transactional / snapshot data)
            fact_tables_q = text(
                """
                SELECT TABLE_NAME
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = 'dbo'
                  AND TABLE_TYPE = 'BASE TABLE'
                  AND TABLE_NAME LIKE 'FACT%'
                ORDER BY TABLE_NAME
                """
            )
            with self._engine.connect() as conn:
                rows = conn.execute(fact_tables_q).fetchall()
                fact_tables = [r[0] for r in rows]

            if not fact_tables:
                return ""

            freshness = self._compute_freshness(fact_tables)
            if not freshness:
                return ""

            lines = [
                f"- {t}: max({meta.get('column')})={meta.get('max_value')} (lag_days={meta.get('lag_days')})"
                for t, meta in freshness.items()
            ]
            return "\n\nGlobal data freshness (all fact tables in database):\n" + "\n".join(lines)
        except Exception as e:
            _logger.warning(f"Global freshness check failed: {e}")
            return ""

    def _compute_freshness(self, tables: list) -> Dict[str, Dict[str, Any]]:
        """
        Compute per-table freshness using real DB values.
        Prefers audit columns (configurable via AUDIT_COLUMNS setting), else best max across other date-like columns.
        Returns dict: { table: {column, max_value, lag_days} }
        """
        if not self._engine or not tables:
            return {}

        today = _dt.date.today()
        freshness: Dict[str, Dict[str, Any]] = {}

        # Load columns for these tables
        cols_q = (
            text(
                """
                SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = 'dbo'
                  AND TABLE_NAME IN :tables
                """
            )
            .bindparams(bindparam("tables", expanding=True))
        )

        with self._engine.connect() as conn:
            rows = conn.execute(cols_q, {"tables": list(tables)}).fetchall()

            by_table: Dict[str, list] = {}
            for t, c, dt in rows:
                by_table.setdefault(t, []).append((c, (dt or "").lower()))

            date_types = {"date", "datetime", "datetime2", "smalldatetime", "datetimeoffset", "timestamp"}

            def _try_max(table: str, col: str):
                q = text(f"SELECT MAX([{col}]) AS max_val FROM dbo.[{table}]")
                return conn.execute(q).scalar()

            for t in tables:
                cols = by_table.get(t, [])
                if not cols:
                    continue

                # Candidates
                candidates = []
                for c, dt in cols:
                    name = (c or "").upper()
                    if dt in date_types or name.endswith("_DT") or name.endswith("_DATE") or "DATE" in name:
                        candidates.append(c)

                # Get audit column names from config (generic, not hardcoded)
                audit_columns = [col.strip().upper() for col in settings.AUDIT_COLUMNS.split(",") if col.strip()]
                
                preferred = []
                for c in audit_columns:
                    if any(colname.upper() == c for colname, _ in cols):
                        preferred.append(c)

                # Business date columns are those that aren't audit columns
                business = [c for c in sorted(set(candidates)) if c.upper() not in audit_columns]

                chosen_col = None
                max_val = None

                # Prefer audit columns
                for c in preferred:
                    v = _try_max(t, c)
                    if v is not None:
                        chosen_col = c
                        max_val = v
                        break

                # Else best business date
                if max_val is None and business:
                    best = None
                    best_col = None
                    for c in business[:8]:
                        v = _try_max(t, c)
                        if v is not None and (best is None or v > best):
                            best = v
                            best_col = c
                    if best is not None:
                        chosen_col = best_col
                        max_val = best

                if chosen_col:
                    lag_days = None
                    try:
                        max_date = max_val.date() if hasattr(max_val, "date") else max_val
                        if isinstance(max_date, _dt.date):
                            lag_days = (today - max_date).days
                    except Exception:
                        lag_days = None

                    freshness[t] = {
                        "column": chosen_col,
                        "max_value": str(max_val) if max_val is not None else None,
                        "lag_days": lag_days,
                    }

        return freshness

    def _get_schema_info_direct(self) -> str:
        """
        Get basic schema information directly from database without requiring SQLAgentService.
        This is a lightweight alternative for simple schema questions.
        """
        if not self._engine:
            return ""
        
        try:
            # Get table count
            table_count_query = text("""
                SELECT COUNT(*) as table_count
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = 'dbo'
                  AND TABLE_TYPE = 'BASE TABLE'
            """)
            
            with self._engine.connect() as conn:
                result = conn.execute(table_count_query)
                table_count = result.scalar()
                
                # Get list of tables (limit to 20 for token efficiency)
                tables_query = text("""
                    SELECT TOP 20 TABLE_NAME
                    FROM INFORMATION_SCHEMA.TABLES
                    WHERE TABLE_SCHEMA = 'dbo'
                      AND TABLE_TYPE = 'BASE TABLE'
                    ORDER BY TABLE_NAME
                """)
                tables_result = conn.execute(tables_query)
                table_names = [row[0] for row in tables_result]
                
                schema_info = f"Database contains {table_count} tables."
                if table_names:
                    schema_info += f"\nSample tables: {', '.join(table_names)}"
                    if table_count > 20:
                        schema_info += f" (and {table_count - 20} more)"
                
                return f"\n\nDatabase Schema Information:\n{schema_info}"
        except Exception as e:
            _logger.debug(f"Could not get schema info directly: {e}")
            return ""
    
    def _extract_tables_from_sql(self, sql: str) -> list:
        """
        Best-effort extraction of table names from SQL Server query.
        Returns unique table identifiers as strings (without schema brackets).
        """
        if not sql:
            return []
        cleaned = re.sub(r"```sql\s*|\s*```", "", sql, flags=re.IGNORECASE).strip()

        # Capture FROM/JOIN tokens; supports dbo.table, [dbo].[table], table alias
        pattern = re.compile(
            r"\b(?:FROM|JOIN)\s+((?:\[[^\]]+\]|\w+)(?:\.(?:\[[^\]]+\]|\w+))?)",
            re.IGNORECASE,
        )
        found = []
        for m in pattern.finditer(cleaned):
            ident = m.group(1)
            ident = ident.replace("[", "").replace("]", "")
            # Normalize dbo.table -> table (keep schema if not dbo)
            if "." in ident:
                schema, table = ident.split(".", 1)
                ident = table if schema.lower() in ("dbo",) else f"{schema}.{table}"
            found.append(ident)

        # Unique preserve order
        out = []
        seen = set()
        for t in found:
            if t and t not in seen:
                seen.add(t)
                out.append(t)
        return out
    

