"""
SQLMaker Agent (LLM)

Specialized LLM agent that generates a SQL Server SELECT query for report/data questions
using ONLY the 8 BIU Star Schema tables. It does not execute SQL.
"""

from typing import Optional, Dict, Any, Set, Tuple, List
import logging
import re
import json

from app.core.config import settings
from app.services.sql_agent import SQLAgentService
from app.services.vector_knowledge_base import get_vector_knowledge_base
from app.services.prompt_loader import get_prompt_loader

_logger = logging.getLogger(__name__)


class SQLMakerAgent:
    def __init__(self, db_url: str):
        self.db_url = db_url
        self._llm = None
        self._schema_provider = SQLAgentService(db_url)
        self._knowledge_base = None  # Lazy initialization - only create when needed
        self._initialized = False
        self._prompt_loader = get_prompt_loader()
        self._column_cache: Dict[str, Set[str]] = {}  # {TABLE_NAME: {col1, col2, ...}}
        self._column_cache_loaded = False

    def _ensure_initialized(self):
        if self._initialized:
            return
        try:
            from app.core.llm_factory import get_llm

            self._llm = get_llm(temperature=0.0)
            self._initialized = True
        except Exception as e:
            _logger.error(f"Failed to initialize SQLMaker LLM: {e}")
            self._llm = None
            self._initialized = True

    async def generate_sql(self, question: str, previous_sql_query: Optional[str] = None, conversation_history: Optional[str] = None, semantic_context=None, followup_answers: Optional[dict] = None) -> Dict[str, Any]:
        """
        Generate SQL query from natural language question.
        
        Args:
            question: The natural language question
            previous_sql_query: Previous SQL query for context (can be used for modifications)
            conversation_history: Formatted conversation history for additional context
            semantic_context: SemanticContext from SemanticLayerService (Tier 2 resolver)
            
        Returns:
          { success: True, sql_query: str }
          { success: False, error: str, sql_query: Optional[str] }
        """
        self._ensure_initialized()
        if not self._llm:
            return {
                "success": False,
                "error": "SQLMaker LLM not available. Check Azure OpenAI configuration.",
                "sql_query": None,
            }

        try:
            schema_info = self._schema_provider.get_schema_info()
        except Exception as e:
            schema_info = ""
            _logger.warning(f"SQLMaker could not load schema info: {e}")
        
        # Get actual table list from KB database to enforce strict table usage
        # SQLMaker should only use tables from KB database (regulatory_data_mart), not app database
        actual_tables = []
        try:
            from app.services.schema_helper import get_all_tables
            from app.core.database import get_kb_engine
            engine = get_kb_engine()
            actual_tables = get_all_tables(engine)
            _logger.debug(f"SQLMaker: Found {len(actual_tables)} actual tables in KB database")
        except Exception as e:
            _logger.warning(f"SQLMaker could not get actual table list from KB database: {e}")
            actual_tables = []

        # Get domain knowledge context from vector knowledge base (lazy initialization)
        domain_knowledge = None
        try:
            # Lazy initialize vector KB only when needed
            if self._knowledge_base is None:
                try:
                    self._knowledge_base = get_vector_knowledge_base()
                except Exception as e:
                    _logger.debug(f"Vector KB not available: {e}. Continuing without it.")
                    self._knowledge_base = None
            
            # Only try to use vector KB if it's actually initialized and working
            if (self._knowledge_base and 
                hasattr(self._knowledge_base, '_initialized') and 
                self._knowledge_base._initialized and
                hasattr(self._knowledge_base, 'collection') and
                self._knowledge_base.collection is not None):
                
                # Extract table names from question dynamically
                # Use schema helper to get all tables from KB database, then check which ones are mentioned
                question_lower = question.lower()
                mentioned_tables = []
                try:
                    from app.services.schema_helper import get_tables_from_sql, get_all_tables
                    from app.core.database import get_kb_engine
                    
                    # Get all tables from KB database dynamically (not app database)
                    engine = get_kb_engine()
                    all_tables = get_all_tables(engine)
                    
                    # Check which tables are mentioned in the question
                    for table in all_tables:
                        if table.lower() in question_lower:
                            mentioned_tables.append(table)
                except Exception as e:
                    _logger.debug(f"Could not get tables dynamically: {e}. Continuing without table filtering.")
                    mentioned_tables = None
                
                # Get relevant knowledge from vector DB with enhanced retrieval
                domain_knowledge = self._knowledge_base.get_relevant_knowledge(
                    question=question,
                    table_names=mentioned_tables if mentioned_tables else None,
                    knowledge_types=['column_definition', 'table_schema', 'data_patterns', 'business_rule'],
                    max_results=15,  # Increased from 10 for better table/synonym discovery
                    min_relevance_score=None  # Return all results, sorted by relevance
                )
        except Exception as e:
            _logger.debug(f"Could not retrieve knowledge from vector KB: {e}. Continuing without it.")
            domain_knowledge = None
        except Exception as e:
            domain_knowledge = ""
            _logger.warning(f"SQLMaker could not load domain knowledge: {e}")

        # Use LLM to intelligently decide if previous SQL should be reused
        should_reuse_previous_sql = False
        if followup_answers and previous_sql_query and previous_sql_query.strip():
            # Follow-up clarifications always refine the existing SQL — skip the LLM decision
            should_reuse_previous_sql = True
            _logger.info("SQLMaker: follow-up answers present — forcing SQL reuse/modification")
        elif previous_sql_query and previous_sql_query.strip():
            # Ask LLM to decide if the previous SQL is related to the new question
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                
                decision_prompt = self._prompt_loader.get_prompt("sql_maker", "decision_prompt")
                
                decision_input = json.dumps({
                    "previous_sql_query": previous_sql_query[:500],  # Truncate for token efficiency
                    "new_question": question
                }, ensure_ascii=False)
                
                decision_resp = await self._llm.ainvoke([
                    SystemMessage(content=decision_prompt),
                    HumanMessage(content=decision_input)
                ])
                decision_text = decision_resp.content if hasattr(decision_resp, "content") else str(decision_resp)
                
                # Parse LLM response
                import json as json_module
                try:
                    decision_json = json_module.loads(decision_text)
                    should_reuse_previous_sql = decision_json.get("should_reuse", False)
                    _logger.info(f"LLM decision: should_reuse={should_reuse_previous_sql}, reason={decision_json.get('reason', 'N/A')}")
                except Exception as e:
                    _logger.warning(f"Could not parse LLM decision, defaulting to false: {e}")
                    should_reuse_previous_sql = False
            except Exception as e:
                _logger.warning(f"LLM decision failed, defaulting to false: {e}")
                should_reuse_previous_sql = False
        
        # Build system prompt - prioritize previous SQL reuse if LLM determined it's related
        if previous_sql_query and previous_sql_query.strip() and should_reuse_previous_sql:
            system_prompt = self._prompt_loader.get_prompt("sql_maker", "system_prompt_modify")
        else:
            # Original system prompt when no previous SQL
            system_prompt = self._prompt_loader.get_prompt("sql_maker", "system_prompt_new")

        # Build user prompt with schema + domain knowledge using template
        previous_sql_section = ""
        if previous_sql_query and previous_sql_query.strip() and should_reuse_previous_sql:
            previous_sql_section = self._prompt_loader.get_prompt(
                "sql_maker",
                "user_prompt_modify_section",
                previous_sql_query=previous_sql_query
            )
        elif previous_sql_query and previous_sql_query.strip() and not should_reuse_previous_sql:
            previous_sql_section = self._prompt_loader.get_prompt("sql_maker", "user_prompt_unrelated_section")
        
        domain_knowledge_section = ""
        if domain_knowledge:
            domain_knowledge_section = f"Domain Knowledge:\n{domain_knowledge[:3000]}\n"
        
        actual_tables_section = ""
        if actual_tables:
            actual_tables_section = (
                f"\n{'='*80}\n"
                f"CRITICAL: ACTUAL TABLES IN DATABASE (USE ONLY THESE - DO NOT INVENT OTHERS):\n"
                f"{'='*80}\n"
                f"{', '.join(sorted(actual_tables))}\n"
                f"{'='*80}\n"
                f"\nSTRICT RULE: You MUST use ONLY table names from the list above. "
                f"If you need a table that is NOT in this list, you MUST find an alternative from this list. "
                f"NEVER invent table names like 'customer_dim', 'loan_dim', etc. - use the EXACT names from the list above.\n\n"
            )
        
        # Get actual column names for tables mentioned in domain knowledge
        # This helps prevent generic column name generation by showing actual column names
        # NO HARDCODED KEYWORDS - rely entirely on domain knowledge from vector KB
        actual_columns_section = ""
        try:
            from app.services.schema_helper import get_table_columns
            from app.core.database import get_kb_engine
            
            # Identify tables based ONLY on domain knowledge (no hardcoded keywords)
            likely_tables = []
            
            # Extract table names that appear in domain knowledge
            # Domain knowledge should contain table names and their business context
            if domain_knowledge and actual_tables:
                domain_lower = domain_knowledge.lower()
                for table in actual_tables:
                    # Check if table name appears in domain knowledge (with variations)
                    table_variations = [
                        table.lower(),
                        table.replace('_', ' ').lower(),
                        table.replace('_', '').lower()
                    ]
                    if any(var in domain_lower for var in table_variations):
                        if table not in likely_tables:
                            likely_tables.append(table)
            
            # Limit to 10 tables max (increased from 3 to cover complex join scenarios)
            likely_tables = likely_tables[:10]
            
            # Get column information for tables identified from domain knowledge
            if likely_tables:
                engine = get_kb_engine()
                columns_info_parts = []
                for table in likely_tables:
                    try:
                        columns = get_table_columns(engine, table)
                        if columns:
                            cols_str = "\n  ".join([f"{col['name']} ({col['type']})" for col in columns])
                            columns_info_parts.append(f"{table}:\n  {cols_str}")
                            _logger.debug(f"SQLMaker: Got {len(columns)} columns for table {table}")
                    except Exception as e:
                        _logger.debug(f"Could not get columns for {table}: {e}")
                
                if columns_info_parts:
                    actual_columns_section = (
                        f"\n{'='*80}\n"
                        f"CRITICAL: ACTUAL COLUMN NAMES FOR RELEVANT TABLES (USE ONLY THESE EXACT NAMES):\n"
                        f"{'='*80}\n"
                        f"{chr(10).join(columns_info_parts)}\n"
                        f"{'='*80}\n"
                        f"\nSTRICT RULES:\n"
                        f"1. You MUST use ONLY the exact column names listed above (case-sensitive).\n"
                        f"2. Do NOT invent generic column names - use the EXACT names from the list above.\n"
                        f"3. Match the user's question intent to the actual column names from the schema.\n"
                        f"4. Use domain knowledge to understand which columns represent status, dates, amounts, etc.\n\n"
                    )
                    _logger.info(f"SQLMaker: Added actual column info for {len(likely_tables)} tables from domain knowledge: {likely_tables}")
        except Exception as e:
            _logger.warning(f"SQLMaker could not get actual column information: {e}")
        
        # Add conversation history context if available
        conversation_context_section = ""
        if conversation_history:
            conversation_context_section = (
                f"\n{'='*80}\n"
                f"CONVERSATION HISTORY (for context and understanding follow-up questions):\n"
                f"{'='*80}\n"
                f"{conversation_history[:2000]}\n"
                f"{'='*80}\n"
                f"\nUse this conversation history to understand the context of the current question.\n"
                f"If the user refers to 'that', 'those', 'the same', etc., they likely refer to entities from the conversation.\n\n"
            )
        
        # Build semantic layer section from Tier 2 resolver (deterministic, YAML-based)
        semantic_layer_section = ""
        if semantic_context:
            try:
                universal_rules = getattr(semantic_context, 'universal_rules', '')
                resolved_context = semantic_context.to_prompt_section(
                    max_chars=settings.SEMANTIC_LAYER_MAX_CONTEXT_CHARS
                )
                
                parts = []
                if universal_rules:
                    parts.append(
                        f"\n{'='*80}\n"
                        f"{universal_rules}\n"
                        f"{'='*80}\n"
                    )
                if resolved_context:
                    parts.append(
                        f"\n{'='*80}\n"
                        f"SEMANTIC LAYER CONTEXT (use these certified definitions and formulas):\n"
                        f"{'='*80}\n"
                        f"{resolved_context}\n"
                        f"{'='*80}\n"
                    )
                semantic_layer_section = "\n".join(parts)
                _logger.info(
                    f"SQLMaker: Injected semantic layer section ({len(semantic_layer_section)} chars) "
                    f"with {len(semantic_context.metrics)} metrics, {len(semantic_context.joins)} joins"
                )
            except Exception as e:
                _logger.warning(f"Failed to build semantic layer section: {e}")
        
        schema_context = schema_info or ""
        user_prompt = self._prompt_loader.get_prompt(
            "sql_maker",
            "user_prompt_template",
            question=question,
            previous_sql_section=previous_sql_section,
            semantic_layer_section=semantic_layer_section,
            domain_knowledge_section=domain_knowledge_section,
            actual_tables_section=actual_tables_section,
            actual_columns_section=actual_columns_section,
            schema_context=schema_context[:15000],  # Increased from 5000 to cover full schema
            conversation_context_section=conversation_context_section  # Add conversation history
        )

        # Inject physical column rules (hard constraints on which columns exist on which tables)
        try:
            physical_rules = self._prompt_loader.get_prompt("sql_maker", "physical_column_rules")
            if physical_rules:
                user_prompt += (
                    f"\n{'='*80}\n"
                    f"{physical_rules}\n"
                    f"{'='*80}\n"
                )
                _logger.info(f"SQLMaker: Injected physical_column_rules ({len(physical_rules)} chars)")
        except Exception as e:
            _logger.debug(f"Could not load physical_column_rules: {e}")

        # Inject follow-up clarifications as a clearly formatted instruction block
        if followup_answers:
            lines = [f"\n{'='*80}", "USER CLARIFICATIONS (apply ALL of these to the SQL):", "="*80]
            for q, a in followup_answers.items():
                lines.append(f"  • {q}")
                lines.append(f"    → Answer: {a}")
            lines.append("="*80)
            lines.append("CRITICAL: The SQL MUST incorporate every clarification above exactly.")
            user_prompt += "\n".join(lines) + "\n"
            _logger.info(f"SQLMaker: Injected {len(followup_answers)} follow-up clarification(s)")

        from langchain_core.messages import SystemMessage, HumanMessage

        # Pass 1: draft SQL
        resp = await self._llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        raw = resp.content if hasattr(resp, "content") else str(resp)
        sql1 = self._clean_and_extract(raw)
        
        # Apply deterministic column fixes BEFORE validation (catches known hallucinations cheaply)
        sql1, det_changes1 = self._apply_deterministic_column_fixes(sql1)
        if det_changes1:
            _logger.info(f"SQLMaker Pass 1 deterministic fixes: {det_changes1}")
        
        # Extract token usage from first response
        token_usage = self._extract_token_usage(resp)

        # If deterministic fixes flagged NEEDS_JOIN, go straight to repair with explicit info
        needs_join = [c for c in det_changes1 if c.startswith("NEEDS_JOIN:")]
        if needs_join:
            reason1 = "; ".join(needs_join)
        else:
            ok1, reason1 = self._validate_candidate(sql1)
            if ok1:
                return {"success": True, "sql_query": sql1, "attempt": 1, "token_usage": token_usage}

        # Pass 2: self-repair using validation feedback (still no explanations; SQL only)
        repair_prompt = self._build_repair_prompt(question, schema_info, sql1, reason1, actual_tables, actual_columns_section)
        # Re-inject follow-up clarifications so the repair pass also respects them
        if followup_answers:
            _lines = [f"\n{'='*80}", "USER CLARIFICATIONS (still apply ALL of these):", "="*80]
            for q, a in followup_answers.items():
                _lines.append(f"  \u2022 {q}")
                _lines.append(f"    \u2192 Answer: {a}")
            _lines.append("="*80)
            repair_prompt += "\n".join(_lines) + "\n"
        resp2 = await self._llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=repair_prompt)])
        raw2 = resp2.content if hasattr(resp2, "content") else str(resp2)
        sql2 = self._clean_and_extract(raw2)
        
        # Apply deterministic fixes to Pass 2 as well
        sql2, det_changes2 = self._apply_deterministic_column_fixes(sql2)
        if det_changes2:
            _logger.info(f"SQLMaker Pass 2 deterministic fixes: {det_changes2}")
        
        # Combine token usage from both attempts
        token_usage2 = self._extract_token_usage(resp2)
        combined_tokens = self._combine_token_usage(token_usage, token_usage2)

        ok2, reason2 = self._validate_candidate(sql2)
        if ok2:
            return {"success": True, "sql_query": sql2, "attempt": 2, "token_usage": combined_tokens}

        # Still failed after repair
        return {
            "success": False,
            "error": f"SQLMaker could not generate a valid SQL query (attempt1: {reason1}; attempt2: {reason2}).",
            "sql_query": sql2 or sql1 or None,
            "token_usage": combined_tokens
        }
    
    def _extract_token_usage(self, response) -> Dict[str, Any]:
        """Extract token usage from LLM response."""
        try:
            if hasattr(response, 'response_metadata'):
                metadata = response.response_metadata
                if 'token_usage' in metadata:
                    usage = metadata['token_usage']
                    return {
                        "prompt_tokens": usage.get('prompt_tokens'),
                        "completion_tokens": usage.get('completion_tokens'),
                        "total_tokens": usage.get('total_tokens')
                    }
                if 'usage' in metadata:
                    usage = metadata['usage']
                    return {
                        "prompt_tokens": usage.get('prompt_tokens'),
                        "completion_tokens": usage.get('completion_tokens'),
                        "total_tokens": usage.get('total_tokens')
                    }
            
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
    
    def _combine_token_usage(self, usage1: Dict[str, Any], usage2: Dict[str, Any]) -> Dict[str, Any]:
        """Combine token usage from multiple LLM calls."""
        def safe_add(a, b):
            if a is None and b is None:
                return None
            return (a or 0) + (b or 0)
        
        return {
            "prompt_tokens": safe_add(usage1.get("prompt_tokens"), usage2.get("prompt_tokens")),
            "completion_tokens": safe_add(usage1.get("completion_tokens"), usage2.get("completion_tokens")),
            "total_tokens": safe_add(usage1.get("total_tokens"), usage2.get("total_tokens"))
        }

    def _clean_and_extract(self, raw_text: str) -> str:
        sql = self._extract_sql(raw_text)
        sql = self._schema_provider._clean_sql_string(sql) if hasattr(self._schema_provider, "_clean_sql_string") else sql
        return sql.strip()

    # ── Shared deterministic column-fix logic (mirrors SQLValidatorAgent) ──
    # Import the canonical fix dict from the validator so both agents stay in sync.
    @staticmethod
    def _get_deterministic_fixes() -> dict:
        """Return the canonical deterministic column-fix dictionary."""
        try:
            from app.services.sql_validator_agent import SQLValidatorAgent
            return SQLValidatorAgent._DETERMINISTIC_COLUMN_FIXES
        except Exception:
            return {}

    def _apply_deterministic_column_fixes(self, sql: str) -> Tuple[str, List[str]]:
        """
        Apply deterministic column-name fixes before validation.
        Lightweight version that handles simple column swaps.
        Returns (fixed_sql, list_of_changes).
        """
        fixes = self._get_deterministic_fixes()
        if not fixes:
            return sql, []

        # Build alias → table mapping from the SQL
        alias_pattern = re.compile(
            r"\b(?:FROM|JOIN)\s+(?:\[?dbo\]?\.)?\[?(\w+)\]?\s+(?:AS\s+)?(\w+)",
            re.IGNORECASE,
        )
        aliases: Dict[str, str] = {}
        for match in alias_pattern.finditer(sql):
            table = match.group(1)
            alias = match.group(2)
            skip = {"AS", "ON", "WHERE", "AND", "OR", "SET", "SELECT",
                    "LEFT", "RIGHT", "INNER", "OUTER", "CROSS", "FULL"}
            if alias and alias.upper() not in skip:
                aliases[alias] = table

        changes: List[str] = []
        fixed_sql = sql

        for (target_table, wrong_col), correct_col in fixes.items():
            refs = [target_table]
            for alias, tbl in aliases.items():
                if tbl.upper() == target_table.upper():
                    refs.append(alias)

            for ref in refs:
                pattern = re.compile(
                    rf"\b{re.escape(ref)}\.{re.escape(wrong_col)}\b",
                    re.IGNORECASE,
                )
                if pattern.search(fixed_sql):
                    if correct_col is None:
                        changes.append(
                            f"NEEDS_JOIN: {ref}.{wrong_col} does not exist on {target_table}. "
                            f"Column '{wrong_col}' likely belongs on a DIM_ table — use a JOIN."
                        )
                    else:
                        fixed_sql = pattern.sub(f"{ref}.{correct_col}", fixed_sql)
                        changes.append(f"{ref}.{wrong_col} → {ref}.{correct_col}")

        if changes:
            _logger.info(f"SQLMaker deterministic fixes: {changes}")
        return fixed_sql, changes

    # ── Pre-execution column validation against INFORMATION_SCHEMA ──
    def _load_column_cache(self):
        """Load all table→columns from INFORMATION_SCHEMA once, cache for instance lifetime."""
        if self._column_cache_loaded:
            return
        try:
            from app.core.database import get_kb_engine
            from sqlalchemy import text
            engine = get_kb_engine()
            query = text("""
                SELECT TABLE_NAME, COLUMN_NAME
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = 'dbo'
                ORDER BY TABLE_NAME, ORDINAL_POSITION
            """)
            with engine.connect() as conn:
                rows = conn.execute(query).fetchall()
                for table_name, col_name in rows:
                    key = table_name.upper()
                    if key not in self._column_cache:
                        self._column_cache[key] = set()
                    self._column_cache[key].add(col_name.upper())
            self._column_cache_loaded = True
            _logger.info(f"SQLMaker: Column cache loaded — {len(self._column_cache)} tables")
        except Exception as e:
            _logger.warning(f"SQLMaker: Could not load column cache: {e}")
            self._column_cache_loaded = True  # Don't retry on every call

    def _check_columns_against_schema(self, sql: str) -> Optional[str]:
        """
        Parse table.column references from SQL and cross-check against cached schema.
        Returns None if all columns are valid, or an error string listing invalid ones.
        """
        self._load_column_cache()
        if not self._column_cache:
            return None  # Can't validate without cache — skip

        # Build alias → table mapping
        alias_pattern = re.compile(
            r"\b(?:FROM|JOIN)\s+(?:\[?dbo\]?\.)?\[?(\w+)\]?\s+(?:AS\s+)?(\w+)",
            re.IGNORECASE,
        )
        aliases: Dict[str, str] = {}
        for match in alias_pattern.finditer(sql):
            table = match.group(1)
            alias = match.group(2)
            skip = {"AS", "ON", "WHERE", "AND", "OR", "SET", "SELECT",
                    "LEFT", "RIGHT", "INNER", "OUTER", "CROSS", "FULL"}
            if alias and alias.upper() not in skip:
                aliases[alias.upper()] = table.upper()

        # Extract all prefix.column references
        col_pattern = re.compile(r"(\w+)\.(\w+)")
        invalid = []
        for match in col_pattern.finditer(sql):
            prefix = match.group(1).upper()
            col = match.group(2).upper()
            # Skip numeric decimals
            if prefix.isdigit():
                continue
            # Resolve alias to table
            table = aliases.get(prefix, prefix)
            # Skip if table not in cache (could be a CTE or sub-select alias)
            if table not in self._column_cache:
                continue
            if col not in self._column_cache[table]:
                invalid.append(f"{table}.{col}")

        if invalid:
            return f"invalid_columns: {', '.join(sorted(set(invalid)))}"
        return None

    def _validate_candidate(self, sql: str) -> Tuple[bool, str]:
        if not sql:
            return False, "empty_sql"
        # Prefer the same validator used elsewhere (blocks unsafe ops, requires SELECT)
        if hasattr(self._schema_provider, "validate_sql"):
            if not self._schema_provider.validate_sql(sql):
                return False, "failed_validate_sql"
        # Extra cheap guardrails
        if "SELECT" not in sql.upper():
            return False, "missing_select"
        if "`" in sql:
            return False, "contains_backticks"
        if "```" in sql:
            return False, "contains_fences"
        # Pre-execution column validation against real schema
        col_error = self._check_columns_against_schema(sql)
        if col_error:
            _logger.warning(f"SQLMaker pre-exec column check failed: {col_error}")
            return False, col_error
        return True, "ok"

    def _build_repair_prompt(self, question: str, schema_info: str, bad_sql: str, failure_reason: str, actual_tables: list = None, actual_columns_section: str = "") -> str:
        # Get domain knowledge for repair attempt too
        try:
            domain_knowledge = self._knowledge_base.get_context_for_sql_generation(question)
        except Exception as e:
            domain_knowledge = ""
            _logger.warning(f"SQLMaker could not load domain knowledge for repair: {e}")
        
        # Get actual table list from KB database for repair prompt too
        actual_tables_repair = actual_tables or []
        if not actual_tables_repair:
            try:
                from app.services.schema_helper import get_all_tables
                from app.core.database import get_kb_engine
                engine = get_kb_engine()
                actual_tables_repair = get_all_tables(engine)
            except Exception as e:
                _logger.debug(f"Could not get actual table list for repair: {e}")
                actual_tables_repair = []
        
        domain_knowledge_section = ""
        if domain_knowledge:
            domain_knowledge_section = f"Domain Knowledge:\n{domain_knowledge[:2000]}\n\n"
        
        actual_tables_section = ""
        if actual_tables_repair:
            actual_tables_section = (
                f"\n{'='*80}\n"
                f"CRITICAL: ACTUAL TABLES IN DATABASE (USE ONLY THESE - DO NOT INVENT OTHERS):\n"
                f"{'='*80}\n"
                f"{', '.join(sorted(actual_tables_repair))}\n"
                f"{'='*80}\n"
                f"\nSTRICT RULE: You MUST use ONLY table names from the list above. "
                f"If you need a table that is NOT in this list, you MUST find an alternative from this list. "
                f"NEVER invent table names like 'customer_dim', 'loan_dim', etc. - use the EXACT names from the list above.\n\n"
            )
        
        # If actual_columns_section was not provided, try to get it for repair
        repair_columns_section = actual_columns_section
        if not repair_columns_section:
            try:
                from app.services.schema_helper import get_table_columns
                from app.core.database import get_kb_engine
                
                # Extract table names from domain knowledge (NO HARDCODED KEYWORDS)
                likely_tables = []
                if domain_knowledge and actual_tables_repair:
                    domain_lower = domain_knowledge.lower()
                    for table in actual_tables_repair:
                        table_variations = [
                            table.lower(),
                            table.replace('_', ' ').lower(),
                            table.replace('_', '').lower()
                        ]
                        if any(var in domain_lower for var in table_variations):
                            if table not in likely_tables:
                                likely_tables.append(table)
                
                if likely_tables:
                    engine = get_kb_engine()
                    columns_info_parts = []
                    for table in likely_tables[:2]:  # Limit to 2 for repair
                        try:
                            columns = get_table_columns(engine, table)
                            if columns:
                                cols_str = "\n  ".join([f"{col['name']} ({col['type']})" for col in columns])
                                columns_info_parts.append(f"{table}:\n  {cols_str}")
                        except Exception as e:
                            _logger.debug(f"Could not get columns for {table} in repair: {e}")
                    
                    if columns_info_parts:
                        repair_columns_section = (
                            f"\n{'='*80}\n"
                            f"CRITICAL: ACTUAL COLUMN NAMES FOR RELEVANT TABLES (USE ONLY THESE EXACT NAMES):\n"
                            f"{'='*80}\n"
                            f"{chr(10).join(columns_info_parts)}\n"
                            f"{'='*80}\n"
                            f"\nSTRICT RULES: Use ONLY the exact column names listed above. Do NOT invent generic names.\n\n"
                        )
            except Exception as e:
                _logger.debug(f"Could not get column info for repair: {e}")
        
        repair_prompt = self._prompt_loader.get_prompt(
            "sql_maker",
            "repair_prompt_template",
            question=question,
            domain_knowledge_section=domain_knowledge_section,
            actual_tables_section=actual_tables_section,
            actual_columns_section=repair_columns_section,
            schema_info=(schema_info or '')[:5000],
            bad_sql=bad_sql,
            failure_reason=failure_reason
        )
        
        # Inject physical column rules into repair prompt too
        try:
            physical_rules = self._prompt_loader.get_prompt("sql_maker", "physical_column_rules")
            if physical_rules:
                repair_prompt += f"\n\n{physical_rules}\n"
        except Exception:
            pass
        
        return repair_prompt

    def _extract_sql(self, text: str) -> str:
        if not text:
            return ""

        # Strip markdown fences if model ignored instructions
        text = re.sub(r"```sql\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"```", "", text)

        # Take substring starting at the first SELECT
        m = re.search(r"\bSELECT\b", text, flags=re.IGNORECASE)
        if m:
            text = text[m.start() :]

        # If it returned multiple statements, keep first SELECT statement-ish chunk
        # (best-effort; validator will still block non-SELECT ops)
        parts = re.split(r";\s*\n|\n\s*\n", text)
        candidate = parts[0].strip() if parts else text.strip()

        return candidate.strip()


