"""
SQL Validator Agent

Validates SQL queries against the actual database schema and corrects them if they fail.
This agent tries to execute the query (or validate column names) and uses error messages
to generate corrected SQL.
"""

from typing import Dict, Any, Optional, Tuple, List
import logging
import re
import os
from datetime import datetime

from sqlalchemy import text, inspect
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.prompt_loader import get_prompt_loader
from app.services.orchestrator_agent import get_semantic_layer_service

# Setup dedicated logger for SQL validator debugging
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
# Don't clear handlers - we want to share with chat.py logger
if not any(isinstance(h, logging.FileHandler) and h.baseFilename == _log_file for h in _validator_logger.handlers):
    _validator_logger.addHandler(_validator_file_handler)
if settings.DEBUG:
    if not any(isinstance(h, logging.StreamHandler) for h in _validator_logger.handlers):
        _validator_logger.addHandler(logging.StreamHandler())

_logger = logging.getLogger(__name__)


def _mask_sql_for_log(sql: str) -> str:
    """Mask string literals in SQL before writing to logs (prevents PII leakage)."""
    if not sql or not settings.DATA_MASKING_ENABLED:
        return sql or ""
    from app.services.data_masking_service import get_masking_service
    return get_masking_service().mask_sql_literals(sql)


class SQLValidatorAgent:
    """Validates and corrects SQL queries using database schema validation"""
    
    # ── Deterministic column-name replacements ──────────────────────────────
    # Built from the semantic layer joins YAML. Maps (table, wrong_col) → correct_col.
    # These are the most common hallucination patterns the LLM produces.
    _DETERMINISTIC_COLUMN_FIXES: dict = {
        # ─── PK columns — LLM strips the "dim_" prefix ───
        ("DIM_BRANCH", "branch_id"): "dim_branch_id",
        ("DIM_CHANNEL", "channel_id"): "dim_channel_id",
        ("DIM_PRODUCT", "product_id"): "dim_product_id",
        ("DIM_CUSTOMER", "customer_id"): "dim_customer_id",
        ("DIM_LOAN_ACCOUNT", "loan_account_id"): "dim_loan_account_id",
        ("DIM_COLLECTOR", "collector_id"): "dim_collector_id",
        ("DIM_COLLATERAL_TYPE", "collateral_type_id"): "dim_collateral_type_id",
        ("DIM_REGULATORY_CLASSIFICATION", "regulatory_classification_id"): "dim_regulatory_classification_id",
        ("DIM_REGULATORY_CLASSIFICATION", "classification_id"): "dim_regulatory_classification_id",
        ("DIM_GL_ACCOUNT", "gl_account_id"): "dim_gl_account_id",
        ("DIM_REJECTION_REASON", "rejection_reason_id"): "dim_rejection_reason_id",
        ("DIM_PAYMENT_MODE", "payment_mode_id"): "dim_payment_mode_id",
        ("DIM_COLLECTION_OUTCOME", "collection_outcome_id"): "dim_collection_outcome_id",
        ("DIM_WRITE_OFF_REASON", "write_off_reason_id"): "dim_write_off_reason_id",
        ("DIM_RESTRUCTURING_REASON", "restructuring_reason_id"): "dim_restructuring_reason_id",
        ("DIM_DATE", "date_id"): "dim_date_id",
        ("DIM_CUSTOMER_CREDIT_PROFILE", "customer_credit_profile_id"): "dim_customer_credit_profile_id",
        ("DIM_LIMIT", "limit_id"): "dim_limit_id",
        ("DIM_SOURCE_SYSTEM", "source_system_id"): "dim_source_system_id",
        # ─── Non-existent columns — common hallucinations ───
        ("DIM_PRODUCT", "product_type"): "product_group",
        ("DIM_BRANCH", "zone"): "region",
        # ─── DIM_LOAN_ACCOUNT hallucinations (these FKs don't exist here) ───
        # LLM invents dim_branch_id and dim_product_id on DIM_LOAN_ACCOUNT.
        # The correct path is DIM_LOAN_ACCOUNT → FACT_LOAN_DAILY_SNAPSHOT → DIM_BRANCH/DIM_PRODUCT.
        ("DIM_LOAN_ACCOUNT", "dim_branch_id"): None,
        ("DIM_LOAN_ACCOUNT", "dim_product_id"): None,
        # ─── FACT_LOAN_DAILY_SNAPSHOT hallucinations ───
        ("FACT_LOAN_DAILY_SNAPSHOT", "balance"): "total_outstanding",
        ("FACT_LOAN_DAILY_SNAPSHOT", "outstanding_balance"): "total_outstanding",
        ("FACT_LOAN_DAILY_SNAPSHOT", "outstanding_amount"): "total_outstanding",
        ("FACT_LOAN_DAILY_SNAPSHOT", "loan_balance"): "total_outstanding",
        ("FACT_LOAN_DAILY_SNAPSHOT", "outstanding_exposure"): "total_outstanding",
        # ─── FACT_RECOVERY_TRANSACTION hallucinations ───
        ("FACT_RECOVERY_TRANSACTION", "recovery_amount"): "amount",
        ("FACT_RECOVERY_TRANSACTION", "recovered_amount"): "amount",
        ("FACT_RECOVERY_TRANSACTION", "recovery_date"): "transaction_date",
        ("FACT_RECOVERY_TRANSACTION", "recovery_method"): "method",
        # ─── FACT_PAYMENT_TRANSACTION hallucinations ───
        ("FACT_PAYMENT_TRANSACTION", "payment_amount"): "amount",
        ("FACT_PAYMENT_TRANSACTION", "payment_date"): "transaction_date",
        # ─── FACT_DPD_HISTORY hallucinations ───
        ("FACT_DPD_HISTORY", "dpd_bucket"): "bucket",
        ("FACT_DPD_HISTORY", "dpd_stage"): "stage",
        ("FACT_DPD_HISTORY", "days_past_due"): "dpd",
        # ─── FACT_LTV_SNAPSHOT hallucinations ───
        ("FACT_LTV_SNAPSHOT", "ltv_ratio"): "ltv",
        ("FACT_LTV_SNAPSHOT", "loan_to_value"): "ltv",
        ("FACT_LTV_SNAPSHOT", "loan_to_value_ratio"): "ltv",
        # ─── DIM_COLLATERAL_TYPE hallucinations ───
        ("DIM_COLLATERAL_TYPE", "collateral_type"): "collateral_type_name",
        ("DIM_COLLATERAL_TYPE", "type_name"): "collateral_type_name",
        ("DIM_COLLATERAL_TYPE", "name"): "collateral_type_name",
        # ─── FACT_APPLICATION_DECISION hallucinations ───
        ("FACT_APPLICATION_DECISION", "application_status"): "decision_outcome",
        ("FACT_APPLICATION_DECISION", "status"): "decision_outcome",
        ("FACT_APPLICATION_DECISION", "decision_status"): "decision_outcome",
        # ─── FACT_COLLATERAL_MASTER hallucinations ───
        ("FACT_COLLATERAL_MASTER", "collateral_value"): "pledged_amount",
        ("FACT_COLLATERAL_MASTER", "collateral_amount"): "pledged_amount",
        # ─── FACT_FEE_CHARGE_TRANSACTION hallucinations ───
        ("FACT_FEE_CHARGE_TRANSACTION", "fee_amount"): "amount",
        ("FACT_FEE_CHARGE_TRANSACTION", "charge_amount"): "amount",
        # ─── FACT_CUSTOMER_EXPOSURE_SNAPSHOT hallucinations ───
        ("FACT_CUSTOMER_EXPOSURE_SNAPSHOT", "outstanding_exposure"): "total_exposure",
        ("FACT_CUSTOMER_EXPOSURE_SNAPSHOT", "total_outstanding"): "total_exposure",
        # ─── FACT_PROVISIONING_SNAPSHOT hallucinations ───
        ("FACT_PROVISIONING_SNAPSHOT", "provisioning_amount"): "provision_amount",
        ("FACT_PROVISIONING_SNAPSHOT", "provisioning_percentage"): "provision_percentage",
        # ─── DIM_COLLECTION_OUTCOME hallucinations ───
        ("DIM_COLLECTION_OUTCOME", "outcome"): "outcome_name",
        ("DIM_COLLECTION_OUTCOME", "collection_outcome"): "outcome_name",
        # ─── DIM_REJECTION_REASON hallucinations ───
        ("DIM_REJECTION_REASON", "reason"): "rejection_reason",
        ("DIM_REJECTION_REASON", "rejection_reason_name"): "rejection_reason",
        # ─── DIM_WRITE_OFF_REASON hallucinations ───
        ("DIM_WRITE_OFF_REASON", "reason"): "write_off_reason",
        # ─── DIM_RESTRUCTURING_REASON hallucinations ───
        ("DIM_RESTRUCTURING_REASON", "reason"): "restructuring_reason",
        # ─── Dimension columns wrongly placed on FACT tables (GPT-4o-mini hallucinations) ───
        # These columns live on dimension tables, not fact tables.
        # The LLM puts them directly on the fact table instead of doing a JOIN.
        # We map them to None so the deterministic fixer can flag them for LLM repair.
        ("FACT_LOAN_APPLICATION", "branch_name"): None,
        ("FACT_LOAN_APPLICATION", "customer_name"): None,
        ("FACT_LOAN_APPLICATION", "product_name"): None,
        ("FACT_LOAN_APPLICATION", "product_group"): None,
        ("FACT_LOAN_APPLICATION", "region"): None,
        ("FACT_LOAN_APPLICATION", "loan_type"): None,
        ("FACT_LOAN_DAILY_SNAPSHOT", "branch_name"): None,
        ("FACT_LOAN_DAILY_SNAPSHOT", "customer_name"): None,
        ("FACT_LOAN_DAILY_SNAPSHOT", "product_name"): None,
        ("FACT_LOAN_DAILY_SNAPSHOT", "product_group"): None,
        ("FACT_LOAN_DAILY_SNAPSHOT", "region"): None,
        ("FACT_LOAN_DAILY_SNAPSHOT", "loan_type"): None,
    }

    # Tables that DO NOT have dim_branch_id — LLM often invents this column  
    _TABLES_WITHOUT_BRANCH_ID = {
        "DIM_LOAN_ACCOUNT",  # No dim_branch_id; reach DIM_BRANCH via FACT_LOAN_DAILY_SNAPSHOT
        "FACT_PAYMENT_TRANSACTION", "FACT_RECOVERY_TRANSACTION",
        "FACT_DPD_HISTORY", "FACT_NPA_EVENT",
        "FACT_PROVISIONING_SNAPSHOT", "FACT_COLLECTION_CASE",
        "FACT_COLLECTION_ACTIVITY", "FACT_COLLATERAL_MASTER",
        "FACT_COLLATERAL_VALUATION_SNAPSHOT", "FACT_LTV_SNAPSHOT",
        "FACT_GL_LOAN_BALANCE_SNAPSHOT", "FACT_CUSTOMER_EXPOSURE_SNAPSHOT",
        "FACT_WRITE_OFF_EVENT", "FACT_SETTLEMENT_EVENT",
        "FACT_RESTRUCTURING_EVENT", "FACT_MORATORIUM_PERIOD",
        "FACT_FIELD_VISIT", "FACT_LEGAL_CASE",
        "FACT_PROMISE_TO_PAY", "FACT_REPAYMENT_SCHEDULE",
        "FACT_INTEREST_ACCRUAL_SNAPSHOT", "FACT_FEE_CHARGE_TRANSACTION",
        "FACT_CAM_RISK_SCORE", "FACT_APPLICATION_DECISION",
        "FACT_DATA_QUALITY_ISSUE",
    }
    
    def __init__(self, db: Session):
        self.db = db
        self._llm = None
        self._knowledge_base = None  # Vector knowledge base for business context
        self._initialized = False
        self._column_cache = {}  # Cache column names per table
        self._prompt_loader = get_prompt_loader()
    
    # ── Deterministic column-name fixer (no LLM, pure regex) ────────────────
    def _apply_deterministic_column_fixes(self, sql: str) -> Tuple[str, List[str]]:
        """
        Apply deterministic column-name fixes based on _DETERMINISTIC_COLUMN_FIXES.
        Also detects and removes invalid dim_branch_id references on tables that lack it.
        Returns (fixed_sql, list_of_changes_applied).
        This runs BEFORE any LLM call to catch the most common hallucination patterns.
        """
        # Build alias → table mapping from the SQL
        alias_pattern = re.compile(
            r"\b(?:FROM|JOIN)\s+(?:\[?dbo\]?\.)?\[?(\w+)\]?\s+(?:AS\s+)?(\w+)",
            re.IGNORECASE
        )
        aliases: Dict[str, str] = {}
        for match in alias_pattern.finditer(sql):
            table = match.group(1)
            alias = match.group(2)
            if alias and alias.upper() not in ("AS", "ON", "WHERE", "AND", "OR", "SET", "SELECT", "LEFT", "RIGHT", "INNER", "OUTER", "CROSS", "FULL"):
                aliases[alias] = table

        changes: List[str] = []
        fixed_sql = sql

        for (target_table, wrong_col), correct_col in self._DETERMINISTIC_COLUMN_FIXES.items():
            # Find all aliases (and bare table names) that refer to target_table
            refs = [target_table]  # bare table name
            for alias, tbl in aliases.items():
                if tbl.upper() == target_table.upper():
                    refs.append(alias)

            for ref in refs:
                # Pattern: ref.wrong_col (word-boundary safe)
                pattern = re.compile(
                    rf"\b{re.escape(ref)}\.{re.escape(wrong_col)}\b",
                    re.IGNORECASE,
                )
                if pattern.search(fixed_sql):
                    if correct_col is None:
                        # None means this column does NOT belong on this table at all
                        # (e.g., branch_name on FACT_LOAN_APPLICATION — it lives on DIM_BRANCH).
                        # We can't do a simple swap; flag it so the LLM repair knows exactly what's wrong.
                        changes.append(
                            f"NEEDS_JOIN: {ref}.{wrong_col} does not exist on {target_table}. "
                            f"Column '{wrong_col}' likely belongs on a DIM_ table — use a JOIN instead."
                        )
                    else:
                        fixed_sql = pattern.sub(f"{ref}.{correct_col}", fixed_sql)
                        changes.append(f"{ref}.{wrong_col} → {ref}.{correct_col}")

        # ─── Detect invalid dim_branch_id on tables that don't have it ───
        # LLM often invents dim_branch_id on tables like FACT_PAYMENT_TRANSACTION
        for alias, tbl in list(aliases.items()):
            if tbl.upper() in self._TABLES_WITHOUT_BRANCH_ID:
                # Check if SQL references alias.dim_branch_id
                branch_pat = re.compile(
                    rf"\b{re.escape(alias)}\.dim_branch_id\b",
                    re.IGNORECASE,
                )
                if branch_pat.search(fixed_sql):
                    _validator_logger.warning(
                        f"⚠️ Invalid dim_branch_id on {tbl} (alias {alias}) — "
                        f"this table does NOT have dim_branch_id. "
                        f"Only FACT_LOAN_APPLICATION and FACT_LOAN_DAILY_SNAPSHOT have it."
                    )
                    changes.append(f"WARNING: {alias}.dim_branch_id invalid on {tbl}")
        # Also check bare table names
        for tbl in self._TABLES_WITHOUT_BRANCH_ID:
            branch_pat = re.compile(
                rf"\b{re.escape(tbl)}\.dim_branch_id\b",
                re.IGNORECASE,
            )
            if branch_pat.search(fixed_sql):
                _validator_logger.warning(
                    f"⚠️ Invalid dim_branch_id on {tbl} (bare ref) — "
                    f"this table does NOT have dim_branch_id."
                )
                if f"WARNING: {tbl}.dim_branch_id invalid on {tbl}" not in changes:
                    changes.append(f"WARNING: {tbl}.dim_branch_id invalid on {tbl}")

        if changes:
            _validator_logger.info(f"🔧 Deterministic column fixes applied: {changes}")
            _logger.info(f"Deterministic column fixes: {changes}")

        return fixed_sql, changes

    def _ensure_initialized(self):
        if self._initialized:
            _validator_logger.debug("LLM already initialized")
            return
        try:
            _validator_logger.info("📝 Initializing LLM for SQL Validator...")
            from app.core.llm_factory import get_llm
            
            self._llm = get_llm(temperature=0.0)
            self._initialized = True
            _validator_logger.info(f"✅ LLM initialized successfully (provider: {settings.LLM_PROVIDER})")
            
            # Initialize vector knowledge base for business context
            try:
                from app.services.vector_knowledge_base import get_vector_knowledge_base
                self._knowledge_base = get_vector_knowledge_base()
                _validator_logger.info("✅ Knowledge base access initialized for validator")
            except Exception as e:
                _validator_logger.debug(f"Vector KB not available for validator: {e}. Continuing without it.")
                self._knowledge_base = None
        except Exception as e:
            _validator_logger.error(f"❌ SQLValidator LLM initialization failed: {e}", exc_info=True)
            _logger.warning(f"SQLValidator LLM not available: {e}")
            self._llm = None
            self._initialized = True
    
    async def validate_and_correct(
        self,
        sql_query: str,
        original_question: str,
        schema_info: Optional[str] = None,
        error_message: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validates SQL query and attempts to correct it if it fails.
        This is the safety net - it will ALWAYS attempt to fix SQLMaker errors.
        
        Returns:
            {
                "valid": bool,
                "corrected_sql": Optional[str],
                "error": Optional[str],
                "attempts": int
            }
        """
        # ── Step 0: Apply deterministic column-name fixes (no LLM needed) ──
        sql_query, det_changes = self._apply_deterministic_column_fixes(sql_query)
        if det_changes:
            _validator_logger.info(f"🔧 Pre-validation deterministic fixes: {det_changes}")
            # If the original error was about invalid columns that we just fixed,
            # clear the error and re-validate cleanly
            if error_message and "Invalid column name" in error_message:
                # Check if all the invalid columns in the error are ones we just fixed
                _validator_logger.info("Re-checking if deterministic fixes resolved the column errors...")
                schema_check = self._validate_against_schema(sql_query)
                if schema_check["valid"]:
                    _validator_logger.info("✅ Deterministic fixes fully resolved the error — no LLM needed")
                    return {
                        "valid": True,
                        "corrected_sql": sql_query,
                        "error": None,
                        "attempts": 0
                    }

        # CRITICAL: If error_message is provided (from SQL execution failure), ALWAYS attempt correction
        # This ensures validator handles all SQLMaker errors, even if schema validation passes
        if error_message:
            _validator_logger.info("=" * 80)
            _validator_logger.info("🔧 VALIDATOR: Error message provided - ALWAYS attempting correction")
            _validator_logger.info(f"Error message: {error_message[:500]}")
            _validator_logger.info(f"Original SQL: {_mask_sql_for_log(sql_query)}")
            _logger.info(f"Error message provided from execution failure. Will ALWAYS attempt correction: {error_message[:200]}")
            
            # Ensure LLM is initialized before attempting correction
            _validator_logger.info("📝 Ensuring LLM is initialized...")
            self._ensure_initialized()
            _validator_logger.info(f"📝 LLM initialized: {self._initialized}, LLM available: {self._llm is not None}")
            
            # Use the execution error message directly for correction
            if self._llm:
                _validator_logger.info("✅ LLM is available - proceeding with correction")
                _validator_logger.info("📝 Calling _correct_sql_with_llm()...")
                correction_result = await self._correct_sql_with_llm(
                    sql_query=sql_query,
                    error_message=error_message,
                    original_question=original_question,
                    schema_info=schema_info
                )
                
                _validator_logger.info(f"📝 LLM correction returned:")
                _validator_logger.info(f"  - Has corrected_sql: {bool(correction_result.get('corrected_sql'))}")
                _validator_logger.info(f"  - Valid: {correction_result.get('valid')}")
                _validator_logger.info(f"  - Error: {correction_result.get('error')}")
                
                # If correction succeeded, validate it again
                if correction_result.get("corrected_sql"):
                    corrected_sql = correction_result["corrected_sql"]
                    _validator_logger.info(f"✅ LLM generated corrected SQL:")
                    _validator_logger.info(f"SQL: {_mask_sql_for_log(corrected_sql)}")
                    
                    _validator_logger.info("📝 Re-validating corrected SQL against schema...")
                    re_validation = self._validate_against_schema(corrected_sql)
                    _validator_logger.info(f"📝 Re-validation result: valid={re_validation.get('valid')}, error={re_validation.get('error')}")
                    
                    if re_validation["valid"]:
                        _validator_logger.info("✅ Validator corrected SQL and validation passed")
                        _logger.info("✅ Validator corrected SQL and validation passed")
                        return {
                            "valid": True,
                            "corrected_sql": corrected_sql,
                            "error": None,
                            "attempts": correction_result.get("attempts", 1)
                        }
                    else:
                        # Correction attempted but validation still fails - return it anyway for execution to try
                        _validator_logger.warning(f"⚠️ Corrected SQL still has validation errors: {re_validation.get('error')}, but returning for execution attempt")
                        _logger.warning(f"Corrected SQL still has validation errors: {re_validation.get('error')}, but returning for execution attempt")
                        return {
                            "valid": False,
                            "corrected_sql": corrected_sql,
                            "error": re_validation.get("error", "Correction attempted but validation still fails"),
                            "attempts": correction_result.get("attempts", 1)
                        }
                else:
                    _validator_logger.warning("⚠️ LLM correction did not return corrected SQL")
                    _logger.warning("LLM correction did not return corrected SQL")
                    return correction_result
            else:
                _validator_logger.error("❌ LLM not available for correction")
                _logger.warning("LLM not available for correction")
                return {
                    "valid": False,
                    "corrected_sql": None,
                    "error": "LLM not available for correction",
                    "attempts": 0
                }
        
        # If no error_message provided, do normal validation flow
        # First, try basic validation
        validation_result = self._validate_sql_structure(sql_query)
        if not validation_result["valid"]:
            return validation_result
        
        # Try to validate against actual database schema
        schema_validation = self._validate_against_schema(sql_query)
        if schema_validation["valid"]:
            # Even if validation passes, check if there are obvious column errors or unnecessary joins
            # This catches cases where SQLMaker uses wrong table/column combinations or unnecessary joins
            obvious_errors = self._detect_obvious_column_errors(sql_query)
            if obvious_errors:
                _logger.info(f"Detected obvious column errors or unnecessary joins, attempting correction: {obvious_errors}")
                if self._llm:
                    correction_result = await self._correct_sql_with_llm(
                        sql_query=sql_query,
                        error_message=f"Query optimization needed: {obvious_errors}. Consider simplifying by removing unnecessary joins.",
                        original_question=original_question,
                        schema_info=schema_info
                    )
                    # Re-validate the corrected SQL
                    if correction_result.get("corrected_sql"):
                        re_validation = self._validate_against_schema(correction_result["corrected_sql"])
                        if re_validation["valid"]:
                            return {
                                "valid": True,
                                "corrected_sql": correction_result["corrected_sql"],
                                "error": None,
                                "attempts": 1
                            }
            return {"valid": True, "corrected_sql": sql_query, "error": None, "attempts": 0}
        
        # Semantic layer validation — catch domain-specific issues even if schema validates
        semantic_violations = self._validate_with_semantic_rules(sql_query)
        if semantic_violations and self._llm:
            _logger.info(f"Semantic layer violations detected: {semantic_violations}")
            _validator_logger.info(f"🔍 Semantic layer violations: {semantic_violations}")
            correction_result = await self._correct_sql_with_llm(
                sql_query=sql_query,
                error_message=f"Semantic validation issues: {semantic_violations}",
                original_question=original_question,
                schema_info=schema_info
            )
            if correction_result.get("corrected_sql"):
                re_validation = self._validate_against_schema(correction_result["corrected_sql"])
                if re_validation["valid"]:
                    return {
                        "valid": True,
                        "corrected_sql": correction_result["corrected_sql"],
                        "error": None,
                        "attempts": 1
                    }
            # If correction failed or no corrected SQL, return original since schema was valid
            return {"valid": True, "corrected_sql": sql_query, "error": None, "attempts": 0}
        
        # If validation failed, ALWAYS try to correct using LLM
        # Use provided error_message if available (from execution), otherwise use schema validation error
        error_msg = error_message if error_message else schema_validation.get('error', 'Unknown error')
        _logger.info(f"SQL validation failed: {error_msg}, attempting correction...")
        if self._llm:
            correction_result = await self._correct_sql_with_llm(
                sql_query=sql_query,
                error_message=error_msg,
                original_question=original_question,
                schema_info=schema_info
            )
            
            # If correction succeeded, validate it again
            if correction_result.get("corrected_sql"):
                re_validation = self._validate_against_schema(correction_result["corrected_sql"])
                if re_validation["valid"]:
                    return {
                        "valid": True,
                        "corrected_sql": correction_result["corrected_sql"],
                        "error": None,
                        "attempts": correction_result.get("attempts", 1)
                    }
                else:
                    # Correction didn't work, but return it anyway for execution to try
                    _logger.warning(f"Corrected SQL still has errors: {re_validation.get('error')}")
                    return {
                        "valid": False,
                        "corrected_sql": correction_result["corrected_sql"],
                        "error": re_validation.get("error", "Correction attempted but validation still fails"),
                        "attempts": correction_result.get("attempts", 1)
                    }
            
            return correction_result
        
        return {
            "valid": False,
            "corrected_sql": None,
            "error": schema_validation["error"],
            "attempts": 0
        }
    
    def _detect_obvious_column_errors(self, sql: str) -> Optional[str]:
        """
        Detect obvious column errors using actual schema validation.
        Completely generic - uses only database schema, no hardcoded values.
        """
        errors = []
        
        # Extract tables and columns from SQL
        tables = self._extract_tables(sql)
        columns_used = self._extract_columns(sql)
        
        # Check each column against actual schema
        invalid_columns = []
        for table, column in columns_used:
            # Skip unknown table (will be handled by error message parsing)
            if table == "unknown":
                continue
                
            if not self._column_exists(table, column):
                invalid_columns.append(f"{table}.{column}")
                # Try to find similar column names in the same table
                similar_columns = self._find_similar_columns(table, column)
                if similar_columns:
                    errors.append(f"{table} does not have {column}. Similar columns found: {', '.join(similar_columns)}")
        
        if invalid_columns:
            errors.append(f"Invalid columns detected: {', '.join(invalid_columns)}")
        
        return "; ".join(errors) if errors else None
    
    def _find_similar_columns(self, table_name: str, invalid_column: str, max_results: int = 5) -> list:
        """Find similar column names in the table using actual schema - completely generic"""
        try:
            # Get all columns for the table
            query = text("""
                SELECT COLUMN_NAME
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = 'dbo'
                  AND TABLE_NAME = :table_name
                ORDER BY ORDINAL_POSITION
            """)
            
            all_columns = self.db.execute(query, {
                "table_name": table_name
            }).fetchall()
            
            if not all_columns:
                return []
            
            # Find similar columns using string matching
            invalid_upper = invalid_column.upper()
            similar = []
            
            for row in all_columns:
                col_name = row[0].upper()
                # Check for similarity
                if invalid_upper in col_name or col_name in invalid_upper:
                    # Exact match or contains
                    priority = 1 if col_name == invalid_upper else 2
                    similar.append((priority, row[0]))
                elif self._column_name_similarity(invalid_upper, col_name) > 0.5:
                    # Similar by edit distance
                    priority = 3
                    similar.append((priority, row[0]))
            
            # Sort by priority and return top results
            similar.sort(key=lambda x: x[0])
            return [col for _, col in similar[:max_results]]
            
        except Exception as e:
            _logger.warning(f"Error finding similar columns for {table_name}.{invalid_column}: {e}")
            return []
    
    def _column_name_similarity(self, col1: str, col2: str) -> float:
        """Simple similarity check - returns 0.0 to 1.0"""
        col1 = col1.upper()
        col2 = col2.upper()
        
        # Exact match
        if col1 == col2:
            return 1.0
        
        # One contains the other
        if col1 in col2 or col2 in col1:
            return 0.8
        
        # Check common substrings
        common_chars = set(col1) & set(col2)
        if len(common_chars) > len(col1) * 0.5:
            return 0.6
        
        return 0.0
    
    def _validate_sql_structure(self, sql: str) -> Dict[str, Any]:
        """Basic structural validation"""
        if not sql or not sql.strip():
            return {"valid": False, "error": "Empty SQL query"}
        
        sql_upper = sql.upper()
        
        # Must be a SELECT statement
        if "SELECT" not in sql_upper:
            return {"valid": False, "error": "Query must be a SELECT statement"}
        
        # Block dangerous operations
        dangerous_keywords = ["DROP", "DELETE", "TRUNCATE", "ALTER", "CREATE", "INSERT", "UPDATE"]
        for keyword in dangerous_keywords:
            if re.search(rf"\b{keyword}\b", sql_upper):
                return {"valid": False, "error": f"Dangerous operation detected: {keyword}"}
        
        return {"valid": True, "error": None}
    
    def _validate_against_schema(self, sql: str) -> Dict[str, Any]:
        """
        Validates SQL query against actual database schema by checking table and column names.
        Uses INFORMATION_SCHEMA to verify tables and columns exist.
        """
        try:
            # Extract table and column names from SQL
            tables = self._extract_tables(sql)
            columns_used = self._extract_columns(sql)
            
            if not tables:
                return {"valid": True, "error": None}  # Can't validate without tables
            
            # FIRST: Check if tables exist (this catches "Invalid object name" errors)
            invalid_tables = []
            for table in tables:
                if not self._table_exists(table):
                    invalid_tables.append(table)
            
            if invalid_tables:
                # Try to find similar table names
                suggestions = {}
                for invalid_table in invalid_tables:
                    similar = self._find_similar_tables(invalid_table, max_results=3)
                    if similar:
                        suggestions[invalid_table] = similar
                
                error_msg = f"Invalid table names: {', '.join(invalid_tables)}"
                if suggestions:
                    suggestion_text = "; ".join([f"{table} -> similar: {', '.join(sims)}" for table, sims in suggestions.items()])
                    error_msg += f" (Suggestions: {suggestion_text})"
                return {"valid": False, "error": error_msg}
            
            # SECOND: Check each column against actual schema
            invalid_columns = []
            for table, column in columns_used:
                # Skip unknown table (will be handled by error message parsing)
                if table == "unknown":
                    continue
                    
                if not self._column_exists(table, column):
                    invalid_columns.append(f"{table}.{column}")
            
            if invalid_columns:
                error_msg = f"Invalid column names: {', '.join(invalid_columns)}"
                return {"valid": False, "error": error_msg}
            
            # Try a dry-run execution (with TOP 0 to avoid data retrieval)
            # This catches syntax errors and other runtime issues
            try:
                dry_run_sql = self._create_dry_run_query(sql)
                self.db.execute(text(dry_run_sql))
                return {"valid": True, "error": None}
            except Exception as e:
                error_str = str(e)
                # Extract meaningful error message
                if "Invalid column name" in error_str:
                    # Extract column name from error
                    col_match = re.search(r"Invalid column name '([^']+)'", error_str)
                    if col_match:
                        invalid_col = col_match.group(1)
                        # Try to find similar columns in the tables used
                        tables_in_query = self._extract_tables(sql)
                        suggestions = []
                        for table in tables_in_query:
                            similar = self._find_similar_columns(table, invalid_col, max_results=3)
                            if similar:
                                suggestions.append(f"{table}: {', '.join(similar)}")
                        
                        error_msg = f"Invalid column name: {invalid_col}"
                        if suggestions:
                            error_msg += f". Similar columns found: {'; '.join(suggestions)}"
                        return {"valid": False, "error": error_msg}
                return {"valid": False, "error": error_str}
        
        except Exception as e:
            _logger.warning(f"Schema validation error: {e}")
            # If validation itself fails, assume valid (fail open)
            return {"valid": True, "error": None}
    
    def _validate_with_semantic_rules(self, sql: str) -> Optional[str]:
        """
        Validate SQL against semantic layer rules (SCD2, date FK type, NPA naming, etc.).
        Returns a string describing violations, or None if clean.
        """
        try:
            sls = get_semantic_layer_service()
            if not sls or not settings.SEMANTIC_LAYER_ENABLED:
                return None

            applicable_rules = sls.get_validation_rules_for_sql(sql)
            if not applicable_rules:
                return None

            violations = []
            sql_upper = sql.upper()

            for rule in applicable_rules:
                rule_id = rule.get("rule_id", "UNKNOWN")
                check_type = rule.get("check_type", "")
                severity = rule.get("severity", "warning")

                # Only enforce error-level and warning-level rules
                if severity not in ("error", "warning"):
                    continue

                if check_type == "must_contain":
                    pattern = rule.get("pattern", "")
                    if pattern and not re.search(pattern, sql, re.IGNORECASE):
                        # Check if the relevant tables are actually in the query
                        tables = rule.get("applies_to_tables", [])
                        if tables and any(t.upper() in sql_upper for t in tables):
                            violations.append(
                                f"[{rule_id}] {rule.get('description', 'Missing required clause')}. "
                                f"Fix: {rule.get('fix_template', 'Add required WHERE clause')}"
                            )

                elif check_type == "must_not_contain":
                    pattern = rule.get("pattern", "")
                    if pattern and re.search(pattern, sql, re.IGNORECASE):
                        violations.append(
                            f"[{rule_id}] {rule.get('description', 'Forbidden pattern found')}. "
                            f"Fix: {rule.get('fix_template', 'Remove the pattern')}"
                        )

                elif check_type == "replace_pattern":
                    wrong = rule.get("wrong_pattern", "")
                    if wrong and re.search(wrong, sql, re.IGNORECASE):
                        violations.append(
                            f"[{rule_id}] {rule.get('description', 'Incorrect pattern')}. "
                            f"Fix: {rule.get('fix_template', 'Use correct pattern')}"
                        )

                elif check_type == "sql_function":
                    pattern = rule.get("pattern", "")
                    if pattern and re.search(pattern, sql, re.IGNORECASE):
                        violations.append(
                            f"[{rule_id}] {rule.get('description', 'SQL function issue')}. "
                            f"Fix: {rule.get('fix_template', 'Use correct syntax')}"
                        )

            if not violations:
                return None

            return "; ".join(violations)

        except Exception as e:
            _logger.warning(f"Semantic rule validation error: {e}")
            return None
    
    def _extract_tables(self, sql: str) -> list:
        """Extract table names from SQL"""
        tables = []
        # Match FROM and JOIN clauses, handling table aliases
        # Pattern: FROM table [AS] alias or JOIN table [AS] alias
        # Handle both "table alias" and "table AS alias" formats
        pattern = re.compile(
            r"\b(?:FROM|JOIN)\s+(?:\[?dbo\]?\.)?\[?(\w+)\]?\s+(?:AS\s+)?(\w+)",
            re.IGNORECASE
        )
        for match in pattern.finditer(sql):
            table = match.group(1)
            alias = match.group(2)
            # table is the actual table name, alias is optional
            if table and table.upper() not in ["SELECT", "WHERE", "GROUP", "ORDER", "HAVING"]:
                if alias and alias.upper() != "AS":
                    tables.append(table)
        
        # Also match tables without aliases
        pattern_no_alias = re.compile(
            r"\b(?:FROM|JOIN)\s+(?:\[?dbo\]?\.)?\[?(\w+)\]?(?:\s|$)",
            re.IGNORECASE
        )
        for match in pattern_no_alias.finditer(sql):
            table = match.group(1)
            if table and table.upper() not in ["SELECT", "WHERE", "GROUP", "ORDER", "HAVING", "AS"]:
                tables.append(table)
        
        return list(set(tables))  # Remove duplicates
    
    def _extract_columns(self, sql: str) -> list:
        """Extract (table, column) pairs from SQL"""
        columns = []
        
        # Extract table aliases (handle both "table alias" and "table AS alias")
        alias_pattern = re.compile(
            r"\b(?:FROM|JOIN)\s+(?:\[?dbo\]?\.)?\[?(\w+)\]?\s+(?:AS\s+)?(\w+)",
            re.IGNORECASE
        )
        aliases = {}
        for match in alias_pattern.finditer(sql):
            table = match.group(1)
            alias = match.group(2)
            if alias and alias.upper() != "AS":
                aliases[alias.lower()] = table
        
        # Extract column references (table.column or alias.column)
        # Pattern: word characters before and after dot
        col_pattern = re.compile(r"(\w+)\.(\w+)", re.IGNORECASE)
        for match in col_pattern.finditer(sql):
            prefix = match.group(1).lower()
            col = match.group(2)
            
            # Skip if this looks like a numeric literal (e.g., 0.6, 1.5, 100.25)
            # Both prefix and col being purely numeric indicates a decimal number, not table.column
            if prefix.isdigit() and col.isdigit():
                continue
            
            # Skip if prefix is purely numeric (e.g., 0.6 where prefix=0, col=6)
            # This catches decimal numbers where prefix is digits
            if prefix.isdigit():
                continue
            
            # Check if prefix is a table alias
            if prefix in aliases:
                table = aliases[prefix]
            else:
                # Check if prefix is an actual table name
                table = prefix
            
            # Skip if prefix is a SQL keyword
            if prefix.upper() not in ["AS", "SELECT", "FROM", "WHERE", "JOIN", "ON", "AND", "OR", "GROUP", "ORDER", "HAVING"]:
                columns.append((table, col))
        
        # Also extract unqualified column names from WHERE clause (e.g., WHERE column_name = 'value')
        # This catches cases where column is used without table prefix
        # First, strip string literals so we don't pick up words inside quotes
        sql_no_strings = re.sub(r"'[^']*'", "''", sql)
        where_pattern = re.compile(r"WHERE\s+(.+?)(?:\s+ORDER\s+BY|\s+GROUP\s+BY|\s*$)", re.IGNORECASE | re.DOTALL)
        where_match = where_pattern.search(sql_no_strings)
        if where_match:
            where_clause = where_match.group(1)
            # Extract column names that appear before =, <, >, etc. (unqualified)
            unqualified_col_pattern = re.compile(r"\b([A-Z_][A-Z0-9_]*)\s*[=<>!]", re.IGNORECASE)
            tables_found = self._extract_tables(sql)
            # Build set of already-captured column names (any table) for deduplication
            already_captured_cols = {c.upper() for _, c in columns}
            for match in unqualified_col_pattern.finditer(where_clause):
                col_name = match.group(1)
                # Skip SQL keywords that may appear in WHERE clause
                if col_name.upper() in ("AND", "OR", "NOT", "IN", "IS", "NULL", "BETWEEN", "LIKE", "EXISTS", "CASE", "WHEN", "THEN", "ELSE", "END"):
                    continue
                # Skip if this column was already captured with ANY table prefix
                # This prevents re-attributing qualified columns (e.g., b.branch_name) to other tables
                if col_name.upper() in already_captured_cols:
                    continue
                # If we found tables in the query, try to match unqualified columns to those tables
                if tables_found:
                    # For unqualified columns, check against all tables found
                    for table in tables_found:
                        columns.append((table, col_name))
                else:
                    # If no tables found, still add it (will be validated later)
                    columns.append(("unknown", col_name))
        
        return columns
    
    def _table_exists(self, table_name: str) -> bool:
        """Check if a table exists in the database using INFORMATION_SCHEMA"""
        try:
            query = text("""
                SELECT COUNT(*) 
                FROM INFORMATION_SCHEMA.TABLES 
                WHERE TABLE_SCHEMA = 'dbo' 
                  AND TABLE_NAME = :table_name
            """)
            result = self.db.execute(query, {
                "table_name": table_name
            }).scalar()
            
            return result > 0
        except Exception as e:
            _logger.warning(f"Error checking table {table_name}: {e}")
            # If we can't check, assume it exists (fail open)
            return True
    
    def _find_similar_tables(self, invalid_table: str, max_results: int = 5) -> list:
        """Find similar table names in the database using actual schema - completely generic"""
        try:
            # Get all tables from the database
            query = text("""
                SELECT TABLE_NAME
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = 'dbo'
                  AND TABLE_TYPE = 'BASE TABLE'
                ORDER BY TABLE_NAME
            """)
            
            all_tables = self.db.execute(query).fetchall()
            
            if not all_tables:
                return []
            
            # Find similar tables using string matching
            invalid_upper = invalid_table.upper()
            similar = []
            
            for row in all_tables:
                table_name = row[0]
                table_upper = table_name.upper()
                
                # Check for similarity
                if invalid_upper in table_upper or table_upper in invalid_upper:
                    # Exact match or contains
                    priority = 1 if table_upper == invalid_upper else 2
                    similar.append((priority, table_name))
                elif self._table_name_similarity(invalid_upper, table_upper) > 0.4:
                    # Similar by edit distance (lower threshold for tables)
                    priority = 3
                    similar.append((priority, table_name))
                # Also check if keywords match (e.g., "loan" in both "Loans" and "super_loan_account_dim")
                elif self._has_common_keywords(invalid_upper, table_upper):
                    priority = 4
                    similar.append((priority, table_name))
            
            # Sort by priority and return top results
            similar.sort(key=lambda x: x[0])
            return [table for _, table in similar[:max_results]]
            
        except Exception as e:
            _logger.warning(f"Error finding similar tables for {invalid_table}: {e}")
            return []
    
    def _table_name_similarity(self, table1: str, table2: str) -> float:
        """Simple similarity check for table names - returns 0.0 to 1.0"""
        table1 = table1.upper()
        table2 = table2.upper()
        
        # Exact match
        if table1 == table2:
            return 1.0
        
        # One contains the other
        if table1 in table2 or table2 in table1:
            return 0.8
        
        # Check common substrings
        common_chars = set(table1) & set(table2)
        if len(common_chars) > len(table1) * 0.4:
            return 0.6
        
        return 0.0
    
    def _has_common_keywords(self, name1: str, name2: str) -> bool:
        """Check if two names share common keywords (e.g., 'loan', 'customer', 'account')"""
        # Normalize names for comparison
        name1_upper = name1.upper()
        name2_upper = name2.upper()
        
        # Extract potential keywords (words longer than 3 chars)
        # Split on both underscore and camelCase boundaries
        import re
        words1 = set([w for w in re.split(r'[_\s]+', name1_upper) if len(w) > 3])
        words2 = set([w for w in re.split(r'[_\s]+', name2_upper) if len(w) > 3])
        
        # Also check if name1 contains any significant word from name2 (or vice versa)
        # This helps match "LoanAccounts" with "super_loan_account_dim" (loan + account match)
        for word in words1:
            if len(word) > 3 and word in name2_upper:
                return True
        for word in words2:
            if len(word) > 3 and word in name1_upper:
                return True
        
        return len(words1 & words2) > 0
    
    def _column_exists(self, table_name: str, column_name: str) -> bool:
        """Check if a column exists in a table using INFORMATION_SCHEMA"""
        cache_key = f"{table_name}.{column_name}"
        if cache_key in self._column_cache:
            return self._column_cache[cache_key]
        
        try:
            query = text("""
                SELECT COUNT(*) 
                FROM INFORMATION_SCHEMA.COLUMNS 
                WHERE TABLE_SCHEMA = 'dbo' 
                  AND TABLE_NAME = :table_name 
                  AND COLUMN_NAME = :column_name
            """)
            result = self.db.execute(query, {
                "table_name": table_name,
                "column_name": column_name
            }).scalar()
            
            exists = result > 0
            self._column_cache[cache_key] = exists
            return exists
        except Exception as e:
            _logger.warning(f"Error checking column {table_name}.{column_name}: {e}")
            # If we can't check, assume it exists (fail open)
            return True
    
    def _create_dry_run_query(self, sql: str) -> str:
        """Create a dry-run query that validates syntax without returning data"""
        # Wrap in a subquery with TOP 0
        # This validates the query structure without executing it fully
        if "SELECT" in sql.upper():
            # Try to add TOP 0 if not already present
            if "TOP" not in sql.upper():
                # Handle DISTINCT properly - TOP must come after DISTINCT in SQL Server
                if re.search(r"SELECT\s+DISTINCT", sql, re.IGNORECASE):
                    # SELECT DISTINCT ... -> SELECT DISTINCT TOP 0 ...
                    sql = re.sub(r"SELECT\s+DISTINCT\s+", "SELECT DISTINCT TOP 0 ", sql, count=1, flags=re.IGNORECASE)
                else:
                    # SELECT ... -> SELECT TOP 0 ...
                    sql = re.sub(r"SELECT\s+", "SELECT TOP 0 ", sql, count=1, flags=re.IGNORECASE)
        return sql
    
    async def _correct_sql_with_llm(
        self,
        sql_query: str,
        error_message: str,
        original_question: str,
        schema_info: Optional[str] = None
    ) -> Dict[str, Any]:
        """Use LLM to correct SQL based on error message"""
        self._ensure_initialized()
        if not self._llm:
            return {
                "valid": False,
                "corrected_sql": None,
                "error": error_message,
                "attempts": 0
            }
        
        # Get actual column names from database
        _validator_logger.info("📝 Getting actual columns for tables from database...")
        actual_columns = self._get_actual_columns_for_tables(sql_query)
        _validator_logger.info(f"✅ Retrieved column info (length: {len(actual_columns) if actual_columns else 0})")
        
        # Get business context from knowledge base to understand which tables/columns are correct
        knowledge_context = ""
        if self._knowledge_base:
            try:
                # Check if KB is initialized
                if (hasattr(self._knowledge_base, '_initialized') and 
                    self._knowledge_base._initialized and
                    hasattr(self._knowledge_base, 'collection') and
                    self._knowledge_base.collection is not None):
                    
                    # Extract table names from SQL to filter knowledge
                    tables_in_sql = self._extract_tables(sql_query)
                    
                    # Get relevant knowledge for the original question
                    knowledge_context = self._knowledge_base.get_relevant_knowledge(
                        question=original_question,  # Use original question to understand intent
                        table_names=tables_in_sql if tables_in_sql else None,
                        knowledge_types=['table_schema', 'column_definition', 'data_patterns'],
                        max_results=8,  # Get top 8 most relevant chunks
                        min_relevance_score=None
                    )
                    _validator_logger.info(f"✅ Retrieved knowledge context for validator (length: {len(knowledge_context)})")
            except Exception as e:
                _validator_logger.debug(f"Could not retrieve knowledge from KB: {e}")
                knowledge_context = ""
        
        # Also get list of all available tables for better context
        all_tables = []
        try:
            all_tables_query = text("""
                SELECT TABLE_NAME
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = 'dbo'
                  AND TABLE_TYPE = 'BASE TABLE'
                ORDER BY TABLE_NAME
            """)
            all_tables_result = self.db.execute(all_tables_query).fetchall()
            all_tables = [row[0] for row in all_tables_result]
            _validator_logger.info(f"✅ Retrieved all available tables: {', '.join(all_tables)}")
            
            # If actual_columns is empty (table doesn't exist), find similar tables and get their columns
            if not actual_columns or len(actual_columns.strip()) == 0:
                _validator_logger.info("⚠️ No columns found for invalid table. Finding similar tables...")
                tables_in_sql = self._extract_tables(sql_query)
                for invalid_table in tables_in_sql:
                    if not self._table_exists(invalid_table):
                        similar_tables = self._find_similar_tables(invalid_table, max_results=2)
                        _validator_logger.info(f"📝 Found {len(similar_tables)} similar tables for '{invalid_table}': {similar_tables}")
                        
                        # Get columns from similar tables
                        similar_columns_info = []
                        for similar_table in similar_tables:
                            try:
                                query = text("""
                                    SELECT COLUMN_NAME, DATA_TYPE
                                    FROM INFORMATION_SCHEMA.COLUMNS
                                    WHERE TABLE_SCHEMA = 'dbo'
                                      AND TABLE_NAME = :table_name
                                    ORDER BY ORDINAL_POSITION
                                """)
                                results = self.db.execute(query, {"table_name": similar_table}).fetchall()
                                if results:
                                    cols = [f"{similar_table}.{row[0]} ({row[1]})" for row in results]
                                    similar_columns_info.append(f"{similar_table} (similar to '{invalid_table}'):\n  " + "\n  ".join(cols))
                                    _validator_logger.info(f"✅ Got {len(cols)} columns from {similar_table}")
                            except Exception as e:
                                _validator_logger.warning(f"⚠️ Error getting columns for {similar_table}: {e}")
                        
                        if similar_columns_info:
                            actual_columns = "\n\n".join(similar_columns_info)
                            _validator_logger.info(f"✅ Generated column info from similar tables (length: {len(actual_columns)})")
            
            # Add tables list to actual_columns info
            if all_tables:
                tables_list = f"Available tables in database:\n{', '.join(all_tables)}\n\n"
                actual_columns = tables_list + (actual_columns if actual_columns else "")
        except Exception as e:
            _validator_logger.warning(f"⚠️ Could not get all tables list: {e}")
        
        system_prompt = self._prompt_loader.get_prompt("sql_validator", "system_prompt")
        
        # Build user prompt using template
        actual_columns_section = ""
        if actual_columns:
            _validator_logger.info(f"📝 Adding actual columns info to prompt (length: {len(actual_columns)})")
            actual_columns_section = self._prompt_loader.get_prompt(
                "sql_validator",
                "actual_columns_section_template",
                actual_columns=actual_columns
            )
        
        schema_info_section = ""
        if schema_info:
            schema_info_section = self._prompt_loader.get_prompt(
                "sql_validator",
                "schema_info_section_template",
                schema_info=schema_info[:2000]
            )
        
        # Check if error is about table or column
        is_table_error = "Invalid object name" in error_message or "42S02" in error_message
        is_column_error = "Invalid column name" in error_message or "42S22" in error_message
        
        table_error_section = ""
        if is_table_error:
            table_error_section = self._prompt_loader.get_prompt("sql_validator", "table_error_section_template")
        
        column_error_section = ""
        if is_column_error:
            column_error_section = self._prompt_loader.get_prompt("sql_validator", "column_error_section_template")
        
        user_prompt = self._prompt_loader.get_prompt(
            "sql_validator",
            "user_prompt_template",
            original_question=original_question,
            sql_query=sql_query,
            error_message=error_message,
            knowledge_context=knowledge_context,  # Add knowledge base context
            actual_columns_section=actual_columns_section,
            schema_info_section=schema_info_section,
            table_error_section=table_error_section,
            column_error_section=column_error_section
        )
        
        try:
            from langchain_core.messages import SystemMessage, HumanMessage
            
            # Log the actual columns info being sent to LLM (for debugging)
            if actual_columns:
                _validator_logger.info(f"📝 Actual columns info being sent to LLM (first 1000 chars): {actual_columns[:1000]}")
            else:
                _validator_logger.warning("⚠️ No actual columns info available for LLM - this may cause incorrect column names")
            
            _validator_logger.info("📝 Invoking LLM for SQL correction...")
            resp = await self._llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ])
            
            _validator_logger.info("✅ LLM response received")
            corrected_sql = resp.content if hasattr(resp, "content") else str(resp)
            _validator_logger.info(f"📝 Raw LLM response (first 500 chars): {_mask_sql_for_log(corrected_sql[:500])}")
            
            corrected_sql = self._clean_sql(corrected_sql)
            _validator_logger.info(f"📝 Cleaned SQL: {_mask_sql_for_log(corrected_sql)}")
            
            # Validate the corrected SQL
            validation = self._validate_against_schema(corrected_sql)
            if validation["valid"]:
                return {
                    "valid": True,
                    "corrected_sql": corrected_sql,
                    "error": None,
                    "attempts": 1
                }
            else:
                return {
                    "valid": False,
                    "corrected_sql": corrected_sql,
                    "error": validation["error"],
                    "attempts": 1
                }
        
        except Exception as e:
            _logger.error(f"Error correcting SQL with LLM: {e}")
            return {
                "valid": False,
                "corrected_sql": None,
                "error": f"LLM correction failed: {str(e)}",
                "attempts": 1
            }
    
    def _get_actual_columns_for_tables(self, sql: str) -> str:
        """Get actual column names for tables used in SQL"""
        tables = self._extract_tables(sql)
        if not tables:
            return ""
        
        columns_info = []
        for table in tables:
            try:
                query = text("""
                    SELECT COLUMN_NAME, DATA_TYPE
                    FROM INFORMATION_SCHEMA.COLUMNS
                    WHERE TABLE_SCHEMA = 'dbo'
                      AND TABLE_NAME = :table_name
                    ORDER BY ORDINAL_POSITION
                """)
                results = self.db.execute(query, {"table_name": table}).fetchall()
                if results:
                    cols = [f"{table}.{row[0]} ({row[1]})" for row in results]
                    columns_info.append(f"{table}:\n  " + "\n  ".join(cols))
            except Exception as e:
                _logger.warning(f"Error getting columns for {table}: {e}")
        
        return "\n\n".join(columns_info)
    
    def _clean_sql(self, sql: str) -> str:
        """Clean SQL from markdown and extract query"""
        if not sql:
            return ""
        
        # Remove markdown fences
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"```", "", sql)
        
        # Extract SQL starting from SELECT
        m = re.search(r"\bSELECT\b", sql, flags=re.IGNORECASE)
        if m:
            sql = sql[m.start():]
        
        # Take first statement
        parts = re.split(r";\s*\n|\n\s*\n", sql)
        sql = parts[0].strip() if parts else sql.strip()
        
        return sql.strip()

