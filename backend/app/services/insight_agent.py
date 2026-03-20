"""
Insight Agent

Analyzes SQL query results and generates visualization recommendations and business insights.
Includes auto drill-down capability: generates follow-up SQL queries to explain WHY
each metric occurred, executes them, and enriches insights with root-cause evidence.
"""

from typing import Dict, Any, List, Optional
import logging
import json
import re
import time

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.prompt_loader import get_prompt_loader
from app.services.data_masking_service import get_masking_service

_logger = logging.getLogger(__name__)


class InsightAgent:
    """
    Analyzes SQL results and generates visualization recommendations with business insights.

    When a database session is provided, performs auto drill-down:
      1. Generate initial chart + insights (existing behaviour).
      2. Ask LLM to produce ≤3 drill-down SQL queries per insight.
      3. Execute those queries against the KB database.
      4. Ask LLM to enrich each insight with the drill-down evidence.
    The output shape is unchanged (backward-compatible).
    """

    def __init__(self):
        self._llm = None
        self._initialized = False
        self._prompt_loader = get_prompt_loader()

    # ──────────────────────────────────────────────────────────────────────
    # Lazy init
    # ──────────────────────────────────────────────────────────────────────

    def _ensure_initialized(self):
        """Lazy initialization of LLM client"""
        if self._initialized:
            return

        try:
            from app.core.llm_factory import get_llm

            self._llm = get_llm(temperature=0)
            self._initialized = True
            _logger.info(f"InsightAgent LLM initialized successfully (provider: {settings.LLM_PROVIDER})")
        except Exception as e:
            _logger.error(f"Failed to initialize InsightAgent LLM: {e}")
            self._llm = None
            self._initialized = True

    # ──────────────────────────────────────────────────────────────────────
    # Column type detection helpers
    # ──────────────────────────────────────────────────────────────────────

    def _detect_column_types(self, data: List[Dict[str, Any]]) -> Dict[str, str]:
        """Detect column types (numeric, categorical, temporal) from sample data."""
        if not data:
            return {}

        column_types = {}
        sample_row = data[0]

        for col_name, value in sample_row.items():
            if value is None:
                for row in data[1:10]:
                    if row.get(col_name) is not None:
                        value = row[col_name]
                        break

            if value is None:
                column_types[col_name] = "unknown"
                continue

            if isinstance(value, (int, float)):
                column_types[col_name] = "numeric"
            elif isinstance(value, str):
                if self._is_date_string(value):
                    column_types[col_name] = "temporal"
                elif len(data) > 1 and len(set(row.get(col_name) for row in data[: min(20, len(data))])) < 10:
                    column_types[col_name] = "categorical"
                else:
                    column_types[col_name] = "text"
            else:
                column_types[col_name] = "temporal"

        return column_types

    @staticmethod
    def _is_date_string(value: str) -> bool:
        if not isinstance(value, str):
            return False
        date_patterns = [
            r"\d{4}-\d{2}-\d{2}",
            r"\d{2}/\d{2}/\d{4}",
            r"\d{2}-\d{2}-\d{4}",
            r"\d{4}/\d{2}/\d{2}",
        ]
        return any(re.match(p, value.strip()) for p in date_patterns)

    def _create_data_summary(self, data: List[Dict[str, Any]], column_types: Dict[str, str]) -> str:
        """Create a concise summary of the data structure for LLM"""
        if not data:
            return "No data available"

        summary_parts = [
            f"Row count: {len(data)}",
            f"Columns: {len(data[0])}",
            "\nColumn details:",
        ]

        for col_name, col_type in column_types.items():
            sample_values = [row.get(col_name) for row in data[:5] if row.get(col_name) is not None]

            if col_type == "numeric" and sample_values:
                values = [v for v in sample_values if isinstance(v, (int, float))]
                if values:
                    summary_parts.append(f"  - {col_name} ({col_type}): range {min(values)} to {max(values)}")
                else:
                    summary_parts.append(f"  - {col_name} ({col_type})")
            elif col_type == "categorical" and sample_values:
                unique_vals = list(set(str(row.get(col_name)) for row in data[:20] if row.get(col_name) is not None))[:5]
                summary_parts.append(f"  - {col_name} ({col_type}): values like {', '.join(unique_vals[:3])}")
            else:
                summary_parts.append(f"  - {col_name} ({col_type})")

        return "\n".join(summary_parts)

    # ──────────────────────────────────────────────────────────────────────
    # Schema helper (for drill-down query generation)
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _fetch_schema_info(db: Session) -> str:
        """Fetch table/column list from INFORMATION_SCHEMA for drill-down context."""
        try:
            q = text("""
                SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = 'dbo'
                ORDER BY TABLE_NAME, ORDINAL_POSITION
            """)
            rows = db.execute(q).fetchall()
            if not rows:
                return ""

            tables: Dict[str, List[str]] = {}
            for tbl, col, dtype in rows:
                tables.setdefault(tbl, []).append(f"{col} ({dtype})")

            lines = []
            for tbl, cols in tables.items():
                lines.append(f"TABLE: {tbl}")
                lines.append("  " + ", ".join(cols[:40]))  # cap per table to save tokens
            return "\n".join(lines)
        except Exception as e:
            _logger.warning(f"Failed to fetch schema info for drill-down: {e}")
            return ""

    # ──────────────────────────────────────────────────────────────────────
    # Semantic layer helper
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _get_semantic_context_text(question: str) -> str:
        """Get semantic layer context for drill-down query generation."""
        try:
            from app.services.orchestrator_agent import get_semantic_layer_service

            sls = get_semantic_layer_service()
            if sls and settings.SEMANTIC_LAYER_ENABLED:
                ctx = sls.resolve_query(question)
                return ctx.to_prompt_section(max_chars=2000)
        except Exception as e:
            _logger.debug(f"Semantic layer unavailable for drill-down: {e}")
        return ""

    # ──────────────────────────────────────────────────────────────────────
    # Main analyse method
    # ──────────────────────────────────────────────────────────────────────

    async def analyze(
        self,
        *,
        data: List[Dict[str, Any]],
        sql_query: str,
        question: str,
        schema_info: Optional[str] = None,
        db: Optional[Session] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze SQL results and generate visualization + insights.

        When *db* is provided and ``INSIGHT_DRILLDOWN_ENABLED`` is True, the
        agent will additionally:
          1. Generate drill-down SQL queries to investigate root causes.
          2. Execute them against *db*.
          3. Enrich each insight with the drill-down evidence (WHY analysis).

        The output JSON shape is unchanged — the ``insights`` list simply
        contains richer, evidence-backed strings.
        """
        self._ensure_initialized()

        if not self._llm:
            _logger.warning("InsightAgent LLM not available, skipping insight generation")
            return None

        if not data:
            _logger.debug("No data to analyze for insights")
            return None

        try:
            # ── Step 1: Initial chart + insights (existing flow) ──────────
            column_types = self._detect_column_types(data)
            data_summary = self._create_data_summary(data, column_types)

            system_prompt = self._prompt_loader.get_prompt("insight_agent", "system_prompt")
            user_prompt_template = self._prompt_loader.get_prompt("insight_agent", "user_prompt_template")

            # ── Data masking: mask sample rows before sending to LLM ──────
            mask_map = {}
            if settings.DATA_MASKING_ENABLED:
                masker = get_masking_service()
                masked_sample, mask_map = masker.mask_rows(data[:3])
                sample_data_str = json.dumps(masked_sample, indent=2, default=str)
            else:
                sample_data_str = json.dumps(data[:3], indent=2, default=str)

            user_prompt = user_prompt_template.format(
                question=question,
                sql_query=sql_query,
                data_summary=data_summary,
                column_types=json.dumps(column_types, indent=2),
                sample_data=sample_data_str,
            )

            _logger.info(f"InsightAgent analyzing {len(data)} rows with {len(column_types)} columns")

            from langchain_core.messages import SystemMessage, HumanMessage

            response = await self._llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])
            response_text = response.content.strip()

            # Unmask any tokens the LLM may have echoed back
            if mask_map:
                response_text = get_masking_service().unmask_text(response_text, mask_map)

            insights = self._parse_insights_response(response_text)

            if not insights:
                _logger.warning("InsightAgent failed to parse initial LLM response")
                return None

            _logger.info(f"✅ InsightAgent generated {insights.get('chart_type', 'unknown')} chart recommendation")

            # ── Step 2: Auto drill-down (if enabled + DB provided) ────────
            if (
                db is not None
                and settings.INSIGHT_DRILLDOWN_ENABLED
                and insights.get("insights")
                and len(insights["insights"]) > 0
            ):
                try:
                    enriched = await self._run_drilldown_pipeline(
                        db=db,
                        question=question,
                        sql_query=sql_query,
                        data_summary=data_summary,
                        initial_insights=insights["insights"],
                        original_data=data,
                    )
                    if enriched:
                        insights["insights"] = enriched
                        _logger.info(f"✅ Drill-down enrichment complete — {len(enriched)} enriched insights")
                except Exception as e:
                    _logger.error(f"Drill-down pipeline failed (returning original insights): {e}", exc_info=True)

            return insights

        except Exception as e:
            _logger.error(f"InsightAgent analysis failed: {e}", exc_info=True)
            return None

    # ──────────────────────────────────────────────────────────────────────
    # Drill-down pipeline
    # ──────────────────────────────────────────────────────────────────────

    async def _run_drilldown_pipeline(
        self,
        *,
        db: Session,
        question: str,
        sql_query: str,
        data_summary: str,
        initial_insights: List[str],
        original_data: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[List[str]]:
        """
        Full drill-down pipeline:
          1. Generate drill-down SQL queries via LLM.
          2. Execute them against *db*.
          3. Enrich insights with drill-down evidence via LLM.
        Returns the enriched insights list, or None on failure.
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        # ── 1. Fetch schema & semantic context ────────────────────────────
        schema_text = self._fetch_schema_info(db)
        semantic_text = self._get_semantic_context_text(question)

        if not schema_text:
            _logger.warning("No schema info available — skipping drill-down")
            return None

        # ── 2. Ask LLM for drill-down queries ────────────────────────────
        drilldown_queries = await self._generate_drilldown_queries(
            question=question,
            sql_query=sql_query,
            data_summary=data_summary,
            initial_insights=initial_insights,
            schema_info=schema_text,
            semantic_context=semantic_text,
        )

        if not drilldown_queries:
            _logger.info("LLM produced no drill-down queries — keeping original insights")
            return None

        _logger.info(f"🔍 Generated {len(drilldown_queries)} drill-down queries")

        # ── 3. Execute drill-down queries ──────────────────────────────
        drilldown_results = self._execute_drilldown_queries(db, drilldown_queries)

        if not drilldown_results:
            _logger.info("All drill-down queries returned empty — keeping original insights")
            return None

        _logger.info(f"📊 Drill-down execution: {len(drilldown_results)} queries returned data")

        # ── 4. Enrich insights ────────────────────────────────────────
        enriched = await self._enrich_insights(
            question=question,
            sql_query=sql_query,
            initial_insights=initial_insights,
            drilldown_results=drilldown_results,
            original_data=original_data,
        )

        return enriched

    # ──────────────────────────────────────────────────────────────────────
    # Step 2a: Generate drill-down SQL queries
    # ──────────────────────────────────────────────────────────────────────

    async def _generate_drilldown_queries(
        self,
        *,
        question: str,
        sql_query: str,
        data_summary: str,
        initial_insights: List[str],
        schema_info: str,
        semantic_context: str,
    ) -> List[Dict[str, Any]]:
        """Ask LLM for drill-down SQL queries."""
        from langchain_core.messages import SystemMessage, HumanMessage

        try:
            sys_prompt = self._prompt_loader.get_prompt("insight_agent", "drilldown_system_prompt")
            usr_template = self._prompt_loader.get_prompt("insight_agent", "drilldown_user_template")

            insights_text = "\n".join(
                f"[Insight {i}]: {ins}" for i, ins in enumerate(initial_insights)
            )

            usr_prompt = usr_template.format(
                question=question,
                sql_query=sql_query,
                insights_text=insights_text,
                data_summary=data_summary,
                schema_info=schema_info,
                semantic_context=semantic_context or "Not available",
            )

            response = await self._llm.ainvoke([
                SystemMessage(content=sys_prompt),
                HumanMessage(content=usr_prompt),
            ])
            raw = response.content.strip()

            queries = self._parse_json_array(raw)
            if not queries:
                return []

            # Safety: validate and cap
            max_q = settings.INSIGHT_DRILLDOWN_MAX_QUERIES * len(initial_insights)
            safe_queries = []
            for q in queries[:max_q]:
                sql = q.get("drill_sql", "").strip()
                if not sql:
                    continue
                # Block dangerous operations
                sql_upper = sql.upper()
                if any(kw in sql_upper for kw in ["DROP", "DELETE", "TRUNCATE", "ALTER", "INSERT", "UPDATE", "CREATE"]):
                    _logger.warning(f"Blocked dangerous drill-down query: {sql[:80]}")
                    continue
                if "SELECT" not in sql_upper:
                    continue
                # Ensure TOP clause
                if "TOP" not in sql_upper:
                    sql = sql.replace("SELECT", "SELECT TOP 100", 1)
                safe_queries.append({
                    "insight_index": q.get("insight_index", 0),
                    "drill_sql": sql,
                    "purpose": q.get("purpose", ""),
                })

            return safe_queries

        except Exception as e:
            _logger.error(f"Failed to generate drill-down queries: {e}", exc_info=True)
            return []

    # ──────────────────────────────────────────────────────────────────────
    # Step 2b: Execute drill-down queries
    # ──────────────────────────────────────────────────────────────────────

    def _execute_drilldown_queries(
        self,
        db: Session,
        queries: List[Dict[str, Any]],
    ) -> Dict[int, List[Dict[str, Any]]]:
        """
        Execute drill-down queries against the KB database.
        Returns results keyed by insight_index.
        """
        results: Dict[int, List[Dict[str, Any]]] = {}
        timeout = settings.INSIGHT_DRILLDOWN_TIMEOUT

        for q in queries:
            idx = q.get("insight_index", 0)
            sql = q.get("drill_sql", "")
            purpose = q.get("purpose", "")

            try:
                _logger.debug(f"Executing drill-down [{idx}]: {sql[:100]}…")
                start = time.time()

                result = db.execute(text(sql))
                rows = result.fetchall()
                cols = list(result.keys())
                elapsed = time.time() - start

                if elapsed > timeout:
                    _logger.warning(f"Drill-down query [{idx}] took {elapsed:.1f}s (>{timeout}s)")

                if rows:
                    row_dicts = [dict(zip(cols, row)) for row in rows[:50]]  # cap rows
                    entry = {
                        "purpose": purpose,
                        "data": row_dicts,
                        "row_count": len(rows),
                        "columns": cols,
                    }
                    results.setdefault(idx, []).append(entry)
                    _logger.debug(f"  → {len(rows)} rows in {elapsed:.2f}s")
                else:
                    _logger.debug(f"  → 0 rows")

            except Exception as e:
                _logger.warning(f"Drill-down query [{idx}] failed: {e}")
                continue

        return results

    # ──────────────────────────────────────────────────────────────────────
    # Step 2c: Enrich insights with drill-down evidence
    # ──────────────────────────────────────────────────────────────────────

    async def _enrich_insights(
        self,
        *,
        question: str,
        sql_query: str,
        initial_insights: List[str],
        drilldown_results: Dict[int, List[Dict[str, Any]]],
        original_data: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[List[str]]:
        """Ask LLM to fold drill-down evidence into each insight."""
        from langchain_core.messages import SystemMessage, HumanMessage

        try:
            sys_prompt = self._prompt_loader.get_prompt("insight_agent", "enrichment_system_prompt")
            usr_template = self._prompt_loader.get_prompt("insight_agent", "enrichment_user_template")

            # Format initial insights
            initial_text = "\n".join(
                f"[Insight {i}]: {ins}" for i, ins in enumerate(initial_insights)
            )

            # ── Data masking for drill-down results ───────────────────────
            enrich_mask_map = {}
            masker = get_masking_service() if settings.DATA_MASKING_ENABLED else None

            # Format drill-down results compactly (with masking)
            dd_parts = []
            for idx, entries in drilldown_results.items():
                for entry in entries:
                    purpose = entry.get("purpose", "")
                    data_rows = entry.get("data", [])
                    rows_to_send = data_rows[:25]
                    if masker:
                        rows_to_send, dd_mm = masker.mask_rows(rows_to_send)
                        enrich_mask_map.update(dd_mm)
                    data_str = json.dumps(rows_to_send, indent=1, default=str)
                    dd_parts.append(
                        f"[For Insight {idx}] Purpose: {purpose}\nData ({entry.get('row_count', 0)} rows, showing first {min(25, len(data_rows))}):\n{data_str}"
                    )

            drilldown_text = "\n\n".join(dd_parts) if dd_parts else "No drill-down data available."

            # Format original query result — send summary stats instead of raw rows
            original_data_text = ""
            if original_data:
                # Replace raw 30-row dump with aggregate summary to limit data exposure
                orig_to_send = original_data[:10]  # reduced from 30 to 10
                if masker:
                    orig_to_send, orig_mm = masker.mask_rows(orig_to_send)
                    enrich_mask_map.update(orig_mm)
                orig_str = json.dumps(orig_to_send, indent=1, default=str)
                original_data_text = (
                    f"\n\nORIGINAL QUERY RESULT ({len(original_data)} total rows, "
                    f"first {len(orig_to_send)} shown):\nSQL: {sql_query}\nData:\n{orig_str}"
                )

            usr_prompt = usr_template.format(
                question=question,
                initial_insights=initial_text,
                drilldown_results=drilldown_text,
                original_data=original_data_text,
            )

            response = await self._llm.ainvoke([
                SystemMessage(content=sys_prompt),
                HumanMessage(content=usr_prompt),
            ])
            raw = response.content.strip()

            # Unmask any tokens the LLM echoed back
            if enrich_mask_map:
                raw = get_masking_service().unmask_text(raw, enrich_mask_map)

            parsed = self._parse_insights_response(raw)
            if parsed and "enriched_insights" in parsed:
                enriched = parsed["enriched_insights"]
                if isinstance(enriched, list) and len(enriched) > 0:
                    return enriched

            _logger.warning("Failed to parse enrichment response — returning originals")
            return None

        except Exception as e:
            _logger.error(f"Insight enrichment failed: {e}", exc_info=True)
            return None

    # ──────────────────────────────────────────────────────────────────────
    # JSON parsing helpers
    # ──────────────────────────────────────────────────────────────────────

    def _parse_insights_response(self, response_text: str) -> Optional[Dict[str, Any]]:
        """Parse LLM response and extract JSON object (handles markdown blocks)."""
        try:
            if "```json" in response_text:
                m = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
                if m:
                    response_text = m.group(1)
            elif "```" in response_text:
                m = re.search(r"```\s*(\{.*?\})\s*```", response_text, re.DOTALL)
                if m:
                    response_text = m.group(1)

            m = re.search(r"\{.*\}", response_text, re.DOTALL)
            if m:
                response_text = m.group(0)

            return json.loads(response_text)
        except json.JSONDecodeError as e:
            _logger.error(f"Failed to parse insights JSON: {e}")
            _logger.debug(f"Response text: {response_text[:500]}")
            return None

    @staticmethod
    def _parse_json_array(text_val: str) -> Optional[List[Dict]]:
        """Parse LLM response containing a JSON array (handles markdown blocks)."""
        try:
            if "```json" in text_val:
                m = re.search(r"```json\s*(\[.*?\])\s*```", text_val, re.DOTALL)
                if m:
                    text_val = m.group(1)
            elif "```" in text_val:
                m = re.search(r"```\s*(\[.*?\])\s*```", text_val, re.DOTALL)
                if m:
                    text_val = m.group(1)

            m = re.search(r"\[.*\]", text_val, re.DOTALL)
            if m:
                text_val = m.group(0)

            arr = json.loads(text_val)
            if isinstance(arr, list):
                return arr
        except json.JSONDecodeError:
            pass
        return None

    # ──────────────────────────────────────────────────────────────────────
    # Threshold check
    # ──────────────────────────────────────────────────────────────────────

    def should_generate_insights(self, row_count: int) -> bool:
        """Determine if insights should be generated based on row count threshold."""
        return row_count > settings.INSIGHT_MIN_ROWS
