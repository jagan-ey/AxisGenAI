"""
SemanticLayerService — Deterministic YAML-based context resolver for NL-to-SQL.

Three-tier architecture:
  Tier 1: Universal rules (always injected, ~1K chars)
  Tier 2: Deterministic keyword/synonym resolver (injected per query, ~4K chars)
  Tier 3: ChromaDB fallback (handled by knowledge_base_processor)

This service:
  1. Loads all YAML files from the semantic_layer directory at startup.
  2. Builds an inverted keyword→artifact index (no embeddings, pure text matching).
  3. On each query, scores artifacts by keyword overlap and returns the top-N
     most relevant metrics, dimensions, joins, templates, glossary entries, and KPIs.
  4. Formats the resolved context into prompt-ready text sections.
"""

import os
import re
import logging
import math
from typing import Dict, List, Optional, Any, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Data Classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SemanticContext:
    """Resolved context for a single user query."""
    metrics: List[Dict[str, Any]] = field(default_factory=list)
    dimensions: List[Dict[str, Any]] = field(default_factory=list)
    joins: List[Dict[str, Any]] = field(default_factory=list)
    glossary_entries: List[Dict[str, Any]] = field(default_factory=list)
    kpis: List[Dict[str, Any]] = field(default_factory=list)
    query_templates: List[Dict[str, Any]] = field(default_factory=list)
    validation_rules: List[Dict[str, Any]] = field(default_factory=list)
    access_control: Optional[Dict[str, Any]] = None
    universal_rules: str = ""
    tables_referenced: Set[str] = field(default_factory=set)
    score_details: Dict[str, float] = field(default_factory=dict)

    def to_prompt_section(self, max_chars: int = 4000) -> str:
        """Format resolved context into a prompt-ready text block."""
        sections = []
        char_count = 0

        # --- Metrics (highest priority) ---
        if self.metrics:
            lines = ["=== CERTIFIED METRICS ==="]
            for m in self.metrics[:5]:
                line = f"- {m.get('name', '')}: {m.get('description', '')}"
                formula = m.get("formula", "")
                if formula:
                    line += f"\n  SQL Formula: {formula.strip()}"
                dims = m.get("allowed_dimensions", m.get("dimensions", []))
                if dims:
                    line += f"\n  Allowed dimensions: {', '.join(dims)}"
                lines.append(line)
            block = "\n".join(lines)
            if char_count + len(block) < max_chars:
                sections.append(block)
                char_count += len(block)

        # --- KPIs ---
        if self.kpis:
            lines = ["=== KPI DEFINITIONS ==="]
            for k in self.kpis[:3]:
                line = f"- {k.get('name', '')}: {k.get('description', '')}"
                formula = k.get("formula", "")
                if formula:
                    line += f"\n  SQL: {formula.strip()}"
                lines.append(line)
            block = "\n".join(lines)
            if char_count + len(block) < max_chars:
                sections.append(block)
                char_count += len(block)

        # --- Joins (CRITICAL — rendered before templates to prevent truncation) ---
        if self.joins:
            lines = ["=== REQUIRED JOINS (CRITICAL — use these exact join conditions) ==="]
            for j in self.joins[:60]:
                join_on = j.get("join_on", "")
                active = j.get("active_slice", "")
                line = f"- {j.get('left_table', '')} {j.get('join_type', 'INNER')} JOIN {j.get('right_table', '')} ON {join_on}"
                if active:
                    line += f" AND {active}"
                fk_type = j.get("fk_type", "")
                if fk_type == "date_column":
                    line += f"  [NOTE: {j.get('date_column', '')} is a DATE column, NOT a FK integer]"
                lines.append(line)
            block = "\n".join(lines)
            if char_count + len(block) < max_chars:
                sections.append(block)
                char_count += len(block)

        # --- Query Templates ---
        if self.query_templates:
            lines = ["=== QUERY TEMPLATES ==="]
            for t in self.query_templates[:2]:
                line = f"- {t.get('name', '')}: {t.get('description', '')}"
                sql = t.get("sql_template", "")
                if sql:
                    line += f"\n  SQL Pattern:\n  {sql.strip()}"
                lines.append(line)
            block = "\n".join(lines)
            if char_count + len(block) < max_chars:
                sections.append(block)
                char_count += len(block)

        # --- Dimensions ---
        if self.dimensions:
            lines = ["=== DIMENSION DETAILS ==="]
            # Group dimensions by source_table for compact rendering
            table_columns: Dict[str, List[str]] = {}
            for d in self.dimensions:
                tbl = d.get("source_table", "")
                col = d.get("source_column", d.get("name", ""))
                is_pk = d.get("is_primary_key", False)
                if tbl:
                    if tbl not in table_columns:
                        table_columns[tbl] = []
                    label = f"{col} [PK]" if is_pk else col
                    if label not in table_columns[tbl]:
                        table_columns[tbl].append(label)
            for tbl, cols in list(table_columns.items())[:8]:
                line = f"- {tbl}: columns=[{', '.join(cols[:15])}]"
                lines.append(line)
            block = "\n".join(lines)
            if char_count + len(block) < max_chars:
                sections.append(block)
                char_count += len(block)

        # --- Glossary ---
        if self.glossary_entries:
            lines = ["=== GLOSSARY ==="]
            for g in self.glossary_entries[:5]:
                line = f"- {g.get('term', '')}: {g.get('definition', '').strip()}"
                lines.append(line)
            block = "\n".join(lines)
            if char_count + len(block) < max_chars:
                sections.append(block)
                char_count += len(block)

        # --- Validation Rules ---
        if self.validation_rules:
            lines = ["=== VALIDATION RULES ==="]
            for v in self.validation_rules[:5]:
                line = f"- [{v.get('rule_id', '')}] {v.get('description', '').strip()}"
                fix = v.get("fix_suggestion", "")
                if fix:
                    line += f" Fix: {fix}"
                lines.append(line)
            block = "\n".join(lines)
            if char_count + len(block) < max_chars:
                sections.append(block)
                char_count += len(block)

        return "\n\n".join(sections) if sections else ""

    def get_tables(self) -> Set[str]:
        """Return all tables referenced in the resolved context."""
        tables = set(self.tables_referenced)
        for j in self.joins:
            tables.add(j.get("left_table", ""))
            tables.add(j.get("right_table", ""))
        for m in self.metrics:
            tables.update(m.get("source_tables", []))
            source = m.get("source_table", "")
            if source:
                tables.add(source)
        for d in self.dimensions:
            source = d.get("source_table", "")
            if source:
                tables.add(source)
        tables.discard("")
        return tables


# ═══════════════════════════════════════════════════════════════════════════
# Universal Rules (Tier 1 — always injected)
# ═══════════════════════════════════════════════════════════════════════════

UNIVERSAL_RULES = """CRITICAL SQL RULES (ALWAYS APPLY):
1. SCD2 Dimensions: ALWAYS add "AND {dim_table}.is_current = 1" when joining DIM_CUSTOMER, DIM_LOAN_ACCOUNT, DIM_PRODUCT, DIM_BRANCH, DIM_CHANNEL, DIM_CUSTOMER_CREDIT_PROFILE.
2. Snapshot Tables: ALWAYS filter by snapshot_date. Use "WHERE snapshot_date = (SELECT MAX(snapshot_date) FROM {table})" for latest data. Tables: FACT_LOAN_DAILY_SNAPSHOT, FACT_DPD_HISTORY, FACT_PROVISIONING_SNAPSHOT, FACT_LTV_SNAPSHOT, FACT_INTEREST_ACCRUAL_SNAPSHOT, FACT_COLLATERAL_VALUATION_SNAPSHOT, FACT_GL_LOAN_BALANCE_SNAPSHOT, FACT_CUSTOMER_EXPOSURE_SNAPSHOT.
3. Date Columns: application_date, snapshot_date, transaction_date, due_date, decision_date are DATE columns, NOT FK integers. Join to DIM_DATE.date_value, NOT DIM_DATE.dim_date_id.
4. NPA FK: FACT_NPA_EVENT uses from_classification_id and to_classification_id (NO dim_ prefix).
5. Collection FK: FACT_COLLECTION_ACTIVITY uses dim_collection_outcome_id (NOT dim_outcome_id).
6. CAM FK: FACT_CAM_RISK_SCORE has dim_customer_id + dim_product_id (NO dim_credit_profile_id).
7. SQL Server: Use TOP N (not LIMIT), ISNULL() (not IFNULL), FORMAT() for dates, NULLIF(x,0) for division.
8. Percentages: Use * 100.0 (not 100) to avoid integer division truncation."""


# ═══════════════════════════════════════════════════════════════════════════
# Inverted Index Entry
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class IndexEntry:
    """An artifact in the inverted index."""
    artifact_type: str  # metric, dimension, join, glossary, kpi, template, validation
    artifact_key: str   # unique name/id
    artifact_data: Dict[str, Any]
    keywords: Set[str] = field(default_factory=set)


# ═══════════════════════════════════════════════════════════════════════════
# SemanticLayerService
# ═══════════════════════════════════════════════════════════════════════════

class SemanticLayerService:
    """
    Deterministic semantic layer resolver.
    Loads YAML definitions and resolves user queries to relevant context
    using keyword/synonym matching (no embeddings).
    """

    def __init__(self, semantic_layer_path: str, max_context_chars: int = 4000):
        self.semantic_layer_path = Path(semantic_layer_path)
        self.max_context_chars = max_context_chars

        # Raw loaded data
        self.metrics: List[Dict[str, Any]] = []
        self.dimensions: List[Dict[str, Any]] = []
        self.joins: List[Dict[str, Any]] = []
        self.glossary: List[Dict[str, Any]] = []
        self.kpis: List[Dict[str, Any]] = []
        self.query_templates: List[Dict[str, Any]] = []
        self.validation_rules: List[Dict[str, Any]] = []
        self.access_control: Dict[str, Any] = {}

        # Inverted index: keyword → list of IndexEntry
        self._index: Dict[str, List[IndexEntry]] = defaultdict(list)
        # All artifacts
        self._artifacts: List[IndexEntry] = []
        # Table → joins lookup
        self._table_joins: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        self._loaded = False

    # ───────────────────────────────────────────────────────────────────────
    # Loading
    # ───────────────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load all YAML files and build the inverted index."""
        if self._loaded:
            return

        logger.info(f"Loading semantic layer from: {self.semantic_layer_path}")

        self._load_dimensions()
        self._load_metrics()
        self._load_joins()
        self._load_glossary()
        self._load_kpis()
        self._load_query_templates()
        self._load_validation_rules()
        self._load_access_control()
        self._build_index()

        self._loaded = True
        logger.info(
            f"Semantic layer loaded: {len(self.metrics)} metrics, "
            f"{len(self.dimensions)} dimensions, {len(self.joins)} joins, "
            f"{len(self.glossary)} glossary terms, {len(self.kpis)} KPIs, "
            f"{len(self.query_templates)} templates, "
            f"{len(self.validation_rules)} validation rules, "
            f"{len(self._index)} unique keywords indexed"
        )

    def _load_yaml_file(self, filepath: Path) -> Optional[Dict]:
        """Safely load a single YAML file."""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Failed to load {filepath}: {e}")
            return None

    def _load_yaml_dir(self, subdir: str) -> List[Dict]:
        """Load all YAML files from a subdirectory."""
        results = []
        dir_path = self.semantic_layer_path / subdir
        if not dir_path.exists():
            logger.warning(f"Directory not found: {dir_path}")
            return results

        for yaml_file in sorted(dir_path.glob("*.yaml")):
            data = self._load_yaml_file(yaml_file)
            if data:
                results.append(data)
        return results

    def _load_dimensions(self) -> None:
        """Load dimension YAML files."""
        for data in self._load_yaml_dir("dimensions"):
            dims = data.get("dimensions", [])
            if isinstance(dims, list):
                self.dimensions.extend(dims)

    def _load_metrics(self) -> None:
        """Load metric YAML files."""
        for data in self._load_yaml_dir("metrics"):
            mets = data.get("metrics", [])
            if isinstance(mets, list):
                self.metrics.extend(mets)

    def _load_joins(self) -> None:
        """Load joins YAML."""
        for data in self._load_yaml_dir("joins"):
            joins = data.get("joins", [])
            if isinstance(joins, list):
                self.joins.extend(joins)
        # Build table→joins index
        for j in self.joins:
            self._table_joins[j.get("left_table", "").upper()].append(j)
            self._table_joins[j.get("right_table", "").upper()].append(j)

    def _load_glossary(self) -> None:
        """Load glossary YAML."""
        filepath = self.semantic_layer_path / "glossary.yaml"
        if filepath.exists():
            data = self._load_yaml_file(filepath)
            if data:
                self.glossary = data.get("glossary", [])

    def _load_kpis(self) -> None:
        """Load KPI definitions."""
        filepath = self.semantic_layer_path / "kpis.yaml"
        if filepath.exists():
            data = self._load_yaml_file(filepath)
            if data:
                self.kpis = data.get("kpis", [])

    def _load_query_templates(self) -> None:
        """Load query templates."""
        filepath = self.semantic_layer_path / "query_templates.yaml"
        if filepath.exists():
            data = self._load_yaml_file(filepath)
            if data:
                self.query_templates = data.get("query_templates", [])

    def _load_validation_rules(self) -> None:
        """Load validation rules."""
        filepath = self.semantic_layer_path / "validation_rules.yaml"
        if filepath.exists():
            data = self._load_yaml_file(filepath)
            if data:
                self.validation_rules = data.get("validation_rules", [])

    def _load_access_control(self) -> None:
        """Load access control."""
        filepath = self.semantic_layer_path / "access_control.yaml"
        if filepath.exists():
            data = self._load_yaml_file(filepath)
            if data:
                self.access_control = data.get("access_control", {})

    # ───────────────────────────────────────────────────────────────────────
    # Index Building
    # ───────────────────────────────────────────────────────────────────────

    def _tokenize(self, text: str) -> Set[str]:
        """Tokenize text into lowercase keywords, including common n-grams."""
        if not text:
            return set()
        # Normalize
        text = text.lower().strip()
        # Split on non-alphanumeric
        tokens = set(re.findall(r"[a-z0-9_]+", text))
        # Add common bigrams for compound terms
        words = re.findall(r"[a-z]+", text)
        for i in range(len(words) - 1):
            tokens.add(f"{words[i]}_{words[i+1]}")
        return tokens

    def _extract_keywords(self, artifact: Dict, extra_fields: List[str] = None) -> Set[str]:
        """Extract all searchable keywords from an artifact dict."""
        keywords = set()

        # Standard text fields
        text_fields = ["name", "description", "term", "definition", "rule_id"]
        if extra_fields:
            text_fields.extend(extra_fields)

        for field_name in text_fields:
            val = artifact.get(field_name, "")
            if isinstance(val, str):
                keywords.update(self._tokenize(val))

        # Synonyms (list of strings)
        synonyms = artifact.get("synonyms", [])
        if isinstance(synonyms, list):
            for syn in synonyms:
                if isinstance(syn, str):
                    keywords.update(self._tokenize(syn))

        # Intent keywords (for templates)
        intent_kw = artifact.get("intent_keywords", [])
        if isinstance(intent_kw, list):
            for kw in intent_kw:
                if isinstance(kw, str):
                    keywords.update(self._tokenize(kw))

        # Table names
        for table_field in ["source_table", "left_table", "right_table"]:
            table = artifact.get(table_field, "")
            if isinstance(table, str) and table:
                keywords.update(self._tokenize(table))

        # Column/attribute names
        attrs = artifact.get("attributes", [])
        if isinstance(attrs, list):
            for attr in attrs:
                if isinstance(attr, dict):
                    keywords.update(self._tokenize(attr.get("name", "")))
                    keywords.update(self._tokenize(attr.get("description", "")))
                    for syn in attr.get("synonyms", []):
                        keywords.update(self._tokenize(syn))

        # Dimensions
        dims = artifact.get("allowed_dimensions", artifact.get("dimensions", []))
        if isinstance(dims, list):
            for d in dims:
                if isinstance(d, str):
                    keywords.update(self._tokenize(d))

        return keywords

    def _build_index(self) -> None:
        """Build the inverted keyword → artifact index."""
        self._index.clear()
        self._artifacts.clear()

        # Index metrics
        for m in self.metrics:
            entry = IndexEntry(
                artifact_type="metric",
                artifact_key=m.get("name", ""),
                artifact_data=m,
                keywords=self._extract_keywords(m)
            )
            self._artifacts.append(entry)

        # Index dimensions
        for d in self.dimensions:
            entry = IndexEntry(
                artifact_type="dimension",
                artifact_key=d.get("name", ""),
                artifact_data=d,
                keywords=self._extract_keywords(d)
            )
            self._artifacts.append(entry)

        # Index joins (light keywords from table names + join name)
        for j in self.joins:
            entry = IndexEntry(
                artifact_type="join",
                artifact_key=j.get("name", ""),
                artifact_data=j,
                keywords=self._extract_keywords(j)
            )
            self._artifacts.append(entry)

        # Index glossary
        for g in self.glossary:
            entry = IndexEntry(
                artifact_type="glossary",
                artifact_key=g.get("term", ""),
                artifact_data=g,
                keywords=self._extract_keywords(g)
            )
            self._artifacts.append(entry)

        # Index KPIs
        for k in self.kpis:
            entry = IndexEntry(
                artifact_type="kpi",
                artifact_key=k.get("name", ""),
                artifact_data=k,
                keywords=self._extract_keywords(k)
            )
            self._artifacts.append(entry)

        # Index query templates
        for t in self.query_templates:
            entry = IndexEntry(
                artifact_type="template",
                artifact_key=t.get("name", ""),
                artifact_data=t,
                keywords=self._extract_keywords(t)
            )
            self._artifacts.append(entry)

        # Index validation rules
        for v in self.validation_rules:
            entry = IndexEntry(
                artifact_type="validation",
                artifact_key=v.get("rule_id", ""),
                artifact_data=v,
                keywords=self._extract_keywords(v, extra_fields=["check", "fix_suggestion"])
            )
            self._artifacts.append(entry)

        # Build inverted index
        for entry in self._artifacts:
            for kw in entry.keywords:
                self._index[kw].append(entry)

        logger.info(f"Built index with {len(self._artifacts)} artifacts, {len(self._index)} keywords")

    # ───────────────────────────────────────────────────────────────────────
    # Query Resolution (Tier 2)
    # ───────────────────────────────────────────────────────────────────────

    def resolve_query(self, query: str, user_role: str = "admin") -> SemanticContext:
        """
        Resolve a user query to relevant semantic context.

        Uses TF-IDF-like scoring: each query token is looked up in the inverted
        index, and artifacts are scored by:
          score = SUM(1/log2(1 + df)) for each matching keyword
        where df = number of artifacts containing that keyword.

        Higher scores → more specific/rare keyword matches.
        """
        if not self._loaded:
            self.load()

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return SemanticContext(universal_rules=UNIVERSAL_RULES)

        # Score each artifact
        artifact_scores: Dict[int, float] = defaultdict(float)
        for token in query_tokens:
            matching_entries = self._index.get(token, [])
            if not matching_entries:
                continue
            # IDF-like weight: rare keywords score higher
            idf = 1.0 / math.log2(1 + len(matching_entries))
            for entry in matching_entries:
                idx = id(entry)
                artifact_scores[idx] += idf

        # Build lookup by id
        artifact_by_id = {id(e): e for e in self._artifacts}

        # Sort by score descending
        scored_entries: List[Tuple[float, IndexEntry]] = []
        for artifact_id, score in artifact_scores.items():
            entry = artifact_by_id.get(artifact_id)
            if entry:
                scored_entries.append((score, entry))
        scored_entries.sort(key=lambda x: -x[0])

        # Collect top artifacts by type
        ctx = SemanticContext(universal_rules=UNIVERSAL_RULES)
        tables_found: Set[str] = set()

        type_limits = {
            "metric": 5,
            "kpi": 3,
            "template": 2,
            "dimension": 4,
            "glossary": 5,
            "validation": 5,
        }
        type_counts: Dict[str, int] = defaultdict(int)

        for score, entry in scored_entries:
            atype = entry.artifact_type
            limit = type_limits.get(atype, 3)

            if type_counts[atype] >= limit:
                continue

            if atype == "metric":
                ctx.metrics.append(entry.artifact_data)
                for t in entry.artifact_data.get("source_tables", []):
                    tables_found.add(t.upper())
                source = entry.artifact_data.get("source_table", "")
                if source:
                    tables_found.add(source.upper())
            elif atype == "kpi":
                ctx.kpis.append(entry.artifact_data)
            elif atype == "template":
                ctx.query_templates.append(entry.artifact_data)
            elif atype == "dimension":
                ctx.dimensions.append(entry.artifact_data)
                source = entry.artifact_data.get("source_table", "")
                if source:
                    tables_found.add(source.upper())
            elif atype == "glossary":
                ctx.glossary_entries.append(entry.artifact_data)
                source = entry.artifact_data.get("source_table", "")
                if source:
                    tables_found.add(source.upper())
            elif atype == "validation":
                ctx.validation_rules.append(entry.artifact_data)

            type_counts[atype] += 1
            ctx.score_details[f"{atype}:{entry.artifact_key}"] = score

        # Auto-resolve joins for referenced tables
        for table in tables_found:
            for j in self._table_joins.get(table, []):
                if j not in ctx.joins:
                    ctx.joins.append(j)
                    if len(ctx.joins) >= 10:
                        break

        ctx.tables_referenced = tables_found

        # Apply access control
        if user_role and user_role != "admin" and self.access_control:
            ctx.access_control = self._get_role_restrictions(user_role)

        logger.debug(
            f"Resolved query '{query[:50]}...' → "
            f"{len(ctx.metrics)} metrics, {len(ctx.kpis)} KPIs, "
            f"{len(ctx.joins)} joins, {len(ctx.dimensions)} dims, "
            f"{len(ctx.glossary_entries)} glossary, {len(ctx.query_templates)} templates"
        )

        return ctx

    def _get_role_restrictions(self, role: str) -> Optional[Dict[str, Any]]:
        """Get access restrictions for a given role."""
        roles = self.access_control.get("roles", [])
        for r in roles:
            if r.get("role", "").lower() == role.lower():
                return r
        return None

    # ───────────────────────────────────────────────────────────────────────
    # Validation Rule Lookup
    # ───────────────────────────────────────────────────────────────────────

    def get_validation_rules_for_tables(self, tables: List[str]) -> List[Dict[str, Any]]:
        """Get all validation rules applicable to a set of tables."""
        if not self._loaded:
            self.load()

        tables_upper = {t.upper() for t in tables}
        applicable = []

        for rule in self.validation_rules:
            rule_tables = rule.get("applies_to_tables", [])
            if not rule_tables:
                # Rule applies globally
                applicable.append(rule)
                continue
            if any(t.upper() in tables_upper for t in rule_tables):
                applicable.append(rule)

        return applicable

    def get_validation_rules_for_sql(self, sql: str) -> List[Dict[str, Any]]:
        """Get validation rules relevant to a SQL query by scanning table names."""
        if not self._loaded:
            self.load()

        sql_upper = sql.upper()
        applicable = []

        for rule in self.validation_rules:
            # Check table-specific rules
            rule_tables = rule.get("applies_to_tables", [])
            if rule_tables:
                if any(t.upper() in sql_upper for t in rule_tables):
                    applicable.append(rule)
                    continue

            # Check column-specific rules
            rule_cols = rule.get("applies_to_columns", [])
            if rule_cols:
                if any(c.lower() in sql.lower() for c in rule_cols):
                    applicable.append(rule)
                    continue

            # Check affected columns
            affected = rule.get("affected_columns", [])
            if affected:
                if any(c.split(".")[-1].lower() in sql.lower() for c in affected):
                    applicable.append(rule)
                    continue

            # Global rules (no table/column restriction)
            if not rule_tables and not rule_cols and not affected:
                applicable.append(rule)

        return applicable

    # ───────────────────────────────────────────────────────────────────────
    # Join Resolution
    # ───────────────────────────────────────────────────────────────────────

    def get_joins_for_tables(self, tables: List[str]) -> List[Dict[str, Any]]:
        """Get all join definitions relevant to a set of tables."""
        if not self._loaded:
            self.load()

        relevant = []
        tables_upper = {t.upper() for t in tables}

        for j in self.joins:
            left = j.get("left_table", "").upper()
            right = j.get("right_table", "").upper()
            if left in tables_upper or right in tables_upper:
                if j not in relevant:
                    relevant.append(j)

        return relevant

    # ───────────────────────────────────────────────────────────────────────
    # ChromaDB Export (Tier 3)
    # ───────────────────────────────────────────────────────────────────────

    def get_chromadb_chunks(self) -> List[Dict[str, str]]:
        """
        Export semantic layer as text chunks suitable for ChromaDB ingestion.
        Returns list of dicts with 'content', 'metadata_type', 'metadata_name'.
        """
        if not self._loaded:
            self.load()

        chunks = []

        # Metrics as chunks
        for m in self.metrics:
            content = f"Metric: {m.get('name', '')}\n"
            content += f"Description: {m.get('description', '')}\n"
            formula = m.get("formula", "")
            if formula:
                content += f"SQL Formula: {formula}\n"
            synonyms = m.get("synonyms", [])
            if synonyms:
                content += f"Also known as: {', '.join(synonyms)}\n"
            dims = m.get("allowed_dimensions", m.get("dimensions", []))
            if dims:
                content += f"Allowed dimensions: {', '.join(dims)}\n"
            chunks.append({
                "content": content.strip(),
                "metadata_type": "certified_metric",
                "metadata_name": m.get("name", ""),
                "priority": "high"
            })

        # Glossary as chunks
        for g in self.glossary:
            content = f"Term: {g.get('term', '')}\n"
            content += f"Definition: {g.get('definition', '')}\n"
            synonyms = g.get("synonyms", [])
            if synonyms:
                content += f"Also known as: {', '.join(synonyms)}\n"
            chunks.append({
                "content": content.strip(),
                "metadata_type": "glossary",
                "metadata_name": g.get("term", ""),
                "priority": "high"
            })

        # KPIs as chunks
        for k in self.kpis:
            content = f"KPI: {k.get('name', '')}\n"
            content += f"Description: {k.get('description', '')}\n"
            formula = k.get("formula", "")
            if formula:
                content += f"SQL: {formula}\n"
            chunks.append({
                "content": content.strip(),
                "metadata_type": "kpi",
                "metadata_name": k.get("name", ""),
                "priority": "high"
            })

        # Dimensions as chunks
        for d in self.dimensions:
            content = f"Dimension: {d.get('name', '')} (table: {d.get('source_table', '')})\n"
            desc = d.get("description", "")
            if desc:
                content += f"Description: {desc}\n"
            attrs = d.get("attributes", [])
            if attrs:
                attr_names = [a.get("name", "") for a in attrs if isinstance(a, dict)]
                content += f"Columns: {', '.join(attr_names)}\n"
            chunks.append({
                "content": content.strip(),
                "metadata_type": "dimension",
                "metadata_name": d.get("name", ""),
                "priority": "medium"
            })

        # Universal rules as a single chunk
        chunks.append({
            "content": UNIVERSAL_RULES,
            "metadata_type": "universal_rules",
            "metadata_name": "universal_rules",
            "priority": "critical"
        })

        return chunks

    # ───────────────────────────────────────────────────────────────────────
    # Utility
    # ───────────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, int]:
        """Return loading statistics."""
        return {
            "metrics": len(self.metrics),
            "dimensions": len(self.dimensions),
            "joins": len(self.joins),
            "glossary_terms": len(self.glossary),
            "kpis": len(self.kpis),
            "query_templates": len(self.query_templates),
            "validation_rules": len(self.validation_rules),
            "indexed_keywords": len(self._index),
            "total_artifacts": len(self._artifacts),
        }

    def is_loaded(self) -> bool:
        """Check if the semantic layer has been loaded."""
        return self._loaded

    def reload(self) -> None:
        """Force reload all YAML files."""
        self._loaded = False
        self.metrics.clear()
        self.dimensions.clear()
        self.joins.clear()
        self.glossary.clear()
        self.kpis.clear()
        self.query_templates.clear()
        self.validation_rules.clear()
        self.access_control.clear()
        self._index.clear()
        self._artifacts.clear()
        self._table_joins.clear()
        self.load()
