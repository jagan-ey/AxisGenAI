"""
Unit tests for SemanticLayerService — deterministic YAML-based resolver.

Run with:
    cd "backend-loan copy"
    python -m pytest tests/test_semantic_layer_service.py -v
"""

import os
import sys
import pytest
from pathlib import Path

# Ensure the backend-loan copy root is on sys.path for imports
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND_ROOT))

# We need to set minimal env vars before importing anything that touches settings
os.environ.setdefault("DATABASE_URL", "mssql+pyodbc://sa:pass@localhost/test?driver=ODBC+Driver+17+for+SQL+Server")
os.environ.setdefault("KB_DATABASE_URL", "mssql+pyodbc://sa:pass@localhost/test?driver=ODBC+Driver+17+for+SQL+Server")
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-unit-tests")
os.environ.setdefault("AZURE_OPENAI_API_KEY", "fake")
os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")

from app.services.semantic_layer_service import SemanticLayerService, SemanticContext


# ════════════════════════════════════════════════════════════════════════════
# Fixtures
# ════════════════════════════════════════════════════════════════════════════

SEMANTIC_LAYER_PATH = str(_BACKEND_ROOT / "semantic_layer" / "loan_analytics")


@pytest.fixture(scope="module")
def sls():
    """Load SemanticLayerService once for the entire test module."""
    service = SemanticLayerService(base_path=SEMANTIC_LAYER_PATH)
    service.load()
    return service


# ════════════════════════════════════════════════════════════════════════════
# YAML Loading Tests
# ════════════════════════════════════════════════════════════════════════════


class TestYamlLoading:
    """Verify all YAML files load correctly."""

    def test_metrics_loaded(self, sls):
        assert len(sls.metrics) > 0, "Should load at least one metric"

    def test_dimensions_loaded(self, sls):
        assert len(sls.dimensions) > 0, "Should load at least one dimension"

    def test_joins_loaded(self, sls):
        assert len(sls.joins) > 0, "Should load at least one join"

    def test_glossary_loaded(self, sls):
        assert len(sls.glossary) > 0, "Should load glossary entries"

    def test_kpis_loaded(self, sls):
        assert len(sls.kpis) > 0, "Should load KPI definitions"

    def test_query_templates_loaded(self, sls):
        assert len(sls.query_templates) > 0, "Should load query templates"

    def test_validation_rules_loaded(self, sls):
        assert len(sls.validation_rules) > 0, "Should load validation rules"

    def test_loaded_flag(self, sls):
        assert sls._loaded is True


# ════════════════════════════════════════════════════════════════════════════
# Keyword Tokenization Tests
# ════════════════════════════════════════════════════════════════════════════


class TestTokenization:
    """Verify keyword extraction from queries."""

    def test_basic_tokens(self, sls):
        tokens = sls._tokenize("Show me the total loan amount by product")
        assert "loan" in tokens
        assert "amount" in tokens
        assert "product" in tokens

    def test_stopwords_removed(self, sls):
        tokens = sls._tokenize("Show me the total loan amount")
        # Common English stopwords should be filtered out
        assert "me" not in tokens
        assert "the" not in tokens

    def test_lowercase(self, sls):
        tokens = sls._tokenize("NPA RATIO DPD BUCKET")
        # Tokens should be lowercased
        assert all(t == t.lower() for t in tokens)


# ════════════════════════════════════════════════════════════════════════════
# Query Resolution Tests
# ════════════════════════════════════════════════════════════════════════════


class TestQueryResolution:
    """Verify the deterministic query resolver returns relevant artifacts."""

    def test_resolve_returns_semantic_context(self, sls):
        ctx = sls.resolve_query("What is the total loan amount?")
        assert isinstance(ctx, SemanticContext)

    def test_universal_rules_always_present(self, sls):
        ctx = sls.resolve_query("anything")
        assert len(ctx.universal_rules) > 0, "Universal rules must always be populated"

    def test_npa_query_finds_npa_metric(self, sls):
        ctx = sls.resolve_query("What is the GNPA ratio?")
        names = [m.get("name", "").lower() for m in ctx.metrics]
        # Should find a metric related to NPA/GNPA
        assert any("npa" in n or "gnpa" in n for n in names), f"Expected NPA metric, got: {names}"

    def test_disbursement_query(self, sls):
        ctx = sls.resolve_query("Show monthly disbursement volume trend")
        # Should find disbursement-related artifacts
        all_names = (
            [m.get("name", "") for m in ctx.metrics]
            + [k.get("name", "") for k in ctx.kpis]
            + [t.get("name", "") for t in ctx.query_templates]
        )
        lower_names = [n.lower() for n in all_names]
        assert any("disburs" in n for n in lower_names), f"Expected disbursement artifact, got: {all_names}"

    def test_dpd_query_finds_glossary(self, sls):
        ctx = sls.resolve_query("DPD bucket wise distribution")
        terms = [g.get("term", "").lower() for g in ctx.glossary_entries]
        assert any("dpd" in t for t in terms), f"Expected DPD glossary entry, got: {terms}"

    def test_to_prompt_section_not_empty(self, sls):
        ctx = sls.resolve_query("What is the total portfolio AUM by branch?")
        section = ctx.to_prompt_section(max_chars=4000)
        assert len(section) > 0, "Prompt section should not be empty for a valid query"

    def test_prompt_section_respects_max_chars(self, sls):
        ctx = sls.resolve_query("Show me everything about NPA and collections")
        section = ctx.to_prompt_section(max_chars=500)
        assert len(section) <= 600, "Prompt section should roughly respect max_chars limit"


# ════════════════════════════════════════════════════════════════════════════
# Join Resolution Tests
# ════════════════════════════════════════════════════════════════════════════


class TestJoinResolution:
    """Verify join lookup by table names."""

    def test_get_joins_for_fact_table(self, sls):
        joins = sls.get_joins_for_tables(["FACT_LOAN_SNAPSHOT"])
        assert len(joins) > 0, "FACT_LOAN_SNAPSHOT should have join definitions"

    def test_join_has_required_fields(self, sls):
        joins = sls.get_joins_for_tables(["FACT_LOAN_SNAPSHOT"])
        if joins:
            j = joins[0]
            assert "left_table" in j
            assert "right_table" in j
            assert "join_keys" in j or "join_condition" in j or "keys" in j

    def test_no_joins_for_nonexistent_table(self, sls):
        joins = sls.get_joins_for_tables(["NONEXISTENT_TABLE_XYZ"])
        assert len(joins) == 0


# ════════════════════════════════════════════════════════════════════════════
# Validation Rule Matching Tests
# ════════════════════════════════════════════════════════════════════════════


class TestValidationRules:
    """Verify validation rules are matched against SQL correctly."""

    def test_scd2_rule_matches_dim_table(self, sls):
        sql = "SELECT * FROM FACT_LOAN_SNAPSHOT f JOIN DIM_PRODUCT p ON f.dim_product_id = p.dim_product_id"
        rules = sls.get_validation_rules_for_sql(sql)
        rule_ids = [r.get("rule_id", "") for r in rules]
        # Should include the SCD2 current filter rule since DIM_PRODUCT is referenced
        assert any("SCD2" in rid.upper() for rid in rule_ids), f"Expected SCD2 rule, got: {rule_ids}"

    def test_global_rules_always_returned(self, sls):
        sql = "SELECT 1"
        rules = sls.get_validation_rules_for_sql(sql)
        # Global rules (no table restriction) should always be returned
        assert len(rules) > 0, "Global validation rules should match any query"

    def test_npa_rule_matches_npa_table(self, sls):
        sql = "SELECT * FROM FACT_NPA_EVENT WHERE from_classification_id = 1"
        rules = sls.get_validation_rules_for_sql(sql)
        rule_ids = [r.get("rule_id", "") for r in rules]
        assert any("NPA" in rid.upper() for rid in rule_ids), f"Expected NPA rule, got: {rule_ids}"


# ════════════════════════════════════════════════════════════════════════════
# ChromaDB Export Tests
# ════════════════════════════════════════════════════════════════════════════


class TestChromaDBExport:
    """Verify ChromaDB chunk generation."""

    def test_chunks_not_empty(self, sls):
        chunks = sls.get_chromadb_chunks()
        assert len(chunks) > 0, "Should produce ChromaDB chunks"

    def test_chunk_has_content(self, sls):
        chunks = sls.get_chromadb_chunks()
        for chunk in chunks[:5]:
            assert "content" in chunk, "Each chunk must have 'content'"
            assert len(chunk["content"]) > 0, "Chunk content must not be empty"

    def test_chunk_has_type(self, sls):
        chunks = sls.get_chromadb_chunks()
        for chunk in chunks[:5]:
            assert "type" in chunk, "Each chunk must have 'type'"


# ════════════════════════════════════════════════════════════════════════════
# Reload Tests
# ════════════════════════════════════════════════════════════════════════════


class TestReload:
    """Verify hot-reload functionality."""

    def test_reload_preserves_data(self, sls):
        original_metrics = len(sls.metrics)
        sls.reload()
        assert len(sls.metrics) == original_metrics, "Reload should produce same number of metrics"
        assert sls._loaded is True


# ════════════════════════════════════════════════════════════════════════════
# Edge Cases
# ════════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Edge case handling."""

    def test_empty_query(self, sls):
        ctx = sls.resolve_query("")
        assert isinstance(ctx, SemanticContext)
        # Should still return universal rules
        assert len(ctx.universal_rules) > 0

    def test_nonsense_query(self, sls):
        ctx = sls.resolve_query("xyzzy foobar baz 12345")
        assert isinstance(ctx, SemanticContext)
        # May not find relevant artifacts, but should not crash

    def test_very_long_query(self, sls):
        ctx = sls.resolve_query("loan " * 500)
        assert isinstance(ctx, SemanticContext)
