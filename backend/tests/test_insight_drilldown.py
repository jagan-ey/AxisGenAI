"""
Unit tests for InsightAgent drill-down pipeline.

Run with:
    cd "backend-loan copy"
    python -m pytest tests/test_insight_drilldown.py -v
"""

import os
import sys
import json
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from pathlib import Path

# Ensure the backend-loan copy root is on sys.path
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND_ROOT))

# Set minimal env vars before importing anything that touches settings
os.environ.setdefault("DATABASE_URL", "mssql+pyodbc://sa:pass@localhost/test?driver=ODBC+Driver+17+for+SQL+Server")
os.environ.setdefault("KB_DATABASE_URL", "mssql+pyodbc://sa:pass@localhost/test?driver=ODBC+Driver+17+for+SQL+Server")
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-unit-tests")
os.environ.setdefault("AZURE_OPENAI_API_KEY", "fake")
os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")

from app.services.insight_agent import InsightAgent


# ════════════════════════════════════════════════════════════════════════════
# Fixtures
# ════════════════════════════════════════════════════════════════════════════

SAMPLE_DATA = [
    {"rejection_reason": "CIBIL", "rejects": 450},
    {"rejection_reason": "FOIR", "rejects": 300},
    {"rejection_reason": "KYC", "rejects": 150},
    {"rejection_reason": "Policy", "rejects": 100},
]

SAMPLE_SQL = """
SELECT rejection_reason, COUNT(*) AS rejects
FROM dbo.FACT_LOAN_APPLICATION
WHERE application_status = 'Rejected'
GROUP BY rejection_reason
"""

SAMPLE_QUESTION = "What are the primary rejection reasons?"

INITIAL_INSIGHTS_RESPONSE = json.dumps({
    "chart_type": "pie",
    "x_axis": "rejection_reason",
    "y_axis": ["rejects"],
    "title": "Rejection Mix",
    "grouping": None,
    "aggregation": None,
    "insights": [
        "Metric: CIBIL accounts for 450/1000 = 45% of rejects.",
        "Driver: Bureau-based creditworthiness is the largest failure point.",
        "Action (Credit): Implement pre-bureau soft-check for DSA leads.",
    ],
    "config": {"legend": True},
})

DRILLDOWN_QUERIES_RESPONSE = json.dumps([
    {
        "insight_index": 0,
        "drill_sql": "SELECT TOP 100 CASE WHEN application_status='Rejected' THEN 'Rejected' ELSE 'Approved' END AS status_group, AVG(cibil_score) AS avg_score FROM dbo.FACT_LOAN_APPLICATION GROUP BY CASE WHEN application_status='Rejected' THEN 'Rejected' ELSE 'Approved' END",
        "purpose": "Compare avg CIBIL score: rejected vs approved",
    },
    {
        "insight_index": 1,
        "drill_sql": "SELECT TOP 100 channel_name, COUNT(*) AS cnt FROM dbo.FACT_LOAN_APPLICATION WHERE application_status='Rejected' GROUP BY channel_name ORDER BY cnt DESC",
        "purpose": "Which channels contribute most rejects",
    },
])

ENRICHMENT_RESPONSE = json.dumps({
    "enriched_insights": [
        "Metric: CIBIL causes 45% of rejections (450 of 1,000). WHY: Avg CIBIL of rejected=612 vs approved=742. Action (Credit): Set minimum CIBIL floor of 650.",
        "Driver: DSA channel contributes 68% of all rejects. WHY: 306 of 450 CIBIL rejects from DSA. Action (Sales): Implement DSA quality scorecard.",
        "Action (Credit): Implement pre-bureau soft-check for DSA leads.",
    ],
})


@pytest.fixture
def agent():
    """Create an InsightAgent with mocked LLM."""
    ia = InsightAgent()
    ia._llm = MagicMock()
    ia._initialized = True
    return ia


@pytest.fixture
def mock_db():
    """Create a mock database session."""
    db = MagicMock()
    # Mock schema info query
    schema_result = MagicMock()
    schema_result.fetchall.return_value = [
        ("FACT_LOAN_APPLICATION", "application_id", "int"),
        ("FACT_LOAN_APPLICATION", "application_status", "varchar"),
        ("FACT_LOAN_APPLICATION", "rejection_reason", "varchar"),
        ("FACT_LOAN_APPLICATION", "cibil_score", "int"),
        ("DIM_CHANNEL", "channel_name", "varchar"),
        ("DIM_CHANNEL", "dim_channel_id", "int"),
    ]
    # Mock drill-down query result
    drill_result = MagicMock()
    drill_result.keys.return_value = ["status_group", "avg_score"]
    drill_result.fetchall.return_value = [
        ("Rejected", 612),
        ("Approved", 742),
    ]
    db.execute.side_effect = [schema_result, drill_result, drill_result]
    return db


# ════════════════════════════════════════════════════════════════════════════
# Basic Analyse Tests (no drill-down)
# ════════════════════════════════════════════════════════════════════════════


class TestBasicAnalyse:
    """Test the initial insight generation without drill-down."""

    def test_analyze_returns_insights(self, agent):
        agent._llm.invoke.return_value = MagicMock(content=INITIAL_INSIGHTS_RESPONSE)

        result = agent.analyze(
            data=SAMPLE_DATA,
            sql_query=SAMPLE_SQL,
            question=SAMPLE_QUESTION,
        )

        assert result is not None
        assert result["chart_type"] == "pie"
        assert len(result["insights"]) == 3

    def test_analyze_no_data(self, agent):
        result = agent.analyze(data=[], sql_query=SAMPLE_SQL, question=SAMPLE_QUESTION)
        assert result is None

    def test_analyze_llm_not_initialized(self, agent):
        agent._llm = None
        result = agent.analyze(data=SAMPLE_DATA, sql_query=SAMPLE_SQL, question=SAMPLE_QUESTION)
        assert result is None


# ════════════════════════════════════════════════════════════════════════════
# Column Type Detection Tests
# ════════════════════════════════════════════════════════════════════════════


class TestColumnTypeDetection:

    def test_numeric_detection(self, agent):
        types = agent._detect_column_types([{"amount": 100, "name": "test"}])
        assert types["amount"] == "numeric"

    def test_temporal_detection(self, agent):
        types = agent._detect_column_types([{"date_col": "2025-01-15"}])
        assert types["date_col"] == "temporal"

    def test_categorical_detection(self, agent):
        data = [{"status": "A"}, {"status": "B"}, {"status": "A"}]
        types = agent._detect_column_types(data)
        assert types["status"] == "categorical"

    def test_null_handling(self, agent):
        data = [{"col": None}, {"col": 42}]
        types = agent._detect_column_types(data)
        assert types["col"] == "numeric"


# ════════════════════════════════════════════════════════════════════════════
# Drill-down Query Generation Tests
# ════════════════════════════════════════════════════════════════════════════


class TestDrilldownGeneration:

    def test_generates_drill_queries(self, agent):
        agent._llm.invoke.return_value = MagicMock(content=DRILLDOWN_QUERIES_RESPONSE)

        queries = agent._generate_drilldown_queries(
            question=SAMPLE_QUESTION,
            sql_query=SAMPLE_SQL,
            data_summary="4 rows, 2 columns",
            initial_insights=["CIBIL causes 45% of rejects"],
            schema_info="TABLE: FACT_LOAN_APPLICATION\n  application_id, cibil_score",
            semantic_context="",
        )

        assert len(queries) == 2
        assert queries[0]["insight_index"] == 0
        assert "SELECT" in queries[0]["drill_sql"]

    def test_blocks_dangerous_queries(self, agent):
        dangerous = json.dumps([
            {"insight_index": 0, "drill_sql": "DROP TABLE dbo.FACT_LOAN_APPLICATION", "purpose": "hack"},
            {"insight_index": 0, "drill_sql": "SELECT TOP 100 * FROM dbo.DIM_CHANNEL", "purpose": "safe"},
        ])
        agent._llm.invoke.return_value = MagicMock(content=dangerous)

        queries = agent._generate_drilldown_queries(
            question=SAMPLE_QUESTION,
            sql_query=SAMPLE_SQL,
            data_summary="",
            initial_insights=["test"],
            schema_info="",
            semantic_context="",
        )

        assert len(queries) == 1
        assert "SELECT" in queries[0]["drill_sql"]

    def test_adds_top_clause_if_missing(self, agent):
        no_top = json.dumps([
            {"insight_index": 0, "drill_sql": "SELECT cibil_score FROM dbo.FACT_LOAN_APPLICATION", "purpose": "test"},
        ])
        agent._llm.invoke.return_value = MagicMock(content=no_top)

        queries = agent._generate_drilldown_queries(
            question=SAMPLE_QUESTION,
            sql_query=SAMPLE_SQL,
            data_summary="",
            initial_insights=["test"],
            schema_info="",
            semantic_context="",
        )

        assert "TOP 100" in queries[0]["drill_sql"]


# ════════════════════════════════════════════════════════════════════════════
# Drill-down Execution Tests
# ════════════════════════════════════════════════════════════════════════════


class TestDrilldownExecution:

    def test_executes_and_returns_results(self, agent, mock_db):
        queries = [
            {"insight_index": 0, "drill_sql": "SELECT TOP 100 x FROM dbo.T", "purpose": "test"},
        ]

        # Reset mock for just drill exec
        drill_result = MagicMock()
        drill_result.keys.return_value = ["status_group", "avg_score"]
        drill_result.fetchall.return_value = [("Rejected", 612), ("Approved", 742)]
        mock_db.execute.side_effect = [drill_result]

        results = agent._execute_drilldown_queries(mock_db, queries)

        assert 0 in results
        assert len(results[0]) == 1
        assert results[0][0]["row_count"] == 2

    def test_handles_failed_query(self, agent, mock_db):
        mock_db.execute.side_effect = Exception("SQL error")

        queries = [
            {"insight_index": 0, "drill_sql": "SELECT x FROM bad_table", "purpose": "test"},
        ]

        results = agent._execute_drilldown_queries(mock_db, queries)
        assert len(results) == 0  # Failure is silently skipped


# ════════════════════════════════════════════════════════════════════════════
# Enrichment Tests
# ════════════════════════════════════════════════════════════════════════════


class TestEnrichment:

    def test_enriches_insights(self, agent):
        agent._llm.invoke.return_value = MagicMock(content=ENRICHMENT_RESPONSE)

        drilldown_results = {
            0: [{"purpose": "avg score", "data": [{"status_group": "Rejected", "avg_score": 612}], "row_count": 1, "columns": ["status_group", "avg_score"]}],
        }

        enriched = agent._enrich_insights(
            question=SAMPLE_QUESTION,
            initial_insights=["CIBIL causes 45%", "DSA is top channel", "Action: soft check"],
            drilldown_results=drilldown_results,
        )

        assert enriched is not None
        assert len(enriched) == 3
        assert "612" in enriched[0]

    def test_returns_none_on_parse_failure(self, agent):
        agent._llm.invoke.return_value = MagicMock(content="not valid json at all")

        enriched = agent._enrich_insights(
            question=SAMPLE_QUESTION,
            initial_insights=["test"],
            drilldown_results={0: [{"purpose": "test", "data": [{"x": 1}], "row_count": 1, "columns": ["x"]}]},
        )

        assert enriched is None


# ════════════════════════════════════════════════════════════════════════════
# JSON Parsing Tests
# ════════════════════════════════════════════════════════════════════════════


class TestJsonParsing:

    def test_parse_json_with_markdown(self, agent):
        text = '```json\n{"chart_type": "bar", "insights": []}\n```'
        result = agent._parse_insights_response(text)
        assert result is not None
        assert result["chart_type"] == "bar"

    def test_parse_json_array(self, agent):
        text = '```json\n[{"a": 1}, {"a": 2}]\n```'
        result = InsightAgent._parse_json_array(text)
        assert result is not None
        assert len(result) == 2

    def test_parse_json_array_invalid(self, agent):
        result = InsightAgent._parse_json_array("not json")
        assert result is None

    def test_parse_insights_missing_chart_type(self, agent):
        result = agent._parse_insights_response('{"insights": ["test"]}')
        assert result is not None  # returns dict, just missing chart_type is logged


# ════════════════════════════════════════════════════════════════════════════
# Full Pipeline Integration Test (mocked LLM + DB)
# ════════════════════════════════════════════════════════════════════════════


class TestFullPipeline:

    @patch("app.services.insight_agent.settings")
    def test_full_analyze_with_drilldown(self, mock_settings, agent, mock_db):
        mock_settings.LLM_PROVIDER = "azure_openai"
        mock_settings.INSIGHT_DRILLDOWN_ENABLED = True
        mock_settings.INSIGHT_DRILLDOWN_MAX_QUERIES = 3
        mock_settings.INSIGHT_DRILLDOWN_TIMEOUT = 5
        mock_settings.INSIGHT_MIN_ROWS = 3
        mock_settings.SEMANTIC_LAYER_ENABLED = False

        # LLM calls: 1) initial insights, 2) drill-down queries, 3) enrichment
        agent._llm.invoke.side_effect = [
            MagicMock(content=INITIAL_INSIGHTS_RESPONSE),
            MagicMock(content=DRILLDOWN_QUERIES_RESPONSE),
            MagicMock(content=ENRICHMENT_RESPONSE),
        ]

        # DB calls: 1) schema info, 2) drill query 1 result, 3) drill query 2 result
        schema_result = MagicMock()
        schema_result.fetchall.return_value = [
            ("FACT_LOAN_APPLICATION", "application_id", "int"),
            ("FACT_LOAN_APPLICATION", "cibil_score", "int"),
        ]
        drill_result1 = MagicMock()
        drill_result1.keys.return_value = ["status_group", "avg_score"]
        drill_result1.fetchall.return_value = [("Rejected", 612), ("Approved", 742)]
        drill_result2 = MagicMock()
        drill_result2.keys.return_value = ["channel", "cnt"]
        drill_result2.fetchall.return_value = [("DSA", 306), ("Branch", 100)]

        mock_db.execute.side_effect = [schema_result, drill_result1, drill_result2]

        result = agent.analyze(
            data=SAMPLE_DATA,
            sql_query=SAMPLE_SQL,
            question=SAMPLE_QUESTION,
            db=mock_db,
        )

        assert result is not None
        assert result["chart_type"] == "pie"
        # Insights should be enriched
        assert "612" in result["insights"][0]
        # LLM should have been called 3 times
        assert agent._llm.invoke.call_count == 3

    @patch("app.services.insight_agent.settings")
    def test_drilldown_disabled_skips_pipeline(self, mock_settings, agent, mock_db):
        mock_settings.LLM_PROVIDER = "azure_openai"
        mock_settings.INSIGHT_DRILLDOWN_ENABLED = False
        mock_settings.INSIGHT_MIN_ROWS = 3

        agent._llm.invoke.return_value = MagicMock(content=INITIAL_INSIGHTS_RESPONSE)

        result = agent.analyze(
            data=SAMPLE_DATA,
            sql_query=SAMPLE_SQL,
            question=SAMPLE_QUESTION,
            db=mock_db,
        )

        assert result is not None
        # Only 1 LLM call (initial), no drill-down
        assert agent._llm.invoke.call_count == 1

    def test_no_db_skips_drilldown(self, agent):
        agent._llm.invoke.return_value = MagicMock(content=INITIAL_INSIGHTS_RESPONSE)

        result = agent.analyze(
            data=SAMPLE_DATA,
            sql_query=SAMPLE_SQL,
            question=SAMPLE_QUESTION,
            db=None,
        )

        assert result is not None
        assert agent._llm.invoke.call_count == 1


# ════════════════════════════════════════════════════════════════════════════
# should_generate_insights threshold test
# ════════════════════════════════════════════════════════════════════════════


class TestThreshold:

    def test_above_threshold(self, agent):
        assert agent.should_generate_insights(10) is True

    def test_below_threshold(self, agent):
        assert agent.should_generate_insights(1) is False
