"""
Data Masking Service

Provides PII / financial / regulatory data masking before data is sent to LLM
prompts, and unmasking of LLM responses so that the final user-facing text
contains real values.

Usage:
    from app.services.data_masking_service import DataMaskingService

    svc = DataMaskingService()
    masked_rows, mask_map = svc.mask_rows(rows)
    # … send masked_rows to LLM …
    unmasked_text = svc.unmask_text(llm_output, mask_map)
"""

from __future__ import annotations

import re
import copy
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

_logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Sensitivity registry
# ──────────────────────────────────────────────────────────────────────────────
# Maps **upper-cased** column names → (sensitivity_category, mask_prefix).
# The mask_prefix is used to generate tokens like [CUSTOMER_001].
#
# Categories: pii, financial, regulatory, legal, quasi_pii

_SENSITIVE_COLUMNS: Dict[str, Tuple[str, str]] = {
    # ── PII ─────────────────────────────────────────────────────────────
    "CUSTOMER_NAME":        ("pii",        "CUSTOMER"),
    "DATE_OF_BIRTH":        ("pii",        "DOB"),
    "GENDER":               ("pii",        "GENDER"),
    "DOMICILE_STATE":       ("pii",        "STATE"),
    "DOMICILE_CITY":        ("pii",        "CITY"),
    "COLLECTOR_NAME":       ("pii",        "COLLECTOR"),
    "REMARKS":              ("pii",        "REMARK"),       # free-text, may contain PII
    "KYC_STATUS":           ("pii",        "KYC"),

    # ── Quasi-PII (linkable identifiers) ────────────────────────────────
    "CUSTOMER_ID":          ("quasi_pii",  "CID"),
    "LOAN_ACCOUNT_ID":      ("quasi_pii",  "ACCT"),
    "LEGAL_CASE_ID":        ("quasi_pii",  "CASE"),

    # ── Financial ───────────────────────────────────────────────────────
    "ORIGINAL_PRINCIPAL":           ("financial", "AMT"),
    "INTEREST_RATE":                ("financial", "RATE"),
    "REQUESTED_AMOUNT":             ("financial", "AMT"),
    "APPROVED_AMOUNT":              ("financial", "AMT"),
    "PRINCIPAL_OUTSTANDING":        ("financial", "AMT"),
    "INTEREST_OUTSTANDING":         ("financial", "AMT"),
    "TOTAL_OUTSTANDING":            ("financial", "AMT"),
    "AMOUNT":                       ("financial", "AMT"),
    "PRINCIPAL_COMPONENT":          ("financial", "AMT"),
    "INTEREST_COMPONENT":           ("financial", "AMT"),
    "PROVISION_AMOUNT":             ("financial", "AMT"),
    "PROVISION_PERCENTAGE":         ("financial", "PCT"),
    "WRITE_OFF_AMOUNT":             ("financial", "AMT"),
    "TOTAL_EXPOSURE":               ("financial", "AMT"),
    "AVG_INTEREST_RATE":            ("financial", "RATE"),
    "INCOME_BAND":                  ("financial", "INCOME"),

    # ── Regulatory / Risk ───────────────────────────────────────────────
    "BUREAU_SCORE":         ("regulatory", "SCORE"),
    "INTERNAL_SCORE":       ("regulatory", "SCORE"),
    "PD_ESTIMATE":          ("regulatory", "RISK"),
    "LGD_ESTIMATE":         ("regulatory", "RISK"),
    "EAD_ESTIMATE":         ("regulatory", "RISK"),
    "DPD":                  ("regulatory", "DPD"),

    # ── Legal ───────────────────────────────────────────────────────────
    "COURT_NAME":           ("legal",      "COURT"),
}


class DataMaskingService:
    """
    Stateless-per-call masking service.

    Each call to ``mask_rows`` / ``mask_value`` builds a fresh *mask_map*
    (``{token → real_value}``).  Pass the same map to ``unmask_text`` to
    restore real values in LLM output.
    """

    # Columns that should NEVER be masked (needed for SQL / analytical meaning)
    _NEVER_MASK: Set[str] = {
        "ROW_COUNT", "RECORD_COUNT", "TOTAL_COUNT", "COUNT",
        "TABLE_NAME", "COLUMN_NAME", "DATA_TYPE",
    }

    def __init__(
        self,
        *,
        extra_sensitive_columns: Optional[Dict[str, Tuple[str, str]]] = None,
        categories_to_mask: Optional[Set[str]] = None,
    ):
        """
        Parameters
        ----------
        extra_sensitive_columns
            Additional ``{COLUMN_NAME: (category, prefix)}`` entries.
        categories_to_mask
            Which categories to actually mask.  Defaults to all.
            E.g. ``{"pii", "financial"}`` to skip regulatory / legal.
        """
        self._registry: Dict[str, Tuple[str, str]] = dict(_SENSITIVE_COLUMNS)
        if extra_sensitive_columns:
            self._registry.update(extra_sensitive_columns)
        self._categories = categories_to_mask  # None → mask all

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def mask_rows(
        self,
        rows: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Mask sensitive column values in a list of row dicts.

        Returns
        -------
        (masked_rows, mask_map)
            *masked_rows* is a deep-copied list with tokens in place of real
            values.  *mask_map* maps ``{token → real_value}`` for unmasking.
        """
        if not rows:
            return rows, {}

        mask_map: Dict[str, Any] = {}       # token → real value
        value_map: Dict[str, str] = {}       # (col_upper, str(val)) → token  (dedup)
        counters: Dict[str, int] = {}        # prefix → running counter

        masked_rows: List[Dict[str, Any]] = []
        for row in rows:
            masked_row = {}
            for col, val in row.items():
                col_upper = col.upper()

                if col_upper in self._NEVER_MASK or val is None:
                    masked_row[col] = val
                    continue

                reg = self._registry.get(col_upper)
                if reg is None:
                    masked_row[col] = val
                    continue

                cat, prefix = reg
                if self._categories and cat not in self._categories:
                    masked_row[col] = val
                    continue

                # Deduplicate: same column+value → same token
                dedup_key = f"{col_upper}|{val}"
                if dedup_key in value_map:
                    masked_row[col] = value_map[dedup_key]
                    continue

                # New token
                seq = counters.get(prefix, 0) + 1
                counters[prefix] = seq
                token = f"[{prefix}_{seq:03d}]"

                value_map[dedup_key] = token
                mask_map[token] = val
                masked_row[col] = token

            masked_rows.append(masked_row)

        if mask_map:
            _logger.debug(f"DataMasking: masked {len(mask_map)} unique values across {len(rows)} rows")

        return masked_rows, mask_map

    def mask_sql_literals(self, sql: str) -> str:
        """
        Replace string literals in SQL WHERE / HAVING clauses with ``[MASKED]``.

        This is intended for **logging** — do NOT use it on SQL that will be
        executed, as it will break the query.

        Handles both single-quoted (``'value'``) and N-prefixed (``N'value'``)
        strings, but preserves join-condition style ``= column`` references.
        """
        if not sql:
            return sql
        # Replace N'...' and '...' string literals (non-greedy)
        masked = re.sub(r"N?'[^']*'", "'[MASKED]'", sql)
        return masked

    def unmask_text(self, text: str, mask_map: Dict[str, Any]) -> str:
        """
        Replace ``[PREFIX_NNN]`` tokens in *text* with their real values from
        *mask_map*.  Used after the LLM returns its response.
        """
        if not text or not mask_map:
            return text

        result = text
        for token, real_val in mask_map.items():
            result = result.replace(token, str(real_val))
        return result

    # ──────────────────────────────────────────────────────────────────────
    # Convenience: mask a single value
    # ──────────────────────────────────────────────────────────────────────

    def is_sensitive_column(self, column_name: str) -> bool:
        """Check whether a column is registered as sensitive."""
        upper = column_name.upper()
        if upper in self._NEVER_MASK:
            return False
        reg = self._registry.get(upper)
        if reg is None:
            return False
        if self._categories and reg[0] not in self._categories:
            return False
        return True

    def get_sensitive_columns(self) -> Dict[str, str]:
        """Return ``{COLUMN_NAME: category}`` for all registered sensitive columns."""
        out: Dict[str, str] = {}
        for col, (cat, _) in self._registry.items():
            if self._categories and cat not in self._categories:
                continue
            out[col] = cat
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Module-level singleton (lazy)
# ──────────────────────────────────────────────────────────────────────────────
_instance: Optional[DataMaskingService] = None


def get_masking_service() -> DataMaskingService:
    """Return (or create) the module-level singleton."""
    global _instance
    if _instance is None:
        _instance = DataMaskingService()
    return _instance
