from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator


# =====================================================================
# 1. ENUMS & CONFIGURATION CONSTANTS
# =====================================================================

class MatchStatus(str, Enum):
    EXACT_MATCH = "EXACT_MATCH"
    TOLERANCE_MATCH = "TOLERANCE_MATCH"
    PROBABLE_MATCH = "PROBABLE_MATCH"
    AMOUNT_MISMATCH = "AMOUNT_MISMATCH"
    TIMESTAMP_DRIFT = "TIMESTAMP_DRIFT"
    MISSING_IN_BANK = "MISSING_IN_BANK"
    MISSING_IN_LEDGER = "MISSING_IN_LEDGER"


class RiskPriority(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class BreakStatus(str, Enum):
    OPEN = "OPEN"
    IN_REVIEW = "IN_REVIEW"
    RESOLVED = "RESOLVED"


class SourceType(str, Enum):
    LEDGER = "LEDGER"
    BANK = "BANK"


@dataclass(frozen=True)
class ReconciliationConfig:
    amount_tolerance: float = 0.05          # $0.05 fee/rounding tolerance
    settlement_window_seconds: int = 300    # 300s timestamp alignment window
    probable_match_threshold: float = 0.78  # Confidence threshold for probable match
    high_value_threshold: float = 5000.0    # High-value risk threshold
    critical_value_threshold: float = 25000.0
    similarity_weight: float = 0.35
    amount_weight: float = 0.45
    time_weight: float = 0.20


# =====================================================================
# 2. PYDANTIC SCHEMA VALIDATION
# =====================================================================

class TransactionRecord(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    txn_id: str = Field(..., min_length=2, max_length=64)
    reference_id: str = Field(..., min_length=2, max_length=64)
    counterparty: str = Field(..., min_length=2, max_length=128)
    amount: float = Field(..., gt=0.0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    timestamp: datetime
    source: SourceType
    description: str = Field(default="")

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        code = value.upper()
        if not re.match(r"^[A-Z]{3}$", code):
            raise ValueError(f"Invalid currency code: {value}")
        return code

    @field_validator("timestamp")
    @classmethod
    def normalize_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @field_validator("amount")
    @classmethod
    def round_amount(cls, value: float) -> float:
        if math.isnan(value) or math.isinf(value):
            raise ValueError("Amount must be a finite number.")
        return round(float(value), 4)


@dataclass
class ReconciliationResult:
    break_id: str
    reference_id: str
    ledger_txn_id: Optional[str]
    bank_txn_id: Optional[str]
    counterparty: str
    currency: str
    ledger_amount: Optional[float]
    bank_amount: Optional[float]
    amount_diff: float
    time_diff_seconds: Optional[float]
    similarity_score: float
    confidence_score: float
    status: MatchStatus
    priority: RiskPriority
    risk_score: float
    reason: str
    break_status: BreakStatus = BreakStatus.OPEN
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# =====================================================================
# 3. MODULAR OOP INGESTOR & NORMALIZER
# =====================================================================

class LedgerIngestor:
    """Validates, cleans, and normalizes ledger and bank statement records."""

    def __init__(self, fx_rates_to_usd: Optional[Dict[str, float]] = None) -> None:
        self.fx_rates_to_usd: Dict[str, float] = fx_rates_to_usd or {
            "USD": 1.0,
            "EUR": 1.08,
            "GBP": 1.27,
            "INR": 0.012,
        }
        self.rejected_records: List[Dict[str, Any]] = []

    @staticmethod
    def normalize_reference(ref: str) -> str:
        cleaned = re.sub(r"[^A-Z0-9]", "", ref.upper())
        return cleaned

    @staticmethod
    def normalize_text(text: str) -> str:
        cleaned = re.sub(r"[^A-Z0-9\s]", " ", text.upper())
        tokens = [
            t for t in cleaned.split()
            if t not in {"LTD", "LLC", "INC", "CORP", "CO", "THE"}
        ]
        return " ".join(tokens)

    def convert_to_usd(self, amount: float, currency: str) -> float:
        rate = self.fx_rates_to_usd.get(currency.upper())
        if rate is None:
            raise ValueError(f"Unsupported currency for FX normalization: {currency}")
        return round(amount * rate, 4)

    def ingest_rows(self, raw_rows: List[Dict[str, Any]], source: SourceType) -> pd.DataFrame:
        self.rejected_records = []
        valid_records: List[Dict[str, Any]] = []

        for idx, row in enumerate(raw_rows):
            payload = dict(row)
            payload["source"] = source
            try:
                validated = TransactionRecord(**payload)
                usd_amount = self.convert_to_usd(validated.amount, validated.currency)
                valid_records.append(
                    {
                        "txn_id": validated.txn_id,
                        "reference_id": validated.reference_id,
                        "norm_ref": self.normalize_reference(validated.reference_id),
                        "counterparty": validated.counterparty,
                        "norm_counterparty": self.normalize_text(validated.counterparty),
                        "description": validated.description,
                        "norm_desc": self.normalize_text(validated.description),
                        "amount": validated.amount,
                        "currency": validated.currency,
                        "usd_amount": usd_amount,
                        "timestamp": validated.timestamp,
                        "source": validated.source.value,
                    }
                )
            except Exception as exc:
                self.rejected_records.append(
                    {"row_index": idx, "source": source.value, "raw": row, "error": str(exc)}
                )

        columns = [
            "txn_id",
            "reference_id",
            "norm_ref",
            "counterparty",
            "norm_counterparty",
            "description",
            "norm_desc",
            "amount",
            "currency",
            "usd_amount",
            "timestamp",
            "source",
        ]
        if not valid_records:
            return pd.DataFrame(columns=columns)

        df = pd.DataFrame(valid_records)
        df = df.sort_values(by=["norm_ref", "timestamp"]).reset_index(drop=True)
        return df


# =====================================================================
# 4. HYBRID RULE + SIMILARITY & RISK SCORER
# =====================================================================

class RiskScorer:
    """Computes similarity scores, match confidence, and risk priority queues."""

    def __init__(self, config: ReconciliationConfig) -> None:
        self.config = config

    @staticmethod
    def token_jaccard_similarity(text_a: str, text_b: str) -> float:
        tokens_a = set(text_a.split())
        tokens_b = set(text_b.split())
        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0
        intersection = len(tokens_a.intersection(tokens_b))
        union = len(tokens_a.union(tokens_b))
        return round(intersection / union, 4) if union else 0.0

    def compute_confidence(
        self,
        amount_diff: float,
        time_diff_seconds: float,
        similarity_score: float,
    ) -> float:
        if amount_diff <= self.config.amount_tolerance:
            amt_score = 1.0
        else:
            amt_score = max(0.0, 1.0 - min(amount_diff / 100.0, 1.0))

        window = max(self.config.settlement_window_seconds, 1)
        if time_diff_seconds <= window:
            time_score = 1.0
        else:
            time_score = max(0.0, 1.0 - min((time_diff_seconds - window) / 3600.0, 1.0))

        score = (
            self.config.amount_weight * amt_score
            + self.config.similarity_weight * similarity_score
            + self.config.time_weight * time_score
        )
        return round(float(np.clip(score, 0.0, 1.0)), 4)

    def score_risk(
        self,
        status: MatchStatus,
        abs_usd_diff: float,
        max_usd_exposure: float,
        confidence: float,
    ) -> Tuple[float, RiskPriority]:
        if status in {MatchStatus.EXACT_MATCH, MatchStatus.TOLERANCE_MATCH}:
            return 5.0, RiskPriority.LOW

        exposure_factor = min(max_usd_exposure / self.config.critical_value_threshold, 1.0) * 45.0
        diff_factor = min(abs_usd_diff / max(self.config.high_value_threshold, 1.0), 1.0) * 35.0
        uncertainty_factor = (1.0 - confidence) * 20.0

        missing_bonus = (
            10.0
            if status in {MatchStatus.MISSING_IN_BANK, MatchStatus.MISSING_IN_LEDGER}
            else 0.0
        )
        raw_score = min(
            100.0, round(exposure_factor + diff_factor + uncertainty_factor + missing_bonus, 2)
        )

        if raw_score >= 75.0 or max_usd_exposure >= self.config.critical_value_threshold:
            priority = RiskPriority.CRITICAL
        elif raw_score >= 50.0 or max_usd_exposure >= self.config.high_value_threshold:
            priority = RiskPriority.HIGH
        elif raw_score >= 25.0 or status == MatchStatus.AMOUNT_MISMATCH:
            priority = RiskPriority.MEDIUM
        else:
            priority = RiskPriority.LOW

        return raw_score, priority


# =====================================================================
# 5. IMMUTABLE AUDIT LOGGER & SQLITE PERSISTENCE
# =====================================================================

class AuditLogger:
    """Persists reconciliation results, exception queues, and immutable audit logs in SQLite."""

    def __init__(self, db_path: str) -> None:
        db_dir = os.path.dirname(os.path.abspath(db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reconciliation_breaks (
                    break_id TEXT PRIMARY KEY,
                    reference_id TEXT NOT NULL,
                    ledger_txn_id TEXT,
                    bank_txn_id TEXT,
                    counterparty TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    ledger_amount REAL,
                    bank_amount REAL,
                    amount_diff REAL NOT NULL,
                    time_diff_seconds REAL,
                    similarity_score REAL NOT NULL,
                    confidence_score REAL NOT NULL,
                    status TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    reason TEXT NOT NULL,
                    break_status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_trail (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    break_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    old_status TEXT,
                    new_status TEXT NOT NULL,
                    comment TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _compute_hash(payload: str) -> str:
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def record_audit_event(
        self,
        break_id: str,
        actor: str,
        action: str,
        old_status: Optional[str],
        new_status: str,
        comment: str,
    ) -> str:
        ts = datetime.now(timezone.utc).isoformat()
        raw_chain = f"{break_id}|{actor}|{action}|{old_status}|{new_status}|{comment}|{ts}"
        entry_hash = self._compute_hash(raw_chain)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_trail (
                    break_id, actor, action, old_status, new_status, comment, timestamp, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (break_id, actor, action, old_status, new_status, comment, ts, entry_hash),
            )
        return entry_hash

    def save_results(self, results: List[ReconciliationResult]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for item in results:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO reconciliation_breaks (
                        break_id, reference_id, ledger_txn_id, bank_txn_id, counterparty,
                        currency, ledger_amount, bank_amount, amount_diff, time_diff_seconds,
                        similarity_score, confidence_score, status, priority, risk_score,
                        reason, break_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.break_id,
                        item.reference_id,
                        item.ledger_txn_id,
                        item.bank_txn_id,
                        item.counterparty,
                        item.currency,
                        item.ledger_amount,
                        item.bank_amount,
                        item.amount_diff,
                        item.time_diff_seconds,
                        item.similarity_score,
                        item.confidence_score,
                        item.status.value,
                        item.priority.value,
                        item.risk_score,
                        item.reason,
                        item.break_status.value,
                        item.created_at,
                        now_iso,
                    ),
                )
        for item in results:
            self.record_audit_event(
                break_id=item.break_id,
                actor="SYSTEM_ENGINE",
                action="CLASSIFIED",
                old_status=None,
                new_status=item.status.value,
                comment=item.reason,
            )

    def resolve_break(self, break_id: str, reviewer: str, resolution_note: str) -> bool:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT break_status FROM reconciliation_breaks WHERE break_id = ?",
                (break_id,),
            ).fetchone()
            if not row:
                return False

            old_status = row["break_status"]
            conn.execute(
                """
                UPDATE reconciliation_breaks
                SET break_status = ?, updated_at = ?
                WHERE break_id = ?
                """,
                (BreakStatus.RESOLVED.value, now_iso, break_id),
            )

        self.record_audit_event(
            break_id=break_id,
            actor=reviewer,
            action="HUMAN_RESOLUTION",
            old_status=old_status,
            new_status=BreakStatus.RESOLVED.value,
            comment=resolution_note,
        )
        return True

    def get_exception_queue(self) -> pd.DataFrame:
        priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        with self._connect() as conn:
            df = pd.read_sql_query("SELECT * FROM reconciliation_breaks", conn)
        if df.empty:
            return df
        df["prio_rank"] = df["priority"].map(priority_order).fillna(9)
        df = (
            df.sort_values(by=["prio_rank", "risk_score"], ascending=[True, False])
            .drop(columns=["prio_rank"])
        )
        return df.reset_index(drop=True)

    def get_audit_logs(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM audit_trail ORDER BY audit_id ASC", conn)


# =====================================================================
# 6. CORE RECONCILIATION ENGINE & KPI REPORTER
# =====================================================================

class ReconciliationEngine:
    """Matches ledger vs bank records using deterministic rules, similarity, and risk scoring."""

    def __init__(
        self,
        config: Optional[ReconciliationConfig] = None,
        scorer: Optional[RiskScorer] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.config = config or ReconciliationConfig()
        self.scorer = scorer or RiskScorer(self.config)
        default_db = os.path.join(tempfile.gettempdir(), "reconciliation_audit.db")
        self.audit_logger = audit_logger or AuditLogger(db_path=default_db)

    @staticmethod
    def _make_break_id(ref: str, ledger_id: Optional[str], bank_id: Optional[str]) -> str:
        seed = f"{ref}|{ledger_id or 'NONE'}|{bank_id or 'NONE'}"
        return "BRK-" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:10].upper()

    def reconcile(self, ledger_df: pd.DataFrame, bank_df: pd.DataFrame) -> List[ReconciliationResult]:
        results: List[ReconciliationResult] = []
        matched_bank_indices: set[int] = set()

        bank_by_ref: Dict[str, List[int]] = {}
        for b_idx, b_row in bank_df.iterrows():
            bank_by_ref.setdefault(b_row["norm_ref"], []).append(int(b_idx))

        for _, l_row in ledger_df.iterrows():
            norm_ref = l_row["norm_ref"]
            candidate_indices = [
                i for i in bank_by_ref.get(norm_ref, []) if i not in matched_bank_indices
            ]

            if not candidate_indices:
                for b_idx, b_row in bank_df.iterrows():
                    if int(b_idx) in matched_bank_indices:
                        continue
                    sim = self.scorer.token_jaccard_similarity(
                        f"{l_row['norm_counterparty']} {l_row['norm_desc']}",
                        f"{b_row['norm_counterparty']} {b_row['norm_desc']}",
                    )
                    amt_diff = abs(float(l_row["amount"]) - float(b_row["amount"]))
                    time_diff = abs((l_row["timestamp"] - b_row["timestamp"]).total_seconds())
                    conf = self.scorer.compute_confidence(amt_diff, time_diff, sim)
                    if (
                        sim >= 0.60
                        and amt_diff <= 1.0
                        and conf >= self.config.probable_match_threshold
                    ):
                        candidate_indices = [int(b_idx)]
                        break

            if not candidate_indices:
                usd_amt = float(l_row["usd_amount"])
                risk_score, priority = self.scorer.score_risk(
                    status=MatchStatus.MISSING_IN_BANK,
                    abs_usd_diff=usd_amt,
                    max_usd_exposure=usd_amt,
                    confidence=0.10,
                )
                results.append(
                    ReconciliationResult(
                        break_id=self._make_break_id(l_row["reference_id"], l_row["txn_id"], None),
                        reference_id=l_row["reference_id"],
                        ledger_txn_id=l_row["txn_id"],
                        bank_txn_id=None,
                        counterparty=l_row["counterparty"],
                        currency=l_row["currency"],
                        ledger_amount=float(l_row["amount"]),
                        bank_amount=None,
                        amount_diff=float(l_row["amount"]),
                        time_diff_seconds=None,
                        similarity_score=0.0,
                        confidence_score=0.10,
                        status=MatchStatus.MISSING_IN_BANK,
                        priority=priority,
                        risk_score=risk_score,
                        reason="Ledger entry has no corresponding settlement in bank statement.",
                    )
                )
                continue

            best_idx = candidate_indices[0]
            b_row = bank_df.loc[best_idx]
            matched_bank_indices.add(best_idx)

            ledger_amt = float(l_row["amount"])
            bank_amt = float(b_row["amount"])
            amount_diff = round(abs(ledger_amt - bank_amt), 4)
            time_diff = round(abs((l_row["timestamp"] - b_row["timestamp"]).total_seconds()), 2)

            sim_score = self.scorer.token_jaccard_similarity(
                f"{l_row['norm_counterparty']} {l_row['norm_desc']}",
                f"{b_row['norm_counterparty']} {b_row['norm_desc']}",
            )
            confidence = self.scorer.compute_confidence(amount_diff, time_diff, sim_score)

            within_amt_tol = amount_diff <= self.config.amount_tolerance
            within_time_win = time_diff <= self.config.settlement_window_seconds
            same_ref_exact = l_row["norm_ref"] == b_row["norm_ref"]

            if amount_diff == 0.0 and within_time_win and same_ref_exact:
                status = MatchStatus.EXACT_MATCH
                reason = "Exact reference, amount, and settlement window match."
            elif within_amt_tol and within_time_win:
                status = MatchStatus.TOLERANCE_MATCH
                reason = (
                    f"Matched within ${self.config.amount_tolerance:.2f} fee/rounding tolerance "
                    f"and {self.config.settlement_window_seconds}s window."
                )
            elif confidence >= self.config.probable_match_threshold and within_amt_tol:
                status = MatchStatus.PROBABLE_MATCH
                reason = (
                    f"Probable match via similarity ({sim_score:.2f}) and fee tolerance; "
                    f"review timestamp drift ({time_diff}s)."
                )
            elif not within_amt_tol:
                status = MatchStatus.AMOUNT_MISMATCH
                reason = f"Amount variance of {amount_diff:.4f} {l_row['currency']} exceeds tolerance."
            else:
                status = MatchStatus.TIMESTAMP_DRIFT
                reason = (
                    f"Settlement timestamp drift of {time_diff}s exceeds "
                    f"{self.config.settlement_window_seconds}s window."
                )

            max_usd_exp = max(float(l_row["usd_amount"]), float(b_row["usd_amount"]))
            usd_diff = abs(float(l_row["usd_amount"]) - float(b_row["usd_amount"]))
            risk_score, priority = self.scorer.score_risk(
                status=status,
                abs_usd_diff=usd_diff,
                max_usd_exposure=max_usd_exp,
                confidence=confidence,
            )

            results.append(
                ReconciliationResult(
                    break_id=self._make_break_id(l_row["reference_id"], l_row["txn_id"], b_row["txn_id"]),
                    reference_id=l_row["reference_id"],
                    ledger_txn_id=l_row["txn_id"],
                    bank_txn_id=b_row["txn_id"],
                    counterparty=l_row["counterparty"],
                    currency=l_row["currency"],
                    ledger_amount=ledger_amt,
                    bank_amount=bank_amt,
                    amount_diff=amount_diff,
                    time_diff_seconds=time_diff,
                    similarity_score=sim_score,
                    confidence_score=confidence,
                    status=status,
                    priority=priority,
                    risk_score=risk_score,
                    reason=reason,
                )
            )

        for b_idx, b_row in bank_df.iterrows():
            if int(b_idx) in matched_bank_indices:
                continue
            usd_amt = float(b_row["usd_amount"])
            risk_score, priority = self.scorer.score_risk(
                status=MatchStatus.MISSING_IN_LEDGER,
                abs_usd_diff=usd_amt,
                max_usd_exposure=usd_amt,
                confidence=0.10,
            )
            results.append(
                ReconciliationResult(
                    break_id=self._make_break_id(b_row["reference_id"], None, b_row["txn_id"]),
                    reference_id=b_row["reference_id"],
                    ledger_txn_id=None,
                    bank_txn_id=b_row["txn_id"],
                    counterparty=b_row["counterparty"],
                    currency=b_row["currency"],
                    ledger_amount=None,
                    bank_amount=float(b_row["amount"]),
                    amount_diff=float(b_row["amount"]),
                    time_diff_seconds=None,
                    similarity_score=0.0,
                    confidence_score=0.10,
                    status=MatchStatus.MISSING_IN_LEDGER,
                    priority=priority,
                    risk_score=risk_score,
                    reason="Bank statement entry has no matching record in core ledger.",
                )
            )

        self.audit_logger.save_results(results)
        return results

    @staticmethod
    def compute_kpis(results: List[ReconciliationResult]) -> Dict[str, Any]:
        total = len(results)
        if total == 0:
            return {
                "total_items": 0,
                "straight_through_match_rate_pct": 0.0,
                "total_open_breaks": 0,
                "total_amount_variance": 0.0,
            }

        straight_through = sum(
            1
            for r in results
            if r.status in {MatchStatus.EXACT_MATCH, MatchStatus.TOLERANCE_MATCH}
        )
        open_breaks = sum(
            1
            for r in results
            if r.status not in {MatchStatus.EXACT_MATCH, MatchStatus.TOLERANCE_MATCH}
        )
        total_variance = round(
            sum(
                r.amount_diff
                for r in results
                if r.status not in {MatchStatus.EXACT_MATCH, MatchStatus.TOLERANCE_MATCH}
            ),
            4,
        )

        return {
            "total_items": total,
            "straight_through_match_rate_pct": round((straight_through / total) * 100.0, 2),
            "total_open_breaks": open_breaks,
            "total_amount_variance": total_variance,
        }


# =====================================================================
# 7. SAMPLE EXECUTION & DEMONSTRATION
# =====================================================================

def build_sample_feeds() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ledger_rows = [
        {
            "txn_id": "LED-101",
            "reference_id": "WIRE-9001",
            "counterparty": "Apex Clearing Corp",
            "amount": 1500.00,
            "currency": "USD",
            "timestamp": "2026-12-15T04:00:00Z",
            "description": "Settlement batch 01",
        },
        {
            "txn_id": "LED-102",
            "reference_id": "WIRE-9002",
            "counterparty": "Global FX Desk Ltd",
            "amount": 2500.00,
            "currency": "USD",
            "timestamp": "2026-12-15T04:05:00Z",
            "description": "FX spot leg fee adjusted",
        },
        {
            "txn_id": "LED-103",
            "reference_id": "WIRE-9003",
            "counterparty": "Horizon Custody Bank",
            "amount": 32000.00,
            "currency": "USD",
            "timestamp": "2026-12-15T04:10:00Z",
            "description": "Treasury liquidity transfer",
        },
        {
            "txn_id": "LED-104",
            "reference_id": "WIRE-9004",
            "counterparty": "Meridian Payments Inc",
            "amount": 6400.00,
            "currency": "USD",
            "timestamp": "2026-12-15T04:15:00Z",
            "description": "Vendor clearing wire",
        },
    ]

    bank_rows = [
        {
            "txn_id": "BNK-501",
            "reference_id": "WIRE-9001",
            "counterparty": "APEX CLEARING CORP",
            "amount": 1500.00,
            "currency": "USD",
            "timestamp": "2026-12-15T04:01:30Z",
            "description": "Settlement batch 01",
        },
        {
            "txn_id": "BNK-502",
            "reference_id": "WIRE-9002",
            "counterparty": "Global FX Desk",
            "amount": 2499.97,
            "currency": "USD",
            "timestamp": "2026-12-15T04:07:00Z",
            "description": "FX spot leg fee adjusted",
        },
        {
            "txn_id": "BNK-503",
            "reference_id": "WIRE-9003",
            "counterparty": "Horizon Custody Bank",
            "amount": 29500.00,
            "currency": "USD",
            "timestamp": "2026-12-15T04:12:00Z",
            "description": "Treasury liquidity transfer",
        },
        {
            "txn_id": "BNK-505",
            "reference_id": "WIRE-9005",
            "counterparty": "Vanguard Settlement Co",
            "amount": 1200.00,
            "currency": "USD",
            "timestamp": "2026-12-15T04:20:00Z",
            "description": "Unmatched incoming credit",
        },
    ]
    return ledger_rows, bank_rows


def main() -> None:
    safe_db_path = os.path.join(tempfile.gettempdir(), "reconciliation_demo.db")
    ingestor = LedgerIngestor()
    audit_logger = AuditLogger(db_path=safe_db_path)
    engine = ReconciliationEngine(audit_logger=audit_logger)

    ledger_raw, bank_raw = build_sample_feeds()
    ledger_df = ingestor.ingest_rows(ledger_raw, SourceType.LEDGER)
    bank_df = ingestor.ingest_rows(bank_raw, SourceType.BANK)

    results = engine.reconcile(ledger_df, bank_df)
    kpis = engine.compute_kpis(results)

    print(f"Database stored at: {safe_db_path}")
    print("\n=== RECONCILIATION KPIs ===")
    for k, v in kpis.items():
        print(f"  {k}: {v}")

    print("\n=== EXCEPTION QUEUE (PRIORITIZED BY RISK) ===")
    queue_df = audit_logger.get_exception_queue()
    display_cols = [
        "break_id",
        "reference_id",
        "status",
        "priority",
        "risk_score",
        "confidence_score",
        "amount_diff",
        "break_status",
    ]
    print(queue_df[display_cols].to_string(index=False))

    open_breaks = queue_df[queue_df["status"] != MatchStatus.EXACT_MATCH.value]
    if not open_breaks.empty:
        target_break_id = str(open_breaks.iloc[0]["break_id"])
        audit_logger.resolve_break(
            break_id=target_break_id,
            reviewer="bikram.debnath",
            resolution_note="Verified bank fee/variance and approved break closure.",
        )
        print(f"\nResolved break: {target_break_id}")

    print("\n=== IMMUTABLE AUDIT TRAIL (LAST 5 ENTRIES) ===")
    audit_df = audit_logger.get_audit_logs()
    print(
        audit_df[["audit_id", "break_id", "actor", "action", "new_status", "entry_hash"]]
        .tail(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
