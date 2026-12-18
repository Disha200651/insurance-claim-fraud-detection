"""SQLite persistence for decisions, submitted claims, and evidence uploads."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

from src.config import DB_PATH

ALLOWED_DECISIONS = (
    "Confirm Fraud",
    "Clear Claim",
    "Need More Information",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db(db_path: Path = DB_PATH) -> None:
    """Create all audit tables and indexes if they do not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS investigator_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                risk_score REAL NOT NULL,
                anomaly_score REAL,
                threshold_used REAL NOT NULL,
                predicted_flag INTEGER NOT NULL,
                decision TEXT NOT NULL,
                investigator_name TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_decisions_claim_id
            ON investigator_decisions (claim_id)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS submitted_claims (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_ref TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source_preset TEXT,
                model_name TEXT NOT NULL,
                risk_score REAL NOT NULL,
                threshold_used REAL NOT NULL,
                priority_band TEXT NOT NULL,
                predicted_flag INTEGER NOT NULL,
                anomaly_index REAL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_submitted_claim_ref
            ON submitted_claims (claim_ref)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evidence_uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uploaded_at TEXT NOT NULL,
                claim_ref TEXT,
                filename TEXT NOT NULL,
                file_kind TEXT NOT NULL,
                file_type TEXT,
                size_bytes INTEGER,
                sha256 TEXT,
                ahash TEXT,
                dhash TEXT,
                width INTEGER,
                height INTEGER,
                analysis_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_evidence_sha256
            ON evidence_uploads (sha256)
            """
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Investigator decisions
# ---------------------------------------------------------------------------
def save_decision(
    claim_id: str,
    model_name: str,
    risk_score: float,
    threshold_used: float,
    predicted_flag: int,
    decision: str,
    investigator_name: str = "SIU Reviewer",
    notes: str = "",
    anomaly_score: float | None = None,
    db_path: Path = DB_PATH,
) -> int:
    """Persist an investigator decision (human-in-the-loop review record)."""
    if decision not in ALLOWED_DECISIONS:
        raise ValueError(
            f"Invalid decision '{decision}'. Expected one of {ALLOWED_DECISIONS}."
        )

    init_db(db_path)
    timestamp = _utc_now()
    clean_investigator = investigator_name.strip() or "SIU Reviewer"
    clean_notes = notes.strip()

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO investigator_decisions (
                claim_id, model_name, risk_score, anomaly_score, threshold_used,
                predicted_flag, decision, investigator_name, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(claim_id),
                str(model_name),
                float(risk_score),
                float(anomaly_score) if anomaly_score is not None else None,
                float(threshold_used),
                int(predicted_flag),
                decision,
                clean_investigator,
                clean_notes,
                timestamp,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_decisions(
    decision_filter: str | None = None,
    db_path: Path = DB_PATH,
    claim_id_contains: str | None = None,
) -> pd.DataFrame:
    """Load saved investigator decisions as a DataFrame, newest first."""
    init_db(db_path)
    query = "SELECT * FROM investigator_decisions"
    clauses: list[str] = []
    params: list[object] = []

    if decision_filter and decision_filter != "All":
        clauses.append("decision = ?")
        params.append(decision_filter)
    if claim_id_contains:
        clauses.append("claim_id LIKE ?")
        params.append(f"%{claim_id_contains}%")
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id DESC"

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


# ---------------------------------------------------------------------------
# Submitted claims (Live Claim Intake & What-If Simulator)
# ---------------------------------------------------------------------------
def save_submitted_claim(
    claim_ref: str,
    payload: dict[str, Any],
    model_name: str,
    risk_score: float,
    threshold_used: float,
    priority_band: str,
    predicted_flag: int,
    anomaly_index: float | None = None,
    source_preset: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    """Persist a claim submitted from the live intake simulator."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO submitted_claims (
                claim_ref, created_at, source_preset, model_name, risk_score,
                threshold_used, priority_band, predicted_flag, anomaly_index,
                payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(claim_ref),
                _utc_now(),
                source_preset,
                str(model_name),
                float(risk_score),
                float(threshold_used),
                str(priority_band),
                int(predicted_flag),
                float(anomaly_index) if anomaly_index is not None else None,
                json.dumps(payload, default=str),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_submitted_claims(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load submitted claims, newest first, with parsed payload column."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM submitted_claims ORDER BY id DESC", conn
        )
    if df.empty:
        df["payload"] = []
        return df
    df["payload"] = df["payload_json"].apply(lambda s: json.loads(s))
    return df


# ---------------------------------------------------------------------------
# Evidence uploads (multimodal verification)
# ---------------------------------------------------------------------------
def save_evidence_upload(
    filename: str,
    file_kind: str,
    analysis: dict[str, Any],
    claim_ref: str | None = None,
    sha256: str | None = None,
    ahash: str | None = None,
    dhash: str | None = None,
    size_bytes: int | None = None,
    width: int | None = None,
    height: int | None = None,
    db_path: Path = DB_PATH,
) -> int:
    """Persist metadata and hashes of an uploaded evidence file."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO evidence_uploads (
                uploaded_at, claim_ref, filename, file_kind, file_type,
                size_bytes, sha256, ahash, dhash, width, height, analysis_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _utc_now(),
                claim_ref or None,
                str(filename),
                str(file_kind),
                analysis.get("format") or analysis.get("source"),
                int(size_bytes) if size_bytes is not None else None,
                sha256,
                ahash,
                dhash,
                int(width) if width is not None else None,
                int(height) if height is not None else None,
                json.dumps(analysis, default=str),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_evidence_uploads(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load previously stored evidence uploads, newest first."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM evidence_uploads ORDER BY id DESC", conn
        )
