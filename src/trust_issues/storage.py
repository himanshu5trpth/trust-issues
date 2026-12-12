"""SQLite WAL ledger persistence and canonical JSON-LD export."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .engine import TrustLedgerEngine
from .models import AgentSpec, OutcomeRecord, TrustAuditSummary
from .policy import ensure_path_contained


JSONLD_CONTEXT = {
    "@vocab": "https://w3id.org/trust-issues/vocab#",
    "schema": "https://schema.org/",
    "prov": "http://www.w3.org/ns/prov#",
    "agent_id": "prov:Agent",
    "task_category": "schema:category",
    "generated_at": "prov:generatedAtTime",
}


def to_jsonld(summary: TrustAuditSummary) -> dict[str, Any]:
    """Export TrustAuditSummary as canonical JSON-LD with deterministic SHA-256 digest."""
    body = summary.to_dict()
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "@context": JSONLD_CONTEXT,
        "@type": "TrustAuditDossier",
        "@id": f"urn:sha256:{digest}",
        "digest_sha256": digest,
        **body,
    }


class SQLiteTrustStore:
    """SQLite WAL-mode ledger for durable agent registrations and outcome records."""

    def __init__(self, db_path: Path, workspace_root: Path | None = None) -> None:
        if workspace_root is not None:
            db_path = ensure_path_contained(db_path, workspace_root)
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    tool_version TEXT NOT NULL,
                    base_family TEXT NOT NULL,
                    data_lineage TEXT NOT NULL,
                    prompt_lineage TEXT NOT NULL,
                    weight_hash TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    tool_hash TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (agent_id, agent_version, tool_version)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outcomes (
                    record_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    tool_version TEXT NOT NULL,
                    task_category TEXT NOT NULL,
                    claimed_confidence REAL NOT NULL,
                    verified INTEGER NOT NULL,
                    evidence_type TEXT NOT NULL,
                    evidence_ref TEXT NOT NULL,
                    verifier_id TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    notes TEXT NOT NULL
                )
                """
            )
            # Migrations for ledgers created before tool_hash / reset exclusions existed.
            agent_cols = {row[1] for row in conn.execute("PRAGMA table_info(agents)")}
            if "tool_hash" not in agent_cols:
                conn.execute("ALTER TABLE agents ADD COLUMN tool_hash TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS invalidated_records (
                    record_id TEXT PRIMARY KEY
                )
                """
            )
            conn.commit()

    def save_engine(self, engine: TrustLedgerEngine) -> None:
        with closing(self._connect()) as conn:
            for spec in engine.agents:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO agents
                    (agent_id, agent_version, tool_version, base_family, data_lineage, prompt_lineage, weight_hash, notes, tool_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        spec.agent_id,
                        spec.agent_version,
                        spec.tool_version,
                        spec.base_family,
                        json.dumps(list(spec.data_lineage)),
                        json.dumps(list(spec.prompt_lineage)),
                        spec.weight_hash,
                        spec.notes,
                        spec.tool_hash,
                    ),
                )
            for rec in engine.records:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO outcomes
                    (record_id, timestamp, agent_id, agent_version, tool_version, task_category,
                     claimed_confidence, verified, evidence_type, evidence_ref, verifier_id, risk_level, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.record_id,
                        rec.timestamp,
                        rec.agent_id,
                        rec.agent_version,
                        rec.tool_version,
                        rec.task_category,
                        rec.claimed_confidence,
                        1 if rec.verified else 0,
                        rec.evidence_type,
                        rec.evidence_ref,
                        rec.verifier_id,
                        rec.risk_level,
                        rec.notes,
                    ),
                )
            conn.executemany(
                "INSERT OR IGNORE INTO invalidated_records (record_id) VALUES (?)",
                [(rid,) for rid in engine.invalidated_record_ids],
            )
            conn.commit()

    def load_engine(self, seed: int = 42) -> TrustLedgerEngine:
        engine = TrustLedgerEngine(seed=seed)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT agent_id, agent_version, tool_version, base_family, data_lineage, prompt_lineage, weight_hash, notes, tool_hash FROM agents"
            ).fetchall()
            for row in rows:
                engine.register(
                    AgentSpec(
                        agent_id=row[0],
                        agent_version=row[1],
                        tool_version=row[2],
                        base_family=row[3],
                        data_lineage=tuple(json.loads(row[4])),
                        prompt_lineage=tuple(json.loads(row[5])),
                        weight_hash=row[6],
                        notes=row[7],
                        tool_hash=row[8] or "",
                    )
                )
            rec_rows = conn.execute(
                "SELECT record_id, timestamp, agent_id, agent_version, tool_version, task_category, claimed_confidence, verified, evidence_type, evidence_ref, verifier_id, risk_level, notes FROM outcomes ORDER BY timestamp, record_id"
            ).fetchall()
            for row in rec_rows:
                engine.record(
                    OutcomeRecord(
                        record_id=row[0],
                        timestamp=row[1],
                        agent_id=row[2],
                        agent_version=row[3],
                        tool_version=row[4],
                        task_category=row[5],
                        claimed_confidence=float(row[6]),
                        verified=bool(row[7]),
                        evidence_type=row[8],
                        evidence_ref=row[9],
                        verifier_id=row[10],
                        risk_level=row[11],
                        notes=row[12],
                    )
                )
            engine.restore_invalidated_record_ids(
                r[0] for r in conn.execute("SELECT record_id FROM invalidated_records").fetchall()
            )
        return engine
