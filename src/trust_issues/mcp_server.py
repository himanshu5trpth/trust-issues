"""Stdio MCP 2026 JSON-RPC 2.0 server for Trust Issues."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .engine import TrustLedgerEngine, build_demo_fixture
from .models import EVIDENCE_VERIFIED, RISK_MEDIUM, AgentSpec, OutcomeRecord
from .storage import SQLiteTrustStore


PROTOCOL_VERSION = "2025-03-26"

TOOLS = [
    {
        "name": "trust_register",
        "description": "Register an agent/tool version and its upstream lineage (base_family, data_lineage, prompt_lineage).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string"},
                "agent_version": {"type": "string"},
                "tool_version": {"type": "string"},
                "base_family": {"type": "string"},
                "data_lineage": {"type": "array", "items": {"type": "string"}},
                "prompt_lineage": {"type": "array", "items": {"type": "string"}},
                "weight_hash": {"type": "string"},
                "tool_hash": {"type": "string"},
            },
            "required": ["agent_id", "agent_version", "tool_version", "base_family"],
        },
    },
    {
        "name": "trust_record",
        "description": "Record a verified outcome or unverified self-report for an agent/tool version.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string"},
                "agent_version": {"type": "string"},
                "tool_version": {"type": "string"},
                "task_category": {"type": "string"},
                "claimed_confidence": {"type": "number"},
                "verified": {"type": "boolean"},
                "evidence_type": {"type": "string", "enum": ["verified", "self_report"]},
                "risk_level": {"type": "string"},
            },
            "required": ["agent_id", "agent_version", "tool_version", "task_category", "claimed_confidence", "verified"],
        },
    },
    {
        "name": "trust_score",
        "description": "Compute exact Beta credible interval, Brier score, and ECE for an agent/task slice.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string"},
                "task_category": {"type": "string"},
                "forgetting_factor": {"type": "number"},
            },
            "required": ["agent_id", "task_category"],
        },
    },
    {
        "name": "trust_lineage",
        "description": "Analyze provenance hypergraph and compute Jøsang correlation discounting across agents.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_ids": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "trust_recommend",
        "description": "Route a task claim to a risk-weighted verification tier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string"},
                "task_category": {"type": "string"},
                "risk_level": {"type": "string"},
                "panel_agents": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["agent_id", "task_category"],
        },
    },
    {
        "name": "trust_audit",
        "description": "Run a full reliability, calibration, and lineage audit.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class TrustMCPServer:
    """Stateless-capable JSON-RPC 2.0 stdio MCP server."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path
        if db_path and db_path.exists():
            self.engine = SQLiteTrustStore(db_path).load_engine()
        else:
            self.engine = build_demo_fixture()

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "trust-issues", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                payload = self._call_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _call_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "trust_register":
            spec = AgentSpec(
                agent_id=args["agent_id"],
                agent_version=args["agent_version"],
                tool_version=args["tool_version"],
                base_family=args["base_family"],
                data_lineage=tuple(args.get("data_lineage", [])),
                prompt_lineage=tuple(args.get("prompt_lineage", [])),
                weight_hash=args.get("weight_hash", ""),
                tool_hash=args.get("tool_hash", ""),
            )
            _, reset = self.engine.register(spec)
            return {"registered": spec.to_dict(), "version_reset_triggered": reset}

        if name == "trust_record":
            rec = OutcomeRecord(
                record_id=f"mcp-{len(self.engine.records) + 1:04d}",
                timestamp="2026-12-11T12:00:00Z",
                agent_id=args["agent_id"],
                agent_version=args["agent_version"],
                tool_version=args["tool_version"],
                task_category=args["task_category"],
                claimed_confidence=float(args["claimed_confidence"]),
                verified=bool(args["verified"]),
                evidence_type=args.get("evidence_type", EVIDENCE_VERIFIED),
                risk_level=args.get("risk_level", RISK_MEDIUM),
            )
            self.engine.record(rec)
            return {"recorded": rec.to_dict()}

        if name == "trust_score":
            post = self.engine.score(
                args["agent_id"],
                args["task_category"],
                forgetting_factor=float(args.get("forgetting_factor", 1.0)),
            )
            return post.to_dict()

        if name == "trust_lineage":
            return self.engine.lineage(args.get("agent_ids")).to_dict()

        if name == "trust_recommend":
            dec = self.engine.recommend(
                args["agent_id"],
                args["task_category"],
                risk_level=args.get("risk_level", RISK_MEDIUM),
                panel_agents=args.get("panel_agents"),
            )
            return dec.to_dict()

        if name == "trust_audit":
            return self.engine.audit().to_dict()

        raise ValueError(f"Unknown tool: {name}")


def serve_stdio(db_path: Path | None = None) -> int:
    server = TrustMCPServer(db_path=db_path)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = server.handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0
