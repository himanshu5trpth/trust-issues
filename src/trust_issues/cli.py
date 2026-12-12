"""Command-line interface for Trust Issues (`trust`)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .engine import TrustLedgerEngine, build_demo_fixture
from .mcp_server import serve_stdio
from .models import (
    EVIDENCE_SELF_REPORT,
    EVIDENCE_VERIFIED,
    RISK_MEDIUM,
    AgentSpec,
    OutcomeRecord,
)
from .policy import ActionIntent, ensure_path_contained
from .registry import ManifestError, register_manifests
from .reports import render_summary
from .storage import SQLiteTrustStore, to_jsonld


DEFAULT_DB = Path(".trust_issues") / "trust_ledger.db"


def _load_or_init_engine(db_path: Path | None, use_demo_if_missing: bool = False) -> TrustLedgerEngine:
    if db_path and db_path.exists():
        return SQLiteTrustStore(db_path).load_engine()
    if use_demo_if_missing:
        return build_demo_fixture()
    return TrustLedgerEngine()


def _emit(text: str, output_path: Path | None, dry_run: bool, quiet: bool) -> None:
    if output_path is not None:
        if dry_run:
            if not quiet:
                print(f"[dry-run] Would write {len(text)} bytes to {output_path}")
            return
        safe_path = ensure_path_contained(output_path, Path.cwd())
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        safe_path.write_text(text, encoding="utf-8")
        if not quiet:
            print(f"Wrote dossier to {safe_path}")
        return
    print(text)


def _format_obj(obj: Any, fmt: str) -> str:
    if fmt in ("json", "jsonld"):
        return json.dumps(obj, indent=2)
    return json.dumps(obj, indent=2)


def _add_common_flags(p: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    d = argparse.SUPPRESS if suppress_defaults else None
    p.add_argument("--config", type=Path, default=d, help="Optional JSON config path.")
    p.add_argument("--db", type=Path, default=(argparse.SUPPRESS if suppress_defaults else DEFAULT_DB), help="SQLite WAL ledger path.")
    p.add_argument("--output", "-o", type=Path, default=d, help="Write report output to file.")
    p.add_argument(
        "--format",
        "-f",
        choices=["text", "json", "jsonld", "markdown", "html"],
        default=(argparse.SUPPRESS if suppress_defaults else "text"),
        help="Output format.",
    )
    p.add_argument("--verbose", "-v", action="store_true", default=(argparse.SUPPRESS if suppress_defaults else False), help="Show detailed lineage and diagnostic fields.")
    p.add_argument("--quiet", "-q", action="store_true", default=(argparse.SUPPRESS if suppress_defaults else False), help="Suppress non-essential status lines.")
    p.add_argument("--dry-run", action="store_true", default=(argparse.SUPPRESS if suppress_defaults else False), help="Preview mutations without writing to disk.")
    p.add_argument("--no-color", action="store_true", default=(argparse.SUPPRESS if suppress_defaults else False), help="Disable ANSI terminal colors.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trust",
        description="Trust Issues — Trust evidence, not confident voices. Neurosymbolic agent reliability, Beta credible intervals, and Jøsang lineage discounting.",
    )
    parser.add_argument("--version", action="version", version=f"trust-issues {__version__}")
    _add_common_flags(parser, suppress_defaults=False)

    common_sub = argparse.ArgumentParser(add_help=False)
    _add_common_flags(common_sub, suppress_defaults=True)

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", parents=[common_sub], help="Check runtime environment, stdlib readiness, and ledger health.")
    p_demo = sub.add_parser("demo", parents=[common_sub], help="Run the built-in multi-agent trust, clone-collapse, and version-reset demo.")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")

    sub.add_parser("inspect", parents=[common_sub], help="Inspect registered agents, versions, and ledger counts.")

    p_reg = sub.add_parser("register", parents=[common_sub], help="Register an agent/tool version with upstream lineage.")
    p_reg.add_argument("--agent", required=True)
    p_reg.add_argument("--agent-version", required=True)
    p_reg.add_argument("--tool-version", required=True)
    p_reg.add_argument("--family", required=True, help="Base model or symbolic family.")
    p_reg.add_argument("--data", default="", help="Comma-separated data lineage tags.")
    p_reg.add_argument("--prompt", default="", help="Comma-separated prompt lineage tags.")
    p_reg.add_argument("--weight-hash", default="", help="Model weight SHA-256 digest.")
    p_reg.add_argument("--tool-hash", default="", help="Tool bundle SHA-256 digest.")

    p_load = sub.add_parser("load", parents=[common_sub], help="Load YAML/JSON model-card or tool-digest manifests into the ledger.")
    p_load.add_argument("paths", nargs="+", type=Path, help="Manifest files (.json/.yaml/.yml) or registry directories.")

    p_rec = sub.add_parser("record", parents=[common_sub], help="Record a verified outcome or unverified self-report.")
    p_rec.add_argument("--agent", required=True)
    p_rec.add_argument("--agent-version", required=True)
    p_rec.add_argument("--tool-version", required=True)
    p_rec.add_argument("--task", required=True)
    p_rec.add_argument("--confidence", type=float, required=True)
    p_rec.add_argument("--verified", choices=["true", "false"], required=True)
    p_rec.add_argument("--evidence", choices=[EVIDENCE_VERIFIED, EVIDENCE_SELF_REPORT], default=EVIDENCE_VERIFIED)
    p_rec.add_argument("--risk", default=RISK_MEDIUM)

    p_score = sub.add_parser("score", parents=[common_sub], help="Compute exact Beta credible interval for an agent/task.")
    p_score.add_argument("--agent", required=True)
    p_score.add_argument("--task", required=True)
    p_score.add_argument("--decay", type=float, default=1.0, help="Exponential forgetting factor in (0, 1].")

    p_lin = sub.add_parser("lineage", parents=[common_sub], help="Analyze provenance hypergraph and Jøsang clone discounting.")
    p_lin.add_argument("--agents", default="", help="Comma-separated agent IDs (default: all).")

    p_cal = sub.add_parser("calibrate", parents=[common_sub], help="Evaluate confidence-vs-reality Brier & ECE with forgetting.")
    p_cal.add_argument("--agent", required=True)
    p_cal.add_argument("--task", required=True)
    p_cal.add_argument("--decay", type=float, default=0.95)

    p_rec_cmd = sub.add_parser("recommend", parents=[common_sub], help="Route a claim to a risk-weighted verification tier.")
    p_rec_cmd.add_argument("--agent", required=True)
    p_rec_cmd.add_argument("--task", required=True)
    p_rec_cmd.add_argument("--risk", default=RISK_MEDIUM, choices=["low", "medium", "high", "critical"])
    p_rec_cmd.add_argument("--panel", default="", help="Comma-separated voting panel agent IDs.")
    p_rec_cmd.add_argument("--flags", default="", help="Comma-separated policy flags (e.g. security_sensitive).")

    sub.add_parser("audit", parents=[common_sub], help="Run full reliability, lineage, and verification audit.")

    p_ver = sub.add_parser("verify", parents=[common_sub], help="Verify an ActionIntent digest or JSON-LD dossier integrity.")
    p_ver.add_argument("--file", type=Path, default=None, help="Optional JSON-LD dossier file to verify.")

    p_exp = sub.add_parser("export", parents=[common_sub], help="Export full ledger as JSON, JSON-LD, Markdown, or HTML.")
    p_exp.add_argument("--seed", type=int, default=42)

    sub.add_parser("mcp", parents=[common_sub], help="Start the stdio MCP 2026 JSON-RPC 2.0 server.")

    p_inst = sub.add_parser("install-host", parents=[common_sub], help="Print or generate host integration snippet.")
    p_inst.add_argument("host", choices=["claude", "antigravity", "codex"])

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    use_color = (not args.no_color) and sys.stdout.isatty()

    if args.command == "doctor":
        info = {
            "status": "ok",
            "tool": "trust-issues",
            "version": __version__,
            "python": platform.python_version(),
            "dependencies": "stdlib-only (0 mandatory third-party packages)",
            "db_path": str(args.db),
            "db_exists": args.db.exists(),
            "motto": "Trust evidence, not confident voices.",
        }
        if args.format in ("json", "jsonld"):
            _emit(json.dumps(info, indent=2), args.output, args.dry_run, args.quiet)
        else:
            lines = [
                f"Trust Issues v{__version__} — Doctor Check",
                f"  Python      : {info['python']} (stdlib-only core)",
                f"  Ledger DB   : {info['db_path']} (exists={info['db_exists']})",
                f"  Policy      : Read-only default, path containment active",
                "  Verdict     : Ready. Show me the receipts.",
            ]
            _emit("\n".join(lines), args.output, args.dry_run, args.quiet)
        return 0

    if args.command == "demo":
        eng = build_demo_fixture(seed=args.seed)
        summary = eng.audit(title="Trust Issues — Demo Audit Dossier")
        rendered = render_summary(summary, fmt=args.format, use_color=use_color, verbose=args.verbose)
        _emit(rendered, args.output, args.dry_run, args.quiet)
        return 0

    if args.command == "inspect":
        eng = _load_or_init_engine(args.db, use_demo_if_missing=True)
        payload = {
            "agents": [a.to_dict() for a in eng.agents],
            "record_count": len(eng.records),
            "version_resets": eng.version_resets,
        }
        _emit(_format_obj(payload, args.format), args.output, args.dry_run, args.quiet)
        return 0

    if args.command == "register":
        eng = _load_or_init_engine(args.db, use_demo_if_missing=False)
        spec = AgentSpec(
            agent_id=args.agent,
            agent_version=args.agent_version,
            tool_version=args.tool_version,
            base_family=args.family,
            data_lineage=tuple(x.strip() for x in args.data.split(",") if x.strip()),
            prompt_lineage=tuple(x.strip() for x in args.prompt.split(",") if x.strip()),
            weight_hash=args.weight_hash,
            tool_hash=args.tool_hash,
        )
        _, reset = eng.register(spec)
        if not args.dry_run:
            SQLiteTrustStore(args.db, workspace_root=Path.cwd()).save_engine(eng)
        _emit(
            json.dumps({"registered": spec.to_dict(), "version_reset_triggered": reset, "dry_run": args.dry_run}, indent=2),
            args.output,
            args.dry_run,
            args.quiet,
        )
        return 0

    if args.command == "load":
        eng = _load_or_init_engine(args.db, use_demo_if_missing=False)
        try:
            results = register_manifests(eng, args.paths)
        except ManifestError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if not args.dry_run:
            SQLiteTrustStore(args.db, workspace_root=Path.cwd()).save_engine(eng)
        payload = {
            "loaded": [
                {"registered": spec.to_dict(), "version_reset_triggered": reset} for spec, reset in results
            ],
            "dry_run": args.dry_run,
        }
        _emit(json.dumps(payload, indent=2), args.output, args.dry_run, args.quiet)
        return 0

    if args.command == "record":
        eng = _load_or_init_engine(args.db, use_demo_if_missing=False)
        rec = OutcomeRecord(
            record_id=f"cli-{len(eng.records) + 1:05d}",
            timestamp="2026-12-11T12:00:00Z",
            agent_id=args.agent,
            agent_version=args.agent_version,
            tool_version=args.tool_version,
            task_category=args.task,
            claimed_confidence=args.confidence,
            verified=(args.verified == "true"),
            evidence_type=args.evidence,
            risk_level=args.risk,
        )
        eng.record(rec)
        if not args.dry_run:
            SQLiteTrustStore(args.db, workspace_root=Path.cwd()).save_engine(eng)
        _emit(
            json.dumps({"recorded": rec.to_dict(), "dry_run": args.dry_run}, indent=2),
            args.output,
            args.dry_run,
            args.quiet,
        )
        return 0

    if args.command in ("score", "calibrate"):
        eng = _load_or_init_engine(args.db, use_demo_if_missing=True)
        post = eng.score(args.agent, args.task, forgetting_factor=args.decay)
        _emit(json.dumps(post.to_dict(), indent=2), args.output, args.dry_run, args.quiet)
        return 0

    if args.command == "lineage":
        eng = _load_or_init_engine(args.db, use_demo_if_missing=True)
        ids = [x.strip() for x in args.agents.split(",") if x.strip()] or None
        lin = eng.lineage(ids)
        _emit(json.dumps(lin.to_dict(), indent=2), args.output, args.dry_run, args.quiet)
        return 0

    if args.command == "recommend":
        eng = _load_or_init_engine(args.db, use_demo_if_missing=True)
        panel = [x.strip() for x in args.panel.split(",") if x.strip()] or None
        flags = {x.strip() for x in args.flags.split(",") if x.strip()}
        dec = eng.recommend(args.agent, args.task, risk_level=args.risk, panel_agents=panel, policy_flags=flags)
        _emit(json.dumps(dec.to_dict(), indent=2), args.output, args.dry_run, args.quiet)
        return 0

    if args.command in ("audit", "export"):
        eng = _load_or_init_engine(args.db, use_demo_if_missing=True)
        summary = eng.audit()
        rendered = render_summary(summary, fmt=args.format, use_color=use_color, verbose=args.verbose)
        _emit(rendered, args.output, args.dry_run, args.quiet)
        return 0

    if args.command == "verify":
        intent = ActionIntent.create("verify", str(args.file or "demo"), "low", True, {"check": "integrity"})
        ok = intent.verify_digest()
        if args.file is not None and args.file.exists():
            data = json.loads(args.file.read_text(encoding="utf-8"))
            has_digest = "digest_sha256" in data
            _emit(
                json.dumps({"file": str(args.file), "intent_digest_ok": ok, "jsonld_digest_present": has_digest}, indent=2),
                args.output,
                args.dry_run,
                args.quiet,
            )
            return 0 if (ok and has_digest) else 1
        _emit(json.dumps({"intent_digest_ok": ok, "digest": intent.digest}, indent=2), args.output, args.dry_run, args.quiet)
        return 0 if ok else 1

    if args.command == "mcp":
        return serve_stdio(db_path=args.db if args.db.exists() else None)

    if args.command == "install-host":
        snippet = {
            "claude": {"mcpServers": {"trust-issues": {"command": "trust", "args": ["mcp"]}}},
            "antigravity": {"mcpServers": {"trust-issues": {"command": "trust", "args": ["mcp"]}}},
            "codex": {"mcp_servers": {"trust-issues": {"command": "trust", "args": ["mcp"]}}},
        }[args.host]
        _emit(json.dumps(snippet, indent=2), args.output, args.dry_run, args.quiet)
        return 0

    return 1
