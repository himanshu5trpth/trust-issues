"""Unit tests for Trust Issues neurosymbolic reliability engine, policy, storage, MCP, and CLI."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trust_issues.cli import main as cli_main
from trust_issues.engine import (
    TrustLedgerEngine,
    beta_quantile,
    betainc,
    build_demo_fixture,
)
from trust_issues.mcp_server import TrustMCPServer
from trust_issues.models import (
    EVIDENCE_SELF_REPORT,
    EVIDENCE_VERIFIED,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    TIER_AUTO_ACCEPT,
    TIER_CROSS_FAMILY,
    TIER_HUMAN_GATE,
    AgentSpec,
    OutcomeRecord,
)
from trust_issues.policy import ActionIntent, ensure_path_contained
from trust_issues.reports import render_summary
from trust_issues.storage import SQLiteTrustStore, to_jsonld


class TestBetaMath(unittest.TestCase):
    def test_symmetric_beta_median_and_bounds(self) -> None:
        self.assertAlmostEqual(betainc(2.0, 2.0, 0.5), 0.5, places=6)
        self.assertAlmostEqual(beta_quantile(2.0, 2.0, 0.5), 0.5, places=5)
        lo = beta_quantile(10.0, 2.0, 0.025)
        hi = beta_quantile(10.0, 2.0, 0.975)
        self.assertTrue(0.5 < lo < hi < 1.0)
        self.assertAlmostEqual(betainc(10.0, 2.0, lo), 0.025, places=4)
        self.assertAlmostEqual(betainc(10.0, 2.0, hi), 0.975, places=4)


class TestTrustLedgerEngine(unittest.TestCase):
    def test_self_reports_never_inflate_verified_beta(self) -> None:
        eng = TrustLedgerEngine()
        eng.register(AgentSpec("bragger", "1.0", "1.0", "gpt-family"))
        for i in range(5):
            eng.record(
                OutcomeRecord(
                    record_id=f"sr-{i}",
                    timestamp="2026-12-11T00:00:00Z",
                    agent_id="bragger",
                    agent_version="1.0",
                    tool_version="1.0",
                    task_category="code-fix",
                    claimed_confidence=0.99,
                    verified=True,
                    evidence_type=EVIDENCE_SELF_REPORT,
                )
            )
        post = eng.score("bragger", "code-fix")
        self.assertEqual(post.verified_n, 0)
        self.assertEqual(post.self_report_n, 5)
        self.assertTrue(post.cold_start)
        self.assertAlmostEqual(post.mean, 1.0 / 3.0, places=3)

        dec = eng.recommend("bragger", "code-fix", risk_level=RISK_LOW)
        self.assertEqual(dec.tier, TIER_CROSS_FAMILY)

    def test_version_boundary_reset(self) -> None:
        eng = TrustLedgerEngine()
        _, r1 = eng.register(AgentSpec("oracle", "0.1", "1.0", "fam-a"))
        self.assertFalse(r1)
        for i in range(12):
            eng.record(
                OutcomeRecord(
                    record_id=f"v1-{i}",
                    timestamp="2026-12-11T00:00:00Z",
                    agent_id="oracle",
                    agent_version="0.1",
                    tool_version="1.0",
                    task_category="code-fix",
                    claimed_confidence=0.90,
                    verified=True,
                    evidence_type=EVIDENCE_VERIFIED,
                )
            )
        _, r2 = eng.register(AgentSpec("oracle", "0.2", "1.0", "fam-a"))
        self.assertTrue(r2)
        self.assertEqual(len(eng.version_resets), 1)
        post_v2 = eng.score("oracle", "code-fix")
        self.assertEqual(post_v2.agent_version, "0.2")
        self.assertEqual(post_v2.verified_n, 0)
        self.assertTrue(post_v2.cold_start)

    def test_josang_clone_correlation_discounting(self) -> None:
        eng = build_demo_fixture(seed=42)
        lin = eng.lineage(["fast-oracle", "gpt-clone-a", "gpt-clone-b"])
        self.assertEqual(lin.raw_vote_count, 3)
        self.assertLess(lin.effective_independent_votes, 1.5)
        self.assertGreater(lin.clone_inflation_ratio, 2.0)

        lin_indep = eng.lineage(["fast-oracle", "local-skeptic"])
        self.assertAlmostEqual(lin_indep.effective_independent_votes, 2.0, places=3)

    def test_hard_policy_never_bypassed(self) -> None:
        eng = build_demo_fixture(seed=42)
        # local-skeptic has high accuracy on code-fix
        dec_low = eng.recommend("local-skeptic", "code-fix", risk_level=RISK_LOW)
        self.assertEqual(dec_low.tier, TIER_AUTO_ACCEPT)

        # Even with high reliability, critical or security_sensitive never auto-accepts
        dec_crit = eng.recommend("local-skeptic", "code-fix", risk_level=RISK_CRITICAL)
        self.assertEqual(dec_crit.tier, TIER_HUMAN_GATE)
        self.assertTrue(dec_crit.requires_human_gate)

        dec_sec = eng.recommend(
            "local-skeptic", "code-fix", risk_level=RISK_LOW, policy_flags={"security_sensitive"}
        )
        self.assertNotEqual(dec_sec.tier, TIER_AUTO_ACCEPT)

    def test_exponential_forgetting_under_drift(self) -> None:
        eng = TrustLedgerEngine()
        eng.register(AgentSpec("drifter", "1.0", "1.0", "fam-d"))
        # 8 old successes followed by 6 recent failures
        for i in range(8):
            eng.record(
                OutcomeRecord(
                    f"ok-{i}", "2026-12-11T01:00:00Z", "drifter", "1.0", "1.0",
                    "code-fix", 0.9, True, EVIDENCE_VERIFIED
                )
            )
        for i in range(6):
            eng.record(
                OutcomeRecord(
                    f"fail-{i}", "2026-12-11T02:00:00Z", "drifter", "1.0", "1.0",
                    "code-fix", 0.9, False, EVIDENCE_VERIFIED
                )
            )
        no_decay = eng.score("drifter", "code-fix", forgetting_factor=1.0)
        with_decay = eng.score("drifter", "code-fix", forgetting_factor=0.75)
        self.assertLess(with_decay.mean, no_decay.mean)


class TestPolicyStorageReportsMCP(unittest.TestCase):
    def test_action_intent_and_path_containment(self) -> None:
        intent = ActionIntent.create("export", "out/dossier.html", "low", False, {"k": 1})
        self.assertTrue(intent.verify_digest())
        tampered = ActionIntent(intent.action, intent.target_path, "high", False, {"k": 1}, intent.digest)
        self.assertFalse(tampered.verify_digest())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inside = ensure_path_contained(root / "sub" / "a.db", root)
            self.assertTrue(inside.is_relative_to(root.resolve()))
            with self.assertRaises(PermissionError):
                ensure_path_contained(root / ".." / "escape.db", root)

    def test_sqlite_wal_and_jsonld_roundtrip(self) -> None:
        eng = build_demo_fixture(seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ledger.db"
            store = SQLiteTrustStore(db_path, workspace_root=Path(tmp))
            store.save_engine(eng)
            loaded = store.load_engine(seed=42)
            self.assertEqual(len(loaded.agents), len(eng.agents))
            self.assertEqual(len(loaded.records), len(eng.records))

            summary = loaded.audit()
            jld = to_jsonld(summary)
            self.assertEqual(jld["@type"], "TrustAuditDossier")
            self.assertTrue(jld["digest_sha256"])

            html_out = render_summary(summary, fmt="html")
            self.assertIn("Interval &amp; Lineage Trust Dossier", html_out)

    def test_mcp_server_jsonrpc(self) -> None:
        srv = TrustMCPServer()
        init_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "trust-issues")

        list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertIn("trust_score", tool_names)
        self.assertIn("trust_lineage", tool_names)

        call_resp = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "trust_lineage", "arguments": {"agent_ids": ["fast-oracle", "gpt-clone-a"]}},
            }
        )
        self.assertFalse(call_resp["result"]["isError"])
        self.assertIn("effective_independent_votes", call_resp["result"]["content"][0]["text"])

    def test_cli_smoke(self) -> None:
        self.assertEqual(cli_main(["--no-color", "doctor"]), 0)
        self.assertEqual(cli_main(["--no-color", "--dry-run", "demo", "--format", "json"]), 0)
        self.assertEqual(cli_main(["--no-color", "--dry-run", "demo", "--format", "markdown"]), 0)
        self.assertEqual(cli_main(["--no-color", "--dry-run", "verify"]), 0)


if __name__ == "__main__":
    unittest.main()
