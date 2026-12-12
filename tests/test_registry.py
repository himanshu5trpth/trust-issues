"""Tests for YAML/JSON model-card and tool-digest manifest loading (issue #1)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trust_issues.cli import main as cli_main
from trust_issues.engine import TrustLedgerEngine
from trust_issues.models import EVIDENCE_VERIFIED, AgentProfile, OutcomeRecord
from trust_issues.registry import (
    ManifestError,
    agent_profile_from_manifest,
    load_manifest,
    load_manifests,
    normalize_sha256,
    register_manifest,
)
from trust_issues.storage import SQLiteTrustStore


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


W1, W2 = _sha("weights-v1"), _sha("weights-v2")
T1, T2 = _sha("tool-v1"), _sha("tool-v2")


def _record(eng: TrustLedgerEngine, rid: str) -> None:
    eng.record(
        OutcomeRecord(
            record_id=rid,
            timestamp="2026-12-11T00:00:00Z",
            agent_id="oracle",
            agent_version="1.0",
            tool_version="1.0",
            task_category="code-fix",
            claimed_confidence=0.9,
            verified=True,
            evidence_type=EVIDENCE_VERIFIED,
        )
    )


def _yaml_manifest(weight: str, tool: str) -> str:
    return (
        "agent_id: oracle\n"
        'agent_version: "1.0"\n'
        'tool_version: "1.0"\n'
        "base_family: frontier-gpt\n"
        "data_lineage:\n"
        "  - web-corpus-2025\n"
        "  - synth-code-v3\n"
        "prompt_lineage: [cot-confident-v1]\n"
        f"weight_hash: sha256:{weight.upper()}\n"
        "tools:\n"
        "  shell:\n"
        '    version: "1.0"\n'
        f"    sha256: {tool}\n"
    )


class TestManifestParsing(unittest.TestCase):
    def test_yaml_model_card_and_tool_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oracle.yaml"
            path.write_text(_yaml_manifest(W1, T1), encoding="utf-8")
            profile = load_manifest(path)
        self.assertIsInstance(profile, AgentProfile)
        self.assertEqual(profile.agent_id, "oracle")
        self.assertEqual(profile.base_family, "frontier-gpt")
        self.assertEqual(profile.data_lineage, ("web-corpus-2025", "synth-code-v3"))
        self.assertEqual(profile.prompt_lineage, ("cot-confident-v1",))
        # Normalized: sha256: prefix dropped, case folded.
        self.assertEqual(profile.weight_hash, W1)
        self.assertEqual(profile.tool_hash, T1)

    def test_json_manifest_with_model_card_aliases(self) -> None:
        data = {
            "model_name": "oracle",
            "agent_version": "1.0",
            "tool_version": "1.0",
            "base_model": "frontier-gpt",
            "datasets": ["web-corpus-2025"],
            "weight_hash": W1,
            "tool_hash": T1,
        }
        profile = agent_profile_from_manifest(data)
        self.assertEqual(profile.agent_id, "oracle")
        self.assertEqual(profile.base_family, "frontier-gpt")
        self.assertEqual(profile.data_lineage, ("web-corpus-2025",))
        self.assertEqual(profile.weight_hash, W1)
        self.assertEqual(profile.tool_hash, T1)

    def test_multi_tool_section_folds_into_one_digest(self) -> None:
        data = {
            "agent_id": "oracle",
            "agent_version": "1.0",
            "base_family": "fam",
            "tools": {"shell": T1, "runner": {"sha256": T2}},
        }
        profile = agent_profile_from_manifest(data)
        canonical = "\n".join(sorted([f"runner={T2}", f"shell={T1}"]))
        self.assertEqual(profile.tool_hash, hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    def test_directory_registry_and_wrapper_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.json").write_text(
                json.dumps({"agent_id": "a1", "base_family": "fam", "weight_hash": W1}), encoding="utf-8"
            )
            (root / "b.yaml").write_text("agent_id: a2\nbase_family: fam\ntool_hash: " + T1 + "\n", encoding="utf-8")
            (root / "ignore.txt").write_text("agent_id: nope\n", encoding="utf-8")
            profiles = load_manifests(root)
            self.assertEqual([p.agent_id for p in profiles], ["a1", "a2"])

            wrapper = root / "wrapper.json"
            wrapper.write_text(
                json.dumps({"agents": [{"agent_id": "x", "base_family": "fam"}, {"agent_id": "y", "base_family": "fam"}]}),
                encoding="utf-8",
            )
            self.assertEqual([p.agent_id for p in load_manifests(wrapper)], ["x", "y"])

    def test_invalid_hash_and_missing_identity_rejected(self) -> None:
        with self.assertRaises(ManifestError):
            normalize_sha256("not-a-digest", field="tool_hash")
        with self.assertRaises(ManifestError):
            normalize_sha256("abcd1234", field="tool_hash")  # hex but not SHA-256 length
        with self.assertRaises(ManifestError):
            agent_profile_from_manifest({"weight_hash": W1})
        with self.assertRaises(ManifestError):
            agent_profile_from_manifest({"agent_id": "ora", "base_family": "fam", "tool_hash": "zz" + T1[2:]})
        self.assertEqual(normalize_sha256(""), "")


class TestHashBoundaryReset(unittest.TestCase):
    def _engine_with_history(self, tmp: str) -> tuple[TrustLedgerEngine, Path]:
        path = Path(tmp) / "oracle.yaml"
        path.write_text(_yaml_manifest(W1, T1), encoding="utf-8")
        eng = TrustLedgerEngine()
        _profile, reset = register_manifest(eng, path)
        self.assertFalse(reset)
        for i in range(5):
            _record(eng, f"r{i}")
        return eng, path

    def test_identical_manifest_reload_keeps_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, path = self._engine_with_history(tmp)
            _profile, reset = register_manifest(eng, path)
            self.assertFalse(reset)
            self.assertEqual(eng.score("oracle", "code-fix").verified_n, 5)

    def test_weight_hash_change_same_versions_resets_to_cold_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, path = self._engine_with_history(tmp)
            path.write_text(_yaml_manifest(W2, T1), encoding="utf-8")
            _profile, reset = register_manifest(eng, path)
            self.assertTrue(reset)
            post = eng.score("oracle", "code-fix")
            self.assertEqual(post.verified_n, 0)
            self.assertTrue(post.cold_start)
            self.assertEqual(len(eng.version_resets), 1)
            self.assertIn("weight hash changed", eng.version_resets[0]["reason"])

    def test_tool_hash_change_same_versions_resets_to_cold_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, path = self._engine_with_history(tmp)
            path.write_text(_yaml_manifest(W1, T2), encoding="utf-8")
            _profile, reset = register_manifest(eng, path)
            self.assertTrue(reset)
            post = eng.score("oracle", "code-fix")
            self.assertEqual(post.verified_n, 0)
            self.assertTrue(post.cold_start)
            self.assertIn("tool hash changed", eng.version_resets[0]["reason"])
            _record(eng, "post-reset")
            self.assertEqual(eng.score("oracle", "code-fix").verified_n, 1)

    def test_hash_reset_survives_storage_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, path = self._engine_with_history(tmp)
            path.write_text(_yaml_manifest(W2, T1), encoding="utf-8")
            register_manifest(eng, path)
            self.assertEqual(eng.score("oracle", "code-fix").verified_n, 0)

            db_path = Path(tmp) / "ledger.db"
            SQLiteTrustStore(db_path).save_engine(eng)
            loaded = SQLiteTrustStore(db_path).load_engine()
            post = loaded.score("oracle", "code-fix")
            self.assertEqual(post.verified_n, 0)
            self.assertTrue(post.cold_start)
            specs = [a for a in loaded.agents if a.agent_id == "oracle"]
            self.assertEqual(specs[-1].weight_hash, W2)
            self.assertEqual(specs[-1].tool_hash, T1)


class TestCliLoad(unittest.TestCase):
    def test_cli_load_manifest_into_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "oracle.json"
            manifest.write_text(
                json.dumps(
                    {
                        "agent_id": "oracle",
                        "agent_version": "1.0",
                        "tool_version": "1.0",
                        "base_family": "frontier-gpt",
                        "data_lineage": ["web-corpus-2025"],
                        "weight_hash": W1,
                        "tool_hash": T1,
                    }
                ),
                encoding="utf-8",
            )
            with contextlib.chdir(root):
                rc = cli_main(["--no-color", "--db", str(root / "ledger.db"), "load", str(manifest)])
            self.assertEqual(rc, 0)
            loaded = SQLiteTrustStore(root / "ledger.db").load_engine()
            self.assertEqual([a.agent_id for a in loaded.agents], ["oracle"])
            self.assertEqual(loaded.agents[0].tool_hash, T1)


if __name__ == "__main__":
    unittest.main()
