"""Safety policy, read-only default, path containment, and ActionIntent."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import RISK_CRITICAL, RISK_HIGH


HARD_BLOCKED_FLAGS = frozenset({"critical", "irreversible", "security_sensitive", "pii_export"})


@dataclass(frozen=True)
class ActionIntent:
    """Digest-bound action intent preventing unverified or tampered mutations."""

    action: str
    target_path: str
    risk_level: str
    dry_run: bool
    payload: dict[str, Any]
    digest: str

    @classmethod
    def create(
        cls,
        action: str,
        target_path: str,
        risk_level: str,
        dry_run: bool,
        payload: dict[str, Any],
    ) -> "ActionIntent":
        canonical = json.dumps(
            {
                "action": action,
                "target_path": target_path,
                "risk_level": risk_level,
                "dry_run": dry_run,
                "payload": payload,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return cls(
            action=action,
            target_path=target_path,
            risk_level=risk_level,
            dry_run=dry_run,
            payload=payload,
            digest=digest,
        )

    def verify_digest(self) -> bool:
        expected = ActionIntent.create(
            self.action, self.target_path, self.risk_level, self.dry_run, self.payload
        ).digest
        return self.digest == expected


def ensure_path_contained(target: Path, workspace_root: Path) -> Path:
    """Ensure target path resolves strictly inside workspace_root."""
    resolved_root = workspace_root.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise PermissionError(
            f"Path containment violation: '{resolved_target}' escapes workspace '{resolved_root}'."
        )
    return resolved_target


def hard_policy_blocks_auto_accept(risk_level: str, policy_flags: set[str] | None = None) -> tuple[bool, str]:
    """Return (blocked, rule_name). Hard policy can NEVER be bypassed by AUTO_ACCEPT_LOW_RISK."""
    norm_risk = risk_level.lower().strip()
    if norm_risk == RISK_CRITICAL:
        return True, "HARD_POLICY_CRITICAL_RISK"
    if norm_risk == RISK_HIGH:
        return True, "HARD_POLICY_HIGH_RISK"
    flags = {f.lower().strip() for f in (policy_flags or set())}
    matched = sorted(flags & HARD_BLOCKED_FLAGS)
    if matched:
        return True, f"HARD_POLICY_FLAG:{','.join(matched)}"
    return False, "POLICY_ALLOWS_TIER_EVALUATION"
