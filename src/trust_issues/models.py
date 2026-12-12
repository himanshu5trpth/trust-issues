"""Data models for Trust Issues."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


EVIDENCE_VERIFIED = "verified"
EVIDENCE_SELF_REPORT = "self_report"

RISK_LOW = "low"
RISK_MEDIUM = "medium"
RISK_HIGH = "high"
RISK_CRITICAL = "critical"

TIER_AUTO_ACCEPT = "AUTO_ACCEPT_LOW_RISK"
TIER_SINGLE_VERIFIER = "SINGLE_VERIFIER"
TIER_CROSS_FAMILY = "INDEPENDENT_CROSS_FAMILY_AUDIT"
TIER_HUMAN_GATE = "HUMAN_GATE"


@dataclass(frozen=True)
class AgentSpec:
    """Registered agent/tool specification with provenance lineage."""

    agent_id: str
    agent_version: str
    tool_version: str
    base_family: str
    data_lineage: tuple[str, ...] = field(default_factory=tuple)
    prompt_lineage: tuple[str, ...] = field(default_factory=tuple)
    weight_hash: str = ""
    notes: str = ""
    # SHA-256 digest of the tool binary/script bundle, as declared by a
    # tool-digest manifest. Empty means "not declared"; a change between two
    # non-empty values (like a weight_hash change) is a version boundary.
    tool_hash: str = ""

    def key(self, task_category: str) -> str:
        return f"{self.agent_id}@{self.agent_version}#{self.tool_version}::{task_category}"

    def lineage_tokens(self) -> set[str]:
        tokens = {f"family:{self.base_family.lower().strip()}"}
        for d in self.data_lineage:
            if d.strip():
                tokens.add(f"data:{d.lower().strip()}")
        for p in self.prompt_lineage:
            if p.strip():
                tokens.add(f"prompt:{p.lower().strip()}")
        return tokens

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["data_lineage"] = list(self.data_lineage)
        d["prompt_lineage"] = list(self.prompt_lineage)
        return d


# Manifest loaders (see trust_issues.registry) materialize model-card and
# tool-digest manifests as AgentSpec records; AgentProfile is the public name
# for that loaded profile record.
AgentProfile = AgentSpec


@dataclass(frozen=True)
class OutcomeRecord:
    """Single observed outcome, separating verified evidence from self-reports."""

    record_id: str
    timestamp: str
    agent_id: str
    agent_version: str
    tool_version: str
    task_category: str
    claimed_confidence: float
    verified: bool
    evidence_type: str  # "verified" or "self_report"
    evidence_ref: str = ""
    verifier_id: str = ""
    risk_level: str = RISK_MEDIUM
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BetaPosterior:
    """Exact Beta reliability posterior and calibration metrics."""

    agent_id: str
    agent_version: str
    tool_version: str
    task_category: str
    alpha: float
    beta: float
    mean: float
    lower_95: float
    upper_95: float
    ci_width: float
    verified_n: int
    self_report_n: int
    effective_n: float
    brier_score: float | None
    ece_error: float | None
    overconfidence_bias: float | None
    version_reset_count: int = 0
    cold_start: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LineageCluster:
    """Correlated family cluster detected in the provenance hypergraph."""

    cluster_id: str
    members: tuple[str, ...]
    shared_ancestors: tuple[str, ...]
    mean_correlation: float
    raw_votes: int
    effective_independent_votes: float
    josang_discount_factor: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["members"] = list(self.members)
        d["shared_ancestors"] = list(self.shared_ancestors)
        return d


@dataclass(frozen=True)
class LineageReport:
    """Full provenance hypergraph correlation report for a panel of agents."""

    agents: tuple[str, ...]
    pairwise_rho: dict[str, float]
    clusters: tuple[LineageCluster, ...]
    raw_vote_count: int
    effective_independent_votes: float
    clone_inflation_ratio: float
    agent_discounts: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "agents": list(self.agents),
            "pairwise_rho": dict(self.pairwise_rho),
            "clusters": [c.to_dict() for c in self.clusters],
            "raw_vote_count": self.raw_vote_count,
            "effective_independent_votes": self.effective_independent_votes,
            "clone_inflation_ratio": self.clone_inflation_ratio,
            "agent_discounts": dict(self.agent_discounts),
        }


@dataclass(frozen=True)
class VerificationDecision:
    """Risk-weighted verification routing recommendation."""

    agent_id: str
    agent_version: str
    tool_version: str
    task_category: str
    risk_level: str
    tier: str
    posterior: BetaPosterior
    effective_panel_votes: float
    requires_human_gate: bool
    policy_rule: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["posterior"] = self.posterior.to_dict()
        return d


@dataclass(frozen=True)
class TrustAuditSummary:
    """Complete dossier summary across all registered agents and tasks."""

    title: str
    generated_at: str
    seed: int
    agents: tuple[AgentSpec, ...]
    posteriors: tuple[BetaPosterior, ...]
    lineage: LineageReport
    decisions: tuple[VerificationDecision, ...]
    version_resets: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "generated_at": self.generated_at,
            "seed": self.seed,
            "agents": [a.to_dict() for a in self.agents],
            "posteriors": [p.to_dict() for p in self.posteriors],
            "lineage": self.lineage.to_dict(),
            "decisions": [d.to_dict() for d in self.decisions],
            "version_resets": list(self.version_resets),
            "warnings": list(self.warnings),
        }
