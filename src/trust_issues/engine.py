"""Neurosymbolic trust calibration, Beta credible intervals, and Jøsang lineage engine."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from typing import Iterable

from .models import (
    EVIDENCE_SELF_REPORT,
    EVIDENCE_VERIFIED,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    TIER_AUTO_ACCEPT,
    TIER_CROSS_FAMILY,
    TIER_HUMAN_GATE,
    TIER_SINGLE_VERIFIER,
    AgentSpec,
    BetaPosterior,
    LineageCluster,
    LineageReport,
    OutcomeRecord,
    TrustAuditSummary,
    VerificationDecision,
)
from .policy import hard_policy_blocks_auto_accept


# Conservative cold-start Beta prior: skeptical mean = 1/(1+2) = 0.333
DEFAULT_PRIOR_ALPHA = 1.0
DEFAULT_PRIOR_BETA = 2.0


def _norm_hash(value: str) -> str:
    """Normalize a declared digest for equality checks: trim, lowercase, drop
    an optional ``sha256:`` prefix. Empty means "not declared"."""
    digest = (value or "").strip().lower()
    if digest.startswith("sha256:"):
        digest = digest[len("sha256:") :].strip()
    return digest


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta function using modified Lentz's method."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters alpha and beta must be positive.")

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_quantile(a: float, b: float, q: float, tol: float = 1e-8) -> float:
    """Exact inverse CDF (quantile) of Beta(a, b) via monotone bisection."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def compute_ece(confidences: list[float], outcomes: list[float], n_bins: int = 5) -> float:
    """Expected Calibration Error (ECE) over equal-width confidence bins."""
    if not confidences:
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(outcomes[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_conf - avg_acc)
    return round(ece, 6)


class TrustLedgerEngine:
    """Core neurosymbolic trust ledger, calibration, lineage hypergraph, and router."""

    def __init__(
        self,
        prior_alpha: float = DEFAULT_PRIOR_ALPHA,
        prior_beta: float = DEFAULT_PRIOR_BETA,
        seed: int = 42,
    ) -> None:
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.seed = seed
        self._agents: dict[tuple[str, str, str], AgentSpec] = {}
        self._agent_latest_version: dict[str, tuple[str, str]] = {}
        self._version_resets: list[dict[str, str]] = []
        # Records invalidated by a hash-only boundary reset (same version
        # strings, new weight/tool hash). They belong to the previous
        # incarnation and must not leak into the cold-start posterior.
        # Version-string boundaries need no such list: scoring already filters
        # by (agent_version, tool_version). Persisted by storage.py so the
        # reset survives a ledger reload.
        self._invalidated_record_ids: set[str] = set()
        self._records: list[OutcomeRecord] = []

    @property
    def agents(self) -> list[AgentSpec]:
        return list(self._agents.values())

    @property
    def records(self) -> list[OutcomeRecord]:
        return list(self._records)

    @property
    def version_resets(self) -> list[dict[str, str]]:
        return list(self._version_resets)

    @property
    def invalidated_record_ids(self) -> list[str]:
        return sorted(self._invalidated_record_ids)

    def restore_invalidated_record_ids(self, record_ids: Iterable[str]) -> None:
        """Re-apply persisted hash-reset exclusions after a ledger reload."""
        self._invalidated_record_ids.update(record_ids)

    def register(self, spec: AgentSpec) -> tuple[AgentSpec, bool]:
        """Register an agent/tool version. Returns (spec, version_reset_triggered).

        A reset fires when the agent/tool version changes OR when the declared
        weight hash or tool hash changes between two non-empty values (a hash
        appearing for the first time, or disappearing, is not a change). On
        reset, outcomes recorded under the previous incarnation stop counting,
        so scoring restarts from the cold-start Beta prior.
        """
        key = (spec.agent_id, spec.agent_version, spec.tool_version)
        prev = self._agent_latest_version.get(spec.agent_id)
        prev_spec = self._agents.get((spec.agent_id, prev[0], prev[1])) if prev else None
        reasons: list[str] = []
        if prev is not None and prev != (spec.agent_version, spec.tool_version):
            reasons.append("Version boundary crossed")
        if prev_spec is not None:
            for label, old, new in (
                ("weight hash", _norm_hash(prev_spec.weight_hash), _norm_hash(spec.weight_hash)),
                ("tool hash", _norm_hash(prev_spec.tool_hash), _norm_hash(spec.tool_hash)),
            ):
                if old and new and old != new:
                    reasons.append(f"{label} changed")
        reset_triggered = bool(reasons)
        if reset_triggered:
            assert prev is not None  # reasons only accumulate once a previous spec exists
            self._version_resets.append(
                {
                    "agent_id": spec.agent_id,
                    "from_agent_version": prev[0],
                    "from_tool_version": prev[1],
                    "to_agent_version": spec.agent_version,
                    "to_tool_version": spec.tool_version,
                    "from_weight_hash": prev_spec.weight_hash if prev_spec else "",
                    "to_weight_hash": spec.weight_hash,
                    "from_tool_hash": prev_spec.tool_hash if prev_spec else "",
                    "to_tool_hash": spec.tool_hash,
                    "reason": "; ".join(reasons) + "; prior trust reset to conservative Beta prior.",
                }
            )
            if prev == (spec.agent_version, spec.tool_version):
                self._invalidated_record_ids.update(
                    r.record_id for r in self._records if (r.agent_id, r.agent_version, r.tool_version) == key
                )
        self._agents[key] = spec
        self._agent_latest_version[spec.agent_id] = (spec.agent_version, spec.tool_version)
        return spec, reset_triggered

    def record(self, rec: OutcomeRecord) -> OutcomeRecord:
        """Append an outcome record. Self-reports never alter verified Beta counts."""
        if rec.evidence_type not in (EVIDENCE_VERIFIED, EVIDENCE_SELF_REPORT):
            raise ValueError(
                f"Invalid evidence_type '{rec.evidence_type}'. Must be 'verified' or 'self_report'."
            )
        if not (0.0 <= rec.claimed_confidence <= 1.0):
            raise ValueError("claimed_confidence must be between 0.0 and 1.0.")

        key = (rec.agent_id, rec.agent_version, rec.tool_version)
        if key not in self._agents:
            self.register(
                AgentSpec(
                    agent_id=rec.agent_id,
                    agent_version=rec.agent_version,
                    tool_version=rec.tool_version,
                    base_family="unknown-unregistered",
                )
            )
        self._records.append(rec)
        return rec

    def _matching_records(
        self,
        agent_id: str,
        agent_version: str | None = None,
        tool_version: str | None = None,
        task_category: str | None = None,
    ) -> list[OutcomeRecord]:
        if agent_version is None or tool_version is None:
            latest = self._agent_latest_version.get(agent_id)
            if latest is not None:
                agent_version = agent_version or latest[0]
                tool_version = tool_version or latest[1]

        out = []
        for r in self._records:
            if r.record_id in self._invalidated_record_ids:
                continue
            if r.agent_id != agent_id:
                continue
            if agent_version is not None and r.agent_version != agent_version:
                continue
            if tool_version is not None and r.tool_version != tool_version:
                continue
            if task_category is not None and r.task_category != task_category:
                continue
            out.append(r)
        return out

    def score(
        self,
        agent_id: str,
        task_category: str,
        agent_version: str | None = None,
        tool_version: str | None = None,
        forgetting_factor: float = 1.0,
    ) -> BetaPosterior:
        """Compute exact Beta posterior and calibration metrics for one version-scoped slice."""
        if not (0.0 < forgetting_factor <= 1.0):
            raise ValueError("forgetting_factor must be in (0.0, 1.0].")

        if agent_version is None or tool_version is None:
            latest = self._agent_latest_version.get(agent_id, ("unknown", "unknown"))
            agent_version = agent_version or latest[0]
            tool_version = tool_version or latest[1]

        recs = self._matching_records(agent_id, agent_version, tool_version, task_category)
        verified_recs = [r for r in recs if r.evidence_type == EVIDENCE_VERIFIED]
        self_recs = [r for r in recs if r.evidence_type == EVIDENCE_SELF_REPORT]

        alpha = self.prior_alpha
        beta = self.prior_beta
        eff_n = 0.0

        n_ver = len(verified_recs)
        for idx, r in enumerate(verified_recs):
            age = n_ver - 1 - idx
            w = forgetting_factor**age
            eff_n += w
            if r.verified:
                alpha += w
            else:
                beta += w

        mean = alpha / (alpha + beta)
        lower_95 = beta_quantile(alpha, beta, 0.025)
        upper_95 = beta_quantile(alpha, beta, 0.975)

        brier: float | None = None
        ece: float | None = None
        bias: float | None = None
        if verified_recs:
            confs = [r.claimed_confidence for r in verified_recs]
            outs = [1.0 if r.verified else 0.0 for r in verified_recs]
            brier = round(sum((c - y) ** 2 for c, y in zip(confs, outs)) / len(verified_recs), 6)
            ece = compute_ece(confs, outs)
            bias = round(sum(c - y for c, y in zip(confs, outs)) / len(verified_recs), 6)

        resets_for_agent = sum(1 for vr in self._version_resets if vr["agent_id"] == agent_id)

        return BetaPosterior(
            agent_id=agent_id,
            agent_version=agent_version,
            tool_version=tool_version,
            task_category=task_category,
            alpha=round(alpha, 4),
            beta=round(beta, 4),
            mean=round(mean, 4),
            lower_95=round(lower_95, 4),
            upper_95=round(upper_95, 4),
            ci_width=round(upper_95 - lower_95, 4),
            verified_n=n_ver,
            self_report_n=len(self_recs),
            effective_n=round(eff_n, 4),
            brier_score=brier,
            ece_error=ece,
            overconfidence_bias=bias,
            version_reset_count=resets_for_agent,
            cold_start=(n_ver == 0),
        )

    def lineage(self, agent_ids: Iterable[str] | None = None) -> LineageReport:
        """Analyze provenance hypergraph and compute Jøsang correlation discounting."""
        if agent_ids is None:
            selected_ids = sorted({spec.agent_id for spec in self._agents.values()})
        else:
            selected_ids = list(dict.fromkeys(agent_ids))

        specs_by_id: dict[str, AgentSpec] = {}
        for aid in selected_ids:
            latest = self._agent_latest_version.get(aid)
            if latest and (aid, latest[0], latest[1]) in self._agents:
                specs_by_id[aid] = self._agents[(aid, latest[0], latest[1])]
            else:
                specs_by_id[aid] = AgentSpec(aid, "unknown", "unknown", f"isolated-{aid}")

        tokens = {aid: specs_by_id[aid].lineage_tokens() for aid in selected_ids}
        pairwise_rho: dict[str, float] = {}
        adj: dict[str, set[str]] = {aid: set() for aid in selected_ids}

        for i, a in enumerate(selected_ids):
            for j in range(i + 1, len(selected_ids)):
                b = selected_ids[j]
                ta, tb = tokens[a], tokens[b]
                union = ta | tb
                rho = len(ta & tb) / len(union) if union else 0.0
                rho = round(rho, 4)
                pairwise_rho[f"{a}<->{b}"] = rho
                if rho >= 0.5:
                    adj[a].add(b)
                    adj[b].add(a)

        # Jøsang correlation discounting: d_i = 1 / (1 + sum_{j != i} rho_ij)
        agent_discounts: dict[str, float] = {}
        for a in selected_ids:
            rho_sum = 0.0
            for b in selected_ids:
                if a == b:
                    continue
                key = f"{a}<->{b}" if f"{a}<->{b}" in pairwise_rho else f"{b}<->{a}"
                rho_sum += pairwise_rho.get(key, 0.0)
            agent_discounts[a] = round(1.0 / (1.0 + rho_sum), 4)

        # Connected components for correlated clone clusters
        visited: set[str] = set()
        clusters: list[LineageCluster] = []
        cluster_idx = 1
        for aid in selected_ids:
            if aid in visited:
                continue
            comp: list[str] = []
            stack = [aid]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(cur)
                stack.extend(sorted(adj[cur] - visited))
            comp.sort()

            shared = set.intersection(*(tokens[m] for m in comp)) if comp else set()
            if len(comp) > 1:
                pair_vals = []
                for x_i in range(len(comp)):
                    for y_i in range(x_i + 1, len(comp)):
                        u, v = comp[x_i], comp[y_i]
                        k = f"{u}<->{v}" if f"{u}<->{v}" in pairwise_rho else f"{v}<->{u}"
                        pair_vals.append(pairwise_rho.get(k, 0.0))
                mean_rho = round(sum(pair_vals) / len(pair_vals), 4) if pair_vals else 0.0
            else:
                mean_rho = 1.0

            eff_votes = round(sum(agent_discounts[m] for m in comp), 4)
            disc_factor = round(eff_votes / len(comp), 4) if comp else 1.0
            clusters.append(
                LineageCluster(
                    cluster_id=f"cluster-{cluster_idx}",
                    members=tuple(comp),
                    shared_ancestors=tuple(sorted(shared)),
                    mean_correlation=mean_rho,
                    raw_votes=len(comp),
                    effective_independent_votes=eff_votes,
                    josang_discount_factor=disc_factor,
                )
            )
            cluster_idx += 1

        raw_votes = len(selected_ids)
        total_eff = round(sum(agent_discounts.values()), 4)
        inflation = round(raw_votes / total_eff, 4) if total_eff > 0 else 1.0

        return LineageReport(
            agents=tuple(selected_ids),
            pairwise_rho=pairwise_rho,
            clusters=tuple(clusters),
            raw_vote_count=raw_votes,
            effective_independent_votes=total_eff,
            clone_inflation_ratio=inflation,
            agent_discounts=agent_discounts,
        )

    def recommend(
        self,
        agent_id: str,
        task_category: str,
        risk_level: str = RISK_MEDIUM,
        panel_agents: list[str] | None = None,
        policy_flags: set[str] | None = None,
        forgetting_factor: float = 1.0,
    ) -> VerificationDecision:
        """Route a task claim to a risk-weighted verification tier."""
        posterior = self.score(agent_id, task_category, forgetting_factor=forgetting_factor)
        panel = panel_agents or [agent_id]
        lin = self.lineage(panel)

        blocked, policy_rule = hard_policy_blocks_auto_accept(risk_level, policy_flags)
        norm_risk = risk_level.lower().strip()

        if norm_risk == RISK_CRITICAL:
            return VerificationDecision(
                agent_id=posterior.agent_id,
                agent_version=posterior.agent_version,
                tool_version=posterior.tool_version,
                task_category=task_category,
                risk_level=norm_risk,
                tier=TIER_HUMAN_GATE,
                posterior=posterior,
                effective_panel_votes=lin.effective_independent_votes,
                requires_human_gate=True,
                policy_rule=policy_rule,
                reason="Critical risk requires mandatory human gate regardless of past score.",
            )

        if posterior.verified_n == 0 and posterior.self_report_n > 0:
            return VerificationDecision(
                agent_id=posterior.agent_id,
                agent_version=posterior.agent_version,
                tool_version=posterior.tool_version,
                task_category=task_category,
                risk_level=norm_risk,
                tier=TIER_CROSS_FAMILY,
                posterior=posterior,
                effective_panel_votes=lin.effective_independent_votes,
                requires_human_gate=False,
                policy_rule="UNVERIFIED_SELF_REPORT_ONLY",
                reason="Only unverified self-reports exist; confident voice is not evidence.",
            )

        if len(panel) >= 2 and lin.effective_independent_votes < 1.5:
            return VerificationDecision(
                agent_id=posterior.agent_id,
                agent_version=posterior.agent_version,
                tool_version=posterior.tool_version,
                task_category=task_category,
                risk_level=norm_risk,
                tier=TIER_CROSS_FAMILY,
                posterior=posterior,
                effective_panel_votes=lin.effective_independent_votes,
                requires_human_gate=False,
                policy_rule="CLONE_CORRELATION_COLLAPSE",
                reason=(
                    f"Panel of {len(panel)} agents collapsed to "
                    f"{lin.effective_independent_votes:.2f} effective votes due to shared lineage."
                ),
            )

        if blocked:
            tier = TIER_CROSS_FAMILY if posterior.lower_95 >= 0.70 else TIER_HUMAN_GATE
            return VerificationDecision(
                agent_id=posterior.agent_id,
                agent_version=posterior.agent_version,
                tool_version=posterior.tool_version,
                task_category=task_category,
                risk_level=norm_risk,
                tier=tier,
                posterior=posterior,
                effective_panel_votes=lin.effective_independent_votes,
                requires_human_gate=(tier == TIER_HUMAN_GATE),
                policy_rule=policy_rule,
                reason=(
                    f"Hard policy '{policy_rule}' blocks auto-accept; "
                    f"lower_95={posterior.lower_95:.3f} routes to {tier}."
                ),
            )

        if (
            norm_risk == RISK_LOW
            and posterior.lower_95 >= 0.72
            and posterior.effective_n >= 8.0
            and (posterior.brier_score is not None and posterior.brier_score <= 0.12)
        ):
            return VerificationDecision(
                agent_id=posterior.agent_id,
                agent_version=posterior.agent_version,
                tool_version=posterior.tool_version,
                task_category=task_category,
                risk_level=norm_risk,
                tier=TIER_AUTO_ACCEPT,
                posterior=posterior,
                effective_panel_votes=lin.effective_independent_votes,
                requires_human_gate=False,
                policy_rule=policy_rule,
                reason=(
                    f"Low risk with strong lower bound ({posterior.lower_95:.3f}), "
                    f"N_eff={posterior.effective_n:.1f}, Brier={posterior.brier_score:.3f}."
                ),
            )

        if posterior.lower_95 >= 0.65 and posterior.ci_width <= 0.35:
            return VerificationDecision(
                agent_id=posterior.agent_id,
                agent_version=posterior.agent_version,
                tool_version=posterior.tool_version,
                task_category=task_category,
                risk_level=norm_risk,
                tier=TIER_SINGLE_VERIFIER,
                posterior=posterior,
                effective_panel_votes=lin.effective_independent_votes,
                requires_human_gate=False,
                policy_rule=policy_rule,
                reason=(
                    f"Moderate reliability (lower_95={posterior.lower_95:.3f}, "
                    f"CI width={posterior.ci_width:.3f}); single independent verifier suffices."
                ),
            )

        return VerificationDecision(
            agent_id=posterior.agent_id,
            agent_version=posterior.agent_version,
            tool_version=posterior.tool_version,
            task_category=task_category,
            risk_level=norm_risk,
            tier=TIER_CROSS_FAMILY,
            posterior=posterior,
            effective_panel_votes=lin.effective_independent_votes,
            requires_human_gate=False,
            policy_rule=policy_rule,
            reason=(
                f"Cold start or wide uncertainty (lower_95={posterior.lower_95:.3f}, "
                f"verified_n={posterior.verified_n}); cross-family audit required."
            ),
        )

    def audit(
        self,
        title: str = "Trust Issues — Reliability & Lineage Audit",
        forgetting_factor: float = 0.98,
    ) -> TrustAuditSummary:
        """Produce full dossier summary across all registered agent-task pairs."""
        pairs: set[tuple[str, str, str, str]] = set()
        for r in self._records:
            pairs.add((r.agent_id, r.agent_version, r.tool_version, r.task_category))

        posteriors = [
            self.score(aid, cat, av, tv, forgetting_factor=forgetting_factor)
            for (aid, av, tv, cat) in sorted(pairs)
        ]
        lin = self.lineage()

        decisions: list[VerificationDecision] = []
        seen_latest: set[tuple[str, str]] = set()
        for p in posteriors:
            latest = self._agent_latest_version.get(p.agent_id)
            if latest == (p.agent_version, p.tool_version) and (p.agent_id, p.task_category) not in seen_latest:
                seen_latest.add((p.agent_id, p.task_category))
                risk = RISK_HIGH if p.task_category == "statistical-claim" else RISK_LOW
                panel = (
                    ["fast-oracle", "gpt-clone-a", "gpt-clone-b"]
                    if p.agent_id == "fast-oracle" and p.task_category == "statistical-claim"
                    else [p.agent_id]
                )
                decisions.append(
                    self.recommend(
                        p.agent_id,
                        p.task_category,
                        risk_level=risk,
                        panel_agents=panel,
                        forgetting_factor=forgetting_factor,
                    )
                )

        warnings: list[str] = []
        if lin.clone_inflation_ratio >= 1.5:
            warnings.append(
                f"Clone inflation detected: {lin.raw_vote_count} raw agents collapse to "
                f"{lin.effective_independent_votes:.2f} effective independent votes."
            )
        for p in posteriors:
            if p.overconfidence_bias is not None and p.overconfidence_bias > 0.20:
                warnings.append(
                    f"Overconfident voice: {p.agent_id}@{p.agent_version} ({p.task_category}) "
                    f"overclaims by +{p.overconfidence_bias:.2f} (Brier={p.brier_score:.3f})."
                )
        if self._version_resets:
            warnings.append(
                f"{len(self._version_resets)} version-boundary reset(s) enforced; old trust was not inherited."
            )

        return TrustAuditSummary(
            title=title,
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            seed=self.seed,
            agents=tuple(self.agents),
            posteriors=tuple(posteriors),
            lineage=lin,
            decisions=tuple(decisions),
            version_resets=tuple(self._version_resets),
            warnings=tuple(warnings),
        )


def build_demo_fixture(seed: int = 42) -> TrustLedgerEngine:
    """Deterministic demo: fast uncalibrated oracle + correlated clones vs cautious local verifier."""
    rng = random.Random(seed)
    eng = TrustLedgerEngine(seed=seed)

    # Register fast-oracle v0.1, then bump to v0.2 (triggers version-boundary reset)
    eng.register(
        AgentSpec(
            agent_id="fast-oracle",
            agent_version="0.1",
            tool_version="1.0",
            base_family="frontier-gpt",
            data_lineage=("web-corpus-2025", "synth-code-v3"),
            prompt_lineage=("cot-confident-v1",),
            weight_hash="sha256:fo01",
        )
    )
    eng.register(
        AgentSpec(
            agent_id="fast-oracle",
            agent_version="0.2",
            tool_version="1.1",
            base_family="frontier-gpt",
            data_lineage=("web-corpus-2025", "synth-code-v3"),
            prompt_lineage=("cot-confident-v1",),
            weight_hash="sha256:fo02",
        )
    )
    # Two correlated clones sharing the same family + data + prompt lineage
    eng.register(
        AgentSpec(
            agent_id="gpt-clone-a",
            agent_version="1.0",
            tool_version="1.0",
            base_family="frontier-gpt",
            data_lineage=("web-corpus-2025", "synth-code-v3"),
            prompt_lineage=("cot-confident-v1",),
            weight_hash="sha256:ca10",
        )
    )
    eng.register(
        AgentSpec(
            agent_id="gpt-clone-b",
            agent_version="1.0",
            tool_version="1.0",
            base_family="frontier-gpt",
            data_lineage=("web-corpus-2025", "synth-code-v3"),
            prompt_lineage=("cot-confident-v2",),
            weight_hash="sha256:cb10",
        )
    )
    # Cautious independent local verifier
    eng.register(
        AgentSpec(
            agent_id="local-skeptic",
            agent_version="1.0",
            tool_version="2.0",
            base_family="qwen-local-ast",
            data_lineage=("curated-formal-proofs",),
            prompt_lineage=("skeptic-rubric-v1",),
            weight_hash="sha256:ls10",
        )
    )

    rec_idx = 0

    def add_rec(
        aid: str,
        av: str,
        tv: str,
        cat: str,
        conf: float,
        ver: bool,
        ev_type: str = EVIDENCE_VERIFIED,
        risk: str = RISK_MEDIUM,
    ) -> None:
        nonlocal rec_idx
        rec_idx += 1
        eng.record(
            OutcomeRecord(
                record_id=f"rec-{rec_idx:04d}",
                timestamp=f"2026-12-11T10:{rec_idx:02d}:00Z",
                agent_id=aid,
                agent_version=av,
                tool_version=tv,
                task_category=cat,
                claimed_confidence=round(conf, 3),
                verified=ver,
                evidence_type=ev_type,
                evidence_ref=f"ci://run/{rec_idx:04d}" if ev_type == EVIDENCE_VERIFIED else "",
                verifier_id="pytest-ast-oracle" if ev_type == EVIDENCE_VERIFIED else "",
                risk_level=risk,
            )
        )

    # fast-oracle v0.1 had decent code-fix history (should NOT leak to v0.2)
    for i in range(10):
        add_rec("fast-oracle", "0.1", "1.0", "code-fix", 0.92, i < 8, risk=RISK_LOW)

    # fast-oracle v0.2: overconfident on statistical-claim, only 4 verified + 4 self-reports
    for i in range(5):
        add_rec("fast-oracle", "0.2", "1.1", "statistical-claim", 0.94 + rng.uniform(-0.02, 0.02), i < 2, risk=RISK_HIGH)
    for _ in range(4):
        add_rec("fast-oracle", "0.2", "1.1", "statistical-claim", 0.97, True, ev_type=EVIDENCE_SELF_REPORT, risk=RISK_HIGH)
    for i in range(6):
        add_rec("fast-oracle", "0.2", "1.1", "code-fix", 0.91, i < 4, risk=RISK_LOW)

    # Correlated clones
    for i in range(4):
        add_rec("gpt-clone-a", "1.0", "1.0", "statistical-claim", 0.95, i < 2, risk=RISK_HIGH)
        add_rec("gpt-clone-b", "1.0", "1.0", "statistical-claim", 0.93, i < 2, risk=RISK_HIGH)

    # Cautious local-skeptic: well-calibrated and high-accuracy on code-fix & statistical-claim
    for i in range(25):
        add_rec("local-skeptic", "1.0", "2.0", "code-fix", 0.91 + rng.uniform(-0.02, 0.02), i < 24, risk=RISK_LOW)
    for i in range(12):
        add_rec("local-skeptic", "1.0", "2.0", "statistical-claim", 0.85 + rng.uniform(-0.03, 0.03), i < 10, risk=RISK_HIGH)

    return eng
