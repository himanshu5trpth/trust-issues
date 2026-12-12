"""Terminal, JSON, JSON-LD, Markdown, and dark-mode HTML Dossier formatters."""

from __future__ import annotations

import html
import json
from typing import Any

from .models import (
    TIER_AUTO_ACCEPT,
    TIER_CROSS_FAMILY,
    TIER_HUMAN_GATE,
    TIER_SINGLE_VERIFIER,
    TrustAuditSummary,
)
from .storage import to_jsonld


def _c(text: str, code: str, use_color: bool) -> str:
    if not use_color:
        return text
    return f"\033[{code}m{text}\033[0m"


def _tier_badge(tier: str, use_color: bool) -> str:
    if tier == TIER_AUTO_ACCEPT:
        return _c(tier, "32;1", use_color)
    if tier == TIER_SINGLE_VERIFIER:
        return _c(tier, "36;1", use_color)
    if tier == TIER_CROSS_FAMILY:
        return _c(tier, "33;1", use_color)
    return _c(tier, "31;1", use_color)


def format_text(summary: TrustAuditSummary, use_color: bool = True, verbose: bool = False) -> str:
    lines: list[str] = []
    lines.append(_c(f"=== {summary.title} ===", "1;33", use_color))
    lines.append(f"Generated: {summary.generated_at} | Seed: {summary.seed} | Agents: {len(summary.agents)}")
    lines.append("")

    if summary.warnings:
        lines.append(_c("Skeptical Alerts:", "1;31", use_color))
        for w in summary.warnings:
            lines.append(f"  ! {w}")
        lines.append("")

    lines.append(_c("1. Beta Reliability & Calibration Ledger", "1;36", use_color))
    header = (
        f"{'Agent@Ver':<22} {'Task':<18} {'Mean':>6} {'95% CI':<17} "
        f"{'Ver/Self':>8} {'Brier':>7} {'Bias':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for p in summary.posteriors:
        av = f"{p.agent_id}@{p.agent_version}"
        ci = f"[{p.lower_95:.3f}, {p.upper_95:.3f}]"
        vs = f"{p.verified_n}/{p.self_report_n}"
        brier = f"{p.brier_score:.3f}" if p.brier_score is not None else "  n/a"
        bias = f"{p.overconfidence_bias:+.3f}" if p.overconfidence_bias is not None else "  n/a"
        lines.append(f"{av:<22} {p.task_category:<18} {p.mean:>6.3f} {ci:<17} {vs:>8} {brier:>7} {bias:>7}")

    lines.append("")
    lines.append(_c("2. Source Family Tree & Jøsang Correlation Discounting", "1;36", use_color))
    lin = summary.lineage
    lines.append(
        f"Raw panel votes: {lin.raw_vote_count} -> Effective independent votes: "
        f"{lin.effective_independent_votes:.2f} (clone inflation: {lin.clone_inflation_ratio:.2f}x)"
    )
    for cl in lin.clusters:
        members = ", ".join(cl.members)
        ancestors = ", ".join(cl.shared_ancestors)
        lines.append(
            f"  - {cl.cluster_id}: [{members}] | raw={cl.raw_votes}, eff={cl.effective_independent_votes:.2f}, "
            f"discount={cl.josang_discount_factor:.2f}"
        )
        if verbose:
            lines.append(f"      shared ancestors: {ancestors}")

    lines.append("")
    lines.append(_c("3. Risk-Weighted Verification Routing", "1;36", use_color))
    for d in summary.decisions:
        badge = _tier_badge(d.tier, use_color)
        lines.append(
            f"  * {d.agent_id}@{d.agent_version} [{d.task_category} | risk={d.risk_level}] -> {badge}"
        )
        lines.append(f"      rule={d.policy_rule} | {d.reason}")

    if summary.version_resets:
        lines.append("")
        lines.append(_c("4. Version-Boundary Resets", "1;35", use_color))
        for vr in summary.version_resets:
            lines.append(
                f"  - {vr['agent_id']}: {vr['from_agent_version']}#{vr['from_tool_version']} "
                f"-> {vr['to_agent_version']}#{vr['to_tool_version']} ({vr['reason']})"
            )

    return "\n".join(lines)


def format_markdown(summary: TrustAuditSummary) -> str:
    lines: list[str] = [f"# {summary.title}", ""]
    lines.append(f"- **Generated**: `{summary.generated_at}`")
    lines.append(f"- **Raw Votes -> Effective Independent Votes**: `{summary.lineage.raw_vote_count}` -> `{summary.lineage.effective_independent_votes:.2f}` (`{summary.lineage.clone_inflation_ratio:.2f}x` inflation)")
    lines.append("")

    if summary.warnings:
        lines.append("## Skeptical Alerts")
        for w in summary.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## Beta Reliability & Calibration")
    lines.append("| Agent | Version | Task | Mean | 95% CI | Verified / Self-Report | Brier | Overconfidence |")
    lines.append("|---|---|---|---:|---|---:|---:|---:|")
    for p in summary.posteriors:
        brier = f"{p.brier_score:.3f}" if p.brier_score is not None else "n/a"
        bias = f"{p.overconfidence_bias:+.3f}" if p.overconfidence_bias is not None else "n/a"
        lines.append(
            f"| `{p.agent_id}` | `{p.agent_version}` | `{p.task_category}` | {p.mean:.3f} | "
            f"[{p.lower_95:.3f}, {p.upper_95:.3f}] | {p.verified_n} / {p.self_report_n} | {brier} | {bias} |"
        )
    lines.append("")

    lines.append("## Verification Routing Decisions")
    lines.append("| Agent | Task | Risk | Tier | Policy Rule | Reason |")
    lines.append("|---|---|---|---|---|---|")
    for d in summary.decisions:
        lines.append(
            f"| `{d.agent_id}@{d.agent_version}` | `{d.task_category}` | `{d.risk_level}` | "
            f"**{d.tier}** | `{d.policy_rule}` | {d.reason} |"
        )
    lines.append("")
    return "\n".join(lines)


def format_html(summary: TrustAuditSummary) -> str:
    """Dark-mode interactive HTML Interval & Lineage Trust Dossier."""
    lin = summary.lineage
    tier_colors = {
        TIER_AUTO_ACCEPT: "#34d399",
        TIER_SINGLE_VERIFIER: "#38bdf8",
        TIER_CROSS_FAMILY: "#fbbf24",
        TIER_HUMAN_GATE: "#f87171",
    }

    posterior_rows = []
    for p in summary.posteriors:
        left_pct = round(p.lower_95 * 100, 1)
        width_pct = round(max(1.0, (p.upper_95 - p.lower_95) * 100), 1)
        mean_pct = round(p.mean * 100, 1)
        brier = f"{p.brier_score:.3f}" if p.brier_score is not None else "n/a"
        bias = f"{p.overconfidence_bias:+.3f}" if p.overconfidence_bias is not None else "n/a"
        posterior_rows.append(
            f"""
            <tr>
              <td><strong>{html.escape(p.agent_id)}</strong> <span class="muted">v{html.escape(p.agent_version)}</span></td>
              <td><code>{html.escape(p.task_category)}</code></td>
              <td>{p.mean:.3f}</td>
              <td>
                <div class="ci-track" title="95% CI [{p.lower_95:.3f}, {p.upper_95:.3f}]">
                  <div class="ci-bar" style="left:{left_pct}%;width:{width_pct}%"></div>
                  <div class="ci-mean" style="left:{mean_pct}%"></div>
                </div>
                <span class="muted small">[{p.lower_95:.3f}, {p.upper_95:.3f}]</span>
              </td>
              <td>{p.verified_n} / <span class="warn">{p.self_report_n}</span></td>
              <td>{brier}</td>
              <td>{bias}</td>
            </tr>
            """
        )

    cluster_cards = []
    for cl in lin.clusters:
        members_html = " ".join(f"<span class='chip'>{html.escape(m)}</span>" for m in cl.members)
        ancestors_html = html.escape(", ".join(cl.shared_ancestors))
        cluster_cards.append(
            f"""
            <div class="card">
              <div class="card-title">{html.escape(cl.cluster_id)} &middot; {cl.raw_votes} raw &rarr; {cl.effective_independent_votes:.2f} effective</div>
              <div class="chips">{members_html}</div>
              <div class="muted small">J&oslash;sang discount: <strong>{cl.josang_discount_factor:.2f}</strong> &middot; Shared: {ancestors_html}</div>
            </div>
            """
        )

    decision_rows = []
    for d in summary.decisions:
        color = tier_colors.get(d.tier, "#e2e8f0")
        decision_rows.append(
            f"""
            <tr>
              <td><strong>{html.escape(d.agent_id)}</strong>@{html.escape(d.agent_version)}</td>
              <td><code>{html.escape(d.task_category)}</code></td>
              <td><span class="risk risk-{html.escape(d.risk_level)}">{html.escape(d.risk_level)}</span></td>
              <td><span class="tier" style="color:{color};border-color:{color}">{html.escape(d.tier)}</span></td>
              <td><code>{html.escape(d.policy_rule)}</code></td>
              <td>{html.escape(d.reason)}</td>
            </tr>
            """
        )

    alerts_html = "".join(f"<li>{html.escape(w)}</li>" for w in summary.warnings)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(summary.title)}</title>
  <style>
    :root {{
      --bg: #0b1116;
      --panel: #121b22;
      --border: #23323d;
      --text: #e6edf3;
      --muted: #8b9bb0;
      --accent: #eab308;
      --green: #34d399;
      --warn: #fbbf24;
      --danger: #f87171;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 28px;
      background: radial-gradient(circle at top right, #16242f, var(--bg) 55%);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 22px; }}
    h1 {{ margin: 0; font-size: 1.65rem; color: var(--accent); letter-spacing: -0.02em; }}
    .tagline {{ color: var(--muted); font-style: italic; margin-top: 4px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}
    .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
    .kpi-label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; }}
    .alerts {{ background: rgba(248, 113, 113, 0.08); border: 1px solid rgba(248, 113, 113, 0.35); border-radius: 10px; padding: 12px 18px; margin-bottom: 22px; }}
    .alerts h2 {{ margin: 0 0 6px 0; font-size: 0.95rem; color: var(--danger); }}
    .alerts ul {{ margin: 0; padding-left: 18px; font-size: 0.9rem; }}
    section {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }}
    h2 {{ margin: 0 0 14px 0; font-size: 1.08rem; color: #f8fafc; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); vertical-align: middle; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }}
    .ci-track {{ position: relative; width: 150px; height: 10px; background: #1e293b; border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 8px; }}
    .ci-bar {{ position: absolute; top: 0; bottom: 0; background: linear-gradient(90deg, #38bdf8, #34d399); border-radius: 99px; opacity: 0.85; }}
    .ci-mean {{ position: absolute; top: -1px; bottom: -1px; width: 2px; background: #fef08a; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
    .card {{ background: #0f171e; border: 1px solid var(--border); border-radius: 8px; padding: 12px; }}
    .card-title {{ font-weight: 600; margin-bottom: 8px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
    .chip {{ background: #1e293b; border: 1px solid #334155; padding: 2px 8px; border-radius: 99px; font-size: 0.8rem; }}
    .tier {{ border: 1px solid; border-radius: 6px; padding: 2px 8px; font-size: 0.78rem; font-weight: 700; white-space: nowrap; }}
    .risk {{ font-size: 0.78rem; font-weight: 600; text-transform: uppercase; }}
    .risk-high, .risk-critical {{ color: var(--danger); }}
    .risk-medium {{ color: var(--warn); }}
    .risk-low {{ color: var(--green); }}
    .muted {{ color: var(--muted); }}
    .small {{ font-size: 0.8rem; }}
    .warn {{ color: var(--warn); }}
    code {{ background: #1e293b; padding: 1px 5px; border-radius: 4px; font-size: 0.84em; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Trust Issues &mdash; Interval &amp; Lineage Trust Dossier</h1>
        <div class="tagline">Trust evidence, not confident voices.</div>
      </div>
      <div class="muted small">Generated {html.escape(summary.generated_at)} &middot; Seed {summary.seed}</div>
    </header>

    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Registered Versions</div><div class="kpi-val">{len(summary.agents)}</div></div>
      <div class="kpi"><div class="kpi-label">Raw Panel Votes</div><div class="kpi-val">{lin.raw_vote_count}</div></div>
      <div class="kpi"><div class="kpi-label">Effective Independent Votes</div><div class="kpi-val" style="color:var(--warn)">{lin.effective_independent_votes:.2f}</div></div>
      <div class="kpi"><div class="kpi-label">Version Boundary Resets</div><div class="kpi-val" style="color:var(--green)">{len(summary.version_resets)}</div></div>
    </div>

    <div class="alerts">
      <h2>Skeptical Alerts</h2>
      <ul>{alerts_html}</ul>
    </div>

    <section>
      <h2>1. Exact Beta Credible Intervals &amp; Calibration</h2>
      <table>
        <thead>
          <tr><th>Agent</th><th>Task</th><th>Mean</th><th>95% Credible Interval</th><th>Verified / Self</th><th>Brier</th><th>Overconfidence</th></tr>
        </thead>
        <tbody>{''.join(posterior_rows)}</tbody>
      </table>
    </section>

    <section>
      <h2>2. Provenance Hypergraph &amp; J&oslash;sang Correlation Discounting</h2>
      <div class="cards">{''.join(cluster_cards)}</div>
    </section>

    <section>
      <h2>3. Risk-Weighted Verification Routing</h2>
      <table>
        <thead>
          <tr><th>Agent</th><th>Task</th><th>Risk</th><th>Verification Tier</th><th>Policy Rule</th><th>Rationale</th></tr>
        </thead>
        <tbody>{''.join(decision_rows)}</tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""


def render_summary(
    summary: TrustAuditSummary,
    fmt: str = "text",
    use_color: bool = True,
    verbose: bool = False,
) -> str:
    fmt = fmt.lower().strip()
    if fmt == "json":
        return json.dumps(summary.to_dict(), indent=2)
    if fmt == "jsonld":
        return json.dumps(to_jsonld(summary), indent=2)
    if fmt == "markdown":
        return format_markdown(summary)
    if fmt == "html":
        return format_html(summary)
    return format_text(summary, use_color=use_color, verbose=verbose)
