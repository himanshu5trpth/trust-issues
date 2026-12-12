---
name: trust
description: "Trust evidence, not confident voices. Calibrate agent and tool reliability with exact Beta credible intervals, version-boundary resets, Jøsang lineage correlation discounting, and risk-weighted verification routing."
---

# Trust Issues (`/trust`)

> *I do not care how confident the model sounds; show me the receipt.*

Use **Trust Issues** whenever you need to decide whether an AI agent, model version, or multi-agent voting panel actually deserves trust on a specific task category and risk tier.

## Core Capabilities

1. **Trust Ledger & Cold Start (`register`, `record`)**: Tracks `(AgentVersion, ToolVersion, TaskCategory)` verified outcomes strictly separated from unverified self-reports, initialized with conservative `Beta(1.0, 2.0)` priors.
2. **Confidence vs Reality (`score`, `calibrate`)**: Computes exact Beta 95% credible intervals, Brier scores, Expected Calibration Error (ECE), overconfidence bias, and version-boundary resets so `v0.2` never silently inherits `v0.1` trust.
3. **Source Family Tree (`lineage`)**: Builds a provenance hypergraph over `(base_family, data_lineage, prompt_lineage)` and applies Jøsang correlation discounting so correlated clones cannot double-count votes.
4. **Trust But Verify (`recommend`, `audit`)**: Routes claims to `AUTO_ACCEPT_LOW_RISK` (never bypassing hard policy), `SINGLE_VERIFIER`, `INDEPENDENT_CROSS_FAMILY_AUDIT`, or `HUMAN_GATE`.

## Quick Commands

- CLI: `trust demo --format html --output dossier.html`
- Slash command: `/trust`
- MCP server: `trust mcp`

## References & Helpers

- `references/worked_examples.md`: Worked input/output pairs for cold start, clone collapse, and version resets.
- `references/sample_panel.json`: Ready-to-use agent panel fixture.
- `assets/policy_matrix.json`: Risk-weighted verification routing thresholds.
- `scripts/run_trust.py`: Zero-dependency helper to invoke the local CLI or MCP server.
