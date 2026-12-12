<p align="center">
  <img src="assets/logo.png" alt="Trust Issues mascot" width="220" />
</p>

<h1 align="center">Trust Issues</h1>

<p align="center"><em>Trust evidence, not confident voices.</em></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License" /></a>
  <a href="https://github.com/himanshu5trpth/trust-issues/releases"><img src="https://img.shields.io/badge/version-0.1.0-blue.svg" alt="Version 0.1.0" /></a>
  <a href="#platform-packages"><img src="https://img.shields.io/badge/platforms-Claude%20%7C%20Antigravity%20%7C%20Codex-10b981.svg" alt="Supported Platforms" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://github.com/himanshu5trpth/trust-issues/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
</p>

**Trust Issues** (`trust`) is a zero-dependency neurosymbolic reliability ledger, calibration engine, and verification router for AI agents and toolchains. It separates verified receipts from unverified self-reports, computes exact Beta credible intervals, resets trust across version boundaries, discounts correlated model clones via Jøsang provenance math, and routes high-risk claims to independent verification.

## Why it matters and who benefits

Confident language models often sound equally certain when they are right and when they are guessing. Worse, running three clones of the same base model and prompt template creates an illusion of consensus while actually counting one opinion three times.

- **Developers & agent builders**: Stop `v0.2` from silently inheriting `v0.1` trust after a model or tool upgrade. Route low-risk verified tasks to fast acceptance while locking critical or security-sensitive actions behind hard policy gates.
- **Researchers & statisticians**: Track Brier scores, Expected Calibration Error (ECE), overconfidence bias, and exact 95% Beta credible intervals instead of relying on raw accuracy averages.
- **Students & everyday users**: Inspect a clear dark-mode HTML **Interval & Lineage Trust Dossier** or terminal table showing which tools earned their keep and which ones are bluffing.

## How it works

<p align="center">
  <img src="assets/overview.png" alt="Trust Issues quick overview" width="100%" />
</p>

1. **Separate receipts from talk**: `register` and `record` log `(AgentVersion, ToolVersion, TaskCategory)` outcomes into a conservative `Beta(1.0, 2.0)` prior. Unverified self-reports never inflate verified Beta counts.
2. **Enforce version boundaries**: Bumping an agent or tool version triggers a clean reset so new releases earn their own evidence.
3. **Collapse clone votes**: `lineage` builds a provenance hypergraph over base model family, training data tags, and prompt templates, applying Jøsang correlation discounting so clones cannot double-count votes.
4. **Route by risk and interval**: `recommend` combines the lower 95% credible bound, effective sample size, Brier score, and hard policy rules to pick `AUTO_ACCEPT_LOW_RISK`, `SINGLE_VERIFIER`, `INDEPENDENT_CROSS_FAMILY_AUDIT`, or `HUMAN_GATE`.

## See it run

<p align="center">
  <img src="assets/demo.gif" alt="Trust Issues CLI and HTML Dossier walkthrough" width="100%" />
</p>

Full terminal output from the demo run is archived in [assets/demo-transcript.txt](assets/demo-transcript.txt).

## Platform packages

| Platform | Entry / Manifest | Command |
|---|---|---|
| **Claude Code** | `.claude-plugin/marketplace.json`, `.claude-plugin/plugin.json` | `/trust` |
| **Antigravity** | `.agents/plugins/marketplace.json`, `plugin.json`, `skills/trust/SKILL.md` | `/trust` |
| **ChatGPT / Codex** | `plugin.json`, `skills/trust/SKILL.md`, `trust mcp` | `trust` |
| **Local CLI / Python** | `trust` / `trust.cmd` / `python -m trust_issues` | `trust --help` |

## Installation

### Claude Code
```bash
claude plugin marketplace add himanshu5trpth/trust-issues
claude plugin install trust-issues@trust-issues-marketplace
```

### Antigravity
```bash
git clone https://github.com/himanshu5trpth/trust-issues.git ~/.gemini/plugins/trust-issues
```

### ChatGPT / Codex
Add the stdio MCP server in your Codex configuration (`trust install-host codex` prints the exact block):
```toml
[mcp_servers.trust-issues]
command = "trust"
args = ["mcp"]
```

### Local pip install (Python 3.11+, zero mandatory dependencies)
```bash
git clone https://github.com/himanshu5trpth/trust-issues.git
cd trust-issues
pip install -e .
```

### Direct ZIP download
Download the repository ZIP from GitHub, extract it, and run `./trust doctor` (POSIX) or `trust.cmd doctor` (Windows).

## Quick start

```bash
# Check environment and ledger health
trust doctor

# Run the built-in multi-agent demo (fast uncalibrated oracle + clones vs cautious local verifier)
trust demo

# Generate the dark-mode Interval & Lineage Trust Dossier
trust demo --format html --output dossier.html

# Inspect Jøsang clone correlation discounting
trust lineage --agents fast-oracle,gpt-clone-a,gpt-clone-b,local-skeptic

# Route a high-risk statistical claim
trust recommend --agent fast-oracle --task statistical-claim --risk high --panel fast-oracle,gpt-clone-a,gpt-clone-b
```

## Detailed workflow

<p align="center">
  <img src="assets/architecture.png" alt="Trust Issues full component architecture" width="100%" />
</p>

1. **Zone 1 (Inputs & Policy)**: Agent specs (`base_family`, `data_lineage`, `prompt_lineage`) and outcome records enter under a read-only default. `ActionIntent` binds every mutation target and payload with a SHA-256 digest, and `ensure_path_contained` prevents writes outside the workspace. Hard policy rules (`critical`, `high`, `security_sensitive`, `irreversible`) block `AUTO_ACCEPT_LOW_RISK` unconditionally.
2. **Zone 2 (Neurosymbolic Core)**: `engine.py` computes exact incomplete-beta quantiles (`betainc` via Lentz continued fractions + bisection), Brier scores, ECE, overconfidence bias, exponential forgetting weights for drift repair, and Jøsang correlation discounting `d_i = 1 / (1 + sum_{j != i} rho_ij)`.
3. **Zone 3 (Ledger & Export)**: `storage.py` persists registrations and outcomes in SQLite WAL mode (`trust_ledger.db`) and exports canonical JSON-LD (`TrustAuditDossier`) with a deterministic SHA-256 digest. `mcp_server.py` exposes all tools over stdio JSON-RPC 2.0.
4. **Zone 4 (Hosts & Deliverables)**: `cli.py` and `reports.py` render terminal tables, JSON, JSON-LD, Markdown, and the dark-mode interactive HTML **Interval & Lineage Trust Dossier**.

## Commands and options

Global flags: `--help`, `--version`, `--config`, `--db`, `--output`, `--format {text,json,jsonld,markdown,html}`, `--verbose`, `--quiet`, `--dry-run`, `--no-color`.

Subcommands:
- `doctor`: Verify Python runtime, stdlib-only core, and SQLite ledger status.
- `demo`: Run the deterministic multi-agent fixture (`--seed`).
- `inspect`: Inspect registered agent versions, record counts, and version resets.
- `register`: Register an `(AgentVersion, ToolVersion)` with upstream lineage tags.
- `load`: Load YAML/JSON model-card and tool-digest manifests (files or a registry directory) into `AgentProfile` records. Declared weight/tool SHA-256 hashes are validated, and a changed hash triggers the same cold-start Beta prior reset as a version bump.
- `record`: Log a `verified` outcome or `self_report` into the ledger.
- `score`: Compute exact Beta 95% credible intervals, Brier score, and ECE.
- `lineage`: Build the provenance hypergraph and compute Jøsang clone discounts.
- `calibrate`: Evaluate confidence vs reality with exponential forgetting (`--decay`).
- `recommend`: Route a task claim to one of the four verification tiers.
- `audit`: Produce a full reliability, lineage, and routing audit.
- `verify`: Verify `ActionIntent` and JSON-LD dossier SHA-256 integrity.
- `export`: Export the full ledger in `json`, `jsonld`, `markdown`, or `html`.
- `mcp`: Launch the stdio MCP 2026 JSON-RPC 2.0 server.
- `install-host {claude,antigravity,codex}`: Print host integration configuration.

## Testing

```bash
python -m unittest discover -s tests -v
```

## License

MIT License (c) 2026 Himanshu Tripathi. See [LICENSE](LICENSE).
