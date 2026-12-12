# Worked Examples — Trust Issues

## Example 1: Self-Report Overconfidence vs Cold Start
- **Input**: `bragger@1.0` claims `0.99` confidence on 5 `self_report` tasks with zero `verified` receipts.
- **Output**:
  - `Beta(1.0, 2.0)` -> `mean = 0.333`, `95% CI = [0.008, 0.842]`, `verified_n = 0`, `self_report_n = 5`.
  - Routing: `INDEPENDENT_CROSS_FAMILY_AUDIT` (`UNVERIFIED_SELF_REPORT_ONLY`).

## Example 2: Correlated Clone Collapse (Jøsang Discounting)
- **Input**: `fast-oracle`, `gpt-clone-a`, and `gpt-clone-b` all share `frontier-gpt` + `web-corpus-2025` + `synth-code-v3`.
- **Output**:
  - `raw_vote_count = 3`
  - `effective_independent_votes = 1.22` (`clone_inflation_ratio = 2.46x`)
  - Routing: `INDEPENDENT_CROSS_FAMILY_AUDIT` (`CLONE_CORRELATION_COLLAPSE`).

## Example 3: Hard Policy Override
- **Input**: `local-skeptic@1.0` has `24/25` verified `code-fix` passes (`lower_95 = 0.752`), but task is tagged `critical` or `security_sensitive`.
- **Output**:
  - `AUTO_ACCEPT_LOW_RISK` is blocked.
  - Routes to `HUMAN_GATE` (`HARD_POLICY_CRITICAL_RISK`) or `INDEPENDENT_CROSS_FAMILY_AUDIT`.
