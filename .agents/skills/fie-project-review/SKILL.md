---
name: fie-project-review
description: Audit or simplify the Financial Intelligence Engine across architecture, repository layout, security boundaries, unused code, Python quality and integration tests. Use for whole-project reviews and milestone readiness checks.
---

# Review the Financial Intelligence Engine

Start in the directory containing pyproject.toml. Establish the baseline with Git status including untracked files. When Git has no snapshot, make a private temporary copy of source and tests before cleanup. Exclude credentials, report data, databases and virtual environments.

1. Map web, MCP and CLI entry points. Trace PDF intake, persistence, retrieval, generation, verification, comparison and rendering. Check one accepted answer and one abstention. Compare API fields with browser and MCP consumers. Check schema compatibility for saved reports.
2. Keep HTTP parsing, authentication and error mapping at the edge. Services own research and arithmetic. Flag business logic in routes, evaluation code importing HTTP internals, cycles, hidden configuration reads and duplicated extraction. Trace model outages, invalid PDFs, URL restrictions, credentials, deletion and backup behavior.
3. Inventory package data, static assets, dependencies, migrations, tests, scripts, skills and evaluation inputs. Check dynamic registrations, documentation, package metadata and external entry points before classifying a file as dead. Distinguish frozen labels from their one-time generators. For authorized cleanup, remove proven redundancy, preserve distinct assertions and keep a recoverable copy of untracked sources. Protect original reports, credentials, backups and benchmark history.
4. Apply [Python engineering checks](../python-engineering-quality/SKILL.md) and [integration checks](../fie-integration/SKILL.md). Review browser scripts with Node syntax checks. For UI changes, exercise the affected path in a browser. For comparison changes run both datasets listed in README, recording value accuracy, differences and abstentions separately. Keep gold labels fixed during a run.
5. Review the final change set against the baseline. Explain findings by impact, changes, removed behavior, test counts, branch coverage, failures, skipped integrations and remaining risks. Distinguish local fixtures, disposable database checks, external model runs and historical data.
