# Portfolio verification

The portfolio version was checked in the local development workspace and in a
separate copy containing only the candidate repository files. A temporary
PostgreSQL database was created and all three migrations applied. The user's
existing report database was outside the test environment.

| Environment | Passed | Skipped | Branch-enabled coverage |
|---|---:|---:|---:|
| Full local corpus, isolated PostgreSQL, Python 3.14 | 408 | 0 | 87.29% |
| Clean checkout, PostgreSQL, fresh Python 3.13 environment | 388 | 20 | 86.35% |
| Clean checkout, in-memory storage, fresh Python 3.13 environment | 384 | 24 | 85.82% |

The 20 corpus checks use local annual-report PDFs or historical full-text
evaluation datasets. Four additional database integration checks are skipped
without a test database. The 85% coverage threshold was retained. The clean
Python 3.13 installation used the published package metadata and development
extra. Dependency consistency, Ruff lint and formatting, Mypy, JavaScript
syntax and Terraform validation passed.

The integration suite exercised PDF persistence, report deletion, pgvector
search and deletion, background job deduplication and worker execution,
checkpointed review recovery and the final approved research record.

The [synthetic example](../../examples/northstar-annual-report.pdf) was uploaded
through the browser, and the financial result, evidence and audit tabs were
checked in Chrome. The [workspace screenshot](../../examples/workspace-preview.png)
shows the actual result. The demo required no inference API or database.

Financial regression fixes retain the statement's per-share section when
extracting metrics and calculating profitability, distinguish explicit currency
codes and scales, and include gross profit in the gross-margin analysis.
Model-free agent requests use a bounded report tool without a model call.
Re-extracting the local Qualcomm FY 2025 filing confirmed net income of
$5,541 million versus $10,142 million in FY 2024. The nearby per-share amounts
no longer create a false total-income conflict.

The GitHub workflow includes tests and a container smoke check. Execution on
GitHub, a Docker runtime test on this Mac, live Vertex inference, cloud
deployment and enterprise identity/authorization remain outside the verified
portfolio scope.
