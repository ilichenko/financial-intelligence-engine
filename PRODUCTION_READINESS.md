# Before using this app beyond localhost

This project remains a single-user local prototype. PostgreSQL persistence and a test restore are in place, but the app is not ready to be exposed on a network.

## In place

- HTTP Basic authentication on the UI and API routes, including API docs. Requests fail closed if credentials are missing. Staging and production also validate database and credential settings at startup.
- Responses disable browser caching and set a Content Security Policy, anti-framing, MIME-sniffing, and referrer protections.
- Database role is intended for app use, and scheduled local backups retain seven archives.
- Upload size and page limits; direct PDF imports reject private hosts, but the resolved address is not pinned for the HTTP connection.
- Request traces, aggregate process metrics, bounded PostgreSQL background jobs and CI test configuration.
- Dockerfile and syntax-validated Terraform configuration. Cloud deployment and the live Vertex AI adapter remain unverified.

## Required before network exposure

1. Choose a hosting environment and domain; keep the app bound to localhost behind a TLS reverse proxy or managed HTTPS service.
2. Replace the shared Basic Auth password with individual identities and per-user report authorization.
3. Pin or allowlist outbound fetch destinations so URL imports cannot be used for server-side request forgery.
4. Put encrypted backups on a separate device or storage account, define retention, and schedule periodic restore drills.
5. Decide how report data, database files, logs, model requests, and secrets are encrypted, retained, and deleted.
6. Add request limits, operational monitoring, and an incident/recovery process before inviting other users.

Keep the portfolio demo bound to localhost. A network deployment requires TLS, multi-user access control, per-report permissions, off-device backups and production monitoring.
