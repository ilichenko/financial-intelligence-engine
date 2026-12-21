"""Apply numbered SQL migrations in order, or baseline the existing schema."""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

MIGRATIONS_DIR = Path(__file__).parent


def migrate() -> None:
    """Apply outstanding schema changes to the configured report database."""
    load_dotenv()
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit("Set DATABASE_URL in .env before running migrations.")

    migrations = sorted(MIGRATIONS_DIR.glob("[0-9][0-9][0-9]_*.sql"))
    with psycopg.connect(database_url) as connection:
        connection.execute("CREATE SCHEMA IF NOT EXISTS fie")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS fie.schema_migrations (
                   version TEXT PRIMARY KEY,
                   filename TEXT NOT NULL,
                   applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
               )"""
        )
        connection.commit()

        applied = {
            row[0] for row in connection.execute("SELECT version FROM fie.schema_migrations")
        }
        if not applied:
            existing_tables = connection.execute(
                "SELECT to_regclass('fie.reports'), to_regclass('fie.report_pages')"
            ).fetchone()
            if existing_tables is None:
                raise RuntimeError("Could not inspect the existing report schema.")
            if all(existing_tables):
                initial = next((path for path in migrations if path.name.startswith("001_")), None)
                if initial is None:
                    raise SystemExit("Existing schema found, but migration 001 is missing.")
                connection.execute(
                    "INSERT INTO fie.schema_migrations (version, filename) VALUES (%s, %s)",
                    (initial.stem.split("_", 1)[0], initial.name),
                )
                connection.commit()
                applied.add(initial.stem.split("_", 1)[0])
            elif any(existing_tables):
                raise SystemExit(
                    "The report schema is incomplete. Back up the database and inspect it before migrating."
                )

        for migration in migrations:
            version = migration.stem.split("_", 1)[0]
            if version in applied:
                continue
            with connection.transaction():
                connection.execute(migration.read_text())
                connection.execute(
                    "INSERT INTO fie.schema_migrations (version, filename) VALUES (%s, %s)",
                    (version, migration.name),
                )
            print(f"Applied {migration.name}")

    if not migrations:
        print("No SQL migrations found.")
    elif all(path.stem.split("_", 1)[0] in applied for path in migrations):
        print("Database schema is up to date.")


if __name__ == "__main__":
    migrate()
