"""Back up PostgreSQL report data and locally stored original PDFs."""

import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values
from psycopg.conninfo import conninfo_to_dict

PROJECT_DIR = Path(__file__).resolve().parents[1]
UPLOADS_DIR = PROJECT_DIR / "uploads"
BACKUP_DIR = (
    Path.home() / "Library" / "Application Support" / "Financial Intelligence Engine" / "Backups"
)
BACKUP_LIMIT = 7


def backup() -> Path:
    file_settings = dotenv_values(PROJECT_DIR / ".env")
    database_url = os.getenv("DATABASE_URL") or file_settings.get("DATABASE_URL")
    if not database_url:
        raise SystemExit("DATABASE_URL is missing from .env; no backup was created.")
    pg_dump = shutil.which("pg_dump")
    if not pg_dump:
        raise SystemExit("pg_dump was not found. Add PostgreSQL's bin directory to PATH.")

    configured_uploads = os.getenv("REPORT_UPLOAD_DIR") or file_settings.get("REPORT_UPLOAD_DIR")
    uploads_dir = Path(configured_uploads or UPLOADS_DIR)
    if configured_uploads and not uploads_dir.is_dir():
        raise SystemExit("The configured report directory is unavailable; no backup was created.")

    BACKUP_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
    BACKUP_DIR.chmod(0o700)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = BACKUP_DIR / f"fie-backup-{timestamp}.tar"
    temporary_dir = Path(tempfile.mkdtemp(prefix=".fie-backup-", dir=BACKUP_DIR))
    try:
        dump_path = temporary_dir / "database.dump"
        pg_env = os.environ.copy()
        connection = conninfo_to_dict(database_url)
        pg_variables = {
            "host": "PGHOST",
            "port": "PGPORT",
            "dbname": "PGDATABASE",
            "user": "PGUSER",
            "password": "PGPASSWORD",
            "sslmode": "PGSSLMODE",
            "sslcert": "PGSSLCERT",
            "sslkey": "PGSSLKEY",
            "sslrootcert": "PGSSLROOTCERT",
        }
        for key, variable in pg_variables.items():
            if connection.get(key) is not None:
                pg_env[variable] = str(connection[key])
        subprocess.run(
            [pg_dump, "--format=custom", "--file", str(dump_path)],
            env=pg_env,
            check=True,
        )

        with tarfile.open(temporary_dir / "archive.tar", "w") as archive:
            archive.add(dump_path, arcname="database.dump")
            if uploads_dir.is_dir():
                archive.add(uploads_dir, arcname="uploads")
            manifest = json.dumps(
                {"created_at_utc": timestamp, "contains": ["PostgreSQL dump", "uploads/ PDFs"]},
                indent=2,
            ).encode()
            info = tarfile.TarInfo("manifest.json")
            info.size = len(manifest)
            archive.addfile(info, io.BytesIO(manifest))

        os.replace(temporary_dir / "archive.tar", destination)
        destination.chmod(0o600)
        old_backups = sorted(BACKUP_DIR.glob("fie-backup-*.tar"), reverse=True)
        for old_backup in old_backups[BACKUP_LIMIT:]:
            old_backup.unlink()
        return destination
    finally:
        shutil.rmtree(temporary_dir, ignore_errors=True)


if __name__ == "__main__":
    print(backup())
