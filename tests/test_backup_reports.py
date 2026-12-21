import tarfile
from pathlib import Path

from scripts import backup_reports


def test_backup_contains_database_and_pdfs_and_keeps_seven_archives(monkeypatch, tmp_path) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / ".env").write_text("DATABASE_URL=postgresql://test-user@localhost/test-db\n")
    uploads = project_dir / "uploads"
    uploads.mkdir()
    (uploads / "annual-report.pdf").write_bytes(b"test PDF bytes")
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    for day in range(1, 10):
        (backup_dir / f"fie-backup-202611{day:02d}T000000000000Z.tar").write_bytes(b"old")

    monkeypatch.setattr(backup_reports, "PROJECT_DIR", project_dir)
    monkeypatch.setattr(backup_reports, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(backup_reports, "BACKUP_DIR", backup_dir)
    monkeypatch.setattr(backup_reports.shutil, "which", lambda _: "/fake/pg_dump")

    def fake_pg_dump(arguments, env, check):
        dump_path = arguments[arguments.index("--file") + 1]
        (tmp_path / "pg-env.txt").write_text(f"{env['PGDATABASE']} {env['PGHOST']} {env['PGUSER']}")
        Path(dump_path).write_bytes(b"test database dump")

    monkeypatch.setattr(backup_reports.subprocess, "run", fake_pg_dump)
    archive_path = backup_reports.backup()

    with tarfile.open(archive_path) as archive:
        assert {"database.dump", "uploads/annual-report.pdf", "manifest.json"} <= set(
            archive.getnames()
        )
    assert (tmp_path / "pg-env.txt").read_text() == "test-db localhost test-user"
    assert len(list(backup_dir.glob("fie-backup-*.tar"))) == 7
    assert archive_path.stat().st_mode & 0o777 == 0o600
