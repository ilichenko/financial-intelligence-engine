"""Install and run the daily macOS LaunchAgent report backup."""

import os
import plistlib
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
LABEL = "com.fie.reports-backup"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG_DIR = Path.home() / "Library" / "Logs"


def install() -> None:
    python = PROJECT_DIR / ".venv" / "bin" / "python"
    if not python.is_file():
        raise SystemExit(
            "Project .venv is missing. Create it and install project dependencies first."
        )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    configuration = {
        "Label": LABEL,
        "ProgramArguments": [str(python), str(PROJECT_DIR / "scripts" / "backup_reports.py")],
        "WorkingDirectory": str(PROJECT_DIR),
        "StartCalendarInterval": {"Hour": 2, "Minute": 15},
        "RunAtLoad": False,
        "KeepAlive": False,
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "PYTHONUNBUFFERED": "1",
        },
        "StandardOutPath": str(LOG_DIR / "fie-backup.log"),
        "StandardErrorPath": str(LOG_DIR / "fie-backup-error.log"),
    }
    with PLIST_PATH.open("wb") as plist_file:
        plistlib.dump(configuration, plist_file)
    PLIST_PATH.chmod(0o600)

    domain = f"gui/{os.getuid()}"
    subprocess.run(
        ["/bin/launchctl", "bootout", domain, str(PLIST_PATH)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    subprocess.run(["/bin/launchctl", "bootstrap", domain, str(PLIST_PATH)], check=True)
    subprocess.run(["/bin/launchctl", "kickstart", "-k", f"{domain}/{LABEL}"], check=True)
    print(f"Installed {PLIST_PATH}; backups run daily at 02:15 and one is running now.")


if __name__ == "__main__":
    try:
        install()
    except subprocess.CalledProcessError as error:
        print(f"Could not install the backup schedule: {error}", file=sys.stderr)
        raise SystemExit(error.returncode) from error
