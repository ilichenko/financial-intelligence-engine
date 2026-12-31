"""Run FIE checks on a disposable Unix-socket-only PostgreSQL cluster."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import psycopg
from psycopg.conninfo import make_conninfo


def main() -> None:
    """Bootstrap pgvector as admin and run application code as a restricted role."""
    root = Path(__file__).resolve().parents[4]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    for key in ("OPENAI_API_KEY", "LOCAL_API_KEY", "APP_PASSWORD", "SEC_USER_AGENT"):
        env.pop(key, None)
    env.update(PYTHON_DOTENV_DISABLED="1", AI_PROVIDER="extractive", RETRIEVAL_PROVIDER="bm25")
    with TemporaryDirectory(prefix="fie-", dir="/tmp") as work:
        data = str(Path(work) / "cluster")
        subprocess.run(
            ["initdb", "-D", data, "-U", "postgres", "-A", "trust", "-E", "UTF8", "--no-locale"],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        ctl = ["pg_ctl", "-D", data, "-w"]
        subprocess.run(
            [*ctl, "-o", f"-k {work} -h ''", "start"],
            check=True,
            env=env,
        )
        try:
            admin = make_conninfo(host=work, dbname="postgres", user="postgres", port=5432)
            with psycopg.connect(admin, autocommit=True) as conn:
                conn.execute("CREATE EXTENSION vector")
                conn.execute("CREATE ROLE fie_test LOGIN")
                conn.execute("GRANT CREATE ON DATABASE postgres TO fie_test")
            url = make_conninfo(admin, user="fie_test")
            env.update(DATABASE_URL=url, TEST_DATABASE_URL=url)
            for _ in range(2):
                subprocess.run(
                    [sys.executable, "database/migrate.py"], cwd=root, env=env, check=True
                )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--cov=app",
                    "--cov-branch",
                    "--cov-report=term-missing:skip-covered",
                ],
                cwd=root,
                env=env,
                check=True,
            )
        finally:
            subprocess.run([*ctl, "-m", "fast", "stop"], check=True, env=env)


if __name__ == "__main__":
    main()
