"""Process queued reconciliation jobs with bounded retries."""

import argparse
import logging
import os
import time

from dotenv import load_dotenv

from app.services.reconciliation_jobs import run_one


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    url = os.getenv("DATABASE_URL")
    if not url:
        raise SystemExit("Set DATABASE_URL.")
    while True:
        try:
            worked = run_one(url)
        except Exception as exc:
            # Database errors can contain connection details.
            logging.error("Reconciliation job failed (%s)", type(exc).__name__)
            if args.once:
                raise
            worked = False
        if args.once:
            return
        if not worked:
            time.sleep(2)


if __name__ == "__main__":
    main()
