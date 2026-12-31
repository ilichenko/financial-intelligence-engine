"""Summarize JSON telemetry lines from a log file."""

import argparse
import json
from pathlib import Path
from statistics import median


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--input-price-per-million", type=float)
    parser.add_argument("--output-price-per-million", type=float)
    args = parser.parse_args()
    if (args.input_price_per_million is None) != (args.output_price_per_million is None):
        parser.error("Provide both token prices or neither.")
    spans: dict[str, list[float]] = {}
    incoming = outgoing = missing = failures = 0
    for line in args.log.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        if record.get("event") == "span":
            spans.setdefault(record["span"], []).append(record["seconds"])
            failures += not record["success"]
        if record.get("event") == "model_usage":
            incoming += record["input_tokens"]
            outgoing += record["output_tokens"]
            missing += record["missing_usage"]
    summary = {}
    for name, values in spans.items():
        ordered = sorted(values)
        summary[name] = {
            "count": len(values),
            "median_seconds": median(values),
            "p95_seconds": ordered[(95 * len(values) + 99) // 100 - 1],
        }
    cost = None
    if args.input_price_per_million is not None and args.output_price_per_million is not None:
        cost = (
            incoming * args.input_price_per_million + outgoing * args.output_price_per_million
        ) / 1_000_000
    print(
        json.dumps(
            {
                "spans": summary,
                "failed_spans": failures,
                "input_tokens": incoming,
                "output_tokens": outgoing,
                "calls_missing_usage": missing,
                "estimated_token_cost": cost,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
