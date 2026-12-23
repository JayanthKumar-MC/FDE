"""Run the audit from the command line."""

import argparse
import json

from datetime import date
from pathlib import Path

from .audit import audit


def display(report: dict) -> None:
    """Print status totals and each flagged order."""

    print("Audit date:", report["as_of"])
    print("Rows read:", report["rows_read"])
    print("Rows with problems:", report["problem_rows"])

    for status, data in report["by_status"].items():

        print(
            f"{status}: {data['count']} orders, "
            f"INR {data['amount_inr']}"
        )

    for item in report["problems"]:

        print(
            f"Row {item['row']} [{item['order_id']}]:",
            " | ".join(item["errors"]),
        )


def main(argv: list[str] | None = None) -> int:
    """Return 0 for clean data, 1 for findings and 2 for errors."""

    parser = argparse.ArgumentParser(
        description="Audit an order CSV"
    )

    parser.add_argument(
        "file",
        type=Path,
        help="Path to the orders CSV file",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="New CSV for problem rows",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON",
    )

    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=date.today(),
        metavar="YYYY-MM-DD",
        help="Audit date (default: today)",
    )

    args = parser.parse_args(argv)

    try:

        report = audit(
            args.file,
            args.as_of,
            args.output,
        )

    except (OSError, ValueError) as exc:

        parser.error(str(exc))

    if args.json:

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

    else:

        display(report)

    return int(bool(report["problem_rows"]))


if __name__ == "__main__":
    raise SystemExit(main())