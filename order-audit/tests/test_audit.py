"""Test order validation, reporting, CSV export and the CLI."""

import json

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from order_audit.__main__ import main

from order_audit.audit import (
    COLUMNS,
    audit,
    build_report,
    normalize_orders,
    read_orders,
)


# ==================================================
# Test constants
# ==================================================

TODAY = date(2026, 12, 22)


GOOD = {
    "order_id": "001",
    "order_date": TODAY.isoformat(),
    "customer_id": "C1",
    "product_id": "P1",
    "quantity": "3",
    "unit_price_inr": "0.10",
    "amount_inr": "0.30",
    "status": "delivered",
    "payment_method": "card",
    "city": "Pune",
}


# ==================================================
# Test data helper
# ==================================================

def orders(*changes: dict) -> pd.DataFrame:
    """Build one order per dictionary of overrides."""

    return pd.DataFrame(
        [
            GOOD | change
            for change in changes
        ]
    )


# ==================================================
# Test data normalization
# ==================================================

def test_normalize() -> None:
    """Trim whitespace, fill nulls and preserve original data."""

    raw = orders(
        {
            "city": None,
            "status": " shipped ",
            "quantity": 3,
        }
    )

    raw.index = [70]

    before = raw.copy()

    clean = normalize_orders(raw)

    # Missing values should become empty strings.
    assert clean.at[0, "city"] == ""

    # Surrounding whitespace should be removed.
    assert clean.at[0, "status"] == "shipped"

    # Numeric values should be converted into strings.
    assert clean.at[0, "quantity"] == "3"

    # Original DataFrame should remain unchanged.
    pd.testing.assert_frame_equal(
        raw,
        before,
    )


# ==================================================
# Parameterized validation tests
# ==================================================

@pytest.mark.parametrize(
    "field,value,message",
    [
        # Missing values
        (
            "customer_id",
            " ",
            "missing customer_id",
        ),
        (
            "amount_inr",
            "",
            "missing amount_inr",
        ),

        # Negative amount
        (
            "amount_inr",
            "-1",
            "amount_inr must be positive",
        ),

        # Zero amount
        (
            "amount_inr",
            "0",
            "amount_inr must be positive",
        ),

        # Amount mismatch
        (
            "amount_inr",
            "0.31",
            "amount mismatch (expected INR 0.30)",
        ),

        # Invalid amount
        (
            "amount_inr",
            "NaN",
            "invalid amount_inr",
        ),

        # Zero quantity
        (
            "quantity",
            "0",
            "quantity must be positive",
        ),

        # Decimal quantity
        (
            "quantity",
            "1.5",
            "invalid quantity",
        ),

        # Invalid unit price
        (
            "unit_price_inr",
            "abc",
            "invalid unit_price_inr",
        ),

        # Negative unit price
        (
            "unit_price_inr",
            "-2",
            "unit_price_inr must be positive",
        ),

        # Invalid calendar date
        (
            "order_date",
            "2025-02-29",
            "invalid order_date",
        ),

        # Incorrect date format
        (
            "order_date",
            "2026/10/05",
            "invalid order_date",
        ),

        # Future date
        (
            "order_date",
            "2026-12-23",
            "future order_date",
        ),

        # Misspelled status
        (
            "status",
            "Deliverd",
            "unknown status Deliverd",
        ),

        # Unsupported status
        (
            "status",
            "pending_payment",
            "unknown status pending_payment",
        ),
    ],
)
def test_invalid_order(
    field: str,
    value: str,
    message: str,
) -> None:
    """Identify the specific rule violated by each input."""

    report = build_report(
        orders({field: value}),
        TODAY,
    )

    assert report["problem_rows"] == 1

    assert message in report["problems"][0]["errors"]


# ==================================================
# Test status summary
# ==================================================

def test_status_totals() -> None:
    """Include flagged rows and sum exact amounts by status."""

    df = orders(
        {},
        {
            "order_id": "002",
        },
        {
            "order_id": "003",
            "status": "shipped",
            "amount_inr": "-1",
        },
    )

    # Test nonsequential DataFrame indexes.
    df.index = [70, 15, 90]

    report = build_report(
        df,
        TODAY,
    )

    expected_summary = {
        "delivered": {
            "count": 2,
            "amount_inr": "0.60",
        },
        "shipped": {
            "count": 1,
            "amount_inr": "-1.00",
        },
    }

    assert report["by_status"] == expected_summary

    # One problematic record.
    assert report["problem_rows"] == 1

    # The problematic record contains two errors.
    assert len(report["problems"][0]["errors"]) == 2


# ==================================================
# Test empty DataFrame
# ==================================================

def test_empty_orders() -> None:
    """Accept a complete header with no orders."""

    df = pd.DataFrame(
        columns=COLUMNS
    )

    report = build_report(
        df,
        TODAY,
    )

    assert report["rows_read"] == 0

    assert report["by_status"] == {}

    assert report["problems"] == []


# ==================================================
# Test duplicate detection and CSV export
# ==================================================

def test_duplicate_export(tmp_path: Path) -> None:
    """Export both duplicates once and preserve original fields."""

    source = tmp_path / "orders.csv"

    output = tmp_path / "problems.csv"

    df = orders(
        {
            "order_id": " 001 ",
        },
        {
            "order_id": "002",
        },
        {
            "city": "",
        },
    )

    # Additional column to verify data preservation.
    df["note"] = [
        "first",
        "clean",
        "last",
    ]

    # Create temporary input CSV.
    df.to_csv(
        source,
        index=False,
    )

    # Run the complete audit.
    report = audit(
        source,
        TODAY,
        output,
    )

    # Read the exported CSV.
    saved = pd.read_csv(
        output,
        dtype=str,
        keep_default_na=False,
    )

    # Both duplicate records should be exported.
    assert report["problem_rows"] == len(saved) == 2

    # Verify original CSV row numbers.
    assert saved["audit_row"].tolist() == [
        "2",
        "4",
    ]

    # Verify original values are preserved.
    assert saved["order_id"].tolist() == [
        " 001 ",
        "001",
    ]

    # Verify additional columns are preserved.
    assert saved["note"].tolist() == [
        "first",
        "last",
    ]

    # Both records must contain duplicate errors.
    assert saved["audit_errors"].str.contains(
        "duplicate order_id"
    ).all()

    # The second duplicate also has a missing city.
    assert "missing city" in saved.at[1, "audit_errors"]


# ==================================================
# Test CSV header validation
# ==================================================

@pytest.mark.parametrize(
    "header,message",
    [
        # Empty file
        (
            "",
            "empty",
        ),

        # Missing required columns
        (
            "wrong_id,status",
            "Missing columns: order_id",
        ),

        # Duplicate column
        (
            ",".join(COLUMNS) + ",city",
            "Duplicate",
        ),

        # Reserved column
        (
            ",".join(COLUMNS) + ",audit_row",
            "reserved",
        ),
    ],
)
def test_bad_header(
    tmp_path: Path,
    header: str,
    message: str,
) -> None:
    """Reject empty files and invalid CSV headers."""

    path = tmp_path / "bad.csv"

    path.write_text(
        header,
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        read_orders(path)


# ==================================================
# Test CLI JSON output
# ==================================================

def test_cli_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    """Accept an order on the audit date and print valid JSON."""

    path = tmp_path / "clean.csv"

    orders({}).to_csv(
        path,
        index=False,
    )

    exit_code = main(
        [
            str(path),
            "--as-of",
            TODAY.isoformat(),
            "--json",
        ]
    )

    assert exit_code == 0

    captured = capsys.readouterr()

    report = json.loads(
        captured.out
    )

    assert report["as_of"] == TODAY.isoformat()

    assert report["rows_read"] == 1

    assert report["problem_rows"] == 0


# ==================================================
# Test CLI problem reporting
# ==================================================

def test_cli_findings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    """Return exit code 1 and identify the problematic record."""

    path = tmp_path / "orders.csv"

    orders(
        {"city": ""}
    ).to_csv(
        path,
        index=False,
    )

    exit_code = main(
        [
            str(path),
            "--as-of",
            TODAY.isoformat(),
        ]
    )

    assert exit_code == 1

    captured = capsys.readouterr()

    assert "Row 2 [001]: missing city" in captured.out


# ==================================================
# Test CLI error handling
# ==================================================

@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "header",
        "overwrite",
    ],
)
def test_cli_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    case: str,
) -> None:
    """Return exit code 2 without a traceback or input data loss."""

    path = tmp_path / "orders.csv"

    args = [str(path)]

    # Incorrect CSV header.
    if case == "header":

        path.write_text(
            "wrong_id,status\n",
            encoding="utf-8",
        )

    # Attempt to overwrite the input file.
    if case == "overwrite":

        orders({}).to_csv(
            path,
            index=False,
        )

        original = path.read_bytes()

        args.extend(
            [
                "-o",
                str(path),
            ]
        )

    # Verify the CLI exits with an error.
    with pytest.raises(SystemExit) as exc:

        main(args)

    assert exc.value.code == 2

    stderr = capsys.readouterr().err

    assert "error:" in stderr

    assert "Traceback" not in stderr

    if case == "header":

        assert "Missing columns: order_id" in stderr

    if case == "overwrite":

        assert path.read_bytes() == original