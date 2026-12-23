"""Reusable order validation and reporting."""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd


# ==================================================
# Constants
# ==================================================

COLUMNS = (
    "order_id",
    "order_date",
    "customer_id",
    "product_id",
    "quantity",
    "unit_price_inr",
    "amount_inr",
    "status",
    "payment_method",
    "city",
)


STATUSES = {
    "cancelled",
    "delivered",
    "processing",
    "returned",
    "shipped",
}


Errors = list[list[str]]


# ==================================================
# Report type definitions
# ==================================================

class Problem(TypedDict):
    """One flagged CSV record."""

    row: int
    order_id: str
    errors: list[str]


class Report(TypedDict):
    """JSON-compatible audit result."""

    as_of: str
    rows_read: int
    problem_rows: int
    by_status: dict[str, dict[str, int | str]]
    problems: list[Problem]


# ==================================================
# CSV loading and schema validation
# ==================================================

def check_columns(df: pd.DataFrame) -> None:
    """Reject missing, duplicate or reserved column names."""

    if df.columns.has_duplicates or "" in df.columns:
        raise ValueError(
            "Duplicate or empty column names"
        )

    missing = [
        column for column in COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    reserved_columns = {
        "audit_row",
        "audit_errors",
    }

    if reserved_columns.intersection(df.columns):
        raise ValueError(
            "Input contains reserved audit columns"
        )


def read_orders(path: Path) -> pd.DataFrame:
    """Read an order CSV using Pandas."""

    try:
        raw = pd.read_csv(
            path,
            header=None,
            dtype="string",
            encoding="utf-8-sig",
            keep_default_na=False,
        )

    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            "The CSV file is empty."
        ) from exc

    except pd.errors.ParserError as exc:
        raise ValueError(
            "Invalid CSV file format."
        ) from exc

    # Assign headers manually to detect duplicate names.
    raw.columns = raw.iloc[0].tolist()

    check_columns(raw)

    return raw.iloc[1:].reset_index(drop=True)


# ==================================================
# Data preparation
# ==================================================

def normalize_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a clean copy without modifying original data."""

    check_columns(df)

    data = (
        df[list(COLUMNS)]
        .astype("string")
        .fillna("")
        .reset_index(drop=True)
    )

    return data.apply(
        lambda col: col.str.strip()
    )


# ==================================================
# Currency utilities
# ==================================================

def inr(paise: int) -> str:
    """Format integer paise as rupees without rounding errors."""

    whole, part = divmod(
        abs(paise),
        100,
    )

    return f"{'-' if paise < 0 else ''}{whole}.{part:02d}"


# ==================================================
# Error handling utility
# ==================================================

def flag(
    errors: Errors,
    mask: pd.Series | np.ndarray,
    message: str,
) -> None:
    """Append a validation message to every matching row."""

    for i in np.flatnonzero(mask):
        errors[i].append(message)


# ==================================================
# Date validation
# ==================================================

def check_dates(
    days: pd.Series,
    today: date,
    errors: Errors,
) -> None:
    """Validate date format, calendar validity and future dates."""

    for i, value in enumerate(days):

        # Missing values are handled separately.
        if not value:
            continue

        try:
            day = date.fromisoformat(value)

        except ValueError:
            errors[i].append("invalid order_date")
            continue

        # Enforce the exact YYYY-MM-DD format.
        if day.isoformat() != value:
            errors[i].append("invalid order_date")

        elif day > today:
            errors[i].append("future order_date")


# ==================================================
# Numeric validation
# ==================================================

def parse_numbers(
    text: pd.Series,
    errors: Errors,
    *,
    currency: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse numeric values and identify invalid entries.

    Currency values are converted into integer paise.
    """

    if currency:
        pattern = r"-?[0-9]{1,15}(?:\.[0-9]{1,2})?"

    else:
        pattern = r"-?[0-9]{1,12}"

    valid = text.str.fullmatch(
        pattern
    ).to_numpy(dtype=bool)

    # Flag invalid numeric values.
    flag(
        errors,
        text.ne("") & ~valid,
        f"invalid {text.name}",
    )

    scale = 100 if currency else 1

    # Preserve exact arithmetic using Python integers.
    values = np.array(
        [
            int(Decimal(value) * scale)
            for value in text.where(valid, "0")
        ],
        dtype=object,
    )

    # Flag negative and zero values.
    flag(
        errors,
        valid & (values <= 0),
        f"{text.name} must be positive",
    )

    return values, valid


# ==================================================
# Financial validation
# ==================================================

def check_amounts(
    df: pd.DataFrame,
    errors: Errors,
) -> np.ndarray:
    """Validate financial fields and return recorded amounts."""

    quantity, valid_quantity = parse_numbers(
        df["quantity"],
        errors,
        currency=False,
    )

    price, valid_price = parse_numbers(
        df["unit_price_inr"],
        errors,
        currency=True,
    )

    amount, valid_amount = parse_numbers(
        df["amount_inr"],
        errors,
        currency=True,
    )

    # Calculate expected amounts using NumPy.
    expected = quantity * price

    mismatch = (
        valid_quantity
        & valid_price
        & valid_amount
        & (amount != expected)
    )

    for i in np.flatnonzero(mismatch):

        errors[i].append(
            f"amount mismatch (expected INR {inr(expected[i])})"
        )

    return amount


# ==================================================
# Validation coordinator
# ==================================================

def validate(
    df: pd.DataFrame,
    today: date,
) -> tuple[Errors, np.ndarray]:
    """Apply all validation rules to normalized orders."""

    errors: Errors = [
        [] for _ in range(len(df))
    ]

    # Check missing values.
    for key in COLUMNS:

        flag(
            errors,
            df[key].eq(""),
            f"missing {key}",
        )

    # Check duplicate order IDs.
    ids = df["order_id"]

    duplicate_mask = (
        ids.ne("")
        & ids.duplicated(keep=False)
    )

    flag(
        errors,
        duplicate_mask,
        "duplicate order_id",
    )

    # Check unknown statuses.
    status = df["status"]

    unknown_status = (
        status.ne("")
        & ~status.isin(STATUSES)
    )

    for i in np.flatnonzero(unknown_status):

        errors[i].append(
            f"unknown status {status.iat[i]}"
        )

    # Check order dates.
    check_dates(
        df["order_date"],
        today,
        errors,
    )

    # Check financial fields.
    amounts = check_amounts(
        df,
        errors,
    )

    return errors, amounts


# ==================================================
# Status summary
# ==================================================

def summarize_status(
    status: pd.Series,
    amounts: np.ndarray,
) -> dict[str, dict[str, int | str]]:
    """Count orders and calculate recorded totals by status."""

    groups = pd.Series(
        amounts,
        dtype=object,
    ).groupby(
        status.replace(
            "",
            "(missing)",
        ).to_numpy()
    )

    return {
        key: {
            "count": len(group),
            "amount_inr": inr(sum(group)),
        }
        for key, group in groups
    }


# ==================================================
# Report generation
# ==================================================

def build_report(
    orders: pd.DataFrame,
    today: date,
) -> Report:
    """Generate an audit report from an in-memory DataFrame."""

    df = normalize_orders(orders)

    errors, amounts = validate(
        df,
        today,
    )

    problems = [
        Problem(
            row=i + 2,
            order_id=df["order_id"].iat[i],
            errors=issues,
        )
        for i, issues in enumerate(errors)
        if issues
    ]

    return Report(
        as_of=today.isoformat(),

        rows_read=len(df),

        problem_rows=len(problems),

        by_status=summarize_status(
            df["status"],
            amounts,
        ),

        problems=problems,
    )


# ==================================================
# CSV export
# ==================================================

def export_problems(
    orders: pd.DataFrame,
    problems: list[Problem],
    output: Path,
) -> None:
    """Export original problematic records to a new CSV file."""

    row_positions = [
        problem["row"] - 2
        for problem in problems
    ]

    flagged = orders.iloc[row_positions].copy()

    flagged["audit_row"] = [
        problem["row"]
        for problem in problems
    ]

    flagged["audit_errors"] = [
        " | ".join(problem["errors"])
        for problem in problems
    ]

    with output.open(
        "x",
        newline="",
        encoding="utf-8-sig",
    ) as target:

        flagged.to_csv(
            target,
            index=False,
        )


# ==================================================
# Application coordinator
# ==================================================

def audit(
    path: Path,
    today: date,
    output: Path | None = None,
) -> Report:
    """Run the file-based audit used by the CLI."""

    orders = read_orders(path)

    report = build_report(
        orders,
        today,
    )

    if output is not None:

        export_problems(
            orders,
            report["problems"],
            output,
        )

    return report