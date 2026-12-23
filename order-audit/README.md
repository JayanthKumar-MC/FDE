## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | CSV processing, data validation and aggregation |
| NumPy | Numerical arrays and boolean operations |
| Decimal | Accurate financial calculations |
| argparse | Command-line interface |
| pathlib | File handling |
| datetime | Date validation |
| csv | CSV structure validation |
| json | Machine-readable reports |
| pytest | Automated testing |
| GitHub Actions | Continuous integration |

## Data Processing Pipeline

1. Read the CSV file into a Pandas DataFrame.
2. Validate required columns.
3. Remove surrounding whitespace.
4. Detect missing values.
5. Identify duplicate order IDs.
6. Validate order statuses.
7. Validate order dates.
8. Convert numeric fields into NumPy arrays.
9. Detect nonpositive amounts and incorrect totals.
10. Group orders by status using Pandas.
11. Generate the audit report.
12. Export problematic records into a new CSV file.

## Dependencies

- pandas
- numpy
- pytest