
import csv
import re
import sys
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "tickets.csv"
PROCESSED_FILE = PROJECT_ROOT / "data" / "processed" / "tickets_cleaned.csv"

REQUIRED_COLUMNS = [
    "ticket_id",
    "customer_name",
    "vehicle",
    "ticket_text",
    "category",
]

ALLOWED_CATEGORIES = {
    "engine",
    "brakes",
    "electrical",
    "maintenance",
    "transmission",
    "other",
}


def clean_text(text):
    """Normalize ticket text while preserving its meaning."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text is empty. Please provide a valid complaint.")

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        raise ValueError("Ticket text is empty after cleaning.")

    return text.lower()


def clean_dataset():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_FILE}")

    with RAW_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != REQUIRED_COLUMNS:
            raise ValueError("Dataset contains incorrect or missing columns.")

        rows = list(reader)

    if not rows:
        raise ValueError("Dataset is empty. Please add support tickets.")

    cleaned_rows = []

    for row_number, row in enumerate(rows, start=2):

        if None in row:
            raise ValueError(
                f"Row {row_number} contains an incorrect number of columns."
            )

        for column in REQUIRED_COLUMNS:
            if not row[column] or not row[column].strip():
                raise ValueError(
                    f"Row {row_number}: '{column}' cannot be empty."
                )

        category = row["category"].strip().lower()

        if category not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Row {row_number}: Unknown category '{category}'."
            )

        cleaned_row = row.copy()
        cleaned_row["cleaned_text"] = clean_text(row["ticket_text"])
        cleaned_row["category"] = category

        cleaned_rows.append(cleaned_row)

    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)

    output_columns = REQUIRED_COLUMNS + ["cleaned_text"]

    with PROCESSED_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=output_columns)
        writer.writeheader()
        writer.writerows(cleaned_rows)

    print("========== TEXT CLEANING COMPLETE ==========")
    print(f"Original tickets: {len(rows)}")
    print(f"Cleaned tickets: {len(cleaned_rows)}")
    print(f"Output file: {PROCESSED_FILE}")


if __name__ == "__main__":
    try:
        clean_dataset()
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}")
        sys.exit(1)
