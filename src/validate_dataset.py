
import csv
from collections import Counter
from pathlib import Path

DATASET_PATH = Path(__file__).parent.parent / "data" / "raw" / "tickets.csv"

EXPECTED_COLUMNS = [
    "ticket_id",
    "customer_name",
    "vehicle",
    "ticket_text",
    "category",
]

EXPECTED_CATEGORIES = {
    "engine",
    "brakes",
    "electrical",
    "maintenance",
    "transmission",
    "other",
}


def validate_dataset():
    if not DATASET_PATH.exists():
        print("ERROR: Dataset file was not found.")
        return

    with DATASET_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    print("\n========== DATASET VALIDATION ==========")

    if reader.fieldnames != EXPECTED_COLUMNS:
        print("ERROR: Column names or order are incorrect.")
        print("Found:", reader.fieldnames)
        return

    print("Column structure: PASS")

    missing_values = []
    duplicate_ids = []
    ticket_ids = []
    category_counts = Counter()

    for row_number, row in enumerate(rows, start=2):
        if None in row:
            missing_values.append(row_number)
            continue

        for column in EXPECTED_COLUMNS:
            if not row[column] or not row[column].strip():
                missing_values.append(row_number)
                break

        ticket_id = row["ticket_id"].strip()
        ticket_ids.append(ticket_id)

        category = row["category"].strip()
        category_counts[category] += 1

    duplicate_ids = [
        ticket_id
        for ticket_id, count in Counter(ticket_ids).items()
        if count > 1
    ]

    print("Total tickets:", len(rows))
    print("Unique ticket IDs:", len(set(ticket_ids)))

    print("\nCategory distribution:")
    for category in sorted(EXPECTED_CATEGORIES):
        print(f"{category}: {category_counts[category]}")

    unexpected_categories = set(category_counts) - EXPECTED_CATEGORIES

    print("\nMissing or malformed rows:", len(missing_values))
    print("Duplicate IDs:", duplicate_ids)
    print("Unexpected categories:", unexpected_categories)

    checks = {
        "Expected ticket count": len(rows) == 120,
        "Unique ticket IDs": len(ticket_ids) == len(set(ticket_ids)),
        "No missing or malformed rows": len(missing_values) == 0,
        "No unexpected categories": len(unexpected_categories) == 0,
        "All six categories present": set(category_counts) == EXPECTED_CATEGORIES,
        "Twenty tickets per category": all(
            category_counts[category] == 20
            for category in EXPECTED_CATEGORIES
        ),
    }

    print("\n========== VALIDATION RESULTS ==========")

    for check, passed in checks.items():
        print(f"{check}: {'PASS' if passed else 'FAIL'}")

    if all(checks.values()):
        print("\nDATASET VALIDATION PASSED.")
    else:
        print("\nDATASET VALIDATION FAILED. Review the issues above.")


if __name__ == "__main__":
    validate_dataset()
