
import csv
import joblib
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CLEANED_DATA = BASE_DIR / "data" / "processed" / "tickets_cleaned.csv"
TEST_FEATURES = BASE_DIR / "data" / "processed" / "ticket_features_test.csv"
MODEL_PATH = BASE_DIR / "models" / "ticket_classifier.joblib"
REPORT_PATH = BASE_DIR / "data" / "processed" / "error_analysis.csv"

# Estimated operational impact, not measured financial loss.

CATEGORY_IMPACT = {
    "engine": "High",
    "brakes": "Critical",
    "electrical": "Medium",
    "maintenance": "Low",
    "transmission": "High",
    "other": "Low",
}

CATEGORY_IMPACT_REASON = {
    "engine": (
        "Possible engine fault; delayed diagnosis may worsen "
        "vehicle damage."
    ),
    "brakes": (
        "Potential braking-system safety issue; urgent technician "
        "review recommended."
    ),
    "electrical": (
        "Electrical fault may affect starting, lighting, or vehicle "
        "operation; inspect according to symptoms."
    ),
    "maintenance": (
        "Routine service may be delayed or assigned to the wrong "
        "service queue."
    ),
    "transmission": (
        "Gearbox or clutch complaint may be assigned to the wrong "
        "technician."
    ),
    "other": (
        "Administrative request may be routed to an unnecessary "
        "service queue."
    ),
}


def load_csv(file_path):
    """Load a CSV file and return its rows."""
    if not file_path.exists():
        raise FileNotFoundError(f"Required file not found: {file_path}")

    with file_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"Input file is empty: {file_path}")

    return rows


def analyse_errors(cleaned_data, test_features, model_bundle):
    """Compare model predictions with actual held-out ticket categories."""
    if not cleaned_data or not test_features:
        raise ValueError("Ticket data cannot be empty.")

    required_cleaned = {
        "ticket_id", "customer_name", "vehicle",
        "ticket_text", "category", "cleaned_text"
    }
    required_test = {"ticket_id", "category"}

    if not required_cleaned.issubset(cleaned_data[0]):
        raise ValueError("Cleaned dataset is missing required columns.")

    if not required_test.issubset(test_features[0]):
        raise ValueError("Test dataset is missing required columns.")

    if not model_bundle or not {
        "vectorizer", "classifier"
    }.issubset(model_bundle):
        raise ValueError("Model bundle must contain vectorizer and classifier.")

    cleaned_by_id = {row["ticket_id"]: row for row in cleaned_data}

    test_ids = [row["ticket_id"] for row in test_features]

    if len(test_ids) != len(set(test_ids)):
        raise ValueError("Duplicate ticket IDs found in test data.")

    missing_ids = set(test_ids) - set(cleaned_by_id)
    if missing_ids:
        raise ValueError(
            f"Test tickets missing from cleaned data: {sorted(missing_ids)}"
        )

    vectorizer = model_bundle["vectorizer"]
    classifier = model_bundle["classifier"]

    texts = []
    actual_categories = []
    ticket_records = []

    for test_row in test_features:
        ticket = cleaned_by_id[test_row["ticket_id"]]

        if not ticket["cleaned_text"].strip():
            raise ValueError(
                f"Ticket {ticket['ticket_id']} has empty cleaned text."
            )

        if not test_row["category"].strip():
            raise ValueError(
                f"Ticket {test_row['ticket_id']} has an empty category."
            )

        if ticket["category"] != test_row["category"]:
            raise ValueError(
                f"Category mismatch for ticket {test_row['ticket_id']}."
            )

        texts.append(ticket["cleaned_text"])
        actual_categories.append(test_row["category"])
        ticket_records.append(ticket)

    transformed_text = vectorizer.transform(texts)
    predictions = classifier.predict(transformed_text)

    results = []

    for ticket, actual, predicted in zip(
        ticket_records, actual_categories, predictions
    ):
        is_error = actual != predicted

        results.append({
            "ticket_id": ticket["ticket_id"],
            "customer_name": ticket["customer_name"],
            "vehicle": ticket["vehicle"],
            "ticket_text": ticket["ticket_text"],
            "actual_category": actual,
            "predicted_category": predicted,
            "is_error": is_error,
            "impact": (
                CATEGORY_IMPACT[actual] if is_error else "None - correct"
            ),
            "impact_reason": (
                CATEGORY_IMPACT_REASON[actual]
                if is_error else "No routing error; actual and predicted categories match."
            ),
        })

    return results


def summarize_errors(results):
    """Summarize errors by actual category and confusion pair."""
    if not results:
        raise ValueError("No analysis results to summarize.")

    errors = [row for row in results if row["is_error"]]

    category_counts = Counter(row["actual_category"] for row in results)
    category_errors = Counter(row["actual_category"] for row in errors)
    confusion_pairs = Counter(
        (row["actual_category"], row["predicted_category"])
        for row in errors
    )

    print("\n========== ERROR ANALYSIS ==========")
    print(f"Tickets analysed: {len(results)}")
    print(f"Misclassified tickets: {len(errors)}")
    print(
        f"Error rate: {len(errors) / len(results):.2%}"
    )

    print("\nErrors by actual category:")
    for category in sorted(category_counts):
        total = category_counts[category]
        mistakes = category_errors[category]
        rate = mistakes / total if total else 0
        print(
            f"{category}: {mistakes}/{total} errors "
            f"({rate:.2%})"
        )

    print("\nConfusion pairs (actual -> predicted):")
    if confusion_pairs:
        for (actual, predicted), count in confusion_pairs.most_common():
            print(f"{actual} -> {predicted}: {count}")
    else:
        print("No classification errors found.")

    print("\nEstimated impact of errors:")
    for impact in ("Critical", "High", "Medium", "Low"):
        matching = [
            row for row in errors if row["impact"] == impact
        ]
        if matching:
            print(f"{impact}: {len(matching)} ticket(s)")

    return {
        "total": len(results),
        "errors": len(errors),
        "category_errors": category_errors,
        "confusion_pairs": confusion_pairs,
    }


def save_report(results):
    """Save every held-out prediction for review."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(results[0].keys())

    with REPORT_PATH.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nDetailed report saved to: {REPORT_PATH}")


def main():
    """Run the complete error-analysis workflow."""
    try:
        cleaned_data = load_csv(CLEANED_DATA)
        test_features = load_csv(TEST_FEATURES)

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_PATH}. "
                "Run python src/train_model.py first."
            )

        model_bundle = joblib.load(MODEL_PATH)

        results = analyse_errors(
            cleaned_data,
            test_features,
            model_bundle
        )

        summarize_errors(results)
        save_report(results)

        print("\nError analysis completed successfully.")

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()
