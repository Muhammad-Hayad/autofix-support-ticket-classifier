
import csv
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "tickets_cleaned.csv"

TRAIN_OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ticket_features_train.csv"
)
TEST_OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ticket_features_test.csv"
)

TEXT_COLUMN = "cleaned_text"
REQUIRED_COLUMNS = ["ticket_id", "category", TEXT_COLUMN]

TEST_SIZE = 0.20
RANDOM_STATE = 42


def create_vectorizer():
    """Create the TF-IDF vectorizer for workshop ticket text."""

    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        stop_words=None,
        sublinear_tf=True,
    )


def extract_features(train_texts, test_texts):
    """Fit TF-IDF on training text and transform testing text."""

    if not train_texts:
        raise ValueError("No training ticket texts provided.")

    if not test_texts:
        raise ValueError("No testing ticket texts provided.")

    for texts in (train_texts, test_texts):
        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):
            raise ValueError(
                "Ticket text cannot be empty. Please provide valid text."
            )

    vectorizer = create_vectorizer()

    try:
        train_matrix = vectorizer.fit_transform(train_texts)
        test_matrix = vectorizer.transform(test_texts)
    except ValueError as error:
        raise ValueError(
            "No usable words found in the training tickets. "
            "Please provide meaningful workshop complaint text."
        ) from error

    if train_matrix.shape[1] == 0:
        raise ValueError("No usable text features could be extracted.")

    return vectorizer, train_matrix, test_matrix


def load_tickets():
    """Load cleaned workshop tickets from the processed dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None or not all(
            column in reader.fieldnames
            for column in REQUIRED_COLUMNS
        ):
            raise ValueError("Dataset is missing required columns.")

        rows = list(reader)

    if not rows:
        raise ValueError(
            "Dataset is empty. Please provide workshop tickets."
        )

    for row_number, row in enumerate(rows, start=2):
        if None in row:
            raise ValueError(
                f"Row {row_number}: contains unexpected extra values."
            )

        for column in REQUIRED_COLUMNS:
            if not row[column] or not row[column].strip():
                raise ValueError(
                    f"Row {row_number}: '{column}' cannot be empty."
                )

    return rows


def save_features(rows, feature_matrix, feature_names, output_file):
    """Save ticket metadata and TF-IDF features to a CSV file."""

    output_file.parent.mkdir(parents=True, exist_ok=True)

    output_columns = REQUIRED_COLUMNS[:2] + list(feature_names)

    with output_file.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(output_columns)

        for row, features in zip(rows, feature_matrix.toarray()):
            writer.writerow(
                [row["ticket_id"], row["category"], *features]
            )


def print_category_counts(title, rows):
    """Display the number of tickets in each category."""

    from collections import Counter

    counts = Counter(row["category"] for row in rows)

    print(f"\n{title}")

    for category, count in sorted(counts.items()):
        print(f"{category}: {count}")


def run_feature_extraction():
    """Split tickets and extract leakage-free TF-IDF features."""

    rows = load_tickets()

    labels = [row["category"] for row in rows]

    train_rows, test_rows = train_test_split(
        rows,
        test_size=TEST_SIZE,
        stratify=labels,
        random_state=RANDOM_STATE,
    )

    train_texts = [row[TEXT_COLUMN] for row in train_rows]
    test_texts = [row[TEXT_COLUMN] for row in test_rows]

    vectorizer, train_matrix, test_matrix = extract_features(
        train_texts,
        test_texts,
    )

    feature_names = vectorizer.get_feature_names_out()

    save_features(
        train_rows,
        train_matrix,
        feature_names,
        TRAIN_OUTPUT_FILE,
    )

    save_features(
        test_rows,
        test_matrix,
        feature_names,
        TEST_OUTPUT_FILE,
    )

    print("\n========== TF-IDF FEATURE EXTRACTION ==========")
    print(f"Total tickets: {len(rows)}")
    print(f"Training tickets: {len(train_rows)}")
    print(f"Testing tickets: {len(test_rows)}")
    print(f"Unique training features: {len(feature_names)}")

    print_category_counts("TRAINING CATEGORY COUNTS", train_rows)
    print_category_counts("TESTING CATEGORY COUNTS", test_rows)

    print(f"\nTraining matrix shape: {train_matrix.shape}")
    print(f"Testing matrix shape: {test_matrix.shape}")

    print(f"Training output: {TRAIN_OUTPUT_FILE}")
    print(f"Testing output: {TEST_OUTPUT_FILE}")

    print("\nVectorizer fitted on training data only.")
    print("Testing data transformed using the fitted vectorizer.")
    print("\nFeature extraction completed successfully.")


if __name__ == "__main__":
    try:
        run_feature_extraction()
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}")
        sys.exit(1)
