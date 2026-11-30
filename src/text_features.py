
import csv
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "tickets_cleaned.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "ticket_features.csv"

TEXT_COLUMN = "cleaned_text"
REQUIRED_COLUMNS = ["ticket_id", "category", TEXT_COLUMN]


def create_vectorizer():
    """Create the TF-IDF vectorizer for workshop ticket text."""

    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        stop_words=None,
        sublinear_tf=True,
    )



def extract_features(texts):
    """Convert a collection of ticket texts into numerical TF-IDF features."""

    if not texts:
        raise ValueError("No ticket texts provided for feature extraction.")

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError(
            "Ticket text cannot be empty. Please provide valid text."
        )

    vectorizer = create_vectorizer()

    try:
        feature_matrix = vectorizer.fit_transform(texts)
    except ValueError as error:
        raise ValueError(
            "No usable words found in the tickets. "
            "Please provide meaningful workshop complaint text."
        ) from error

    if feature_matrix.shape[1] == 0:
        raise ValueError("No usable text features could be extracted.")

    return vectorizer, feature_matrix


def load_tickets():
    """Load cleaned workshop tickets from the processed dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {INPUT_FILE}")

    with INPUT_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None or not all(
            column in reader.fieldnames for column in REQUIRED_COLUMNS
        ):
            raise ValueError("Dataset is missing required columns.")

        rows = list(reader)

    if not rows:
        raise ValueError("Dataset is empty. Please provide workshop tickets.")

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


def save_features(rows, feature_matrix, feature_names):
    """Save ticket metadata and numerical features to a CSV file."""

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    output_columns = REQUIRED_COLUMNS[:2] + list(feature_names)

    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(output_columns)

        for row, features in zip(rows, feature_matrix.toarray()):
            writer.writerow(
                [row["ticket_id"], row["category"], *features]
            )


def run_feature_extraction():
    """Run the complete workshop ticket feature extraction process."""

    rows = load_tickets()
    texts = [row[TEXT_COLUMN] for row in rows]

    vectorizer, feature_matrix = extract_features(texts)
    feature_names = vectorizer.get_feature_names_out()

    save_features(rows, feature_matrix, feature_names)

    total_values = feature_matrix.shape[0] * feature_matrix.shape[1]
    sparsity = (
        1 - feature_matrix.nnz / total_values
    ) * 100

    print("\n========== TF-IDF FEATURE EXTRACTION ==========")
    print(f"Total tickets: {feature_matrix.shape[0]}")
    print(f"Unique text features: {feature_matrix.shape[1]}")
    print(f"Feature matrix shape: {feature_matrix.shape}")
    print(f"Non-zero values: {feature_matrix.nnz}")
    print(f"Matrix sparsity: {sparsity:.2f}%")
    print(f"Output file: {OUTPUT_FILE}")
    print("\nFeature extraction completed successfully.")


if __name__ == "__main__":
    try:
        run_feature_extraction()
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}")
        sys.exit(1)