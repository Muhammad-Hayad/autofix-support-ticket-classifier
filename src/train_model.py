
import csv
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

CLEANED_DATA = BASE_DIR / "data" / "processed" / "tickets_cleaned.csv"
TRAIN_FEATURES = BASE_DIR / "data" / "processed" / "ticket_features_train.csv"
TEST_FEATURES = BASE_DIR / "data" / "processed" / "ticket_features_test.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "ticket_classifier.joblib"


def load_csv(file_path):
    """Load a CSV file and return its records."""
    try:
        with open(file_path, "r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))
    except FileNotFoundError:
        raise FileNotFoundError(f"Required file not found: {file_path}")



def validate_data(cleaned_data, train_features, test_features):
    """Validate the cleaned dataset and train/test split."""

    required_columns = {"ticket_id", "category", "cleaned_text"}

    if not cleaned_data:
        raise ValueError("The cleaned dataset is empty.")

    if not train_features or not test_features:
        raise ValueError("Training or testing features are empty.")

    if not required_columns.issubset(cleaned_data[0].keys()):
        raise ValueError("The cleaned dataset is missing required columns.")

    cleaned_ids = {row["ticket_id"] for row in cleaned_data}
    train_ids = {row["ticket_id"] for row in train_features}
    test_ids = {row["ticket_id"] for row in test_features}

    if "" in cleaned_ids or "" in train_ids or "" in test_ids:
        raise ValueError("Empty ticket IDs found.")

    if train_ids & test_ids:
        raise ValueError("Training and testing data contain overlapping ticket IDs.")

    if cleaned_ids != train_ids | test_ids:
        raise ValueError("Training and testing IDs do not match the cleaned dataset.")

    for row in cleaned_data:
        if not row["cleaned_text"].strip():
            raise ValueError(f"Empty ticket text found for ID: {row['ticket_id']}")

        if not row["category"].strip():
            raise ValueError(f"Empty category found for ID: {row['ticket_id']}")

    print("Dataset validation passed.")



def prepare_training_data(cleaned_data, train_features, test_features):
    """Prepare text and labels using the existing Task 2 split."""

    train_ids = {row["ticket_id"] for row in train_features}
    test_ids = {row["ticket_id"] for row in test_features}

    train_rows = [
        row for row in cleaned_data if row["ticket_id"] in train_ids
    ]
    test_rows = [
        row for row in cleaned_data if row["ticket_id"] in test_ids
    ]

    X_train_text = [row["cleaned_text"] for row in train_rows]
    y_train = [row["category"] for row in train_rows]

    X_test_text = [row["cleaned_text"] for row in test_rows]
    y_test = [row["category"] for row in test_rows]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        stop_words=None,
        sublinear_tf=True
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print(f"Training samples: {len(X_train_text)}")
    print(f"Testing samples: {len(X_test_text)}")
    print(f"TF-IDF features: {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test, vectorizer



def train_models(X_train, y_train):
    """Train a baseline model and a Logistic Regression classifier."""

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    classifier = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    classifier.fit(X_train, y_train)

    print("\nBoth models trained successfully.")

    return baseline, classifier


def cross_validate_models(X_train_text, y_train):
    """Compare baseline and Logistic Regression using stratified cross-validation."""

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    baseline_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            stop_words=None,
            sublinear_tf=True
        )),
        ("classifier", DummyClassifier(strategy="most_frequent"))
    ])

    model_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            stop_words=None,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    baseline_scores = cross_val_score(
        baseline_pipeline,
        X_train_text,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    model_scores = cross_val_score(
        model_pipeline,
        X_train_text,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    print("\n========== 5-FOLD CROSS-VALIDATION ==========")

    print("Baseline fold accuracies:", baseline_scores)
    print(f"Baseline mean accuracy: {baseline_scores.mean():.4f}")
    print(
        f"Baseline accuracy range: "
        f"{baseline_scores.min():.4f} - {baseline_scores.max():.4f}"
    )

    print("\nLogistic Regression fold accuracies:", model_scores)
    print(f"Logistic Regression mean accuracy: {model_scores.mean():.4f}")
    print(
        f"Logistic Regression accuracy range: "
        f"{model_scores.min():.4f} - {model_scores.max():.4f}"
    )

    return baseline_scores, model_scores


def evaluate_models(baseline, classifier, X_test, y_test):
    """Evaluate both models using the held-out test dataset."""

    baseline_predictions = baseline.predict(X_test)
    model_predictions = classifier.predict(X_test)

    baseline_accuracy = accuracy_score(y_test, baseline_predictions)
    model_accuracy = accuracy_score(y_test, model_predictions)

    print("\n========== MODEL COMPARISON ==========")
    print(f"Baseline Accuracy: {baseline_accuracy:.4f}")
    print(f"Logistic Regression Accuracy: {model_accuracy:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(
        classification_report(
            y_test,
            model_predictions,
            zero_division=0
        )
    )

    print("\n========== CONFUSION MATRIX ==========")
    labels = sorted(set(y_test))
    matrix = confusion_matrix(
        y_test,
        model_predictions,
        labels=labels
    )

    print("Category order:", labels)
    print(matrix)

    return model_accuracy



def save_model(vectorizer, classifier):
    """Save the trained vectorizer and classifier together."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_bundle = {
        "vectorizer": vectorizer,
        "classifier": classifier
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print(f"\nModel saved successfully: {MODEL_PATH}")



def main():
    """Run the complete model training and evaluation process."""

    try:
        # Load datasets
        cleaned_data = load_csv(CLEANED_DATA)
        train_features = load_csv(TRAIN_FEATURES)
        test_features = load_csv(TEST_FEATURES)

        # Validate datasets
        validate_data(cleaned_data, train_features, test_features)

        # Prepare raw training text for cross-validation
        train_ids = {row["ticket_id"] for row in train_features}

        training_rows = [
            row for row in cleaned_data
            if row["ticket_id"] in train_ids
        ]

        X_train_text = [row["cleaned_text"] for row in training_rows]
        y_train_cv = [row["category"] for row in training_rows]

        # Run cross-validation on the training set
        cross_validate_models(X_train_text, y_train_cv)

        # Prepare TF-IDF training and testing data
        X_train, X_test, y_train, y_test, vectorizer = prepare_training_data(
            cleaned_data,
            train_features,
            test_features
        )

        # Train models
        baseline, classifier = train_models(X_train, y_train)

        # Evaluate models
        evaluate_models(baseline, classifier, X_test, y_test)

        # Save the trained model
        save_model(vectorizer, classifier)

        print("\nModel training and evaluation completed successfully.")

    except (FileNotFoundError, ValueError) as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()
