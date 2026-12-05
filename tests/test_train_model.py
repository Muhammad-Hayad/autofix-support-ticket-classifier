import pytest

from src.train_model import load_csv, validate_data
from src.train_model import train_models
from src.train_model import evaluate_models
from src.train_model import save_model
from src.train_model import main


def test_load_csv_missing_file():
    """A missing CSV should raise a clear error."""

    with pytest.raises(FileNotFoundError, match="Required file not found"):
        load_csv("missing_file.csv")


def test_validate_data_rejects_empty_cleaned_data():
    """An empty cleaned dataset should be rejected."""

    with pytest.raises(ValueError, match="cleaned dataset is empty"):
        validate_data([], [{"ticket_id": "1"}], [{"ticket_id": "2"}])


def test_validate_data_rejects_empty_training_features():
    """Empty training features should be rejected."""

    with pytest.raises(ValueError, match="Training or testing features are empty"):
        validate_data(
            [{"ticket_id": "1", "category": "engine", "cleaned_text": "engine noise"}],
            [],
            [{"ticket_id": "1"}]
        )



def test_validate_data_rejects_missing_required_columns():
    """A cleaned dataset without required columns should be rejected."""

    cleaned_data = [
        {
            "ticket_id": "1",
            "cleaned_text": "engine noise"
            # category is intentionally missing
        }
    ]

    train_features = [{"ticket_id": "1"}]
    test_features = [{"ticket_id": "2"}]

    with pytest.raises(ValueError, match="missing required columns"):
        validate_data(cleaned_data, train_features, test_features)


def test_validate_data_rejects_overlapping_ids():
    """A ticket must not appear in both training and testing data."""

    cleaned_data = [
        {
            "ticket_id": "1",
            "category": "engine",
            "cleaned_text": "engine noise"
        }
    ]

    train_features = [{"ticket_id": "1"}]
    test_features = [{"ticket_id": "1"}]

    with pytest.raises(ValueError, match="overlapping ticket IDs"):
        validate_data(cleaned_data, train_features, test_features)



def test_validate_data_rejects_empty_ticket_text():
    """A ticket with empty cleaned text should be rejected."""

    cleaned_data = [
        {
            "ticket_id": "1",
            "category": "engine",
            "cleaned_text": "   "
        },
        {
            "ticket_id": "2",
            "category": "brakes",
            "cleaned_text": "brake noise"
        }
    ]

    train_features = [{"ticket_id": "1"}]
    test_features = [{"ticket_id": "2"}]

    with pytest.raises(ValueError, match="Empty ticket text"):
        validate_data(cleaned_data, train_features, test_features)




def test_validate_data_rejects_empty_category():
    """A ticket with an empty category should be rejected."""

    cleaned_data = [
        {
            "ticket_id": "1",
            "category": "   ",
            "cleaned_text": "engine noise"
        },
        {
            "ticket_id": "2",
            "category": "brakes",
            "cleaned_text": "brake noise"
        }
    ]

    train_features = [{"ticket_id": "1"}]
    test_features = [{"ticket_id": "2"}]

    with pytest.raises(ValueError, match="Empty category"):
        validate_data(cleaned_data, train_features, test_features)



def test_validate_data_accepts_valid_data(capsys):
    """Valid cleaned data and matching train/test IDs should pass."""

    cleaned_data = [
        {
            "ticket_id": "1",
            "category": "engine",
            "cleaned_text": "engine noise"
        },
        {
            "ticket_id": "2",
            "category": "brakes",
            "cleaned_text": "brake noise"
        }
    ]

    train_features = [{"ticket_id": "1"}]
    test_features = [{"ticket_id": "2"}]

    validate_data(cleaned_data, train_features, test_features)

    captured = capsys.readouterr()
    assert "Dataset validation passed." in captured.out


def test_train_models_returns_trained_models():
    """Both models should train and return predictions."""

    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [
        "engine noise warning light",
        "engine overheating problem",
        "brake pedal making noise",
        "brakes are not working"
    ]

    labels = ["engine", "engine", "brakes", "brakes"]

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(texts)

    baseline, classifier = train_models(X_train, labels)

    assert baseline.predict(X_train).shape == (4,)
    assert classifier.predict(X_train).shape == (4,)



def test_evaluate_models_returns_valid_accuracy():
    """Model evaluation should return a valid accuracy score."""

    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [
        "engine noise warning light",
        "engine overheating problem",
        "brake pedal making noise",
        "brakes are not working"
    ]

    labels = ["engine", "engine", "brakes", "brakes"]

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(texts)

    baseline, classifier = train_models(X_train, labels)

    accuracy = evaluate_models(
        baseline,
        classifier,
        X_train,
        labels
    )

    assert 0.0 <= accuracy <= 1.0


def test_save_model_creates_loadable_bundle(tmp_path, monkeypatch):
    """The saved model should contain a loadable vectorizer and classifier."""

    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer

    import src.train_model as training

    texts = [
        "engine noise",
        "engine overheating",
        "brake noise",
        "brake failure"
    ]

    labels = ["engine", "engine", "brakes", "brakes"]

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(texts)

    _, classifier = train_models(X_train, labels)

    model_path = tmp_path / "ticket_classifier.joblib"

    monkeypatch.setattr(training, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(training, "MODEL_PATH", model_path)

    save_model(vectorizer, classifier)

    bundle = joblib.load(model_path)

    assert "vectorizer" in bundle
    assert "classifier" in bundle
    assert len(bundle["vectorizer"].get_feature_names_out()) > 0



def test_main_handles_missing_file(monkeypatch, capsys):
    """Main should display a clear error if a required file is missing."""

    import src.train_model as training

    def mock_load_csv(file_path):
        raise FileNotFoundError("Required file not found: test.csv")

    monkeypatch.setattr(training, "load_csv", mock_load_csv)

    main()

    captured = capsys.readouterr()

    assert "Error:" in captured.out
    assert "Required file not found" in captured.out
    assert "Model training and evaluation completed successfully." not in captured.out


def test_main_completes_successfully(monkeypatch, capsys):
    """Main should complete training and evaluation with valid project data."""

    import src.train_model as training

    # Avoid overwriting the actual saved model during this test.
    monkeypatch.setattr(training, "save_model", lambda vectorizer, classifier: None)

    training.main()

    captured = capsys.readouterr()

    assert "Dataset validation passed." in captured.out
    assert "Both models trained successfully." in captured.out
    assert "Model training and evaluation completed successfully." in captured.out




