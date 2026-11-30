
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from text_features import extract_features, load_tickets


def test_extract_features_creates_train_and_test_matrices():
    train_texts = [
        "brake pedal is not working",
        "engine warning light is on",
        "need an oil change",
    ]
    test_texts = ["brake pedal feels soft"]

    vectorizer, train_matrix, test_matrix = extract_features(
        train_texts, test_texts
    )

    features = vectorizer.get_feature_names_out().tolist()

    assert train_matrix.shape[0] == 3
    assert test_matrix.shape[0] == 1
    assert train_matrix.shape[1] > 0
    assert test_matrix.shape[1] == train_matrix.shape[1]
    assert "brake pedal" in features
    assert "engine warning" in features
    assert "oil change" in features


def test_vectorizer_fits_training_data_only():
    train_texts = ["brake pedal is working"]
    test_texts = ["zxqvword blorfphrase quuxterm"]

    vectorizer, train_matrix, test_matrix = extract_features(
        train_texts, test_texts
    )

    features = vectorizer.get_feature_names_out().tolist()

    assert "zxqvword" not in features
    assert "blorfphrase" not in features
    assert "quuxterm" not in features
    assert train_matrix.shape[1] == test_matrix.shape[1]
    assert test_matrix.shape[0] == 1
    assert test_matrix.nnz == 0


def test_extract_features_preserves_negation():
    vectorizer, train_matrix, test_matrix = extract_features(
        ["brakes are not working"],
        ["brakes are working"],
    )

    features = vectorizer.get_feature_names_out().tolist()

    assert "not" in features
    assert "not working" in features
    assert train_matrix.shape[1] == test_matrix.shape[1]


def test_extract_features_rejects_empty_training_list():
    with pytest.raises(ValueError, match="No training ticket texts"):
        extract_features([], ["brake pedal problem"])


def test_extract_features_rejects_empty_testing_list():
    with pytest.raises(ValueError, match="No testing ticket texts"):
        extract_features(["brake pedal problem"], [])


def test_extract_features_rejects_empty_ticket():
    with pytest.raises(ValueError, match="Ticket text cannot be empty"):
        extract_features(
            ["engine is overheating", "   "],
            ["brake pedal problem"],
        )


def test_extract_features_rejects_punctuation_only_training_text():
    with pytest.raises(ValueError, match="No usable words found"):
        extract_features(["!!! ??? ..."], ["brake pedal problem"])


def test_load_tickets_rejects_extra_csv_values(tmp_path, monkeypatch):
    csv_file = tmp_path / "invalid_tickets.csv"

    csv_file.write_text(
        "ticket_id,category,cleaned_text\n"
        "AF-1001,engine,engine overheating,unexpected value\n",
        encoding="utf-8",
    )

    monkeypatch.setattr("text_features.INPUT_FILE", csv_file)

    with pytest.raises(ValueError, match="unexpected extra values"):
        load_tickets()
