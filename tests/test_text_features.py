
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from text_features import extract_features, load_tickets

def test_extract_features_creates_tfidf_matrix():
    texts = [
        "brake pedal is not working",
        "engine warning light is on",
        "need an oil change",
    ]

    vectorizer, matrix = extract_features(texts)

    features = vectorizer.get_feature_names_out().tolist()

    assert matrix.shape[0] == 3
    assert matrix.shape[1] > 0
    assert "brake pedal" in features
    assert "engine warning" in features
    assert "oil change" in features


def test_extract_features_preserves_negation():
    vectorizer, matrix = extract_features(
        ["brakes are not working"]
    )

    features = vectorizer.get_feature_names_out().tolist()

    assert "not" in features
    assert "not working" in features


def test_extract_features_rejects_empty_list():
    with pytest.raises(ValueError, match="No ticket texts provided"):
        extract_features([])


def test_extract_features_rejects_empty_ticket():
    with pytest.raises(ValueError, match="Ticket text cannot be empty"):
        extract_features(["engine is overheating", "   "])

def test_extract_features_rejects_punctuation_only_text():
    with pytest.raises(ValueError, match="No usable words found"):
        extract_features(["!!! ??? ..."])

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
