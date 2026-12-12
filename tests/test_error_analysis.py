
import pytest

from src.error_analysis import analyse_errors, summarize_errors


class DummyVectorizer:
    def transform(self, texts):
        return texts


class DummyClassifier:
    def predict(self, texts):
        return ["brakes", "other"]


@pytest.fixture
def sample_data():
    cleaned_data = [
        {
            "ticket_id": "AF-TEST-01",
            "customer_name": "Ali Khan",
            "vehicle": "Honda City 2018",
            "ticket_text": "Brake pedal feels soft.",
            "category": "brakes",
            "cleaned_text": "brake pedal feels soft",
        },
        {
            "ticket_id": "AF-TEST-02",
            "customer_name": "Usman Ahmed",
            "vehicle": "Suzuki Alto 2020",
            "ticket_text": "Need a previous service invoice.",
            "category": "other",
            "cleaned_text": "need previous service invoice",
        },
    ]

    test_features = [
        {"ticket_id": "AF-TEST-01", "category": "brakes"},
        {"ticket_id": "AF-TEST-02", "category": "other"},
    ]

    model_bundle = {
        "vectorizer": DummyVectorizer(),
        "classifier": DummyClassifier(),
    }

    return cleaned_data, test_features, model_bundle


def test_analyse_errors_returns_predictions(sample_data):
    cleaned_data, test_features, model_bundle = sample_data

    results = analyse_errors(
        cleaned_data,
        test_features,
        model_bundle
    )

    assert len(results) == 2
    assert results[0]["actual_category"] == "brakes"
    assert results[0]["predicted_category"] == "brakes"
    assert results[0]["is_error"] is False

    assert results[1]["actual_category"] == "other"
    assert results[1]["predicted_category"] == "other"
    assert results[1]["is_error"] is False


def test_analyse_errors_rejects_empty_data(sample_data):
    cleaned_data, test_features, model_bundle = sample_data

    with pytest.raises(ValueError, match="cannot be empty"):
        analyse_errors([], test_features, model_bundle)




def test_analyse_errors_rejects_missing_cleaned_columns(sample_data):
    cleaned_data, test_features, model_bundle = sample_data

    cleaned_data[0].pop("vehicle")

    with pytest.raises(ValueError, match="missing required columns"):
        analyse_errors(cleaned_data, test_features, model_bundle)


def test_analyse_errors_rejects_duplicate_test_ids(sample_data):
    cleaned_data, test_features, model_bundle = sample_data

    test_features.append(test_features[0].copy())

    with pytest.raises(ValueError, match="Duplicate ticket IDs"):
        analyse_errors(cleaned_data, test_features, model_bundle)


def test_analyse_errors_rejects_category_mismatch(sample_data):
    cleaned_data, test_features, model_bundle = sample_data

    test_features[0]["category"] = "engine"

    with pytest.raises(ValueError, match="Category mismatch"):
        analyse_errors(cleaned_data, test_features, model_bundle)



def test_analyse_errors_rejects_missing_ticket_id(sample_data):
    cleaned_data, test_features, model_bundle = sample_data

    test_features[0]["ticket_id"] = "AF-MISSING-99"

    with pytest.raises(ValueError, match="missing from cleaned data"):
        analyse_errors(cleaned_data, test_features, model_bundle)


def test_analyse_errors_rejects_empty_cleaned_text(sample_data):
    cleaned_data, test_features, model_bundle = sample_data

    cleaned_data[0]["cleaned_text"] = "   "

    with pytest.raises(ValueError, match="empty cleaned text"):
        analyse_errors(cleaned_data, test_features, model_bundle)





def test_summarize_errors_counts_misclassifications(sample_data):
    cleaned_data, test_features, model_bundle = sample_data

    results = analyse_errors(
        cleaned_data,
        test_features,
        model_bundle
    )

    # Simulate one incorrect prediction.
    results[0]["predicted_category"] = "maintenance"
    results[0]["is_error"] = True

    summary = summarize_errors(results)

    assert summary["total"] == 2
    assert summary["errors"] == 1
    assert summary["category_errors"]["brakes"] == 1
    assert summary["confusion_pairs"][("brakes", "maintenance")] == 1



