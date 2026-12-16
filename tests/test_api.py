
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.api import create_app


@pytest.fixture
def client():
    """Create a test API client with a small trained model."""

    training_texts = [
        "brake pedal feels soft",
        "brake fluid is leaking",
        "engine makes loud noise",
        "check engine warning light"
    ]

    training_labels = [
        "brakes",
        "brakes",
        "engine",
        "engine"
    ]

    vectorizer = TfidfVectorizer()
    training_features = vectorizer.fit_transform(training_texts)

    classifier = LogisticRegression(random_state=42)
    classifier.fit(training_features, training_labels)

    model_bundle = {
        "vectorizer": vectorizer,
        "classifier": classifier
    }

    app = create_app(model_bundle)
    app.config["TESTING"] = True

    return app.test_client()


def test_health_endpoint(client):
    """The health endpoint should return a successful response."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json["status"] == "healthy"


def test_predict_valid_ticket(client):
    """A valid workshop ticket should receive a prediction."""

    response = client.post(
        "/predict",
        json={
            "ticket_text": "The brake pedal feels soft."
        }
    )

    assert response.status_code == 200
    assert response.json["predicted_category"] == "brakes"
    assert "ticket_text" in response.json


def test_predict_rejects_missing_ticket_text(client):
    """A request without ticket_text should return an error."""

    response = client.post("/predict", json={})

    assert response.status_code == 400
    assert "required" in response.json["error"]


def test_predict_rejects_empty_ticket_text(client):
    """An empty ticket description should be rejected."""

    response = client.post(
        "/predict",
        json={"ticket_text": "   "}
    )

    assert response.status_code == 400
    assert "cannot be empty" in response.json["error"]


def test_predict_rejects_non_string_ticket_text(client):
    """Ticket text must be a string."""

    response = client.post(
        "/predict",
        json={"ticket_text": 123}
    )

    assert response.status_code == 400
    assert "must be a string" in response.json["error"]


def test_predict_rejects_non_json_request(client):
    """Requests must use JSON content type."""

    response = client.post(
        "/predict",
        data="ticket_text=brake+problem",
        content_type="text/plain"
    )

    assert response.status_code == 400
    assert "application/json" in response.json["error"]


def test_predict_rejects_malformed_json(client):
    """Malformed JSON should return a clear error response."""

    response = client.post(
        "/predict",
        data='{"ticket_text": ',
        content_type="application/json"
    )

    assert response.status_code == 400
    assert response.json["error"] == (
        "Request body must be a valid JSON object."
    )
