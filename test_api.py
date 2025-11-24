import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app import app, model_manager, tokenizer

client = TestClient(app)


# ---------------------------------------------------------
# Helper function
# ---------------------------------------------------------
def create_test_model():
    response = client.post("/models/create", json={
        "num_attention_heads": 2,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_labels": 6
    })
    assert response.status_code == 200
    return response.json()["model_id"]


# ---------------------------------------------------------
# TEST: Root endpoint
# ---------------------------------------------------------
def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "running" in response.json()["message"]


# ---------------------------------------------------------
# TEST: Model creation
# ---------------------------------------------------------
def test_create_model():
    model_id = create_test_model()
    assert model_id in model_manager.models


# ---------------------------------------------------------
# TEST: List models
# ---------------------------------------------------------
def test_list_models():
    client.post("/models/create", json={})
    response = client.get("/models")
    assert response.status_code == 200
    assert "available_models" in response.json()


# ---------------------------------------------------------
# TEST: Training endpoint (Mock Trainer)
# ---------------------------------------------------------
@patch("app.Trainer")
def test_train_model(mock_trainer):
    # Pretend training happens instantly
    mock_instance = MagicMock()
    mock_trainer.return_value = mock_instance

    model_id = create_test_model()

    response = client.post("/models/train", json={
        "model_id": model_id,
        "dataset": "goemotions_small",
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 1e-4
    })

    assert response.status_code == 200
    assert "trained successfully" in response.json()["message"]
    mock_instance.train.assert_called_once()


# ---------------------------------------------------------
# TEST: Prediction endpoint
# ---------------------------------------------------------
def test_predict():
    model_id = create_test_model()

    # Force model to produce stable output
    model = model_manager.get_model(model_id)
    for param in model.parameters():
        param.data.fill_(0.01)

    response = client.post("/models/predict", json={
        "model_id": model_id,
        "text": "I am extremely happy today!"
    })

    assert response.status_code == 200
    json = response.json()
    assert "emotion" in json
    assert "confidence" in json
    assert 0 <= json["confidence"] <= 1


# ---------------------------------------------------------
# TEST: Dataset loader sanity
# ---------------------------------------------------------
def test_small_dataset_loader():
    from app import load_goemotions_small

    dataset = load_goemotions_small(tokenizer, max_samples=20)

    assert len(dataset["train"]) == 20
    assert len(dataset["validation"]) == 4
    assert "input_ids" in dataset["train"][0]
    assert "labels" in dataset["train"][0]
