# Emotion Classification Service

A FastAPI-based machine learning service for creating, training, and running inference on BERT-based emotion classification models.
Supports Python 3.12, HuggingFace Transformers, and the GoEmotions dataset.

## Features

* Create BERT models with configurable parameters

* Train models on:

    * Full GoEmotions dataset

    * Small GoEmotions subset for quick CPU training

* Predict emotion (anger, disgust, fear, joy, sadness, surprise) from text

* List all available models

## Installation

1. Clone the repository
    ```
    git clone https://github.com/Roda0312/ml_service.git
    ```
2. Create a virtual environment using Python 3.12, for example:
    ```
    python3.12 -m venv venv
    source venv/bin/activate
    ```
3. Install dependencies
    ```
    pip install -r requirements.txt 
    ```
## Running the API
Start the FastAPI server:
```
uvicorn app:app --reload
```
Open the following link: http://localhost:8000/docs
### API Endpoints
1. POST /models/create

    Example:
    ```
    {
      "num_attention_heads": 12,
      "hidden_size": 768,
      "num_hidden_layers": 12,
      "num_labels": 6
    }
    ```
    Response:
    ```
    {
      "model_id": "generated-uuid",
      "message": "Model created successfully"
    }
    ```
2. POST /models/train

    Example:
    ```
    {
      "model_id": "your-model-id",
      "dataset": "goemotions_small",
      "epochs": 3,
      "batch_size": 16,
      "learning_rate": 0.0001
    }
    ```
    Datasets:

    "goemotions" — full dataset
    
    "goemotions_small" — ~200 samples (default / faster)

3. POST /models/predict

    Example:
    ```
    {
      "model_id": "your-model-id",
      "text": "I feel fantastic today!"
    }
    ```
    Response:
    ```
    {
      "emotion": "joy",
      "confidence": 0.92
    }
    ```
4. GET /models

    Example:
    ```
    {
      "available_models": ["id1", "id2", "..."]
    }
    ```

## Testing
Run all tests:
```
pytest -q
```