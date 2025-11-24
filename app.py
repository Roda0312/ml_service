import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any, List

from transformers import (
    BertConfig,
    BertTokenizerFast,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
)

import torch
from datasets import load_dataset

# ---------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------
app = FastAPI(title="Emotion Classification Service")


# ---------------------------------------------------------
# Model Registry
# ---------------------------------------------------------
class ModelManager:
    def __init__(self):
        # Maps model_id → {"config": BertConfig, "model": model}
        self.models: Dict[str, Dict[str, Any]] = {}

    def create_model(self, config_dict: dict):
        model_id = str(uuid.uuid4())

        # Build BERT config dynamically from user parameters
        try:
            config = BertConfig(**config_dict)
        except TypeError as e:
            raise HTTPException(status_code=400, detail=str(e))

        # Force classification task
        if not hasattr(config, "num_labels"):
            config.num_labels = 6  # default number of emotions

        model = BertForSequenceClassification(config)

        self.models[model_id] = {
            "config": config,
            "model": model,
        }
        return model_id

    def get_model(self, model_id: str):
        if model_id not in self.models:
            raise HTTPException(status_code=404, detail="Model not found")
        return self.models[model_id]["model"]

    def list_models(self):
        return list(self.models.keys())


model_manager = ModelManager()


# ---------------------------------------------------------
# Shared Tokenizer
# ---------------------------------------------------------
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")


# ---------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------
class CreateModelRequest(BaseModel):
    num_attention_heads: Optional[int] = 12
    hidden_size: Optional[int] = 768
    num_hidden_layers: Optional[int] = 12
    num_labels: Optional[int] = 6


class TrainModelRequest(BaseModel):
    model_id: str
    dataset: Optional[str] = 'goemotions_small'
    epochs: Optional[int] = 5
    learning_rate: Optional[float] = 1e-4
    batch_size: Optional[int] = 16


class PredictRequest(BaseModel):
    model_id: str
    text: str


# mapping from 27 classes to 6 emotion groups
GOEMOTIONS_6 = {
    0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance",
    4: "approval", 5: "caring", 6: "confusion", 7: "curiosity",
    8: "desire", 9: "disappointment", 10: "disapproval", 11: "disgust",
    12: "embarrassment", 13: "excitement", 14: "fear", 15: "gratitude",
    16: "grief", 17: "joy", 18: "love", 19: "nervousness",
    20: "optimism", 21: "pride", 22: "realization", 23: "relief",
    24: "remorse", 25: "sadness", 26: "surprise", 27: "neutral"
}

SIX_LABEL_MAP = {
    "anger": 0,
    "disgust": 1,
    "fear": 2,
    "joy": 3,
    "sadness": 4,
    "surprise": 5
}

# Reverse map for inference
ID2LABEL = {v: k for k, v in SIX_LABEL_MAP.items()}


def map_to_6_classes(labels):
    # GoEmotions is multi-label; choose the first mapped label
    mapped = []
    for lbl in labels:
        emotion_name = GOEMOTIONS_6[lbl]
        if emotion_name in SIX_LABEL_MAP:
            mapped.append(SIX_LABEL_MAP[emotion_name])

    if len(mapped) == 0:
        return None  # discard samples that don't map
    return mapped[0]


def load_goemotions(tokenizer):
    dataset = load_dataset("go_emotions")

    def preprocess(example):
        mapped_label = map_to_6_classes(example["labels"])
        if mapped_label is None:
            return None

        enc = tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )
        enc["labels"] = mapped_label
        return enc

    def remove_other_emotions(example):
        return map_to_6_classes(example["labels"]) is not None

    dataset = dataset.filter(remove_other_emotions)
    dataset = dataset.map(preprocess, remove_columns=dataset["train"].column_names)

    dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return dataset


def load_goemotions_small(tokenizer, max_samples=200):
    full = load_goemotions(tokenizer)

    small_train = full["train"].shuffle(seed=42).select(range(max_samples))
    small_val = full["validation"].shuffle(seed=42).select(range(max_samples // 5))
    small_test = full["test"].shuffle(seed=42).select(range(max_samples // 5))

    return {"train": small_train, "validation": small_val, "test": small_test}


def encode(texts, labels):
    enc = tokenizer(texts, truncation=True, padding=True)
    enc["labels"] = labels
    return enc

# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------

# 1. Create Model ------------------------------------------
@app.post("/models/create")
def create_model(req: CreateModelRequest):
    config = vars(req)
    model_id = model_manager.create_model(config)
    return {"model_id": model_id, "message": "Model created successfully"}


# 2. Train Model -------------------------------------------
@app.post("/models/train")
def train_model(req: TrainModelRequest):
    model = model_manager.get_model(req.model_id)
    model.train()

    if req.dataset == 'goemotions':
        # Load GoEmotions dataset
        dataset = load_goemotions(tokenizer)
    elif req.dataset == 'goemotions_small':
        dataset = load_goemotions_small(tokenizer)
    else:
        raise HTTPException(status_code=404, detail="Dataset not found")

    training_args = TrainingArguments(
        output_dir=f"./outputs/{req.model_id}",
        eval_strategy='epoch',
        num_train_epochs=req.epochs,
        per_device_train_batch_size=req.batch_size,
        per_device_eval_batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        save_strategy="epoch",
        load_best_model_at_end=True,
        dataloader_pin_memory=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
    )

    trainer.train()
    trainer.save_model(f"./saved_models/{req.model_id}")
    tokenizer.save_pretrained(f"./saved_models/{req.model_id}")

    return {"message": f"Model {req.model_id} trained successfully"}



# 3. Inference ----------------------------------------------
@app.post("/models/predict")
def predict(req: PredictRequest):
    model = model_manager.get_model(req.model_id)
    model.eval()

    inputs = tokenizer(req.text, return_tensors="pt", truncation=True)
    logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)

    label_id = torch.argmax(probs).item()
    emotion = ID2LABEL[label_id]

    return {
        "emotion": emotion,
        "confidence": probs[0][label_id].item()
    }



# 4. List Models ---------------------------------------------
@app.get("/models")
def list_models():
    return {"available_models": model_manager.list_models()}


# 5. Root ----------------------------------------------------
@app.get("/")
def root():
    return {"message": "Emotion Classification Service is running"}