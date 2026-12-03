"""Train the NEXUS fusion model on labeled records or run a synthetic smoke test."""
import argparse
import json
import logging
import math
import os
import random
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from datasets.loaders.labeled_dataset import LabeledExample, load_labeled_dataset
from ml.pipeline import CLASS_NAMES, NexusAIModel
from backend.app.core.config import BASE_DIR
from ml.utils.device import DEVICE
from training.config import DEFAULT_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nexus.train")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def synthetic_batch(batch_size: int, model: NexusAIModel):
    """Generates a synthetic labeled batch shaped like real encoder output,
    so the trainable NEXUS components (projection onward) can be exercised
    without needing a real dataset or GPU-heavy encoders during a quick
    smoke-training run."""
    raw = {
        "image": torch.randn(batch_size, model.image_encoder.embed_dim),
        "text": torch.randn(batch_size, model.text_encoder.embed_dim),
    }
    quality = {
        "image": torch.rand(batch_size, 4),
        "text": torch.rand(batch_size, 4),
    }
    labels = torch.randint(0, 2, (batch_size,))
    return raw, quality, labels


def _new_model() -> NexusAIModel:
    return NexusAIModel(freeze_encoders=DEFAULT_CONFIG.freeze_encoders).to(DEVICE)


def _train_synthetic(epochs: int, batch_size: int, steps_per_epoch: int, learning_rate: float):
    set_seed(DEFAULT_CONFIG.seed)
    model = _new_model()
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=learning_rate, weight_decay=DEFAULT_CONFIG.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        for _ in range(steps_per_epoch):
            raw, quality, labels = synthetic_batch(batch_size, model)
            raw = {k: v.to(DEVICE) for k, v in raw.items()}
            quality = {k: v.to(DEVICE) for k, v in quality.items()}
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            out = model(raw, quality)
            loss = criterion(out["logits"], labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            correct += (out["logits"].argmax(-1) == labels).sum().item()
            total += labels.size(0)

        avg_loss = epoch_loss / steps_per_epoch
        acc = correct / total
        history.append({"epoch": epoch + 1, "loss": avg_loss, "accuracy": acc})
        logger.info("Epoch %d/%d - loss=%.4f acc=%.4f", epoch + 1, epochs, avg_loss, acc)

    return history


def _stratified_split(examples: list[LabeledExample]) -> tuple[list[int], list[int]]:
    rng = random.Random(DEFAULT_CONFIG.seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for label in range(len(CLASS_NAMES)):
        class_indices = [i for i, example in enumerate(examples) if example.label == label]
        if len(class_indices) < 3:
            raise ValueError(f"Need at least 3 labeled examples for class '{CLASS_NAMES[label]}'.")
        rng.shuffle(class_indices)
        validation_count = max(1, math.ceil(len(class_indices) * 0.2))
        validation_indices.extend(class_indices[:validation_count])
        train_indices.extend(class_indices[validation_count:])
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return train_indices, validation_indices


def _batches(examples: list[LabeledExample], indices: list[int], batch_size: int, shuffle: bool):
    grouped: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index in indices:
        grouped[tuple(sorted(examples[index].embeddings))].append(index)

    batches: list[list[int]] = []
    for group_indices in grouped.values():
        if shuffle:
            random.shuffle(group_indices)
        batches.extend(
            group_indices[start:start + batch_size]
            for start in range(0, len(group_indices), batch_size)
        )
    if shuffle:
        random.shuffle(batches)
    return batches


def _make_batch(examples: list[LabeledExample], indices: list[int]):
    modalities = examples[indices[0]].embeddings
    embeddings = {
        modality: torch.cat([examples[index].embeddings[modality] for index in indices]).to(DEVICE)
        for modality in modalities
    }
    quality = {
        modality: torch.cat([examples[index].quality[modality] for index in indices]).to(DEVICE)
        for modality in modalities
    }
    labels = torch.tensor([examples[index].label for index in indices], dtype=torch.long, device=DEVICE)
    return embeddings, quality, labels


def _evaluate(model: NexusAIModel, examples: list[LabeledExample], indices: list[int], batch_size: int) -> dict:
    model.eval()
    confusion = [[0 for _ in CLASS_NAMES] for _ in CLASS_NAMES]
    loss_total = 0.0
    total = 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch_indices in _batches(examples, indices, batch_size, shuffle=False):
            embeddings, quality, labels = _make_batch(examples, batch_indices)
            logits = model(embeddings, quality)["logits"]
            loss_total += criterion(logits, labels).item() * len(batch_indices)
            predictions = logits.argmax(dim=-1)
            for expected, predicted in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
                confusion[expected][predicted] += 1
            total += len(batch_indices)

    per_class = {}
    for label_index, label in enumerate(CLASS_NAMES):
        true_positive = confusion[label_index][label_index]
        actual = sum(confusion[label_index])
        predicted = sum(row[label_index] for row in confusion)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
            "support": actual,
        }
    accuracy = sum(confusion[index][index] for index in range(len(CLASS_NAMES))) / max(total, 1)
    macro_f1 = sum(item["f1"] for item in per_class.values()) / len(CLASS_NAMES)
    return {
        "loss": round(loss_total / max(total, 1), 4),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "samples": total,
    }


def _save_checkpoint(model: NexusAIModel, metadata: dict) -> Path:
    checkpoint_dir = (BASE_DIR / DEFAULT_CONFIG.checkpoint_dir).resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "nexus-multimodal.pt"
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=checkpoint_dir, suffix=".tmp", delete=False) as stream:
            temporary_path = stream.name
        torch.save({"state_dict": model.state_dict(), "metadata": metadata}, temporary_path)
        os.replace(temporary_path, checkpoint_path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return checkpoint_path


def _train_labeled(
    epochs: int, batch_size: int, learning_rate: float, dataset_filename: str
) -> dict:
    set_seed(DEFAULT_CONFIG.seed)
    model = _new_model()
    model.eval()
    examples, dataset_summary = load_labeled_dataset(dataset_filename, model)
    train_indices, validation_indices = _stratified_split(examples)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=DEFAULT_CONFIG.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    history = []
    best_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict | None = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for batch_indices in _batches(examples, train_indices, batch_size, shuffle=True):
            embeddings, quality, labels = _make_batch(examples, batch_indices)
            optimizer.zero_grad(set_to_none=True)
            logits = model(embeddings, quality)["logits"]
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0
            )
            optimizer.step()
            train_loss += loss.item() * len(batch_indices)
            train_correct += (logits.argmax(dim=-1) == labels).sum().item()
            train_total += len(batch_indices)

        validation = _evaluate(model, examples, validation_indices, batch_size)
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss / max(train_total, 1), 4),
            "train_accuracy": round(train_correct / max(train_total, 1), 4),
            "validation": validation,
        }
        history.append(epoch_metrics)
        logger.info(
            "Labeled epoch %d/%d - validation loss=%.4f accuracy=%.4f macro_f1=%.4f",
            epoch + 1, epochs, validation["loss"], validation["accuracy"], validation["macro_f1"],
        )
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            best_metrics = validation
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    if best_state is None or best_metrics is None:
        raise RuntimeError("Training finished without producing a validated checkpoint.")
    model.load_state_dict(best_state)
    checkpoint_metadata = {
        "trained": True,
        "dataset": dataset_summary,
        "classes": CLASS_NAMES,
        "training_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "metrics": best_metrics,
        "best_epoch": max(history, key=lambda item: item["validation"]["macro_f1"])["epoch"],
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": DEFAULT_CONFIG.seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    checkpoint_path = _save_checkpoint(model, checkpoint_metadata)
    return {
        "status": "completed",
        "dataset": dataset_summary,
        "history": history,
        "best_validation": best_metrics,
        "checkpoint": str(checkpoint_path.relative_to(BASE_DIR)),
        "trained": True,
    }


def train(
    epochs: int,
    batch_size: int,
    steps_per_epoch: int = 20,
    learning_rate: float | None = None,
    dataset: str = "synthetic",
) -> list[dict] | dict:
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers.")
    resolved_learning_rate = learning_rate if learning_rate is not None else DEFAULT_CONFIG.learning_rate
    if not 0 < resolved_learning_rate <= 1:
        raise ValueError("learning_rate must be greater than 0 and no greater than 1.")
    if dataset == "synthetic":
        return _train_synthetic(epochs, batch_size, steps_per_epoch, resolved_learning_rate)
    return _train_labeled(epochs, batch_size, resolved_learning_rate, dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.batch_size)
    parser.add_argument("--dataset", default="synthetic", help="synthetic or a labeled file in datasets/raw")
    args = parser.parse_args()
    print(json.dumps(train(args.epochs, args.batch_size, dataset=args.dataset), indent=2))
