import csv

import pytest

from datasets.loaders import labeled_dataset
from ml import pipeline
from ml.encoders.text_encoder import _hash_tokenize
from preprocessing.text_processor import get_text_encoder, preprocess_text
from training import train as training_module
from training.train import train


def test_text_hash_tokenizer_is_stable_and_repeatable():
    first = _hash_tokenize("same words")
    second = _hash_tokenize("same words")
    assert first.tolist() == second.tolist()


def test_labeled_training_evaluates_and_saves_checkpoint(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    raw_dir = project_root / "datasets" / "raw"
    raw_dir.mkdir(parents=True)
    dataset_path = raw_dir / "labeled.csv"
    with dataset_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label", "text"])
        writer.writeheader()
        for index in range(10):
            writer.writerow({
                "label": "credible",
                "text": f"Verified source confirmed the reported result record {index}.",
            })
            writer.writerow({
                "label": "needs_review",
                "text": f"Unverified rumor contradicts the available evidence record {index}.",
            })

    monkeypatch.setattr(labeled_dataset, "BASE_DIR", project_root)
    monkeypatch.setattr(training_module, "BASE_DIR", project_root)
    monkeypatch.setattr(training_module.DEFAULT_CONFIG, "checkpoint_dir", "models/checkpoints")

    result = train(epochs=1, batch_size=8, dataset="labeled.csv")

    assert result["status"] == "completed"
    assert result["trained"] is True
    assert result["dataset"]["samples"] == 20
    assert result["dataset"]["class_counts"] == {"credible": 10, "needs_review": 10}
    assert result["best_validation"]["samples"] == 4
    assert len(result["best_validation"]["confusion_matrix"]) == 2
    assert 0 <= result["best_validation"]["accuracy"] <= 1
    assert result["checkpoint"].replace("\\", "/") == "models/checkpoints/nexus-multimodal.pt"
    checkpoint_path = project_root / result["checkpoint"]
    assert checkpoint_path.is_file()

    original_model = pipeline._MODEL
    original_metadata = pipeline._CHECKPOINT_METADATA
    original_checkpoint_path = pipeline._CHECKPOINT_PATH
    try:
        pipeline._MODEL = None
        pipeline._CHECKPOINT_METADATA = None
        pipeline._CHECKPOINT_PATH = checkpoint_path
        loaded_model = pipeline.get_model()
        assert loaded_model is pipeline.get_model()
        assert get_text_encoder() is loaded_model.text_encoder
        assert pipeline.get_checkpoint_info()["dataset"]["filename"] == "labeled.csv"
        inference = pipeline.run_multimodal_analysis({"text": preprocess_text("A verified source report.")})
        assert "trained NEXUS checkpoint" in inference["model_note"]
    finally:
        pipeline._MODEL = original_model
        pipeline._CHECKPOINT_METADATA = original_metadata
        pipeline._CHECKPOINT_PATH = original_checkpoint_path


def test_labeled_training_rejects_untrusted_dataset_paths(tmp_path, monkeypatch):
    raw_dir = tmp_path / "datasets" / "raw"
    raw_dir.mkdir(parents=True)
    monkeypatch.setattr(labeled_dataset, "BASE_DIR", tmp_path)

    with pytest.raises(ValueError, match="inside datasets/raw"):
        labeled_dataset.load_labeled_dataset("..\\outside.csv")
