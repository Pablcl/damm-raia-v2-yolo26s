import json
import pytest
from app import model_config


def test_legacy_and_versioned_model_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(model_config, "ROOT", tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    assert model_config.model_settings()["path"] == "models/best.pt"
    (models / "active.json").write_text(
        json.dumps({"weights": "best_v1.pt", "version": "v1", "imgsz": 512})
    )
    settings = model_config.model_settings()
    assert settings["path"] == "models/best_v1.pt" and settings["imgsz"] == 512


def test_model_path_cannot_escape_models(tmp_path, monkeypatch):
    monkeypatch.setattr(model_config, "ROOT", tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    (models / "active.json").write_text(
        json.dumps({"weights": "../outside.pt", "imgsz": 512})
    )
    with pytest.raises(ValueError):
        model_config.model_settings()


def test_invalid_inference_resolution_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(model_config, "ROOT", tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    (models / "active.json").write_text(
        json.dumps({"weights": "best_v1.pt", "imgsz": 513})
    )
    with pytest.raises(ValueError):
        model_config.model_settings()


def test_experimental_profile_is_explicit_and_can_disable_multiscale(tmp_path, monkeypatch):
    monkeypatch.setattr(model_config, "ROOT", tmp_path)
    models = tmp_path / "models"
    profiles = models / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "candidate.json").write_text(
        json.dumps({"weights": "candidate.pt", "imgsz": 320, "multiscale": False}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAMM_MODEL_PROFILE", "candidate")
    settings = model_config.model_settings()
    assert settings["path"] == "models/candidate.pt"
    assert settings["imgsz"] == 320 and settings["multiscale"] is False
    monkeypatch.setenv("DAMM_MODEL_PROFILE", "../active")
    with pytest.raises(ValueError):
        model_config.model_settings()
    monkeypatch.delenv("DAMM_MODEL_PROFILE")
    assert model_config.model_settings()["path"] == "models/best.pt"
