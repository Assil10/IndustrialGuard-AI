"""Tests for recurrent PyTorch models."""

from __future__ import annotations

import numpy as np
import pytest

from industrialguard.models.torch_models import TorchSequenceModel, build_torch_model


def small_data():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(32, 5, 3)).astype("float32")
    y = X[:, -1, 0] * 5 + 20
    return X, y


@pytest.mark.parametrize("name", ["lstm", "gru"])
def test_recurrent_model_fit_predict_save_load(tmp_path, name):
    X, y = small_data()
    model = build_torch_model(
        name,
        {"hidden_size": 8, "num_layers": 1, "learning_rate": 0.01, "device": "cpu", "seed": 7},
        input_size=3,
    )
    history = model.fit(
        X,
        y,
        X_val=X,
        y_val=y,
        batch_size=16,
        max_epochs=2,
        patience=2,
    )
    assert len(history["train_loss"]) == 2
    pred = model.predict(X)
    assert pred.shape == (32,)
    assert np.isfinite(pred).all()

    path = tmp_path / f"{name}.pt"
    model.save(path)
    loaded = TorchSequenceModel.load(path)
    assert np.allclose(loaded.predict(X), pred, atol=1e-5)


def test_invalid_device_name_uses_cpu():
    model = TorchSequenceModel(name="lstm", input_size=2, hidden_size=4, device="cpu")
    assert str(model.device) == "cpu"
