"""PyTorch recurrent models for windowed RUL regression."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from ..config import resolve_path
from ..logging_utils import get_logger
from ..utils.io import utc_now
from ..utils.seed import set_seed
from .base import RULModel

logger = get_logger("industrialguard.models.torch")


class SequenceDataset(Dataset):
    """Simple window/target dataset."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(np.asarray(X, dtype="float32"))
        self.y = torch.as_tensor(np.asarray(y, dtype="float32")).view(-1, 1)

    def __len__(self) -> int:
        return int(len(self.X))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]


class _RecurrentNet(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        cell_type: str,
    ):
        super().__init__()
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :])


class TorchSequenceModel(RULModel):
    """LSTM/GRU regressor with early stopping, checkpointing and TensorBoard logs."""

    def __init__(
        self,
        *,
        name: str = "lstm",
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str = "auto",
        seed: int = 42,
    ):
        if name.lower() not in {"lstm", "gru"}:
            raise ValueError(f"Unsupported recurrent model: {name}")
        self.name = name.lower()
        self.config: dict[str, Any] = {
            "name": self.name,
            "input_size": int(input_size),
            "hidden_size": int(hidden_size),
            "num_layers": int(num_layers),
            "dropout": float(dropout),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "device": str(device),
            "seed": int(seed),
            "created_at": utc_now(),
        }
        self.device = self._resolve_device(device)
        # Seed before model initialization so weight draws are reproducible.
        set_seed(int(seed))
        self.net = _RecurrentNet(
            input_size=int(input_size),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            dropout=float(dropout),
            cell_type=self.name,
        ).to(self.device)
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; falling back to CPU")
            return torch.device("cpu")
        return torch.device(device)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        batch_size: int = 256,
        max_epochs: int = 60,
        patience: int = 8,
        grad_clip: float = 1.0,
        checkpoint_path: str | Path | None = None,
        tensorboard_dir: str | Path | None = None,
    ) -> dict:
        """Train with AdamW + MSE, early stopping on validation loss."""
        train_dataset = SequenceDataset(X_train, y_train)
        val_dataset = SequenceDataset(X_val, y_val) if X_val is not None and y_val is not None else None
        num_workers = 0
        generator = torch.Generator().manual_seed(self.config["seed"])
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
        )
        val_loader = (
            DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            if val_dataset is not None
            else None
        )

        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )
        writer = None
        if tensorboard_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                writer = SummaryWriter(log_dir=str(resolve_path(tensorboard_dir)))
            except ImportError:  # pragma: no cover - tensorboard is optional at runtime
                logger.warning("TensorBoard unavailable; continuing without scalar logging")

        best_loss = math.inf
        best_state: dict[str, torch.Tensor] | None = None
        epochs_without_improvement = 0

        for epoch in range(1, int(max_epochs) + 1):
            self.net.train()
            train_losses: list[float] = []
            for features, target in train_loader:
                features = features.to(self.device)
                target = target.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                prediction = self.net(features)
                loss = criterion(prediction, target)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            mean_train_loss = float(np.mean(train_losses))
            self.history["train_loss"].append(mean_train_loss)

            val_loss = mean_train_loss
            if val_loader is not None:
                self.net.eval()
                val_losses: list[float] = []
                with torch.no_grad():
                    for features, target in val_loader:
                        features = features.to(self.device)
                        target = target.to(self.device)
                        val_losses.append(float(criterion(self.net(features), target).cpu()))
                val_loss = float(np.mean(val_losses))
                scheduler.step(val_loss)
            self.history["val_loss"].append(val_loss)

            if writer is not None:
                writer.add_scalar("loss/train", mean_train_loss, epoch)
                writer.add_scalar("loss/val", val_loss, epoch)

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = copy.deepcopy(self.net.state_dict())
                epochs_without_improvement = 0
                if checkpoint_path is not None:
                    self._write_checkpoint(checkpoint_path, epoch, best_loss)
            else:
                epochs_without_improvement += 1

            if epoch <= 3 or epoch % 5 == 0 or epochs_without_improvement == int(patience):
                logger.info(
                    "%s epoch %d/%d train=%.4f val=%.4f best=%.4f",
                    self.name,
                    epoch,
                    max_epochs,
                    mean_train_loss,
                    val_loss,
                    best_loss,
                )
            if epochs_without_improvement >= int(patience):
                logger.info("Early stopping %s after %d epochs", self.name, epoch)
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        if writer is not None:
            writer.close()

        self.history["best_val_loss"] = [best_loss]
        self.history["epochs_run"] = [float(len(self.history["train_loss"]))]
        return self.history

    def predict(self, X: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        """Run batched inference and return float32 predictions."""
        dataset = SequenceDataset(X, np.zeros(len(X), dtype="float32"))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        self.net.eval()
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for features, _ in loader:
                prediction = self.net(features.to(self.device))
                outputs.append(prediction.cpu().numpy().reshape(-1))
        return np.concatenate(outputs).astype("float32")

    def _write_checkpoint(self, path: str | Path, epoch: int, best_loss: float) -> None:
        resolved = resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.config,
                "state_dict": self.net.state_dict(),
                "epoch": int(epoch),
                "best_val_loss": float(best_loss),
            },
            resolved,
        )

    def save(self, path: str | Path) -> Path:
        """Save the final model with its configuration."""
        resolved = resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "state_dict": self.net.state_dict()}, resolved)
        return resolved

    @classmethod
    def load(cls, path: str | Path) -> "TorchSequenceModel":
        """Load a model saved by :meth:`save`."""
        resolved = resolve_path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resolved}")
        payload = torch.load(resolved, map_location="cpu", weights_only=False)
        config = dict(payload["config"])
        config.pop("created_at", None)
        model = cls(**config)
        model.net.load_state_dict(payload["state_dict"])
        return model


def build_torch_model(name: str, params: dict[str, Any], input_size: int) -> TorchSequenceModel:
    """Construct an LSTM or GRU from a training configuration mapping."""
    allowed = {
        "hidden_size",
        "num_layers",
        "dropout",
        "learning_rate",
        "weight_decay",
        "device",
        "seed",
    }
    kwargs = {key: value for key, value in params.items() if key in allowed}
    return TorchSequenceModel(name=name, input_size=input_size, **kwargs)
