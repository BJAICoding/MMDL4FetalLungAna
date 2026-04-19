from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.metrics import compute_classification_metrics, format_metrics_report


@dataclass
class TrainingConfig:
    species: str
    stage: str
    modality: str
    backbone_source: str
    output_dir: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    device: str
    seed: int
    export_image_encoder: bool


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = batch["image"].to(device)
    features = batch["features"].to(device)
    labels = batch["label"].to(device)
    return images, features, labels


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    seen_samples = 0

    for batch in data_loader:
        images, features, labels = _move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images, features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.shape[0]
        total_loss += float(loss.item()) * batch_size
        seen_samples += batch_size

    if seen_samples == 0:
        raise ValueError("Training loader produced zero samples.")
    return total_loss / seen_samples


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    seen_samples = 0
    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []

    for batch in data_loader:
        images, features, labels = _move_batch_to_device(batch, device)
        logits = model(images, features)
        loss = criterion(logits, labels)
        probabilities = torch.softmax(logits, dim=1)

        batch_size = images.shape[0]
        total_loss += float(loss.item()) * batch_size
        seen_samples += batch_size
        all_targets.append(labels.cpu().numpy())
        all_probabilities.append(probabilities.cpu().numpy())

    if seen_samples == 0:
        raise ValueError("Evaluation loader produced zero samples.")

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probabilities, axis=0)
    return {
        "loss": total_loss / seen_samples,
        "metrics": compute_classification_metrics(y_true=y_true, y_prob=y_prob),
        "num_samples": int(seen_samples),
    }


def _normalize_score(value: Any) -> float | None:
    if value is None:
        return None
    score = float(value)
    if not math.isfinite(score):
        return None
    return score


def _select_model_score(metrics: dict[str, Any]) -> float | None:
    for candidate in (
        metrics["macro_avg"]["f1"],
        metrics["observed_macro_avg"]["f1"],
        metrics["accuracy"],
    ):
        normalized = _normalize_score(candidate)
        if normalized is not None:
            return normalized
    return None


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    config: TrainingConfig,
) -> dict[str, Any]:
    set_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config.device)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        params=[parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_score = float("-inf")
    best_checkpoint_path = checkpoints_dir / "best_model.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )
        val_result = evaluate_model(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
        )
        val_score = _select_model_score(val_result["metrics"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_result["loss"],
                "val_accuracy": val_result["metrics"]["accuracy"],
                "val_macro_f1": val_result["metrics"]["macro_avg"]["f1"],
                "val_observed_macro_f1": val_result["metrics"]["observed_macro_avg"]["f1"],
                "val_macro_auc": val_result["metrics"]["macro_avg"]["auc"],
                "val_score_for_selection": val_score,
            }
        )

        if val_score is not None and val_score > best_score:
            best_score = float(val_score)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_score": best_score,
                    "config": asdict(config),
                },
                best_checkpoint_path,
            )

    if not best_checkpoint_path.exists():
        raise RuntimeError("Training finished without writing a best checkpoint.")

    best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    final_val_result = evaluate_model(
        model=model,
        data_loader=val_loader,
        criterion=criterion,
        device=device,
    )
    test_result = evaluate_model(
        model=model,
        data_loader=test_loader,
        criterion=criterion,
        device=device,
    )

    summary = {
        "config": asdict(config),
        "history": history,
        "best_checkpoint": str(best_checkpoint_path),
        "validation": final_val_result,
        "test": test_result,
    }

    (output_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "metrics_summary.txt").write_text(
        "Validation\n"
        + format_metrics_report(final_val_result["metrics"])
        + "\n\n"
        + "Test\n"
        + format_metrics_report(test_result["metrics"]),
        encoding="utf-8",
    )

    if config.export_image_encoder and hasattr(model, "save_image_encoder_checkpoint"):
        model.save_image_encoder_checkpoint(checkpoints_dir / "best_image_encoder.pt")

    return summary
