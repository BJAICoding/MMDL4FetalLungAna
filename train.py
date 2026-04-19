from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config import BACKBONE_CHOICES, CLASS_NAMES, MODALITY_TO_PREFIXES, SPECIES_TO_STAGES
from src.dataset import FetalLungDataset
from src.model import MultiModalClassifier
from src.trainer import TrainingConfig, fit_model
from src.transforms import build_eval_transform, build_train_transform


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Training entry point for Multimodal Deep Learning Fusion Model for Fetal Lung Development in GDM and PE."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--species", choices=("rat", "human"), required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--modality", choices=tuple(MODALITY_TO_PREFIXES.keys()), required=True)
    parser.add_argument("--backbone-source", choices=BACKBONE_CHOICES, required=True)
    parser.add_argument("--image-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--num-workers", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dinov3-checkpoint", type=Path)
    parser.add_argument("--transfer-encoder", type=Path)
    parser.add_argument("--freeze-image-encoder", action="store_true")
    parser.add_argument("--unfreeze-last-n-blocks", type=int)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    valid_stages = set(SPECIES_TO_STAGES[args.species]) | {"all"}
    if args.stage not in valid_stages:
        raise ValueError(f"Unsupported stage '{args.stage}' for species '{args.species}'.")
    if args.species == "human" and args.modality != "us":
        raise ValueError("Human training currently supports only modality='us'.")
    if args.image_size <= 0:
        raise ValueError("image_size must be a positive integer.")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if args.epochs <= 0:
        raise ValueError("epochs must be a positive integer.")
    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if args.weight_decay < 0:
        raise ValueError("weight_decay must be non-negative.")
    if args.num_workers < 0:
        raise ValueError("num_workers must be non-negative.")
    if args.backbone_source == "dinov3" and args.dinov3_checkpoint is None and args.transfer_encoder is None:
        raise ValueError(
            "Please provide --dinov3-checkpoint for Dinov3 training, or provide --transfer-encoder for transfer learning."
        )
    if args.transfer_encoder is not None and args.species != "human":
        raise ValueError("--transfer-encoder is intended for the human transfer-training path.")
    if args.freeze_image_encoder and args.unfreeze_last_n_blocks is None:
        return
    if args.unfreeze_last_n_blocks is not None and args.unfreeze_last_n_blocks < 0:
        raise ValueError("unfreeze_last_n_blocks must be non-negative.")


def build_data_loader(
    data_root: Path,
    species: str,
    split: str,
    stage: str,
    modality: str,
    batch_size: int,
    num_workers: int,
    image_size: int,
    train: bool,
) -> DataLoader:
    transform = build_train_transform(image_size) if train else build_eval_transform(image_size)
    dataset = FetalLungDataset(
        radiomics_root=data_root,
        species=species,
        split=split,
        stage=stage,
        modality=modality,
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_args(args)

    train_loader = build_data_loader(
        data_root=args.data_root,
        species=args.species,
        split="train",
        stage=args.stage,
        modality=args.modality,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        train=True,
    )
    val_loader = build_data_loader(
        data_root=args.data_root,
        species=args.species,
        split="val",
        stage=args.stage,
        modality=args.modality,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        train=False,
    )
    test_loader = build_data_loader(
        data_root=args.data_root,
        species=args.species,
        split="test",
        stage=args.stage,
        modality=args.modality,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        train=False,
    )

    model = MultiModalClassifier(
        num_classes=len(CLASS_NAMES),
        tabular_input_dim=train_loader.dataset.feature_dim,
        backbone_source=args.backbone_source,
        checkpoint_path=args.dinov3_checkpoint,
        require_backbone_checkpoint=args.backbone_source == "dinov3" and args.transfer_encoder is None,
    )

    if args.transfer_encoder is not None:
        model.load_image_encoder_checkpoint(args.transfer_encoder)
    if args.freeze_image_encoder:
        model.freeze_image_encoder(unfreeze_last_n_blocks=args.unfreeze_last_n_blocks or 0)

    summary = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=TrainingConfig(
            species=args.species,
            stage=args.stage,
            modality=args.modality,
            backbone_source=args.backbone_source,
            output_dir=str(args.output_dir),
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            device=args.device,
            seed=args.seed,
            export_image_encoder=args.species == "rat",
        ),
    )

    validation_metrics = summary["validation"]["metrics"]
    test_metrics = summary["test"]["metrics"]

    print(f"Training finished. Outputs saved to: {args.output_dir}")
    print(
        "Validation class coverage: "
        f"{validation_metrics['coverage']['present_classes']}/{validation_metrics['coverage']['total_classes']}"
    )
    print(f"Validation macro F1 (strict): {validation_metrics['macro_avg']['f1']}")
    print(f"Validation macro F1 (observed classes): {validation_metrics['observed_macro_avg']['f1']}")
    print(
        "Test class coverage: "
        f"{test_metrics['coverage']['present_classes']}/{test_metrics['coverage']['total_classes']}"
    )
    print(f"Test macro F1 (strict): {test_metrics['macro_avg']['f1']}")
    print(f"Test macro F1 (observed classes): {test_metrics['observed_macro_avg']['f1']}")


if __name__ == "__main__":
    main()
