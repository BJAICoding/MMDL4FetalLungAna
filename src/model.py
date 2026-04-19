from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import vit_b_16


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a state dictionary or a dictionary containing one.")

    for key in ("state_dict", "model", "teacher", "student", "network"):
        nested = checkpoint.get(key)
        if isinstance(nested, dict):
            if nested and all(isinstance(value, torch.Tensor) for value in nested.values()):
                return nested
            for sub_key in ("state_dict", "model"):
                sub_nested = nested.get(sub_key)
                if isinstance(sub_nested, dict) and sub_nested and all(
                    isinstance(value, torch.Tensor) for value in sub_nested.values()
                ):
                    return sub_nested

    raise ValueError("Unable to locate a compatible state_dict inside the checkpoint.")


def _strip_known_prefixes(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    stripped = state_dict
    removable_prefixes = (
        "module.",
        "model.",
        "teacher.",
        "student.",
        "backbone.",
        "visual_encoder.",
        "image_encoder.",
    )

    while True:
        for prefix in removable_prefixes:
            if stripped and all(key.startswith(prefix) for key in stripped.keys()):
                stripped = {key[len(prefix):]: value for key, value in stripped.items()}
                break
        else:
            return stripped


def _map_timm_style_vit_to_torchvision(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    mapped: dict[str, torch.Tensor] = {}
    block_pattern = re.compile(r"^blocks\.(\d+)\.(.+)$")

    for key, value in state_dict.items():
        if key in {"cls_token", "mask_token"}:
            if key == "cls_token":
                mapped["class_token"] = value
            continue
        if key == "pos_embed":
            mapped["encoder.pos_embedding"] = value
            continue
        if key.startswith("patch_embed.proj."):
            mapped[key.replace("patch_embed.proj.", "conv_proj.")] = value
            continue
        if key.startswith("norm."):
            mapped[key.replace("norm.", "encoder.ln.")] = value
            continue
        if key.startswith("head."):
            mapped[key.replace("head.", "heads.head.")] = value
            continue

        block_match = block_pattern.match(key)
        if not block_match:
            mapped[key] = value
            continue

        block_index = block_match.group(1)
        suffix = block_match.group(2)
        base_key = f"encoder.layers.encoder_layer_{block_index}"
        translated_key = None

        replacements = {
            "norm1.": f"{base_key}.ln_1.",
            "norm2.": f"{base_key}.ln_2.",
            "attn.qkv.": f"{base_key}.self_attention.in_proj_",
            "attn.proj.": f"{base_key}.self_attention.out_proj.",
            "mlp.fc1.": f"{base_key}.mlp.0.",
            "mlp.fc2.": f"{base_key}.mlp.3.",
        }
        for source_prefix, target_prefix in replacements.items():
            if suffix.startswith(source_prefix):
                translated_key = suffix.replace(source_prefix, target_prefix)
                break

        if translated_key is not None:
            mapped[translated_key] = value

    return mapped


def _prepare_vit_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    stripped = _strip_known_prefixes(state_dict)
    if any(key.startswith("blocks.") or key.startswith("patch_embed.") for key in stripped):
        return _map_timm_style_vit_to_torchvision(stripped)
    return stripped


class VisionTransformerEncoder(nn.Module):
    def __init__(
        self,
        backbone_source: str,
        checkpoint_path: str | Path | None,
        require_checkpoint: bool,
    ) -> None:
        super().__init__()
        self.backbone_source = backbone_source
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.model = vit_b_16(weights=None)
        self.feature_dim = self.model.hidden_dim

        if backbone_source == "dinov3":
            if self.checkpoint_path is None:
                if require_checkpoint:
                    raise ValueError(
                        "backbone_source='dinov3' requires --dinov3-checkpoint unless --transfer-encoder is provided."
                    )
            else:
                self.load_external_checkpoint(self.checkpoint_path)
        elif backbone_source == "torchvision_vit_b_16":
            pass
        else:
            raise ValueError(f"Unsupported backbone source: {backbone_source}")

    def load_external_checkpoint(self, checkpoint_path: str | Path) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        raw_state_dict = _extract_state_dict(checkpoint)
        prepared_state_dict = _prepare_vit_state_dict(raw_state_dict)
        incompatible = self.model.load_state_dict(prepared_state_dict, strict=False)
        critical_missing = [key for key in incompatible.missing_keys if not key.startswith("heads.")]
        if critical_missing:
            preview = critical_missing[:15]
            raise ValueError(
                "Checkpoint loading left critical Vision Transformer weights unresolved. "
                f"Missing keys: {preview}"
            )

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        processed = self.model._process_input(images)
        batch_size = processed.shape[0]
        class_token = self.model.class_token.expand(batch_size, -1, -1)
        encoded = torch.cat([class_token, processed], dim=1)
        encoded = self.model.encoder(encoded)
        return encoded[:, 0]


class TabularFeatureProjector(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.output_dim = 128 if input_dim > 0 else 0
        if input_dim > 0:
            self.network = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, 128),
                nn.GELU(),
                nn.Dropout(p=0.10),
                nn.Linear(128, 128),
                nn.GELU(),
            )
        else:
            self.network = None

    def forward(self, features: torch.Tensor | None) -> torch.Tensor | None:
        if self.network is None or features is None or features.shape[-1] == 0:
            return None
        return self.network(features)


class MultiModalClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        tabular_input_dim: int,
        backbone_source: str,
        checkpoint_path: str | Path | None,
        require_backbone_checkpoint: bool,
    ) -> None:
        super().__init__()
        self.image_encoder = VisionTransformerEncoder(
            backbone_source=backbone_source,
            checkpoint_path=checkpoint_path,
            require_checkpoint=require_backbone_checkpoint,
        )
        self.tabular_encoder = TabularFeatureProjector(input_dim=tabular_input_dim)
        fusion_input_dim = self.image_encoder.feature_dim + self.tabular_encoder.output_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_input_dim),
            nn.Linear(fusion_input_dim, 256),
            nn.GELU(),
            nn.Dropout(p=0.15),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        image_features = self.image_encoder.forward_features(images)
        tabular_features = self.tabular_encoder(features)
        if tabular_features is not None:
            fused_features = torch.cat([image_features, tabular_features], dim=1)
        else:
            fused_features = image_features
        return self.classifier(fused_features)

    def freeze_image_encoder(self, unfreeze_last_n_blocks: int = 0) -> None:
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = False

        if unfreeze_last_n_blocks <= 0:
            return

        encoder_layers = list(self.image_encoder.model.encoder.layers.children())
        for layer in encoder_layers[-unfreeze_last_n_blocks:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        for parameter in self.image_encoder.model.encoder.ln.parameters():
            parameter.requires_grad = True

    def save_image_encoder_checkpoint(self, output_path: str | Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "backbone_source": self.image_encoder.backbone_source,
                "state_dict": self.image_encoder.model.state_dict(),
            },
            output_path,
        )

    def load_image_encoder_checkpoint(self, checkpoint_path: str | Path) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Image encoder checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
        if not isinstance(state_dict, dict):
            if isinstance(checkpoint, dict) and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
                state_dict = checkpoint
            else:
                raise ValueError("Invalid image encoder checkpoint format.")
        incompatible = self.image_encoder.model.load_state_dict(state_dict, strict=False)
        critical_missing = [key for key in incompatible.missing_keys if not key.startswith("heads.")]
        if critical_missing:
            preview = critical_missing[:15]
            raise ValueError(
                "Image encoder checkpoint loading failed because some backbone weights are missing. "
                f"Missing keys: {preview}"
            )
