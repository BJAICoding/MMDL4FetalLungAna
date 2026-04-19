from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config import LABEL_TO_INDEX, SPECIES_TO_INFO_CSV
from src.data_utils import assert_valid_info_dataframe, resolve_feature_columns


class FetalLungDataset(Dataset):
    def __init__(
        self,
        radiomics_root: str | Path,
        species: str,
        split: str,
        stage: str,
        modality: str,
        transform,
    ) -> None:
        self.radiomics_root = Path(radiomics_root)
        self.species = species
        self.split = split
        self.stage = stage
        self.modality = modality
        self.transform = transform

        info_path = self.radiomics_root / SPECIES_TO_INFO_CSV[species]
        if not info_path.exists():
            raise FileNotFoundError(f"Info CSV not found: {info_path}")

        dataframe = pd.read_csv(info_path)
        assert_valid_info_dataframe(dataframe=dataframe, radiomics_root=self.radiomics_root, species=species)

        dataframe = dataframe[dataframe["species"] == species].copy()
        if stage != "all":
            dataframe = dataframe[dataframe["stage"] == stage].copy()
        if split != "all":
            dataframe = dataframe[dataframe["split"] == split].copy()

        if dataframe.empty:
            raise ValueError(
                f"No samples available for species={species}, split={split}, stage={stage}, modality={modality}."
            )

        self.feature_columns = resolve_feature_columns(dataframe=dataframe, modality=modality, species=species)
        self.samples = dataframe.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def feature_dim(self) -> int:
        return len(self.feature_columns)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.samples.iloc[index]
        image_path = self.radiomics_root / row["image_path"]

        image = Image.open(image_path).convert("L")
        image_tensor = self.transform(image)

        if self.feature_columns:
            feature_values = row[self.feature_columns].to_numpy(dtype=np.float32, copy=True)
            features = torch.from_numpy(feature_values)
        else:
            features = torch.zeros(0, dtype=torch.float32)

        label = torch.tensor(LABEL_TO_INDEX[row["label"]], dtype=torch.long)
        return {
            "image": image_tensor,
            "features": features,
            "label": label,
            "sample_id": row["sample_id"],
            "stage": row["stage"],
            "image_path": row["image_path"],
        }
