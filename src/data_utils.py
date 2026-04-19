from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.config import (
    CLASS_NAMES,
    MODALITY_TO_PREFIXES,
    RAT_REQUIRED_PREFIXES,
    REQUIRED_INFO_COLUMNS,
    SPECIES_TO_FOLDER,
    SPECIES_TO_STAGES,
)


def resolve_feature_columns(dataframe: pd.DataFrame, modality: str, species: str) -> list[str]:
    if species == "human":
        return []
    if modality not in MODALITY_TO_PREFIXES:
        raise ValueError(f"Unsupported modality preset: {modality}")

    feature_columns: list[str] = []
    for prefix in MODALITY_TO_PREFIXES[modality]:
        matching_columns = sorted(column for column in dataframe.columns if column.startswith(prefix))
        if not matching_columns:
            raise ValueError(f"No columns found for prefix '{prefix}' in rats_info.csv")
        feature_columns.extend(matching_columns)
    return feature_columns


def validate_info_dataframe(dataframe: pd.DataFrame, radiomics_root: Path, species: str) -> list[str]:
    errors: list[str] = []
    required_columns = REQUIRED_INFO_COLUMNS[species]
    missing_columns = [column for column in required_columns if column not in dataframe.columns]
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")
        return errors

    invalid_species = set(dataframe["species"]) - {species}
    if invalid_species:
        errors.append(f"Unexpected species values: {sorted(invalid_species)}")

    invalid_stages = set(dataframe["stage"]) - set(SPECIES_TO_STAGES[species])
    if invalid_stages:
        errors.append(f"Unexpected stage values: {sorted(invalid_stages)}")

    invalid_labels = set(dataframe["label"]) - set(CLASS_NAMES)
    if invalid_labels:
        errors.append(f"Unexpected label values: {sorted(invalid_labels)}")

    if dataframe["sample_id"].duplicated().any():
        duplicated_sample_ids = dataframe.loc[dataframe["sample_id"].duplicated(), "sample_id"].tolist()
        errors.append(f"Duplicated sample_id values found: {duplicated_sample_ids[:10]}")

    if dataframe["image_name"].duplicated().any():
        duplicated_image_names = dataframe.loc[dataframe["image_name"].duplicated(), "image_name"].tolist()
        errors.append(f"Duplicated image_name values found: {duplicated_image_names[:10]}")

    if dataframe["split"].isna().any():
        errors.append("Split column contains missing values.")

    missing_paths = [
        image_path
        for image_path in dataframe["image_path"].tolist()
        if not (radiomics_root / image_path).exists()
    ]
    if missing_paths:
        errors.append(f"Missing image files referenced by CSV: {missing_paths[:10]}")

    expected_folder = SPECIES_TO_FOLDER[species]
    invalid_paths = [
        image_path
        for image_path in dataframe["image_path"].tolist()
        if not image_path.startswith(f"{expected_folder}/")
    ]
    if invalid_paths:
        errors.append(f"image_path entries must point to {expected_folder}/: {invalid_paths[:10]}")

    if species == "rat":
        for prefix in RAT_REQUIRED_PREFIXES:
            matching_columns = [column for column in dataframe.columns if column.startswith(prefix)]
            if not matching_columns:
                errors.append(f"rats_info.csv is missing feature columns for prefix '{prefix}'")
                continue
            non_numeric = [column for column in matching_columns if not is_numeric_dtype(dataframe[column])]
            if non_numeric:
                errors.append(f"Non-numeric feature columns found: {non_numeric[:10]}")
                continue
            feature_values = dataframe[matching_columns].to_numpy(dtype=np.float32, copy=True)
            if np.isnan(feature_values).any():
                errors.append(f"NaN values found in rat feature columns for prefix '{prefix}'")
            if np.isinf(feature_values).any():
                errors.append(f"Infinite values found in rat feature columns for prefix '{prefix}'")

    return errors


def assert_valid_info_dataframe(dataframe: pd.DataFrame, radiomics_root: Path, species: str) -> None:
    errors = validate_info_dataframe(dataframe=dataframe, radiomics_root=radiomics_root, species=species)
    if errors:
        error_block = "\n".join(f"- {error}" for error in errors)
        raise ValueError(f"Invalid {species} info table:\n{error_block}")
