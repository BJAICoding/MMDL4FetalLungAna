from __future__ import annotations

CLASS_NAMES = ("Normal", "GDM", "PE")
LABEL_TO_INDEX = {label: index for index, label in enumerate(CLASS_NAMES)}

SPECIES_TO_FOLDER = {"rat": "rats", "human": "humans"}
SPECIES_TO_INFO_CSV = {"rat": "rats_info.csv", "human": "humans_info.csv"}
SPECIES_TO_STAGES = {
    "rat": ("mid_gestation", "late_gestation"),
    "human": ("early_trimester", "late_trimester"),
}

MODALITY_TO_PREFIXES = {
    "us": (),
    "us_path_ihc": ("pathology_", "ihc_"),
    "us_qpcr": ("qpcr_",),
    "us_seq": ("seq_",),
    "multimodal": ("pathology_", "ihc_", "qpcr_", "seq_"),
}

RAT_REQUIRED_PREFIXES = ("pathology_", "ihc_", "qpcr_", "seq_")
REQUIRED_INFO_COLUMNS = {
    "rat": ("sample_id", "image_name", "image_path", "species", "stage", "label", "split"),
    "human": ("sample_id", "image_name", "image_path", "species", "stage", "label", "split"),
}

BACKBONE_CHOICES = ("dinov3", "torchvision_vit_b_16")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
