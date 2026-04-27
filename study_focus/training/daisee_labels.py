from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


DAISEE_LABEL_COLUMNS = ("Boredom", "Engagement", "Confusion", "Frustration")
SPLIT_ALIASES = {
    "train": ("Train", "Training", "train", "training"),
    "validation": ("Validation", "Val", "validation", "val"),
    "test": ("Test", "Testing", "test", "testing"),
}
VIDEO_ROOT_ALIASES = (
    Path(""),
    Path("Dataset"),
    Path("DataSet"),
    Path("Dataset/source"),
    Path("DataSet/source"),
    Path("Dataset/raw"),
    Path("DataSet/raw"),
    Path("Dataset/원천"),
    Path("DataSet/원천"),
)
LABEL_ROOT_ALIASES = (
    Path(""),
    Path("Labels"),
    Path("Dataset/Labels"),
    Path("DataSet/Labels"),
    Path("Dataset/label"),
    Path("DataSet/label"),
    Path("Dataset/라벨"),
    Path("DataSet/라벨"),
)


@dataclass(slots=True)
class DAiSEELabelRecord:
    clip_id: str
    split: str
    boredom: int
    engagement: int
    confusion: int
    frustration: int

    @property
    def clip_stem(self) -> str:
        return Path(self.clip_id).stem


def resolve_split_dir(data_root: Path, split: str) -> Path:
    normalized_split = normalize_split_name(split)
    candidates = []
    for root_alias in VIDEO_ROOT_ALIASES:
        for split_alias in SPLIT_ALIASES[normalized_split]:
            candidates.append(data_root / root_alias / split_alias)

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        f"'{normalized_split}' split folder not found under {data_root}. "
        "Expected a folder like Train/Validation/Test, Dataset/Train, or DataSet/원천/Train."
    )


def resolve_label_csv(data_root: Path, split: str) -> Path:
    normalized_split = normalize_split_name(split)
    file_stems = {
        "train": ("TrainLabels.csv", "TrainingLabels.csv"),
        "validation": ("ValidationLabels.csv", "ValLabels.csv"),
        "test": ("TestLabels.csv", "TestingLabels.csv"),
    }[normalized_split]

    candidates = []
    for root_alias in LABEL_ROOT_ALIASES:
        for file_name in file_stems:
            candidates.append(data_root / root_alias / file_name)

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Label CSV for split '{normalized_split}' not found under {data_root}. "
        "Expected files like Labels/TrainLabels.csv, TrainLabels.csv, or DataSet/라벨/TrainLabels.csv."
    )


def load_label_records(label_csv_path: Path, split: str) -> list[DAiSEELabelRecord]:
    normalized_split = normalize_split_name(split)
    records: list[DAiSEELabelRecord] = []
    with label_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            normalized_row = _normalize_csv_row(row)
            clip_id = _read_clip_id(normalized_row)
            records.append(
                DAiSEELabelRecord(
                    clip_id=clip_id,
                    split=normalized_split,
                    boredom=int(normalized_row["Boredom"]),
                    engagement=int(normalized_row["Engagement"]),
                    confusion=int(normalized_row["Confusion"]),
                    frustration=int(_read_frustration(normalized_row)),
                )
            )
    if not records:
        raise ValueError(f"No label records found in {label_csv_path}")
    return records


def target_class_names(target_mode: str) -> list[str]:
    normalized_mode = normalize_target_mode(target_mode)
    if normalized_mode in {
        "blank_binary",
        "boredom_binary",
        "mind_wandering_binary",
        "mind_wandering_score_binary",
        "mind_wandering_margin_binary",
        "mind_wandering_strict_binary",
        "mind_wandering_extreme_binary",
    }:
        return ["focused", "blank"]
    return ["very_low", "low", "high", "very_high"]


def map_target(record: DAiSEELabelRecord, target_mode: str) -> int | None:
    normalized_mode = normalize_target_mode(target_mode)
    if normalized_mode == "blank_binary":
        return 1 if record.engagement <= 1 else 0
    if normalized_mode == "boredom_binary":
        return 1 if record.boredom >= 2 else 0
    if normalized_mode == "mind_wandering_binary":
        return 1 if record.engagement <= 1 or record.boredom >= 2 else 0
    if normalized_mode == "mind_wandering_score_binary":
        return 1 if _mind_wandering_score(record) >= 3 else 0
    if normalized_mode == "mind_wandering_margin_binary":
        return 1 if _mind_wandering_score(record) >= 3 else 0
    if normalized_mode == "mind_wandering_strict_binary":
        if record.engagement <= 1 and record.boredom >= 2:
            return 1
        if record.engagement >= 2 and record.boredom <= 1:
            return 0
        return None
    if normalized_mode == "mind_wandering_extreme_binary":
        if record.engagement == 0 and record.boredom == 3:
            return 1
        if record.engagement == 3 and record.boredom == 0:
            return 0
        return None
    if normalized_mode == "engagement4":
        return record.engagement
    if normalized_mode == "boredom4":
        return record.boredom
    if normalized_mode == "confusion4":
        return record.confusion
    if normalized_mode == "frustration4":
        return record.frustration
    raise ValueError(f"Unsupported target mode: {target_mode}")


def normalize_split_name(split: str) -> str:
    lowered = split.strip().lower()
    for normalized, aliases in SPLIT_ALIASES.items():
        if lowered == normalized or lowered in {alias.lower() for alias in aliases}:
            return normalized
    raise ValueError(f"Unsupported split name: {split}")


def normalize_target_mode(target_mode: str) -> str:
    lowered = target_mode.strip().lower()
    supported = {
        "blank_binary",
        "boredom_binary",
        "mind_wandering_binary",
        "mind_wandering_score_binary",
        "mind_wandering_margin_binary",
        "mind_wandering_strict_binary",
        "mind_wandering_extreme_binary",
        "engagement4",
        "boredom4",
        "confusion4",
        "frustration4",
    }
    if lowered not in supported:
        raise ValueError(f"Unsupported target mode: {target_mode}")
    return lowered


def is_binary_blank_target_mode(target_mode: str) -> bool:
    return normalize_target_mode(target_mode) in {
        "blank_binary",
        "boredom_binary",
        "mind_wandering_binary",
        "mind_wandering_score_binary",
        "mind_wandering_margin_binary",
        "mind_wandering_strict_binary",
        "mind_wandering_extreme_binary",
    }


def sample_weight_for_record(record: DAiSEELabelRecord, target_mode: str) -> float:
    normalized_mode = normalize_target_mode(target_mode)

    if normalized_mode == "blank_binary":
        return 1.0 if record.engagement in {0, 3} else 0.85

    if normalized_mode == "boredom_binary":
        return 1.0 if record.boredom in {0, 3} else 0.85

    if normalized_mode == "mind_wandering_binary":
        low_engagement_blank = record.engagement <= 1
        high_boredom_blank = record.boredom >= 2
        signals_agree = low_engagement_blank == high_boredom_blank
        score = _mind_wandering_score(record)
        if not signals_agree:
            return 0.35
        if score in {0, 6}:
            return 1.0
        if score in {1, 5}:
            return 0.9
        return 0.8

    if normalized_mode == "mind_wandering_score_binary":
        score = _mind_wandering_score(record)
        if score in {0, 6}:
            return 1.0
        if score in {1, 5}:
            return 0.95
        if score in {2, 4}:
            return 0.85
        return 0.7

    if normalized_mode == "mind_wandering_margin_binary":
        score = _mind_wandering_score(record)
        if score in {0, 6}:
            return 1.0
        if score in {1, 5}:
            return 0.95
        if score in {2, 4}:
            return 0.8
        return 0.3

    if normalized_mode == "mind_wandering_strict_binary":
        if record.engagement in {0, 3} or record.boredom in {0, 3}:
            return 1.0
        return 0.95

    if normalized_mode == "mind_wandering_extreme_binary":
        return 1.0

    return 1.0


def _mind_wandering_score(record: DAiSEELabelRecord) -> int:
    return int(record.boredom + (3 - record.engagement))


def _read_clip_id(row: dict[str, str]) -> str:
    for key in ("ClipID", "clipID", "clip_id", "ClipId"):
        if key in row and row[key]:
            return row[key].strip()
    raise KeyError("ClipID column not found in DAiSEE label CSV")


def _read_frustration(row: dict[str, str]) -> str:
    for key in ("Frustration", "Frustation"):
        if key in row:
            return row[key]
    raise KeyError("Frustration column not found in DAiSEE label CSV")


def _normalize_csv_row(row: dict[str | None, str | None]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for key, value in row.items():
        if key is None:
            continue
        normalized[key.strip()] = (value or "").strip()
    return normalized
