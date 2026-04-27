from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from study_focus.training.daisee_labels import (
    DAiSEELabelRecord,
    load_label_records,
    map_target,
    normalize_split_name,
    normalize_target_mode,
    resolve_label_csv,
    resolve_split_dir,
    sample_weight_for_record,
    target_class_names,
)


VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".webm"}
FRAME_SUFFIXES = {".jpg", ".jpeg", ".png"}
KINETICS_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
KINETICS_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)


@dataclass(slots=True)
class DAiSEEClipExample:
    record: DAiSEELabelRecord
    video_path: Path | None
    frame_dir: Path | None
    target: int
    sample_weight: float = 1.0


class DAiSEEVideoDataset(Dataset):
    """Loads DAiSEE video clips and samples a fixed number of frames per clip."""

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        target_mode: str = "blank_binary",
        num_frames: int = 16,
        frame_size: int = 112,
        resize_height: int = 128,
        resize_width: int = 171,
        frames_root: str | Path | None = None,
        train: bool = False,
        eval_temporal_views: int = 1,
        seed: int = 42,
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.frames_root = None if frames_root is None else Path(frames_root).expanduser().resolve()
        self.split = normalize_split_name(split)
        self.target_mode = normalize_target_mode(target_mode)
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.resize_height = max(int(resize_height), self.frame_size)
        self.resize_width = max(int(resize_width), self.frame_size)
        self.train = train
        self.eval_temporal_views = 1 if train else max(int(eval_temporal_views), 1)
        self.random_state = random.Random(seed)
        self.class_names = target_class_names(self.target_mode)
        self._bad_video_paths: set[str] = set()

        split_dir = resolve_split_dir(self.data_root, self.split)
        frame_split_dir = None
        if self.frames_root is not None:
            frame_split_dir = resolve_split_dir(self.frames_root, self.split)
        label_csv = resolve_label_csv(self.data_root, self.split)
        records = load_label_records(label_csv, self.split)
        video_index = build_video_index(split_dir)
        frame_index = build_frame_index(frame_split_dir) if frame_split_dir is not None else {}
        self.examples = self._build_examples(records, video_index, frame_index)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, float]:
        max_attempts = min(len(self.examples), 8)
        eval_temporal_views = max(int(getattr(self, "eval_temporal_views", 1)), 1)
        for attempt in range(max_attempts):
            example = self.examples[(index + attempt) % len(self.examples)]
            try:
                if eval_temporal_views > 1:
                    clip = read_video_clip_views(
                        example.video_path,
                        num_frames=self.num_frames,
                        frame_size=self.frame_size,
                        resize_height=self.resize_height,
                        resize_width=self.resize_width,
                        view_count=eval_temporal_views,
                    ) if example.frame_dir is None else read_frame_clip_views(
                        example.frame_dir,
                        num_frames=self.num_frames,
                        frame_size=self.frame_size,
                        resize_height=self.resize_height,
                        resize_width=self.resize_width,
                        view_count=eval_temporal_views,
                    )
                else:
                    clip = read_video_clip(
                        example.video_path,
                        num_frames=self.num_frames,
                        frame_size=self.frame_size,
                        resize_height=self.resize_height,
                        resize_width=self.resize_width,
                        augment=self.train,
                        rng=self.random_state,
                    ) if example.frame_dir is None else read_frame_clip(
                        example.frame_dir,
                        num_frames=self.num_frames,
                        frame_size=self.frame_size,
                        resize_height=self.resize_height,
                        resize_width=self.resize_width,
                        augment=self.train,
                        rng=self.random_state,
                    )
                return clip, example.target, float(example.sample_weight)
            except RuntimeError as error:
                source_path = example.frame_dir or example.video_path
                source_key = str(source_path)
                if source_key not in self._bad_video_paths:
                    self._bad_video_paths.add(source_key)
                    print(f"[warn] skipping unreadable input: {source_path} ({error})")

        raise RuntimeError(
            f"Failed to load a valid DAiSEE clip after {max_attempts} attempts around index {index}."
        )

    def class_counts(self) -> list[int]:
        counts = [0 for _ in self.class_names]
        for example in self.examples:
            counts[example.target] += 1
        return counts

    def class_weighted_counts(self) -> list[float]:
        counts = [0.0 for _ in self.class_names]
        for example in self.examples:
            counts[example.target] += float(example.sample_weight)
        return counts

    def _build_examples(
        self,
        records: list[DAiSEELabelRecord],
        video_index: dict[str, Path],
        frame_index: dict[str, Path],
    ) -> list[DAiSEEClipExample]:
        examples: list[DAiSEEClipExample] = []
        missing_sources: list[str] = []
        missing_frame_dirs = 0
        skipped_ambiguous_targets = 0
        for record in records:
            video_path = video_index.get(record.clip_id.lower()) or video_index.get(record.clip_stem.lower())
            frame_dir = frame_index.get(record.clip_id.lower()) or frame_index.get(record.clip_stem.lower())
            if video_path is None and frame_dir is None:
                missing_sources.append(record.clip_id)
                continue
            if self.frames_root is not None and frame_dir is None:
                missing_frame_dirs += 1
            target = map_target(record, self.target_mode)
            if target is None:
                skipped_ambiguous_targets += 1
                continue
            examples.append(
                DAiSEEClipExample(
                    record=record,
                    video_path=video_path,
                    frame_dir=frame_dir,
                    target=target,
                    sample_weight=sample_weight_for_record(record, self.target_mode),
                )
            )

        if not examples:
            raise FileNotFoundError(
                f"No DAiSEE clips could be matched for split '{self.split}' in {self.data_root}."
            )
        if missing_sources:
            preview = ", ".join(missing_sources[:5])
            print(
                f"[warn] {len(missing_sources)} label rows had no matching video or frame directory in {self.split}. "
                f"Examples: {preview}"
            )
        if self.frames_root is not None and missing_frame_dirs:
            print(
                f"[warn] {missing_frame_dirs} clips in {self.split} had no pre-extracted frames under "
                f"{self.frames_root}; falling back to source videos for those clips."
            )
        if skipped_ambiguous_targets:
            print(
                f"[info] skipped {skipped_ambiguous_targets} ambiguous labels for "
                f"target_mode={self.target_mode} in split={self.split}."
            )
        return examples


def build_video_index(split_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in split_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        file_name = path.name.lower()
        file_stem = path.stem.lower()
        index.setdefault(file_name, path)
        index.setdefault(file_stem, path)
    return index


def build_frame_index(split_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in split_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in FRAME_SUFFIXES:
            continue
        frame_dir = path.parent
        index.setdefault(frame_dir.name.lower(), frame_dir)
    return index


def read_video_clip(
    video_path: Path | None,
    num_frames: int,
    frame_size: int,
    resize_height: int,
    resize_width: int,
    augment: bool,
    rng: random.Random,
) -> torch.Tensor:
    if video_path is None:
        raise RuntimeError("Video path is missing for this clip.")
    frames = load_video_frames(video_path, num_frames, temporal_jitter=augment, rng=rng)
    return frames_to_clip_tensor(frames, frame_size, resize_height, resize_width, augment, rng)


def read_frame_clip(
    frame_dir: Path | None,
    num_frames: int,
    frame_size: int,
    resize_height: int,
    resize_width: int,
    augment: bool,
    rng: random.Random,
) -> torch.Tensor:
    if frame_dir is None:
        raise RuntimeError("Frame directory is missing for this clip.")
    frames = load_frame_images(frame_dir, num_frames, temporal_jitter=augment, rng=rng)
    return frames_to_clip_tensor(frames, frame_size, resize_height, resize_width, augment, rng)


def read_video_clip_views(
    video_path: Path | None,
    num_frames: int,
    frame_size: int,
    resize_height: int,
    resize_width: int,
    view_count: int,
) -> torch.Tensor:
    if video_path is None:
        raise RuntimeError("Video path is missing for this clip.")
    frame_views = load_video_frame_views(video_path, num_frames, view_count)
    clips = [
        frames_to_clip_tensor(
            frames,
            frame_size=frame_size,
            resize_height=resize_height,
            resize_width=resize_width,
            augment=False,
            rng=random.Random(0),
        )
        for frames in frame_views
    ]
    return torch.stack(clips, dim=0)


def read_frame_clip_views(
    frame_dir: Path | None,
    num_frames: int,
    frame_size: int,
    resize_height: int,
    resize_width: int,
    view_count: int,
) -> torch.Tensor:
    if frame_dir is None:
        raise RuntimeError("Frame directory is missing for this clip.")
    frame_views = load_frame_image_views(frame_dir, num_frames, view_count)
    clips = [
        frames_to_clip_tensor(
            frames,
            frame_size=frame_size,
            resize_height=resize_height,
            resize_width=resize_width,
            augment=False,
            rng=random.Random(0),
        )
        for frames in frame_views
    ]
    return torch.stack(clips, dim=0)


def load_video_frames(
    video_path: Path,
    num_frames: int,
    temporal_jitter: bool = False,
    rng: random.Random | None = None,
) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            frames = _read_all_frames(capture)
            if not frames:
                raise RuntimeError(f"No frames extracted from video: {video_path}")
            indices = _sample_temporal_indices(len(frames), num_frames, temporal_jitter, rng)
            frames = [frames[index] for index in indices]
        else:
            indices = _sample_temporal_indices(total_frames, num_frames, temporal_jitter, rng)
            frames = _read_selected_frames(capture, indices)

        if not frames:
            raise RuntimeError(f"No frames extracted from video: {video_path}")

        return _pad_frames(frames, num_frames)
    finally:
        capture.release()


def load_frame_images(
    frame_dir: Path,
    num_frames: int,
    temporal_jitter: bool = False,
    rng: random.Random | None = None,
) -> list[np.ndarray]:
    frame_paths = sorted(
        [path for path in frame_dir.iterdir() if path.is_file() and path.suffix.lower() in FRAME_SUFFIXES],
        key=lambda path: path.name,
    )
    if not frame_paths:
        raise RuntimeError(f"No frame images found in {frame_dir}")

    if len(frame_paths) >= num_frames:
        selected_indices = _sample_temporal_indices(len(frame_paths), num_frames, temporal_jitter, rng)
        selected_paths = [frame_paths[index] for index in selected_indices]
    else:
        selected_paths = frame_paths

    frames: list[np.ndarray] = []
    for frame_path in selected_paths:
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Failed to read frame image: {frame_path}")
        frames.append(frame)

    return _pad_frames(frames, num_frames)


def load_video_frame_views(
    video_path: Path,
    num_frames: int,
    view_count: int,
) -> list[list[np.ndarray]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        frames = _read_all_frames(capture)
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"No frames extracted from video: {video_path}")

    view_indices = _sample_eval_temporal_views(len(frames), num_frames, view_count)
    return [[frames[index] for index in indices] for indices in view_indices]


def load_frame_image_views(
    frame_dir: Path,
    num_frames: int,
    view_count: int,
) -> list[list[np.ndarray]]:
    frame_paths = sorted(
        [path for path in frame_dir.iterdir() if path.is_file() and path.suffix.lower() in FRAME_SUFFIXES],
        key=lambda path: path.name,
    )
    if not frame_paths:
        raise RuntimeError(f"No frame images found in {frame_dir}")

    frames: list[np.ndarray] = []
    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Failed to read frame image: {frame_path}")
        frames.append(frame)

    view_indices = _sample_eval_temporal_views(len(frames), num_frames, view_count)
    return [[frames[index] for index in indices] for indices in view_indices]


def frames_to_clip_tensor(
    frames: list[np.ndarray],
    frame_size: int,
    resize_height: int,
    resize_width: int,
    augment: bool,
    rng: random.Random,
) -> torch.Tensor:
    processed = [_resize_frame(frame, resize_height, resize_width) for frame in frames]
    clip = np.stack(processed, axis=0)
    clip = _apply_spatial_transforms(clip, crop_size=frame_size, augment=augment, rng=rng)

    clip = (clip - KINETICS_MEAN) / KINETICS_STD
    clip = np.transpose(clip, (3, 0, 1, 2))
    return torch.from_numpy(clip.astype(np.float32))


def _read_all_frames(capture: cv2.VideoCapture) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    return frames


def _read_selected_frames(capture: cv2.VideoCapture, indices: list[int] | np.ndarray) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    current_index = -1
    selected = set(int(index) for index in indices)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        current_index += 1
        if current_index in selected:
            frames.append(frame)
    return frames


def _pad_frames(frames: list[np.ndarray], num_frames: int) -> list[np.ndarray]:
    if len(frames) >= num_frames:
        return frames
    padded = list(frames)
    while len(padded) < num_frames:
        padded.append(padded[-1].copy())
    return padded


def _resize_frame(frame: np.ndarray, resize_height: int, resize_width: int) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    interpolation = cv2.INTER_LINEAR
    if frame.shape[0] > resize_height or frame.shape[1] > resize_width:
        interpolation = cv2.INTER_AREA
    resized = cv2.resize(rgb, (resize_width, resize_height), interpolation=interpolation)
    return resized.astype(np.float32) / 255.0


def _apply_spatial_transforms(
    clip: np.ndarray,
    crop_size: int,
    augment: bool,
    rng: random.Random,
) -> np.ndarray:
    augmented = _crop_clip(clip, crop_size=crop_size, augment=augment, rng=rng)
    if augment and rng.random() < 0.5:
        augmented = augmented[:, :, ::-1, :]
        contrast_scale = rng.uniform(0.9, 1.1)
        brightness_scale = rng.uniform(0.9, 1.1)
        augmented = np.clip((augmented - 0.5) * contrast_scale + 0.5, 0.0, 1.0)
        augmented = np.clip(augmented * brightness_scale, 0.0, 1.0)
    return augmented


def _crop_clip(clip: np.ndarray, crop_size: int, augment: bool, rng: random.Random) -> np.ndarray:
    _, height, width, _ = clip.shape
    if height == crop_size and width == crop_size:
        return clip

    max_top = max(height - crop_size, 0)
    max_left = max(width - crop_size, 0)
    if augment:
        top = 0 if max_top == 0 else rng.randint(0, max_top)
        left = 0 if max_left == 0 else rng.randint(0, max_left)
    else:
        top = max_top // 2
        left = max_left // 2
    return clip[:, top : top + crop_size, left : left + crop_size, :]


def _sample_temporal_indices(
    total_frames: int,
    num_frames: int,
    temporal_jitter: bool,
    rng: random.Random | None,
) -> list[int]:
    if total_frames <= 0:
        return [0 for _ in range(num_frames)]
    if total_frames <= num_frames:
        return np.linspace(0, max(total_frames - 1, 0), num=num_frames, dtype=int).tolist()
    if not temporal_jitter or rng is None:
        return np.linspace(0, total_frames - 1, num=num_frames, dtype=int).tolist()

    boundaries = np.linspace(0, total_frames, num=num_frames + 1)
    indices: list[int] = []
    for start_boundary, end_boundary in zip(boundaries[:-1], boundaries[1:], strict=True):
        start = int(np.floor(start_boundary))
        end = int(np.ceil(end_boundary)) - 1
        start = min(start, total_frames - 1)
        end = min(max(end, start), total_frames - 1)
        indices.append(rng.randint(start, end))
    return indices


def _sample_eval_temporal_views(
    total_frames: int,
    num_frames: int,
    view_count: int,
) -> list[list[int]]:
    if total_frames <= 0:
        return [[0 for _ in range(num_frames)] for _ in range(max(view_count, 1))]

    if total_frames <= num_frames:
        base_indices = np.linspace(0, max(total_frames - 1, 0), num=num_frames, dtype=int).tolist()
        return [list(base_indices) for _ in range(max(view_count, 1))]

    max_start = total_frames - num_frames
    if view_count <= 1:
        start_positions = [max_start // 2]
    else:
        start_positions = np.linspace(0, max_start, num=view_count, dtype=int).tolist()

    return [list(range(start, start + num_frames)) for start in start_positions]
