from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from study_focus.training.daisee_dataset import KINETICS_MEAN, KINETICS_STD
from study_focus.training.video_model import build_video_model

PREFERRED_DEFAULT_RUN = Path("artifacts") / "daisee_blank" / "2026-04-12_v2"


@dataclass(slots=True)
class FocusPrediction:
    state: str
    confidence: float | None
    blank_probability: float | None
    frames_collected: int
    frames_required: int


@dataclass(slots=True)
class FocusModelBundle:
    detector: "FocusDetector"
    run_dir: Path
    checkpoint_path: Path
    class_names: list[str]
    device: torch.device


class FocusDetector:
    """Runs a DAiSEE-trained focus classifier on a sliding frame window."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        class_names: list[str],
        frame_size: int,
        resize_height: int,
        resize_width: int,
        num_frames: int,
        update_every: int = 8,
        blank_threshold: float = 0.5,
    ) -> None:
        self.model = model.eval()
        self.device = device
        self.class_names = class_names
        self.frame_size = frame_size
        self.resize_height = max(int(resize_height), self.frame_size)
        self.resize_width = max(int(resize_width), self.frame_size)
        self.num_frames = num_frames
        self.update_every = max(update_every, 1)
        self.blank_threshold = blank_threshold
        self.frame_buffer: deque[np.ndarray] = deque(maxlen=num_frames)
        self._frames_since_inference = 0
        self.blank_index = self.class_names.index("blank") if "blank" in self.class_names else None
        self.last_prediction = FocusPrediction(
            state="WARMING_UP",
            confidence=None,
            blank_probability=None,
            frames_collected=0,
            frames_required=self.num_frames,
        )

    def update(self, frame: np.ndarray, face_detected: bool) -> FocusPrediction:
        if not face_detected:
            self.frame_buffer.clear()
            self._frames_since_inference = 0
            self.last_prediction = FocusPrediction(
                state="NO_FACE",
                confidence=None,
                blank_probability=None,
                frames_collected=0,
                frames_required=self.num_frames,
            )
            return self.last_prediction

        self.frame_buffer.append(
            _preprocess_frame(
                frame,
                frame_size=self.frame_size,
                resize_height=self.resize_height,
                resize_width=self.resize_width,
            )
        )
        collected = len(self.frame_buffer)
        if collected < self.num_frames:
            self.last_prediction = FocusPrediction(
                state="WARMING_UP",
                confidence=None,
                blank_probability=None,
                frames_collected=collected,
                frames_required=self.num_frames,
            )
            return self.last_prediction

        if self._frames_since_inference < self.update_every - 1 and self.last_prediction.state not in {"NO_FACE", "WARMING_UP"}:
            self._frames_since_inference += 1
            return self.last_prediction

        self._frames_since_inference = 0
        clip = np.stack(list(self.frame_buffer), axis=0)
        clip = (clip - KINETICS_MEAN) / KINETICS_STD
        clip = np.transpose(clip, (3, 0, 1, 2))
        clip_tensor = torch.from_numpy(clip.astype(np.float32)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(clip_tensor)
            probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        if self.blank_index is not None:
            blank_probability = float(probabilities[self.blank_index])
        else:
            blank_probability = None

        predicted_index = int(np.argmax(probabilities))
        predicted_label = self.class_names[predicted_index].upper()
        if self.blank_index is not None and blank_probability is not None:
            state = "BLANK" if blank_probability >= self.blank_threshold else "FOCUSED"
            confidence = blank_probability if state == "BLANK" else 1.0 - blank_probability
        else:
            state = predicted_label
            confidence = float(probabilities[predicted_index])

        self.last_prediction = FocusPrediction(
            state=state,
            confidence=confidence,
            blank_probability=blank_probability,
            frames_collected=collected,
            frames_required=self.num_frames,
        )
        return self.last_prediction


def load_focus_model_bundle(
    run_dir: Path | None = None,
    checkpoint_path: Path | None = None,
    device_name: str = "auto",
    update_every: int = 8,
    blank_threshold: float | None = None,
) -> FocusModelBundle:
    resolved_run_dir = resolve_run_dir(run_dir)
    resolved_checkpoint = resolve_checkpoint_path(resolved_run_dir, checkpoint_path)
    config = load_config(resolved_run_dir)
    device = resolve_device(device_name)
    resolved_blank_threshold = blank_threshold
    if resolved_blank_threshold is None:
        config_threshold = config.get("recommended_blank_threshold")
        resolved_blank_threshold = 0.25 if config_threshold is None else float(config_threshold)

    class_names = list(config["class_names"])
    model = build_video_model(
        num_classes=len(class_names),
        pretrained=False,
        dropout=float(config.get("dropout", 0.3)),
        architecture=str(config.get("model_arch", "r3d_18")),
    ).to(device)
    checkpoint = torch.load(resolved_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    detector = FocusDetector(
        model=model,
        device=device,
        class_names=class_names,
        frame_size=int(config["frame_size"]),
        resize_height=int(config.get("resize_height", 128)),
        resize_width=int(config.get("resize_width", 171)),
        num_frames=int(config["num_frames"]),
        update_every=update_every,
        blank_threshold=float(resolved_blank_threshold),
    )
    return FocusModelBundle(
        detector=detector,
        run_dir=resolved_run_dir,
        checkpoint_path=resolved_checkpoint,
        class_names=class_names,
        device=device,
    )


def resolve_run_dir(run_dir: Path | None) -> Path:
    if run_dir is not None:
        return run_dir.expanduser().resolve()

    if (PREFERRED_DEFAULT_RUN / "config.json").exists():
        return PREFERRED_DEFAULT_RUN.resolve()

    base_dir = Path("artifacts") / "daisee_blank"
    if not base_dir.exists():
        raise FileNotFoundError("No artifacts/daisee_blank directory found.")

    candidates = sorted([path for path in base_dir.iterdir() if path.is_dir()], key=lambda path: path.name)
    for candidate in reversed(candidates):
        if (candidate / "config.json").exists():
            return candidate.resolve()

    today_dir = base_dir / datetime.now().strftime("%Y-%m-%d")
    if today_dir.exists():
        return today_dir.resolve()

    raise FileNotFoundError("Could not infer a DAiSEE run directory.")


def resolve_checkpoint_path(run_dir: Path, checkpoint_path: Path | None) -> Path:
    if checkpoint_path is not None:
        return checkpoint_path.expanduser().resolve()

    best_path = run_dir / "best.pt"
    if best_path.exists():
        return best_path.resolve()

    last_path = run_dir / "last.pt"
    if last_path.exists():
        return last_path.resolve()

    raise FileNotFoundError(f"No best.pt or last.pt found in {run_dir}")


def load_config(run_dir: Path) -> dict[str, object]:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {run_dir}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def resolve_device(device_name: str) -> torch.device:
    normalized = device_name.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(normalized)


def _preprocess_frame(
    frame: np.ndarray,
    frame_size: int,
    resize_height: int,
    resize_width: int,
) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    interpolation = cv2.INTER_LINEAR
    if frame.shape[0] > resize_height or frame.shape[1] > resize_width:
        interpolation = cv2.INTER_AREA
    resized = cv2.resize(rgb, (resize_width, resize_height), interpolation=interpolation)
    top = max((resize_height - frame_size) // 2, 0)
    left = max((resize_width - frame_size) // 2, 0)
    cropped = resized[top : top + frame_size, left : left + frame_size]
    return cropped.astype(np.float32) / 255.0
