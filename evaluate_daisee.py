from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from study_focus.training.daisee_dataset import DAiSEEVideoDataset
from study_focus.training.metrics import (
    blank_index_for_class_names,
    metric_value,
    predict_from_probabilities,
    summarize_metrics,
    update_confusion_matrix,
)
from study_focus.training.video_model import build_video_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained DAiSEE model checkpoint")
    parser.add_argument("--data-root", type=Path, required=True, help="DAiSEE root directory")
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=None,
        help="Optional pre-extracted frame root. If omitted, uses config.json when available.",
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Training run directory containing config.json")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Direct path to checkpoint file (.pt)")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="Dataset split to evaluate",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument(
        "--eval-temporal-views",
        type=int,
        default=None,
        help="Optional override for temporal clips averaged per sample at evaluation time.",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, mps")
    parser.add_argument("--sample-count", type=int, default=10, help="How many sample predictions to print")
    parser.add_argument("--log-every", type=int, default=20, help="Update progress display every N batches")
    parser.add_argument("--no-progress-bar", action="store_true", help="Disable tqdm progress bars")
    parser.add_argument(
        "--blank-threshold",
        type=float,
        default=None,
        help="Optional blank threshold override. If omitted, uses config/checkpoint recommendation when present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(args.run_dir)
    checkpoint_path = resolve_checkpoint_path(run_dir, args.checkpoint)
    config = load_config(run_dir)
    frames_root = resolve_frames_root(args.frames_root, config)
    device = resolve_device(args.device)

    print(f"[info] device={device}", flush=True)
    print(f"[info] run_dir={run_dir}", flush=True)
    print(f"[info] checkpoint={checkpoint_path}", flush=True)
    print(f"[info] data_root={args.data_root.resolve()}", flush=True)
    if frames_root is not None:
        print(f"[info] frames_root={frames_root.resolve()}", flush=True)
    print(f"[info] split={args.split}", flush=True)

    dataset = DAiSEEVideoDataset(
        data_root=args.data_root,
        frames_root=frames_root,
        split=args.split,
        target_mode=str(config["target_mode"]),
        num_frames=int(config["num_frames"]),
        eval_temporal_views=resolve_eval_temporal_views(args.eval_temporal_views, config),
        frame_size=int(config["frame_size"]),
        resize_height=int(config.get("resize_height", 128)),
        resize_width=int(config.get("resize_width", 171)),
        train=False,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    print(f"[info] samples={len(dataset)} class_names={dataset.class_names}", flush=True)
    print(f"[info] eval_temporal_views={dataset.eval_temporal_views}", flush=True)

    model = build_video_model(
        num_classes=len(dataset.class_names),
        pretrained=False,
        dropout=float(config.get("dropout", 0.3)),
        architecture=str(config.get("model_arch", "r3d_18")),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    recommended_blank_threshold = resolve_blank_threshold(args.blank_threshold, config, checkpoint, dataset.class_names)
    if recommended_blank_threshold is not None:
        print(f"[info] blank_threshold={recommended_blank_threshold:.2f}", flush=True)

    criterion = nn.CrossEntropyLoss()
    evaluation = evaluate_epoch(
        model=model,
        dataloader=dataloader,
        dataset=dataset,
        criterion=criterion,
        device=device,
        split_label=args.split,
        log_every=args.log_every,
        use_progress_bar=not args.no_progress_bar,
        sample_count=args.sample_count,
        blank_threshold=recommended_blank_threshold,
    )

    output = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "target_mode": config["target_mode"],
        "class_names": dataset.class_names,
        "blank_threshold": recommended_blank_threshold,
        "metrics": evaluation["metrics"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "sample_predictions": evaluation["sample_predictions"],
    }
    output_path = run_dir / f"{args.split}_evaluation.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Evaluation Summary ===")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"[info] saved={output_path}", flush=True)


def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    dataset: DAiSEEVideoDataset,
    criterion: nn.Module,
    device: torch.device,
    split_label: str,
    log_every: int,
    use_progress_bar: bool,
    sample_count: int,
    blank_threshold: float | None,
) -> dict[str, object]:
    model.eval()

    total_loss = 0.0
    total_samples = 0
    running_correct = 0
    confusion = torch.zeros((len(dataset.class_names), len(dataset.class_names)), dtype=torch.int64)
    sample_predictions: list[dict[str, object]] = []
    blank_index = blank_index_for_class_names(dataset.class_names)

    progress = tqdm(
        dataloader,
        total=len(dataloader),
        desc=f"eval {split_label}",
        dynamic_ncols=True,
        leave=True,
        disable=(not use_progress_bar) or (not sys.stdout.isatty()),
    )

    with torch.no_grad():
        for batch_index, batch in enumerate(progress, start=1):
            if len(batch) == 3:
                clips, targets, _sample_weights = batch
            else:
                clips, targets = batch
            batch_start = total_samples
            clips = clips.to(device)
            targets = targets.to(device)
            logits, probabilities = forward_model_with_optional_views(model, clips)
            predictions = predict_from_probabilities(probabilities, dataset.class_names, blank_threshold)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions_cpu = predictions.detach().cpu()
            targets_cpu = targets.detach().cpu()
            running_correct += (predictions_cpu == targets_cpu).sum().item()
            update_confusion_matrix(confusion, targets_cpu, predictions_cpu)

            if len(sample_predictions) < sample_count:
                remaining = sample_count - len(sample_predictions)
                for offset in range(min(batch_size, remaining)):
                    example = dataset.examples[batch_start + offset]
                    predicted_index = int(predictions_cpu[offset].item())
                    target_index = int(targets_cpu[offset].item())
                    sample_prediction = {
                        "clip_id": example.record.clip_id,
                        "video_path": None if example.video_path is None else str(example.video_path),
                        "frame_dir": None if example.frame_dir is None else str(example.frame_dir),
                        "target": dataset.class_names[target_index],
                        "predicted": dataset.class_names[predicted_index],
                        "confidence": round(float(probabilities[offset, predicted_index].item()), 4),
                    }
                    if blank_index is not None:
                        sample_prediction["blank_probability"] = round(float(probabilities[offset, blank_index].item()), 4)
                    sample_predictions.append(sample_prediction)

            if batch_index == 1 or batch_index % log_every == 0 or batch_index == len(dataloader):
                average_loss = total_loss / max(total_samples, 1)
                average_accuracy = running_correct / max(total_samples, 1)
                metrics_snapshot = summarize_metrics(0.0, max(total_samples, 1), confusion, dataset.class_names)
                postfix: dict[str, str] = {
                    "loss": f"{average_loss:.4f}",
                    "acc": f"{average_accuracy:.3f}",
                }
                if "blank_recall" in metrics_snapshot:
                    postfix["blank_rec"] = f"{metric_value(metrics_snapshot, 'blank_recall'):.3f}"
                    postfix["blank_f1"] = f"{metric_value(metrics_snapshot, 'blank_f1'):.3f}"
                progress.set_postfix(**postfix)

    progress.close()
    return {
        "metrics": summarize_metrics(total_loss, total_samples, confusion, dataset.class_names),
        "confusion_matrix": confusion.tolist(),
        "sample_predictions": sample_predictions,
    }


def forward_model_with_optional_views(model: nn.Module, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if clips.ndim != 6:
        logits = model(clips)
        probabilities = torch.softmax(logits, dim=1)
        return logits, probabilities

    batch_size, view_count, channels, num_frames, height, width = clips.shape
    flat_clips = clips.view(batch_size * view_count, channels, num_frames, height, width)
    view_logits = model(flat_clips).view(batch_size, view_count, -1)
    logits = view_logits.mean(dim=1)
    probabilities = torch.softmax(view_logits, dim=-1).mean(dim=1)
    return logits, probabilities


def resolve_run_dir(run_dir: Path | None) -> Path:
    if run_dir is not None:
        return run_dir.expanduser().resolve()

    base_dir = Path("artifacts") / "daisee_blank"
    if not base_dir.exists():
        raise FileNotFoundError("No artifacts/daisee_blank directory found. Provide --run-dir explicitly.")

    candidates = sorted(
        [path for path in base_dir.iterdir() if path.is_dir()],
        key=lambda path: path.name,
    )
    for candidate in reversed(candidates):
        if (candidate / "config.json").exists():
            return candidate.resolve()

    today_dir = base_dir / datetime.now().strftime("%Y-%m-%d")
    if today_dir.exists():
        return today_dir.resolve()

    raise FileNotFoundError("Could not infer run directory. Provide --run-dir explicitly.")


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


def resolve_eval_temporal_views(
    override_value: int | None,
    config: dict[str, object],
) -> int:
    if override_value is not None:
        return max(int(override_value), 1)
    return max(int(config.get("eval_temporal_views", 1)), 1)


def resolve_frames_root(cli_frames_root: Path | None, config: dict[str, object]) -> Path | None:
    if cli_frames_root is not None:
        return cli_frames_root.expanduser().resolve()
    config_frames_root = config.get("frames_root")
    if not config_frames_root:
        return None
    return Path(str(config_frames_root)).expanduser().resolve()


def resolve_blank_threshold(
    cli_blank_threshold: float | None,
    config: dict[str, object],
    checkpoint: dict[str, object],
    class_names: list[str],
) -> float | None:
    if blank_index_for_class_names(class_names) is None:
        return None
    if cli_blank_threshold is not None:
        return float(cli_blank_threshold)
    if checkpoint.get("recommended_blank_threshold") is not None:
        return float(checkpoint["recommended_blank_threshold"])
    if config.get("recommended_blank_threshold") is not None:
        return float(config["recommended_blank_threshold"])
    return 0.5


def resolve_device(device_name: str) -> torch.device:
    normalized = device_name.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(normalized)


if __name__ == "__main__":
    main()
