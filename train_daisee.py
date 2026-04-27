from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from study_focus.training.daisee_dataset import DAiSEEVideoDataset
from study_focus.training.daisee_labels import is_binary_blank_target_mode, normalize_target_mode
from study_focus.training.metrics import (
    blank_index_for_class_names,
    confusion_from_binary_probs,
    metric_value,
    optimize_binary_threshold,
    predict_from_probabilities,
    summarize_metrics,
    update_confusion_matrix,
)
from study_focus.training.video_model import build_video_model
from study_focus.training.video_model import supported_video_architectures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DAiSEE-based focus/blank detector")
    parser.add_argument("--data-root", type=Path, required=True, help="DAiSEE root directory")
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=None,
        help="Optional pre-extracted frame root. If omitted, artifacts/daisee_frames is auto-detected when available.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Checkpoint directory. Defaults to the next available artifacts/daisee_blank/YYYY-MM-DD_vN folder.",
    )
    parser.add_argument(
        "--target-mode",
        type=str,
        default="mind_wandering_binary",
        choices=[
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
        ],
        help="Prediction target derived from DAiSEE labels",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--num-frames", type=int, default=16, help="Frames sampled per clip")
    parser.add_argument(
        "--eval-temporal-views",
        type=int,
        default=0,
        help="Temporal clips to average at validation/test time. Set 0 to use mode-based defaults.",
    )
    parser.add_argument("--frame-size", type=int, default=112, help="Final crop size")
    parser.add_argument("--resize-height", type=int, default=128, help="Frame resize height before crop")
    parser.add_argument("--resize-width", type=int, default=171, help="Frame resize width before crop")
    parser.add_argument("--dropout", type=float, default=0.3, help="Classifier dropout")
    parser.add_argument(
        "--model-arch",
        type=str,
        default="r2plus1d_18",
        choices=list(supported_video_architectures()),
        help="Torchvision video backbone",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, mps")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable Kinetics pretrained weights")
    parser.add_argument("--log-every", type=int, default=20, help="Update progress display every N batches")
    parser.add_argument("--no-progress-bar", action="store_true", help="Disable tqdm progress bars")
    parser.add_argument(
        "--sampler",
        type=str,
        default="auto",
        choices=["auto", "none", "balanced"],
        help="Train sampler strategy",
    )
    parser.add_argument(
        "--loss-name",
        type=str,
        default="auto",
        choices=["auto", "cross_entropy", "focal"],
        help="Loss function",
    )
    parser.add_argument(
        "--class-weighting",
        type=str,
        default="auto",
        choices=["auto", "none", "inverse", "inverse_sqrt", "effective_num"],
        help="How to convert class counts into loss weights",
    )
    parser.add_argument(
        "--class-balance-beta",
        type=float,
        default=0.999,
        help="Beta used by effective-number class weights",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Gamma for focal loss")
    parser.add_argument(
        "--sample-weighting",
        type=str,
        default="auto",
        choices=["auto", "none", "label_confidence"],
        help="Optional per-sample loss weighting strategy",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Cross-entropy label smoothing. Ignored for focal loss.",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="one_cycle",
        choices=["none", "one_cycle"],
        help="Learning-rate scheduler",
    )
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=1,
        help="Freeze the pretrained backbone for the first N epochs",
    )
    parser.add_argument(
        "--backbone-lr-multiplier",
        type=float,
        default=0.35,
        help="Backbone LR multiplier relative to --learning-rate",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=2.0,
        help="Gradient clipping norm. Set to 0 to disable.",
    )
    parser.add_argument(
        "--best-metric",
        type=str,
        default="auto",
        choices=[
            "auto",
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
            "accuracy_macro_f1",
            "accuracy_macro_f1_balanced",
            "macro_f1_blank_f1",
            "accuracy_macro_f1_blank_f1",
            "blank_f1",
            "blank_recall",
        ],
        help="Validation metric used to choose best.pt",
    )
    parser.add_argument(
        "--threshold-metric",
        type=str,
        default="auto",
        choices=[
            "auto",
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
            "accuracy_macro_f1",
            "accuracy_macro_f1_balanced",
            "macro_f1_blank_f1",
            "accuracy_macro_f1_blank_f1",
            "blank_f1",
            "blank_recall",
        ],
        help="Metric used to tune the blank probability threshold on validation data",
    )
    parser.add_argument(
        "--blank-threshold",
        type=float,
        default=None,
        help="Optional fixed threshold for classifying BLANK. If omitted, binary modes auto-tune it.",
    )
    parser.add_argument(
        "--threshold-search-min",
        type=float,
        default=None,
        help="Lower bound for automatic blank-threshold search. If omitted, mode-specific defaults are used.",
    )
    parser.add_argument(
        "--threshold-search-max",
        type=float,
        default=None,
        help="Upper bound for automatic blank-threshold search. If omitted, mode-specific defaults are used.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frames_root is None:
        args.frames_root = detect_default_frames_root()
    set_seed(args.seed)
    device = resolve_device(args.device)
    if args.output_dir is None:
        args.output_dir = default_output_dir()

    binary_blank_mode = is_binary_blank_target_mode(args.target_mode)
    best_metric_name = resolve_best_metric_name(args.best_metric, args.target_mode)
    threshold_metric_name = resolve_threshold_metric_name(args.threshold_metric, args.target_mode)
    eval_temporal_views = resolve_eval_temporal_views(args.eval_temporal_views, args.target_mode)
    threshold_search_bounds = resolve_threshold_search_bounds(
        args.target_mode,
        args.threshold_search_min,
        args.threshold_search_max,
    )

    print(f"[info] device={device}", flush=True)
    print(f"[info] output_dir={args.output_dir}", flush=True)
    print(f"[info] data_root={args.data_root.resolve()}", flush=True)
    if args.frames_root is not None:
        print(f"[info] frames_root={args.frames_root.resolve()}", flush=True)
        maybe_warn_about_frames_root(args.frames_root, args.num_frames, args.resize_height, args.resize_width)
    print(f"[info] model_arch={args.model_arch}", flush=True)
    print(f"[info] resize={args.resize_height}x{args.resize_width} crop={args.frame_size}", flush=True)
    print(f"[info] eval_temporal_views={eval_temporal_views}", flush=True)
    print("[info] loading datasets...", flush=True)

    train_dataset = DAiSEEVideoDataset(
        data_root=args.data_root,
        split="train",
        target_mode=args.target_mode,
        num_frames=args.num_frames,
        frame_size=args.frame_size,
        resize_height=args.resize_height,
        resize_width=args.resize_width,
        frames_root=args.frames_root,
        train=True,
        seed=args.seed,
    )
    val_dataset = DAiSEEVideoDataset(
        data_root=args.data_root,
        split="validation",
        target_mode=args.target_mode,
        num_frames=args.num_frames,
        frame_size=args.frame_size,
        resize_height=args.resize_height,
        resize_width=args.resize_width,
        frames_root=args.frames_root,
        train=False,
        eval_temporal_views=eval_temporal_views,
        seed=args.seed,
    )
    test_dataset = DAiSEEVideoDataset(
        data_root=args.data_root,
        split="test",
        target_mode=args.target_mode,
        num_frames=args.num_frames,
        frame_size=args.frame_size,
        resize_height=args.resize_height,
        resize_width=args.resize_width,
        frames_root=args.frames_root,
        train=False,
        eval_temporal_views=eval_temporal_views,
        seed=args.seed,
    )
    print(
        "[info] dataset sizes "
        f"train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)}",
        flush=True,
    )
    print(f"[info] class_names={train_dataset.class_names}", flush=True)
    print(f"[info] train_class_counts={train_dataset.class_counts()}", flush=True)
    print(f"[info] train_weighted_class_counts={train_dataset.class_weighted_counts()}", flush=True)

    sampler_name = resolve_sampler_name(args.sampler, args.target_mode)
    loss_name = resolve_loss_name(args.loss_name, args.target_mode)
    class_weighting_name = resolve_class_weighting_name(args.class_weighting, args.target_mode)
    sample_weighting_name = resolve_sample_weighting_name(args.sample_weighting, args.target_mode)
    train_sampler = build_train_sampler(
        train_dataset,
        sampler_name,
        use_sample_weights=(sample_weighting_name == "label_confidence"),
    )
    print(f"[info] sampler={sampler_name}", flush=True)
    print(f"[info] loss_name={loss_name}", flush=True)
    print(f"[info] class_weighting={class_weighting_name}", flush=True)
    print(f"[info] sample_weighting={sample_weighting_name}", flush=True)
    print(f"[info] scheduler={args.scheduler}", flush=True)
    print(f"[info] best_metric={best_metric_name}", flush=True)
    if binary_blank_mode:
        tuning_message = (
            f"fixed({args.blank_threshold:.2f})" if args.blank_threshold is not None else f"auto({threshold_metric_name})"
        )
        print(f"[info] blank_threshold={tuning_message}", flush=True)
        print(
            "[info] threshold_search_range="
            f"{threshold_search_bounds[0]:.2f}..{threshold_search_bounds[1]:.2f}",
            flush=True,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    print("[info] building model...", flush=True)
    model = build_video_model(
        num_classes=len(train_dataset.class_names),
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
        architecture=args.model_arch,
    ).to(device)
    print("[info] model ready, starting training...", flush=True)

    class_weights = build_class_weights(
        train_dataset.class_weighted_counts() if sample_weighting_name == "label_confidence" else train_dataset.class_counts(),
        weighting_name=class_weighting_name,
        beta=args.class_balance_beta,
    )
    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = build_loss_function(
        loss_name,
        class_weights,
        args.focal_gamma,
        label_smoothing=args.label_smoothing,
    )
    optimizer = build_optimizer(
        model=model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        backbone_lr_multiplier=args.backbone_lr_multiplier,
    )
    scheduler = build_scheduler(
        scheduler_name=args.scheduler,
        optimizer=optimizer,
        max_learning_rate=[group["lr"] for group in optimizer.param_groups],
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    config: dict[str, object] = {
        "target_mode": args.target_mode,
        "class_names": train_dataset.class_names,
        "model_arch": args.model_arch,
        "num_frames": args.num_frames,
        "eval_temporal_views": eval_temporal_views,
        "frame_size": args.frame_size,
        "resize_height": args.resize_height,
        "resize_width": args.resize_width,
        "dropout": args.dropout,
        "frames_root": None if args.frames_root is None else str(args.frames_root.resolve()),
        "sampler": sampler_name,
        "loss_name": loss_name,
        "class_weighting": class_weighting_name,
        "sample_weighting": sample_weighting_name,
        "class_balance_beta": args.class_balance_beta,
        "focal_gamma": args.focal_gamma,
        "label_smoothing": args.label_smoothing,
        "scheduler": args.scheduler,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "backbone_lr_multiplier": args.backbone_lr_multiplier,
        "grad_clip_norm": args.grad_clip_norm,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "best_metric": best_metric_name,
        "threshold_metric": threshold_metric_name,
        "recommended_blank_threshold": args.blank_threshold,
        "threshold_search_min": threshold_search_bounds[0],
        "threshold_search_max": threshold_search_bounds[1],
    }
    write_json(config_path, config)

    best_score = float("-inf")
    best_epoch = 0
    best_blank_threshold = args.blank_threshold
    history: list[dict[str, float | int | None]] = []
    backbone_trainable: bool | None = None

    runtime_blank_threshold = resolve_runtime_blank_threshold(train_dataset.class_names, args.blank_threshold)
    for epoch in range(1, args.epochs + 1):
        should_train_backbone = epoch > max(args.freeze_backbone_epochs, 0)
        if backbone_trainable != should_train_backbone:
            set_backbone_trainable(model, trainable=should_train_backbone)
            backbone_trainable = should_train_backbone
            backbone_state = "unfrozen" if should_train_backbone else "frozen"
            print(f"[info] backbone {backbone_state} for epoch {epoch}", flush=True)
        print(f"[info] epoch {epoch}/{args.epochs} started", flush=True)
        train_result = run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            class_names=train_dataset.class_names,
            train=True,
            epoch_label=f"train {epoch}/{args.epochs}",
            log_every=args.log_every,
            use_progress_bar=not args.no_progress_bar,
            blank_threshold=runtime_blank_threshold,
            collect_blank_probabilities=False,
            use_sample_weights=(sample_weighting_name == "label_confidence"),
            grad_clip_norm=args.grad_clip_norm,
        )

        val_result = run_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            optimizer=None,
            scheduler=None,
            device=device,
            class_names=val_dataset.class_names,
            train=False,
            epoch_label=f"val {epoch}/{args.epochs}",
            log_every=args.log_every,
            use_progress_bar=not args.no_progress_bar,
            blank_threshold=runtime_blank_threshold,
            collect_blank_probabilities=binary_blank_mode,
            use_sample_weights=False,
            grad_clip_norm=0.0,
        )

        selected_blank_threshold = runtime_blank_threshold
        val_metrics = dict(val_result["metrics"])
        if binary_blank_mode:
            if args.blank_threshold is None:
                threshold_result = optimize_binary_threshold(
                    blank_probabilities=val_result["blank_probabilities"],
                    targets=val_result["targets"],
                    class_names=val_dataset.class_names,
                    objective_metric=threshold_metric_name,
                    min_threshold=threshold_search_bounds[0],
                    max_threshold=threshold_search_bounds[1],
                )
                selected_blank_threshold = float(threshold_result["threshold"])
            else:
                threshold_result = {
                    "threshold": float(args.blank_threshold),
                    "score": metric_value(val_metrics, threshold_metric_name),
                    "metrics": val_metrics,
                }

            tuned_confusion = confusion_from_binary_probs(
                blank_probabilities=val_result["blank_probabilities"],
                targets=val_result["targets"],
                class_names=val_dataset.class_names,
                blank_threshold=float(selected_blank_threshold),
            )
            val_metrics = summarize_metrics(
                total_loss=float(val_result["total_loss"]),
                total_samples=int(val_result["total_samples"]),
                confusion=tuned_confusion,
                class_names=val_dataset.class_names,
            )
            print(
                "[info] validation threshold "
                f"epoch={epoch} blank_threshold={selected_blank_threshold:.2f} "
                f"{threshold_metric_name}={metric_value(val_metrics, threshold_metric_name):.4f}",
                flush=True,
            )

        epoch_summary = build_epoch_summary(
            epoch=epoch,
            train_metrics=train_result["metrics"],
            val_metrics=val_metrics,
            blank_threshold=selected_blank_threshold,
            binary_blank_mode=binary_blank_mode,
        )
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))

        score = metric_value(val_metrics, best_metric_name)
        checkpoint_metadata = {
            "recommended_blank_threshold": selected_blank_threshold,
            "selection_metric_name": best_metric_name,
            "selection_metric_value": score,
            "threshold_metric_name": threshold_metric_name,
        }
        save_checkpoint(
            checkpoint_path=args.output_dir / "last.pt",
            model=model,
            epoch=epoch,
            metrics=val_metrics,
            class_names=train_dataset.class_names,
            extra_metadata=checkpoint_metadata,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_blank_threshold = selected_blank_threshold
            save_checkpoint(
                checkpoint_path=args.output_dir / "best.pt",
                model=model,
                epoch=epoch,
                metrics=val_metrics,
                class_names=train_dataset.class_names,
                extra_metadata=checkpoint_metadata,
            )

    best_checkpoint = torch.load(args.output_dir / "best.pt", map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    best_blank_threshold = best_checkpoint.get("recommended_blank_threshold", best_blank_threshold)
    test_result = run_epoch(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        optimizer=None,
        scheduler=None,
        device=device,
        class_names=test_dataset.class_names,
        train=False,
        epoch_label="test",
        log_every=args.log_every,
        use_progress_bar=not args.no_progress_bar,
        blank_threshold=resolve_runtime_blank_threshold(test_dataset.class_names, best_blank_threshold),
        collect_blank_probabilities=False,
        use_sample_weights=False,
        grad_clip_norm=0.0,
    )
    test_metrics = test_result["metrics"]

    config.update(
        {
            "best_epoch": best_epoch,
            "best_metric_score": best_score,
            "recommended_blank_threshold": best_blank_threshold,
        }
    )
    write_json(config_path, config)

    metrics_path = args.output_dir / "metrics.json"
    write_json(
        metrics_path,
        {
            "history": history,
            "best_epoch": best_epoch,
            "best_metric": best_metric_name,
            "best_metric_score": best_score,
            "recommended_blank_threshold": best_blank_threshold,
            "test": test_metrics,
        },
    )

    print("=== Final Test Metrics ===")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW | None,
    scheduler: OneCycleLR | None,
    device: torch.device,
    class_names: list[str],
    train: bool,
    epoch_label: str,
    log_every: int,
    use_progress_bar: bool,
    blank_threshold: float | None,
    collect_blank_probabilities: bool,
    use_sample_weights: bool,
    grad_clip_norm: float,
) -> dict[str, object]:
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0
    confusion = torch.zeros((len(class_names), len(class_names)), dtype=torch.int64)
    running_correct = 0
    blank_probabilities: list[float] = []
    targets_for_threshold: list[int] = []

    progress = tqdm(
        dataloader,
        total=len(dataloader),
        desc=epoch_label,
        dynamic_ncols=True,
        leave=True,
        disable=(not use_progress_bar) or (not sys.stdout.isatty()),
    )

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch_index, batch in enumerate(progress, start=1):
            if len(batch) == 3:
                clips, targets, sample_weights = batch
            else:
                clips, targets = batch
                sample_weights = None
            clips = clips.to(device)
            targets = targets.to(device)
            if sample_weights is not None:
                sample_weights = sample_weights.to(dtype=torch.float32, device=device)
            logits, probabilities = forward_model_with_optional_views(model, clips)
            per_sample_loss = criterion(logits, targets)
            if per_sample_loss.ndim == 0:
                loss = per_sample_loss
            elif use_sample_weights and sample_weights is not None:
                normalized_weights = sample_weights / torch.clamp(sample_weights.mean(), min=1e-6)
                loss = (per_sample_loss * normalized_weights).mean()
            else:
                loss = per_sample_loss.mean()
            predictions = predict_from_probabilities(probabilities, class_names, blank_threshold)

            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip_norm > 0:
                    clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions_cpu = predictions.detach().cpu()
            targets_cpu = targets.detach().cpu()
            update_confusion_matrix(confusion, targets_cpu, predictions_cpu)
            running_correct += (predictions_cpu == targets_cpu).sum().item()

            blank_index = blank_index_for_class_names(class_names)
            if collect_blank_probabilities and blank_index is not None:
                blank_probabilities.extend(probabilities[:, blank_index].detach().cpu().tolist())
                targets_for_threshold.extend(targets_cpu.tolist())

            if batch_index == 1 or batch_index % log_every == 0 or batch_index == len(dataloader):
                average_loss = total_loss / max(total_samples, 1)
                average_accuracy = running_correct / max(total_samples, 1)
                current_metrics = summarize_metrics(0.0, max(total_samples, 1), confusion, class_names)
                postfix: dict[str, str] = {
                    "loss": f"{average_loss:.4f}",
                    "acc": f"{average_accuracy:.3f}",
                }
                if "blank_recall" in current_metrics:
                    postfix["blank_rec"] = f"{metric_value(current_metrics, 'blank_recall'):.3f}"
                    postfix["blank_f1"] = f"{metric_value(current_metrics, 'blank_f1'):.3f}"
                else:
                    postfix["bal_acc"] = f"{metric_value(current_metrics, 'balanced_accuracy'):.3f}"
                progress.set_postfix(**postfix)

    progress.close()

    return {
        "metrics": summarize_metrics(total_loss, total_samples, confusion, class_names),
        "total_loss": total_loss,
        "total_samples": total_samples,
        "blank_probabilities": blank_probabilities,
        "targets": targets_for_threshold,
    }


def build_epoch_summary(
    epoch: int,
    train_metrics: dict[str, float | list[float]],
    val_metrics: dict[str, float | list[float]],
    blank_threshold: float | None,
    binary_blank_mode: bool,
) -> dict[str, float | int | None]:
    summary: dict[str, float | int | None] = {
        "epoch": epoch,
        "train_loss": round(metric_value(train_metrics, "loss"), 4),
        "train_accuracy": round(metric_value(train_metrics, "accuracy"), 4),
        "train_macro_f1": round(metric_value(train_metrics, "macro_f1"), 4),
        "train_balanced_accuracy": round(metric_value(train_metrics, "balanced_accuracy"), 4),
        "train_accuracy_macro_f1": round(metric_value(train_metrics, "accuracy_macro_f1"), 4),
        "val_loss": round(metric_value(val_metrics, "loss"), 4),
        "val_accuracy": round(metric_value(val_metrics, "accuracy"), 4),
        "val_macro_f1": round(metric_value(val_metrics, "macro_f1"), 4),
        "val_balanced_accuracy": round(metric_value(val_metrics, "balanced_accuracy"), 4),
        "val_accuracy_macro_f1": round(metric_value(val_metrics, "accuracy_macro_f1"), 4),
    }
    if binary_blank_mode:
        summary.update(
            {
                "blank_threshold": None if blank_threshold is None else round(blank_threshold, 4),
                "train_focused_recall": round(metric_value(train_metrics, "focused_recall"), 4),
                "train_blank_precision": round(metric_value(train_metrics, "blank_precision"), 4),
                "train_blank_recall": round(metric_value(train_metrics, "blank_recall"), 4),
                "train_blank_f1": round(metric_value(train_metrics, "blank_f1"), 4),
                "val_focused_recall": round(metric_value(val_metrics, "focused_recall"), 4),
                "val_blank_precision": round(metric_value(val_metrics, "blank_precision"), 4),
                "val_blank_recall": round(metric_value(val_metrics, "blank_recall"), 4),
                "val_blank_f1": round(metric_value(val_metrics, "blank_f1"), 4),
            }
        )
    return summary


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


def build_class_weights(
    class_counts: list[int],
    weighting_name: str,
    beta: float,
) -> torch.Tensor | None:
    if weighting_name == "none":
        return None

    counts = torch.tensor(class_counts, dtype=torch.float32)
    if weighting_name == "inverse":
        total = counts.sum()
        weights = total / torch.clamp(counts, min=1.0)
    elif weighting_name == "inverse_sqrt":
        weights = torch.rsqrt(torch.clamp(counts, min=1.0))
    elif weighting_name == "effective_num":
        effective_num = 1.0 - torch.pow(torch.full_like(counts, beta), counts)
        weights = (1.0 - beta) / torch.clamp(effective_num, min=1e-8)
    else:
        raise ValueError(f"Unsupported class weighting: {weighting_name}")
    weights = weights / weights.mean()
    return weights


def build_train_sampler(
    dataset: DAiSEEVideoDataset,
    sampler_name: str,
    use_sample_weights: bool,
) -> WeightedRandomSampler | None:
    if sampler_name == "none":
        return None

    class_counts = dataset.class_counts()
    class_weights = [1.0 / max(count, 1) for count in class_counts]
    sample_weights = [
        class_weights[example.target] * (float(example.sample_weight) if use_sample_weights else 1.0)
        for example in dataset.examples
    ]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def build_loss_function(
    loss_name: str,
    class_weights: torch.Tensor | None,
    focal_gamma: float,
    label_smoothing: float,
) -> nn.Module:
    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing, reduction="none")
    return FocalLoss(alpha=class_weights, gamma=focal_gamma)


def resolve_sampler_name(sampler_name: str, target_mode: str) -> str:
    if sampler_name != "auto":
        return sampler_name
    normalized_mode = normalize_target_mode(target_mode)
    if normalized_mode in {"mind_wandering_binary", "mind_wandering_score_binary"}:
        return "balanced"
    if normalized_mode == "mind_wandering_margin_binary":
        return "balanced"
    if normalized_mode == "mind_wandering_strict_binary":
        return "none"
    if normalized_mode == "mind_wandering_extreme_binary":
        return "none"
    return "balanced" if is_binary_blank_target_mode(target_mode) else "none"


def resolve_loss_name(loss_name: str, target_mode: str) -> str:
    if loss_name != "auto":
        return loss_name
    normalized_mode = normalize_target_mode(target_mode)
    if normalized_mode in {
        "boredom_binary",
        "mind_wandering_binary",
        "mind_wandering_score_binary",
        "mind_wandering_margin_binary",
        "mind_wandering_strict_binary",
    }:
        return "cross_entropy"
    if normalized_mode == "mind_wandering_extreme_binary":
        return "cross_entropy"
    return "focal" if is_binary_blank_target_mode(target_mode) else "cross_entropy"


def resolve_class_weighting_name(class_weighting: str, target_mode: str) -> str:
    if class_weighting != "auto":
        return class_weighting
    normalized_mode = normalize_target_mode(target_mode)
    if normalized_mode == "mind_wandering_extreme_binary":
        return "none"
    if normalized_mode == "mind_wandering_strict_binary":
        return "none"
    if normalized_mode == "mind_wandering_score_binary":
        return "effective_num"
    if normalized_mode == "mind_wandering_margin_binary":
        return "effective_num"
    if normalized_mode == "mind_wandering_binary":
        return "effective_num"
    return "effective_num" if is_binary_blank_target_mode(target_mode) else "none"


def resolve_sample_weighting_name(sample_weighting: str, target_mode: str) -> str:
    if sample_weighting != "auto":
        return sample_weighting
    if normalize_target_mode(target_mode) == "mind_wandering_extreme_binary":
        return "none"
    if normalize_target_mode(target_mode) == "mind_wandering_strict_binary":
        return "none"
    if normalize_target_mode(target_mode) == "mind_wandering_margin_binary":
        return "label_confidence"
    if is_binary_blank_target_mode(target_mode):
        return "label_confidence"
    return "none"


def resolve_best_metric_name(metric_name: str, target_mode: str) -> str:
    if metric_name != "auto":
        return metric_name
    if normalize_target_mode(target_mode) in {
        "boredom_binary",
        "mind_wandering_binary",
        "mind_wandering_score_binary",
        "mind_wandering_margin_binary",
    }:
        return "accuracy_macro_f1"
    if normalize_target_mode(target_mode) in {
        "mind_wandering_strict_binary",
        "mind_wandering_extreme_binary",
    }:
        return "accuracy"
    return "blank_f1" if is_binary_blank_target_mode(target_mode) else "macro_f1"


def resolve_threshold_metric_name(metric_name: str, target_mode: str) -> str:
    if metric_name != "auto":
        return metric_name
    if normalize_target_mode(target_mode) in {
        "boredom_binary",
        "mind_wandering_binary",
        "mind_wandering_score_binary",
        "mind_wandering_margin_binary",
    }:
        return "macro_f1"
    if normalize_target_mode(target_mode) in {
        "mind_wandering_strict_binary",
        "mind_wandering_extreme_binary",
    }:
        return "accuracy"
    return "blank_f1" if is_binary_blank_target_mode(target_mode) else "macro_f1"


def resolve_threshold_search_bounds(
    target_mode: str,
    min_threshold: float | None,
    max_threshold: float | None,
) -> tuple[float, float]:
    if min_threshold is not None or max_threshold is not None:
        lower = 0.05 if min_threshold is None else float(min_threshold)
        upper = 0.95 if max_threshold is None else float(max_threshold)
        return (min(lower, upper), max(lower, upper))

    normalized_mode = normalize_target_mode(target_mode)
    if normalized_mode in {
        "boredom_binary",
        "mind_wandering_binary",
        "mind_wandering_score_binary",
        "mind_wandering_margin_binary",
    }:
        return (0.35, 0.58)
    return (0.05, 0.95)


def resolve_eval_temporal_views(eval_temporal_views: int, target_mode: str) -> int:
    if eval_temporal_views > 0:
        return eval_temporal_views
    normalized_mode = normalize_target_mode(target_mode)
    if normalized_mode in {
        "boredom_binary",
        "mind_wandering_binary",
        "mind_wandering_score_binary",
        "mind_wandering_margin_binary",
        "mind_wandering_strict_binary",
        "mind_wandering_extreme_binary",
    }:
        return 5
    return 3


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    backbone_lr_multiplier: float,
) -> AdamW:
    head_parameters: list[nn.Parameter] = []
    backbone_parameters: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("fc."):
            head_parameters.append(parameter)
        else:
            backbone_parameters.append(parameter)

    parameter_groups = []
    if backbone_parameters:
        parameter_groups.append(
            {
                "params": backbone_parameters,
                "lr": learning_rate * backbone_lr_multiplier,
            }
        )
    if head_parameters:
        parameter_groups.append(
            {
                "params": head_parameters,
                "lr": learning_rate,
            }
        )
    return AdamW(parameter_groups, lr=learning_rate, weight_decay=weight_decay)


def resolve_runtime_blank_threshold(class_names: list[str], blank_threshold: float | None) -> float | None:
    if blank_index_for_class_names(class_names) is None:
        return None
    if blank_threshold is None:
        return 0.5
    return float(blank_threshold)


def build_scheduler(
    scheduler_name: str,
    optimizer: AdamW,
    max_learning_rate: float | list[float],
    epochs: int,
    steps_per_epoch: int,
) -> OneCycleLR | None:
    if scheduler_name == "none":
        return None
    return OneCycleLR(
        optimizer,
        max_lr=max_learning_rate,
        epochs=epochs,
        steps_per_epoch=max(steps_per_epoch, 1),
        pct_start=0.2,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=100.0,
    )


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for name, parameter in model.named_parameters():
        if name.startswith("fc."):
            parameter.requires_grad = True
        else:
            parameter.requires_grad = trainable


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        gathered_log_probs = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        gathered_probs = probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        focal_factor = (1.0 - gathered_probs).pow(self.gamma)
        loss = -focal_factor * gathered_log_probs
        if self.alpha is not None:
            alpha = self.alpha.to(logits.device)
            alpha_t = alpha.gather(dim=0, index=targets)
            loss = alpha_t * loss
        return loss


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    epoch: int,
    metrics: dict[str, float | list[float]],
    class_names: list[str],
    extra_metadata: dict[str, object] | None = None,
) -> None:
    payload: dict[str, object] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
        "class_names": class_names,
        "saved_at": time.time(),
    }
    if extra_metadata:
        payload.update(extra_metadata)
    torch.save(payload, checkpoint_path)


def resolve_device(device_name: str) -> torch.device:
    normalized = device_name.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(normalized)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_output_dir() -> Path:
    date_str = datetime.now().strftime("%Y-%m-%d")
    base_dir = Path("artifacts") / "daisee_blank"
    base_dir.mkdir(parents=True, exist_ok=True)

    version = 1
    while True:
        candidate = base_dir / f"{date_str}_v{version}"
        if not candidate.exists():
            return candidate
        version += 1


def detect_default_frames_root() -> Path | None:
    candidate = Path("artifacts") / "daisee_frames"
    if candidate.is_dir() and (candidate / "metadata.json").is_file():
        return candidate
    return None


def maybe_warn_about_frames_root(
    frames_root: Path,
    requested_num_frames: int,
    requested_resize_height: int,
    requested_resize_width: int,
) -> None:
    metadata_path = frames_root / "metadata.json"
    if not metadata_path.is_file():
        return

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return

    saved_num_frames = int(metadata.get("num_frames", requested_num_frames))
    saved_height = int(metadata.get("resize_height", metadata.get("frame_size", requested_resize_height)))
    saved_width = int(metadata.get("resize_width", metadata.get("frame_size", requested_resize_width)))

    if saved_num_frames < requested_num_frames:
        print(
            f"[warn] frames_root only stores {saved_num_frames} frames per clip, "
            f"but training requests {requested_num_frames}. Re-extracting frames is recommended.",
            flush=True,
        )

    if saved_height < requested_resize_height or saved_width < requested_resize_width:
        print(
            f"[warn] frames_root images are {saved_height}x{saved_width}, "
            f"smaller than the requested {requested_resize_height}x{requested_resize_width} resize. "
            "You will lose the crop-based augmentation benefits unless you re-extract frames.",
            flush=True,
        )


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
