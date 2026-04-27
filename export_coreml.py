from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from study_focus.training.video_model import build_video_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained DAiSEE model to CoreML")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory that contains config.json and best.pt",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint path. Defaults to best.pt, then last.pt inside run-dir.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CoreML file. Defaults to RUN_DIR/StudyFocusBlankClassifier.mlpackage",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="StudyFocusBlankClassifier",
        help="Base name used when --output is omitted",
    )
    parser.add_argument(
        "--minimum-ios",
        type=int,
        default=17,
        choices=[15, 16, 17, 18],
        help="Minimum iOS version for the exported model",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "mps", "cuda"],
        help="Device used while loading and tracing the PyTorch model",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import coremltools as ct
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "coremltools is required. Install it with `python -m pip install coremltools`."
        ) from exc

    run_dir = args.run_dir.resolve()
    config = load_config(run_dir)
    checkpoint_path = resolve_checkpoint_path(run_dir, args.checkpoint)
    output_path = resolve_output_path(run_dir, args.output, args.model_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    class_names = list(config["class_names"])
    num_frames = int(config["num_frames"])
    frame_size = int(config["frame_size"])
    resize_height = int(config.get("resize_height", 128))
    resize_width = int(config.get("resize_width", 171))
    dropout = float(config.get("dropout", 0.3))
    model_arch = str(config.get("model_arch", "r3d_18"))

    model = build_video_model(
        num_classes=len(class_names),
        pretrained=False,
        dropout=dropout,
        architecture=model_arch,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)

    example_input = torch.randn(1, 3, num_frames, frame_size, frame_size, device=device)
    prepare_model_for_coreml_export(model, example_input)
    with torch.no_grad():
        traced_model = torch.jit.trace(model, example_input)
        traced_model = torch.jit.freeze(traced_model.eval())

    minimum_target = resolve_minimum_target(ct, args.minimum_ios)
    classifier_config = ct.ClassifierConfig(class_labels=class_names)
    mlmodel = ct.convert(
        traced_model.cpu(),
        convert_to="mlprogram",
        minimum_deployment_target=minimum_target,
        inputs=[
            ct.TensorType(
                name="clip",
                shape=example_input.shape,
            )
        ],
        classifier_config=classifier_config,
    )

    mlmodel.author = "OpenAI Codex"
    mlmodel.short_description = "Study focus blank/focused classifier exported from the DAiSEE pipeline."
    mlmodel.input_description["clip"] = (
        f"Normalized video tensor shaped [1, 3, {num_frames}, {frame_size}, {frame_size}]"
    )
    mlmodel.user_defined_metadata["class_names"] = json.dumps(class_names, ensure_ascii=False)
    mlmodel.user_defined_metadata["num_frames"] = str(num_frames)
    mlmodel.user_defined_metadata["frame_size"] = str(frame_size)
    mlmodel.user_defined_metadata["resize_height"] = str(resize_height)
    mlmodel.user_defined_metadata["resize_width"] = str(resize_width)
    mlmodel.user_defined_metadata["model_arch"] = model_arch
    mlmodel.user_defined_metadata["source_run_dir"] = str(run_dir)
    mlmodel.user_defined_metadata["source_checkpoint"] = str(checkpoint_path)

    mlmodel.save(str(output_path))

    print(f"[info] run_dir={run_dir}")
    print(f"[info] checkpoint={checkpoint_path}")
    print(f"[info] class_names={class_names}")
    print(f"[info] input_shape={[1, 3, num_frames, frame_size, frame_size]}")
    print(f"[info] saved={output_path.resolve()}")


def load_config(run_dir: Path) -> dict[str, object]:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {run_dir}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def resolve_checkpoint_path(run_dir: Path, checkpoint: Path | None) -> Path:
    if checkpoint is not None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint.resolve()

    for candidate_name in ("best.pt", "last.pt"):
        candidate_path = run_dir / candidate_name
        if candidate_path.exists():
            return candidate_path.resolve()

    raise FileNotFoundError(f"No best.pt or last.pt found in {run_dir}")


def resolve_output_path(run_dir: Path, output: Path | None, model_name: str) -> Path:
    if output is None:
        return run_dir / f"{model_name}.mlpackage"
    if output.suffix:
        return output
    return output.with_suffix(".mlpackage")


def resolve_minimum_target(coremltools_module, minimum_ios: int):
    attr_name = f"iOS{minimum_ios}"
    return getattr(coremltools_module.target, attr_name, coremltools_module.target.iOS17)


def prepare_model_for_coreml_export(model: nn.Module, example_input: torch.Tensor) -> None:
    """Replace export-unfriendly adaptive pooling with a fixed pool for the known input shape."""
    avgpool = getattr(model, "avgpool", None)
    if not isinstance(avgpool, nn.AdaptiveAvgPool3d):
        return

    with torch.no_grad():
        features = model.stem(example_input)
        features = model.layer1(features)
        features = model.layer2(features)
        features = model.layer3(features)
        features = model.layer4(features)

    kernel_size = tuple(int(size) for size in features.shape[2:])
    model.avgpool = nn.AvgPool3d(kernel_size=kernel_size, stride=1)


if __name__ == "__main__":
    main()
