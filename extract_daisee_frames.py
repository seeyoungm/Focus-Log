from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
from tqdm.auto import tqdm

from study_focus.training.daisee_dataset import build_video_index, load_video_frames
from study_focus.training.daisee_labels import (
    load_label_records,
    normalize_split_name,
    resolve_label_csv,
    resolve_split_dir,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-extract DAiSEE clip frames into image folders")
    parser.add_argument("--data-root", type=Path, required=True, help="DAiSEE root directory")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts") / "daisee_frames",
        help="Directory where extracted frame folders will be stored",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        choices=["train", "validation", "test"],
        help="Dataset splits to extract",
    )
    parser.add_argument("--num-frames", type=int, default=16, help="How many frames to extract per clip")
    parser.add_argument("--frame-size", type=int, default=112, help="Legacy square saved image size")
    parser.add_argument("--resize-height", type=int, default=None, help="Saved image height before training crop")
    parser.add_argument("--resize-width", type=int, default=None, help="Saved image width before training crop")
    parser.add_argument("--jpg-quality", type=int, default=95, help="JPEG quality for saved frames")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing extracted clips")
    parser.add_argument("--log-every", type=int, default=20, help="Update progress display every N clips")
    parser.add_argument("--no-progress-bar", action="store_true", help="Disable tqdm progress bars")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    normalized_splits = [normalize_split_name(split) for split in args.splits]
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, int]] = {}
    resize_height, resize_width = resolve_extract_size(args.frame_size, args.resize_height, args.resize_width)
    for split in normalized_splits:
        split_summary = extract_split(
            data_root=args.data_root.expanduser().resolve(),
            output_root=output_root,
            split=split,
            num_frames=args.num_frames,
            resize_height=resize_height,
            resize_width=resize_width,
            jpg_quality=args.jpg_quality,
            overwrite=args.overwrite,
            log_every=args.log_every,
            use_progress_bar=not args.no_progress_bar,
        )
        summary[split] = split_summary

    metadata = {
        "num_frames": args.num_frames,
        "frame_size": args.frame_size,
        "resize_height": resize_height,
        "resize_width": resize_width,
        "splits": normalized_splits,
        "summary": summary,
    }
    metadata_path = output_root / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"[info] saved={metadata_path}")


def extract_split(
    data_root: Path,
    output_root: Path,
    split: str,
    num_frames: int,
    resize_height: int,
    resize_width: int,
    jpg_quality: int,
    overwrite: bool,
    log_every: int,
    use_progress_bar: bool,
) -> dict[str, int]:
    split_dir = resolve_split_dir(data_root, split)
    label_csv = resolve_label_csv(data_root, split)
    records = load_label_records(label_csv, split)
    video_index = build_video_index(split_dir)
    output_split_dir = output_root / split.title()
    output_split_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    skipped_existing = 0
    missing_videos = 0
    failed = 0

    progress = tqdm(
        records,
        total=len(records),
        desc=f"extract {split}",
        dynamic_ncols=True,
        leave=True,
        disable=(not use_progress_bar) or (not sys.stdout.isatty()),
    )

    for index, record in enumerate(progress, start=1):
        video_path = video_index.get(record.clip_id.lower()) or video_index.get(record.clip_stem.lower())
        if video_path is None:
            missing_videos += 1
            if index == 1 or index % log_every == 0 or index == len(records):
                progress.set_postfix(
                    saved=saved,
                    skipped=skipped_existing,
                    missing=missing_videos,
                    failed=failed,
                )
            continue

        clip_dir = output_split_dir / record.clip_stem
        if clip_dir.exists() and not overwrite and count_saved_frames(clip_dir) >= num_frames:
            skipped_existing += 1
            if index == 1 or index % log_every == 0 or index == len(records):
                progress.set_postfix(
                    saved=saved,
                    skipped=skipped_existing,
                    missing=missing_videos,
                    failed=failed,
                )
            continue

        clip_dir.mkdir(parents=True, exist_ok=True)
        try:
            frames = load_video_frames(video_path, num_frames)
            save_frames(clip_dir, frames[:num_frames], resize_height, resize_width, jpg_quality)
            saved += 1
        except RuntimeError as error:
            failed += 1
            tqdm.write(f"[warn] failed to extract {video_path}: {error}")

        if index == 1 or index % log_every == 0 or index == len(records):
            progress.set_postfix(
                saved=saved,
                skipped=skipped_existing,
                missing=missing_videos,
                failed=failed,
            )

    progress.close()

    print(
        f"[info] split={split} saved={saved} skipped_existing={skipped_existing} "
        f"missing_videos={missing_videos} failed={failed}"
    )
    return {
        "saved": saved,
        "skipped_existing": skipped_existing,
        "missing_videos": missing_videos,
        "failed": failed,
    }


def count_saved_frames(clip_dir: Path) -> int:
    return len([path for path in clip_dir.iterdir() if path.is_file() and path.suffix.lower() == ".jpg"])


def save_frames(
    clip_dir: Path,
    frames: list,
    resize_height: int,
    resize_width: int,
    jpg_quality: int,
) -> None:
    for stale_file in clip_dir.glob("*.jpg"):
        stale_file.unlink()

    for index, frame in enumerate(frames):
        interpolation = cv2.INTER_LINEAR
        if frame.shape[0] > resize_height or frame.shape[1] > resize_width:
            interpolation = cv2.INTER_AREA
        resized = cv2.resize(frame, (resize_width, resize_height), interpolation=interpolation)
        output_path = clip_dir / f"{index:03d}.jpg"
        ok = cv2.imwrite(
            str(output_path),
            resized,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)],
        )
        if not ok:
            raise RuntimeError(f"Failed to save frame image: {output_path}")


def resolve_extract_size(
    frame_size: int,
    resize_height: int | None,
    resize_width: int | None,
) -> tuple[int, int]:
    if resize_height is None and resize_width is None:
        return frame_size, frame_size
    if resize_height is None or resize_width is None:
        raise ValueError("--resize-height and --resize-width must be provided together.")
    return resize_height, resize_width


if __name__ == "__main__":
    main()
