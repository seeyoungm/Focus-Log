from __future__ import annotations

import argparse
import json
from pathlib import Path

from study_focus.training.daisee_dataset import DAiSEEVideoDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect DAiSEE folder layout and label distribution")
    parser.add_argument("--data-root", type=Path, required=True, help="DAiSEE root directory")
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=None,
        help="Optional pre-extracted frame root to validate alongside source videos",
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
        help="Target mode to summarize",
    )
    parser.add_argument("--num-frames", type=int, default=16, help="Frame count used for preview dataset build")
    parser.add_argument("--frame-size", type=int, default=112, help="Crop size used for preview dataset build")
    parser.add_argument("--resize-height", type=int, default=128, help="Resize height used for preview dataset build")
    parser.add_argument("--resize-width", type=int, default=171, help="Resize width used for preview dataset build")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary: dict[str, object] = {}
    for split in ("train", "validation", "test"):
        dataset = DAiSEEVideoDataset(
            data_root=args.data_root,
            split=split,
            target_mode=args.target_mode,
            num_frames=args.num_frames,
            frame_size=args.frame_size,
            resize_height=args.resize_height,
            resize_width=args.resize_width,
            frames_root=args.frames_root,
            train=False,
        )
        summary[split] = {
            "samples": len(dataset),
            "class_names": dataset.class_names,
            "class_counts": dataset.class_counts(),
        }

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
