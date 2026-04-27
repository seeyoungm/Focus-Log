import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from study_focus.training.daisee_dataset import (
    DAiSEEClipExample,
    DAiSEEVideoDataset,
    _read_selected_frames,
    read_frame_clip_views,
)
from study_focus.training.daisee_labels import DAiSEELabelRecord


class DAiSEEVideoDatasetTest(unittest.TestCase):
    def test_read_selected_frames_accepts_python_list_indices(self) -> None:
        frames = [np.full((2, 2, 3), fill_value=index, dtype=np.uint8) for index in range(4)]

        class FakeCapture:
            def __init__(self, capture_frames):
                self.capture_frames = list(capture_frames)
                self.index = 0

            def read(self):
                if self.index >= len(self.capture_frames):
                    return False, None
                frame = self.capture_frames[self.index]
                self.index += 1
                return True, frame

        selected = _read_selected_frames(FakeCapture(frames), [0, 2, 3])

        self.assertEqual(len(selected), 3)
        self.assertEqual(int(selected[0][0, 0, 0]), 0)
        self.assertEqual(int(selected[1][0, 0, 0]), 2)
        self.assertEqual(int(selected[2][0, 0, 0]), 3)

    def test_skips_bad_video_and_loads_next_valid_example(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bad_path = root / "bad.avi"
            good_path = root / "good.avi"
            bad_path.write_bytes(b"bad")
            good_path.write_bytes(b"good")

            dataset = object.__new__(DAiSEEVideoDataset)
            dataset.examples = [
                DAiSEEClipExample(
                    record=DAiSEELabelRecord("bad.avi", "train", 0, 0, 0, 0),
                    video_path=bad_path,
                    frame_dir=None,
                    target=1,
                    sample_weight=1.0,
                ),
                DAiSEEClipExample(
                    record=DAiSEELabelRecord("good.avi", "train", 0, 3, 0, 0),
                    video_path=good_path,
                    frame_dir=None,
                    target=0,
                    sample_weight=0.9,
                ),
            ]
            dataset.num_frames = 4
            dataset.frame_size = 16
            dataset.resize_height = 20
            dataset.resize_width = 24
            dataset.train = False
            dataset.random_state = random.Random(42)
            dataset._bad_video_paths = set()

            def fake_read_video_clip(video_path, num_frames, frame_size, resize_height, resize_width, augment, rng):
                if video_path == bad_path:
                    raise RuntimeError("corrupt file")
                return np.zeros((3, num_frames, frame_size, frame_size), dtype=np.float32)

            with patch("study_focus.training.daisee_dataset.read_video_clip", side_effect=fake_read_video_clip):
                clip, target, sample_weight = dataset[0]

            self.assertEqual(target, 0)
            self.assertEqual(clip.shape, (3, 4, 16, 16))
            self.assertAlmostEqual(sample_weight, 0.9)
            self.assertIn(str(bad_path), dataset._bad_video_paths)

    def test_prefers_preextracted_frames_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "sample.avi"
            frame_dir = root / "sample"
            video_path.write_bytes(b"video")
            frame_dir.mkdir()

            dataset = object.__new__(DAiSEEVideoDataset)
            dataset.examples = [
                DAiSEEClipExample(
                    record=DAiSEELabelRecord("sample.avi", "train", 0, 0, 0, 0),
                    video_path=video_path,
                    frame_dir=frame_dir,
                    target=1,
                    sample_weight=0.8,
                )
            ]
            dataset.num_frames = 4
            dataset.frame_size = 16
            dataset.resize_height = 20
            dataset.resize_width = 24
            dataset.train = False
            dataset.random_state = random.Random(42)
            dataset._bad_video_paths = set()

            with (
                patch(
                    "study_focus.training.daisee_dataset.read_frame_clip",
                    return_value=np.zeros((3, 4, 16, 16), dtype=np.float32),
                ) as mock_read_frames,
                patch("study_focus.training.daisee_dataset.read_video_clip") as mock_read_video,
            ):
                clip, target, sample_weight = dataset[0]

            self.assertEqual(target, 1)
            self.assertEqual(clip.shape, (3, 4, 16, 16))
            self.assertAlmostEqual(sample_weight, 0.8)
            mock_read_frames.assert_called_once()
            mock_read_video.assert_not_called()

    def test_build_examples_skips_ambiguous_strict_targets(self) -> None:
        dataset = object.__new__(DAiSEEVideoDataset)
        dataset.frames_root = None
        dataset.split = "train"
        dataset.target_mode = "mind_wandering_strict_binary"

        records = [
            DAiSEELabelRecord("clear_blank.avi", "train", 3, 0, 0, 0),
            DAiSEELabelRecord("clear_focus.avi", "train", 0, 3, 0, 0),
            DAiSEELabelRecord("ambiguous.avi", "train", 0, 1, 0, 0),
        ]
        video_index = {
            "clear_blank.avi": Path("/tmp/clear_blank.avi"),
            "clear_focus.avi": Path("/tmp/clear_focus.avi"),
            "ambiguous.avi": Path("/tmp/ambiguous.avi"),
        }

        examples = DAiSEEVideoDataset._build_examples(dataset, records, video_index, {})

        self.assertEqual(len(examples), 2)
        self.assertEqual([example.target for example in examples], [1, 0])

    def test_eval_temporal_views_stack_multiple_clips(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            frame_dir = Path(temp_dir) / "sample"
            frame_dir.mkdir()
            for index in range(24):
                frame = np.full((12, 12, 3), fill_value=index, dtype=np.uint8)
                frame_path = frame_dir / f"{index:04d}.jpg"
                import cv2

                cv2.imwrite(str(frame_path), frame)

            clip_views = read_frame_clip_views(
                frame_dir=frame_dir,
                num_frames=16,
                frame_size=8,
                resize_height=10,
                resize_width=10,
                view_count=5,
            )

            self.assertEqual(clip_views.shape, (5, 3, 16, 8, 8))


if __name__ == "__main__":
    unittest.main()
