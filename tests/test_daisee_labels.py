import csv
import tempfile
import unittest
from pathlib import Path

from study_focus.training.daisee_labels import (
    is_binary_blank_target_mode,
    load_label_records,
    map_target,
    resolve_label_csv,
    resolve_split_dir,
    sample_weight_for_record,
    target_class_names,
)


class DAiSEELabelUtilsTest(unittest.TestCase):
    def test_resolve_split_dir_and_label_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "Train").mkdir()
            (root / "Labels").mkdir()
            label_csv = root / "Labels" / "TrainLabels.csv"
            label_csv.write_text("ClipID,Boredom,Engagement,Confusion,Frustration\n", encoding="utf-8")

            self.assertEqual(resolve_split_dir(root, "train"), root / "Train")
            self.assertEqual(resolve_label_csv(root, "train"), label_csv)

    def test_load_label_records_handles_clipid_and_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "TrainLabels.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["ClipID", "Boredom", "Engagement", "Confusion", "Frustration"])
                writer.writerow(["1100011002.avi", 0, 2, 0, 0])

            records = load_label_records(csv_path, "train")

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].clip_stem, "1100011002")
            self.assertEqual(records[0].engagement, 2)

    def test_load_label_records_strips_header_and_value_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "TrainLabels.csv"
            csv_path.write_text(
                "ClipID,Boredom,Engagement,Confusion,Frustration \n"
                " 1100011002.avi ,0,2,0,0 \n",
                encoding="utf-8",
            )

            records = load_label_records(csv_path, "train")

            self.assertEqual(records[0].clip_id, "1100011002.avi")
            self.assertEqual(records[0].frustration, 0)

    def test_blank_binary_target_uses_low_engagement_as_blank(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "TrainLabels.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["ClipID", "Boredom", "Engagement", "Confusion", "Frustration"])
                writer.writerow(["a.avi", 0, 1, 0, 0])
                writer.writerow(["b.avi", 0, 3, 0, 0])

            records = load_label_records(csv_path, "train")

            self.assertEqual(map_target(records[0], "blank_binary"), 1)
            self.assertEqual(map_target(records[1], "blank_binary"), 0)
            self.assertEqual(target_class_names("blank_binary"), ["focused", "blank"])

    def test_new_binary_target_modes_map_boredom_and_hybrid_blank(self) -> None:
        record = load_label_records_from_values(boredom=2, engagement=3)
        hybrid_record = load_label_records_from_values(boredom=0, engagement=1)

        self.assertEqual(map_target(record, "boredom_binary"), 1)
        self.assertEqual(map_target(record, "mind_wandering_binary"), 1)
        self.assertEqual(map_target(hybrid_record, "mind_wandering_binary"), 1)
        self.assertEqual(target_class_names("boredom_binary"), ["focused", "blank"])
        self.assertTrue(is_binary_blank_target_mode("mind_wandering_binary"))

    def test_score_based_mind_wandering_target_uses_combined_signal(self) -> None:
        clear_focus = load_label_records_from_values(boredom=0, engagement=3)
        low_engagement_only = load_label_records_from_values(boredom=0, engagement=1)
        mild_disengagement = load_label_records_from_values(boredom=1, engagement=1)
        clear_blank = load_label_records_from_values(boredom=3, engagement=0)

        self.assertEqual(map_target(clear_focus, "mind_wandering_score_binary"), 0)
        self.assertEqual(map_target(low_engagement_only, "mind_wandering_score_binary"), 0)
        self.assertEqual(map_target(mild_disengagement, "mind_wandering_score_binary"), 1)
        self.assertEqual(map_target(clear_blank, "mind_wandering_score_binary"), 1)
        self.assertEqual(target_class_names("mind_wandering_score_binary"), ["focused", "blank"])
        self.assertTrue(is_binary_blank_target_mode("mind_wandering_score_binary"))

    def test_margin_based_mind_wandering_target_keeps_boundary_but_marks_it_uncertain(self) -> None:
        clear_focus = load_label_records_from_values(boredom=0, engagement=3)
        boundary_blank = load_label_records_from_values(boredom=0, engagement=0)
        clear_blank = load_label_records_from_values(boredom=3, engagement=0)

        self.assertEqual(map_target(clear_focus, "mind_wandering_margin_binary"), 0)
        self.assertEqual(map_target(boundary_blank, "mind_wandering_margin_binary"), 1)
        self.assertEqual(map_target(clear_blank, "mind_wandering_margin_binary"), 1)
        self.assertEqual(target_class_names("mind_wandering_margin_binary"), ["focused", "blank"])
        self.assertTrue(is_binary_blank_target_mode("mind_wandering_margin_binary"))

    def test_strict_mind_wandering_target_skips_ambiguous_rows(self) -> None:
        clear_blank = load_label_records_from_values(boredom=3, engagement=0)
        clear_focus = load_label_records_from_values(boredom=0, engagement=3)
        ambiguous_engagement = load_label_records_from_values(boredom=0, engagement=1)
        ambiguous_boredom = load_label_records_from_values(boredom=2, engagement=3)

        self.assertEqual(map_target(clear_blank, "mind_wandering_strict_binary"), 1)
        self.assertEqual(map_target(clear_focus, "mind_wandering_strict_binary"), 0)
        self.assertIsNone(map_target(ambiguous_engagement, "mind_wandering_strict_binary"))
        self.assertIsNone(map_target(ambiguous_boredom, "mind_wandering_strict_binary"))
        self.assertEqual(target_class_names("mind_wandering_strict_binary"), ["focused", "blank"])
        self.assertTrue(is_binary_blank_target_mode("mind_wandering_strict_binary"))

    def test_extreme_mind_wandering_target_only_keeps_extreme_pairs(self) -> None:
        clear_blank = load_label_records_from_values(boredom=3, engagement=0)
        clear_focus = load_label_records_from_values(boredom=0, engagement=3)
        mild_blank = load_label_records_from_values(boredom=2, engagement=1)
        mixed_focus = load_label_records_from_values(boredom=1, engagement=2)

        self.assertEqual(map_target(clear_blank, "mind_wandering_extreme_binary"), 1)
        self.assertEqual(map_target(clear_focus, "mind_wandering_extreme_binary"), 0)
        self.assertIsNone(map_target(mild_blank, "mind_wandering_extreme_binary"))
        self.assertIsNone(map_target(mixed_focus, "mind_wandering_extreme_binary"))
        self.assertEqual(target_class_names("mind_wandering_extreme_binary"), ["focused", "blank"])
        self.assertTrue(is_binary_blank_target_mode("mind_wandering_extreme_binary"))

    def test_mind_wandering_sample_weight_downweights_disagreement(self) -> None:
        agreeing_blank = load_label_records_from_values(boredom=3, engagement=0)
        disagreeing_blank = load_label_records_from_values(boredom=0, engagement=1)
        agreeing_focus = load_label_records_from_values(boredom=0, engagement=3)
        disagreeing_focus = load_label_records_from_values(boredom=2, engagement=3)

        self.assertGreater(sample_weight_for_record(agreeing_blank, "mind_wandering_binary"), 0.9)
        self.assertLess(sample_weight_for_record(disagreeing_blank, "mind_wandering_binary"), 0.8)
        self.assertGreater(sample_weight_for_record(agreeing_focus, "mind_wandering_binary"), 0.9)
        self.assertLess(sample_weight_for_record(disagreeing_focus, "mind_wandering_binary"), 0.8)

    def test_score_based_mind_wandering_sample_weight_prefers_clear_examples(self) -> None:
        clear_focus = load_label_records_from_values(boredom=0, engagement=3)
        boundary_blank = load_label_records_from_values(boredom=1, engagement=1)
        clear_blank = load_label_records_from_values(boredom=3, engagement=0)

        self.assertGreater(sample_weight_for_record(clear_focus, "mind_wandering_score_binary"), 0.99)
        self.assertLess(sample_weight_for_record(boundary_blank, "mind_wandering_score_binary"), 0.8)
        self.assertGreater(sample_weight_for_record(clear_blank, "mind_wandering_score_binary"), 0.99)

    def test_margin_based_mind_wandering_sample_weight_heavily_downweights_boundary_examples(self) -> None:
        boundary_blank = load_label_records_from_values(boredom=0, engagement=0)
        moderate_blank = load_label_records_from_values(boredom=1, engagement=0)
        clear_blank = load_label_records_from_values(boredom=3, engagement=0)

        self.assertLess(sample_weight_for_record(boundary_blank, "mind_wandering_margin_binary"), 0.4)
        self.assertGreater(sample_weight_for_record(moderate_blank, "mind_wandering_margin_binary"), 0.75)
        self.assertGreater(sample_weight_for_record(clear_blank, "mind_wandering_margin_binary"), 0.99)

    def test_strict_mind_wandering_sample_weight_prefers_extremes(self) -> None:
        extreme_blank = load_label_records_from_values(boredom=3, engagement=0)
        mild_blank = load_label_records_from_values(boredom=2, engagement=1)

        self.assertGreater(sample_weight_for_record(extreme_blank, "mind_wandering_strict_binary"), 0.99)
        self.assertLess(sample_weight_for_record(mild_blank, "mind_wandering_strict_binary"), 1.0)


def load_label_records_from_values(boredom: int, engagement: int):
    return load_label_records_from_rows([["a.avi", boredom, engagement, 0, 0]])[0]


def load_label_records_from_rows(rows: list[list[object]]):
    with tempfile.TemporaryDirectory() as temp_dir:
        csv_path = Path(temp_dir) / "TrainLabels.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ClipID", "Boredom", "Engagement", "Confusion", "Frustration"])
            writer.writerows(rows)
        return load_label_records(csv_path, "train")


if __name__ == "__main__":
    unittest.main()
