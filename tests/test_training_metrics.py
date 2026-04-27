import unittest

import torch

from study_focus.training.metrics import metric_value, optimize_binary_threshold, summarize_metrics


class TrainingMetricsTest(unittest.TestCase):
    def test_accuracy_macro_f1_metric_exists(self) -> None:
        confusion = torch.tensor([[8, 2], [3, 7]], dtype=torch.int64)
        metrics = summarize_metrics(0.0, 20, confusion, ["focused", "blank"])

        self.assertIn("accuracy_macro_f1", metrics)
        self.assertIn("accuracy_macro_f1_balanced", metrics)
        self.assertIn("macro_f1_blank_f1", metrics)
        self.assertIn("accuracy_macro_f1_blank_f1", metrics)
        self.assertGreater(metric_value(metrics, "accuracy_macro_f1"), 0.7)
        self.assertGreater(metric_value(metrics, "accuracy_macro_f1_balanced"), 0.7)
        self.assertGreater(metric_value(metrics, "macro_f1_blank_f1"), 0.7)
        self.assertGreater(metric_value(metrics, "accuracy_macro_f1_blank_f1"), 0.7)

    def test_optimize_binary_threshold_improves_blank_f1(self) -> None:
        blank_probabilities = [0.10, 0.30, 0.45, 0.55, 0.80]
        targets = [0, 1, 1, 1, 1]
        class_names = ["focused", "blank"]

        result = optimize_binary_threshold(
            blank_probabilities=blank_probabilities,
            targets=targets,
            class_names=class_names,
            objective_metric="blank_f1",
        )

        self.assertLess(result["threshold"], 0.5)
        self.assertGreater(metric_value(result["metrics"], "blank_f1"), 0.79)


if __name__ == "__main__":
    unittest.main()
