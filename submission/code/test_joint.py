"""联合概率、验证集权重选择与提交完整性；不读取正式测试集。"""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from predict_joint import (MODEL_NAMES, combine_probabilities, infer_studies,
                           select_weight, write_checked_csv)


class JointInferenceTests(unittest.TestCase):
    def test_weight_endpoints_and_three_model_combination(self):
        probabilities = {name: np.full((2, 10), value, dtype=np.float32)
                         for name, value in zip(MODEL_NAMES, (0.2, 0.6, 0.8))}
        np.testing.assert_allclose(combine_probabilities(probabilities, 0.5, 0), 0.4)
        np.testing.assert_allclose(combine_probabilities(probabilities, 0.5, 1), 0.8)
        np.testing.assert_allclose(combine_probabilities(probabilities, 0.5, 0.5), 0.6)
        with self.assertRaises(ValueError):
            combine_probabilities(probabilities, 0.5, float("nan"))
        probabilities[MODEL_NAMES[2]] = np.zeros((3, 10), dtype=np.float32)
        with self.assertRaises(ValueError):
            combine_probabilities(probabilities, 0.5, 0.5)

    def test_validation_can_exclude_weaker_old_models(self):
        labels = np.tile([[0], [1]], (1, 10)).astype(np.float32)
        good = np.tile([[0.4], [0.6]], (1, 10)).astype(np.float32)
        bad = np.tile([[1], [0]], (1, 10)).astype(np.float32)
        weight, metrics = select_weight({"labels": labels, "probabilities": dict(zip(MODEL_NAMES, (bad, bad, good)))}, 0.5)
        self.assertEqual(weight, 1.0)
        self.assertEqual(metrics["macro_auc"], 1.0)

    def test_three_models_keep_study_ids_aligned_and_average_all_views(self):
        class MeanModel(torch.nn.Module):
            def forward(self, x):
                return x.mean((1, 2, 3)).unsqueeze(1).expand(-1, 10)

        with tempfile.TemporaryDirectory() as folder:
            records = []
            for i, pixel in enumerate((0, 255, 255)):
                path = Path(folder) / (str(i) + ".png")
                Image.new("RGB", (32, 32), (pixel,) * 3).save(path)
                records.append({"image_path": path, "subject_id": "subject_1",
                                "study_id": "study_1" if i < 2 else "study_2"})
            with patch("predict_joint.cfg.NUM_WORKERS", 0):
                output = infer_studies({name: MeanModel() for name in MODEL_NAMES}, records, 32,
                                       torch.device("cpu"), 2, output=lambda _: None)
            self.assertEqual(output["study_ids"], ["study_1", "study_2"])
            for probabilities in output["probabilities"].values():
                np.testing.assert_allclose(probabilities[0], 0.5)
                self.assertTrue((probabilities[1] > 0.5).all())

    def test_csv_covers_every_study_and_does_not_replace_file_on_invalid_input(self):
        records = [{"subject_id": "subject_1", "study_id": "study_1"}]
        studies = {"subject_ids": ["subject_1"], "study_ids": ["study_1"]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "submission.csv"
            count = write_checked_csv(studies, np.full((1, 10), 0.2), records, path)
            self.assertEqual(count, 10)
            with path.open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([int(row["Predict_class"]) for row in rows], list(range(1, 11)))
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                write_checked_csv(studies, np.full((1, 10), float("nan")), records, path)
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(ValueError):
                write_checked_csv(studies, np.full((1, 10), 0.2), records + [{"subject_id": "s2", "study_id": "t2"}], path)


if __name__ == "__main__":
    unittest.main()
