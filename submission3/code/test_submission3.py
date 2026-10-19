"""submission3 的关键行为检查：三模型独立、两票规则、固定十行格式。"""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset

from model import MODEL_NAMES, ImageModel
from predict import predict
from train import train_models
from utils import majority_vote, write_submission_csv


class Submission3Tests(unittest.TestCase):
    def test_round_robin_training_saves_three_independent_states(self):
        class TinyDataset(Dataset):
            def __len__(self):
                return 4

            def __getitem__(self, index):
                image = torch.full((3, 32, 32), float(index % 2))
                labels = torch.full((10,), float(index % 2))
                return image, labels, "subject_%d" % index, "study_%d" % index

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(3, 10)

            def forward(self, image):
                return self.fc(image.mean(dim=(2, 3)))

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            directory = Path(directory)
            result = train_models(
                TinyDataset(), TinyDataset(),
                epochs=1, batch_size=2, num_workers=0,
                model_path=directory / "model" / "best_model.pth",
                record_dir=directory / "records",
                model_factory=lambda _name: TinyModel(),
            )
            checkpoint = torch.load(result["model_path"], map_location="cpu", weights_only=True)
            log = result["record_path"].read_text(encoding="utf-8")
        self.assertEqual(tuple(checkpoint["models"]), MODEL_NAMES)
        self.assertEqual([checkpoint["models"][name]["last_epoch"] for name in MODEL_NAMES], [1, 1, 1])
        positions = [log.index("epoch: 1/1, model: %s" % name) for name in MODEL_NAMES]
        self.assertEqual(positions, sorted(positions))

    def test_three_paper_backbones_produce_independent_ten_logits(self):
        self.assertEqual(MODEL_NAMES, ("resnet18", "densenet_lite", "efficientnet_b0"))
        models = [ImageModel(name) for name in MODEL_NAMES]
        self.assertEqual(len({id(model) for model in models}), 3)
        with torch.inference_mode():
            for model in models:
                model.eval()
                self.assertEqual(tuple(model(torch.zeros(1, 3, 160, 160)).shape), (1, 10))


    def test_majority_vote_uses_second_highest_probability(self):
        probabilities = np.array([
            [[0.9, 0.9, 0.1]],
            [[0.6, 0.1, 0.2]],
            [[0.1, 0.2, 0.3]],
        ], dtype=np.float32)
        result = majority_vote(probabilities)
        np.testing.assert_allclose(result, [[0.6, 0.2, 0.2]], atol=1e-6)
        self.assertEqual((result > 0.5).tolist(), [[True, False, False]])
        boundary = majority_vote(np.array([[[0.5]], [[0.5]], [[0.9]]]))
        self.assertFalse(bool(boundary[0, 0] > 0.5))


    def test_submission_keeps_ten_categories_even_when_vote_is_negative(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            output = Path(directory) / "submission.csv"
            count = write_submission_csv(
                ["subject_1"], ["study_1"], np.full((1, 10), 0.2), output
            )
            with output.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(count, 10)
        self.assertEqual([int(row["Predict_class"]) for row in rows], list(range(1, 11)))
        self.assertEqual(list(rows[0]), ["Subject_id", "Study_id", "Predict_class", "Probability"])

    def test_random_baseline_cannot_be_submitted(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            model_path = Path(directory) / "baseline.pth"
            torch.save({"image_size": 160, "models": {
                name: {"last_epoch": 0, "best_state_dict": {}} for name in MODEL_NAMES
            }}, model_path)
            with self.assertRaisesRegex(ValueError, "尚未各完成至少一轮"):
                predict(model_path=model_path)

    def test_predict_runs_three_separate_models_and_writes_ten_rows(self):
        class TinyScoreModel(nn.Module):
            def __init__(self, name):
                super().__init__()
                score = 2.0 if name != "efficientnet_b0" else -2.0
                self.logits = nn.Parameter(torch.tensor([score] + [-2.0] * 9))

            def forward(self, image):
                return self.logits.expand(len(image), -1)

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory)
            image_dir = root / "test"
            image_path = image_dir / "subject_1" / "study_1" / "dicom_1.jpg"
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (32, 32), color="gray").save(image_path)
            test_csv = root / "test.csv"
            test_csv.write_text(
                "Dicom_id,Subject_id,Study_id\ndicom_1,subject_1,study_1\n", encoding="utf-8"
            )
            model_path = root / "model.pth"
            torch.save({"image_size": 32, "models": {
                name: {"last_epoch": 1, "best_state_dict": TinyScoreModel(name).state_dict()}
                for name in MODEL_NAMES
            }}, model_path)
            output_csv = root / "submission.csv"
            with patch("predict.ImageModel", TinyScoreModel):
                result = predict(test_csv, image_dir, model_path, output_csv,
                                 batch_size=1, num_workers=0, device=torch.device("cpu"))
            with output_csv.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(result["row_count"], 10)
        self.assertGreater(float(rows[0]["Probability"]), 0.5)
        self.assertTrue(all(float(row["Probability"]) < 0.5 for row in rows[1:]))


if __name__ == "__main__":
    unittest.main()
