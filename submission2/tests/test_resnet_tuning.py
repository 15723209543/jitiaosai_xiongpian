import contextlib
import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE_DIR))
import model
import predict
import train
from utils import calculate_metrics


torch.set_num_threads(2)


class ResNetTuningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.csv_path = self.root / "samples.csv"
        rows = []
        for i in range(4):
            study = "000" if i < 2 else str(i).zfill(3)
            folder = self.root / "images" / "001" / study
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (250, 240), (i * 60, 40, 90)).save(folder / (str(i) + ".jpg"))
            rows.append([str(i), "001", study, "1;2;3;4;5;6;7;8;9" if i < 3 else "10"])
        with self.csv_path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Dicom_id", "Subject_id", "Study_id", "Predict_class"])
            writer.writerows(rows)
        self.training, self.validation = model.create_dataset(
            self.csv_path, self.csv_path, self.root / "images", self.root / "images", 224, augment=True,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def settings(self, directory, **extra):
        values = dict(
            BATCH_SIZE=2, NUM_WORKERS=0, EPOCHS=1, IMAGE_SIZE=224, DEVICE=torch.device("cpu"),
            MODEL_PATH=directory / "best_model.pth", CONFIG_PATH=directory / "config.json", RECORD_DIR=directory / "logs",
        )
        values.update(extra)
        return patch.multiple(train, **values)

    def run_training(self, directory, **extra):
        with self.settings(directory, **extra), patch.object(predict, "NUM_WORKERS", 0), contextlib.redirect_stdout(io.StringIO()):
            return train.train(self.training, self.validation)

    def test_real_training_save_predict_and_fresh_restart(self):
        original_weights = CODE_DIR.parent / "model" / "best_model.pth"
        digest = hashlib.sha256(original_weights.read_bytes()).hexdigest()
        directory = self.root / "experiment"
        result = self.run_training(directory)
        self.assertEqual(result["completed_epochs"], 1)
        first = torch.load(directory / "best_model.pth", weights_only=True)
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(config["architecture"], "resnet18")
        self.assertEqual(config["stem"], "standard")
        self.assertEqual(config["image_size"], 224)
        self.assertEqual(config["optimizer"], "AdamW")
        self.assertEqual(config["loss"], "weighted_bce")
        self.assertEqual(len(config["per_class_auc"]), 10)
        self.assertEqual(len(config["per_class_f1"]), 10)
        self.assertFalse(config["amp"])
        with Path(result["history_path"]).open() as file:
            history = list(csv.DictReader(file))
        self.assertEqual(len(history), 1)
        self.assertIn("auc_10", history[0])
        self.run_training(directory)
        second = torch.load(directory / "best_model.pth", weights_only=True)
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)
        with patch.object(predict, "NUM_WORKERS", 0), contextlib.redirect_stdout(io.StringIO()):
            prediction = predict.predict(
                self.csv_path, self.root / "images", self.root / "submission.csv",
                directory / "best_model.pth", directory / "config.json", torch.device("cpu"),
            )
        self.assertEqual(prediction["row_count"], 30)
        self.assertEqual(prediction["study_count"], 3)
        with (self.root / "submission.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["Subject_id"], "001")
        self.assertEqual(sorted(int(r["Predict_class"]) for r in rows if r["Study_id"] == "000"), list(range(1, 11)))
        self.assertEqual(digest, hashlib.sha256(original_weights.read_bytes()).hexdigest())

    def test_resnet_variants_and_stem_shapes(self):
        for architecture in ["resnet18", "resnet34", "resnet50"]:
            for stem in ["standard", "small"]:
                with self.subTest(architecture=architecture, stem=stem):
                    network = model.ImageModel(architecture=architecture, stem=stem).eval()
                    shapes = []
                    network.backbone.layer4.register_forward_hook(lambda module, inputs, output: shapes.append(output.shape[-1]))
                    with torch.no_grad():
                        output = network(torch.zeros(1, 3, 64, 64))
                    self.assertEqual(tuple(output.shape), (1, 10))
                    self.assertEqual(shapes[0], 2 if stem == "standard" else 4)
                    del network

    def test_weighting_and_plain_bce(self):
        with patch.object(train, "DEVICE", torch.device("cpu")):
            weights = train.calculate_pos_weight(self.training)
        torch.testing.assert_close(weights[:9], torch.full((9,), (1 / 3) ** 0.5))
        self.assertAlmostEqual(weights[9].item(), 3 ** 0.5, places=6)
        directory = self.root / "bce"
        self.run_training(directory, LOSS="bce")
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(config["loss"], "bce")
        self.assertIsNone(config["pos_weight"])

    def test_scheduler_and_early_stop(self):
        directory = self.root / "plateau"
        def fixed_evaluate(network, *args, **kwargs):
            network.eval()
            return {"macro_auc": 0.5, "macro_f1": 0.2, "loss": 0.3, "accuracy": 0.8,
                    "per_class_auc": [0.5] * 10, "per_class_f1": [0.2] * 10}
        with patch.object(train, "evaluate", side_effect=fixed_evaluate):
            result = self.run_training(directory, EPOCHS=12)
        self.assertEqual(result["completed_epochs"], 9)
        with Path(result["history_path"]).open() as file:
            history = list(csv.DictReader(file))
        self.assertLess(float(history[-1]["learning_rate"]), train.LEARNING_RATE)
        self.assertEqual(json.loads((directory / "config.json").read_text())["best_epoch"], 1)

    def test_validation_has_no_random_augmentation(self):
        self.assertTrue(self.training.augment)
        self.assertFalse(self.validation.augment)
        torch.testing.assert_close(self.validation[0][0], self.validation[0][0])
        self.validation.augment = True
        with self.settings(self.root / "invalid"), self.assertRaisesRegex(ValueError, "随机增强"):
            train.train(self.training, self.validation)

    def test_metrics_handle_missing_auc_classes(self):
        labels = np.zeros((2, 10))
        labels[1, 0] = 1
        scores = np.full((2, 10), 0.2)
        scores[1, 0] = 0.8
        metrics = calculate_metrics(labels, scores)
        self.assertEqual(metrics["per_class_auc"], [1.0] + [None] * 9)
        self.assertEqual(metrics["macro_auc"], 1.0)
        self.assertEqual(len(metrics["per_class_f1"]), 10)

    def test_best_pair_rollback(self):
        directory = self.root / "rollback"
        with self.settings(directory):
            network = model.ImageModel()
            train.save_best_checkpoint(network, {"best_epoch": 1})
            before = (directory / "config.json").read_bytes()
            original_replace = Path.replace
            def fail_config(path, target):
                if path == directory / "config.json.tmp":
                    raise OSError("test failure")
                return original_replace(path, target)
            with patch.object(Path, "replace", fail_config), self.assertRaises(OSError):
                train.save_best_checkpoint(network, {"best_epoch": 2})
            self.assertEqual(before, (directory / "config.json").read_bytes())
            self.assertTrue((directory / "best_model.pth").is_file())


if __name__ == "__main__":
    unittest.main()
