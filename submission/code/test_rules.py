"""新增参赛规则合同测试；只使用临时图片与随机未训练参数。"""

import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from PIL import Image

from model import ImageModel
from predict import predict

TEST_TEMP_ROOT = Path(__file__).resolve().parents[2] / "tmp"
TEST_TEMP_ROOT.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class RulesTests(unittest.TestCase):
    def test_predict_uses_legacy_weights_when_dual_training_has_not_finished(self):
        """来源：本项目自行编写；双模型未训练时仍能用完整单模型参数生成十类结果。"""
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "test" / "subject_1" / "study_1"
            image_dir.mkdir(parents=True)
            Image.new("RGB", (32, 32), (120,) * 3).save(image_dir / "pic_1.png")
            test_csv = root / "test.csv"
            with test_csv.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Dicom_id", "Subject_id", "Study_id"])
                writer.writerow(["pic_1", "subject_1", "study_1"])
            legacy_model = root / "best_model.pth"
            torch.save(ImageModel(architecture="resnet18").state_dict(), legacy_model)
            legacy_config = root / "config.json"
            legacy_config.write_text(json.dumps({
                "architecture": "resnet18", "stem": "standard", "image_size": 32,
                "batch_size": 2, "dropout": 0.2, "threshold": 0.5,
                "label_names": [str(i) for i in range(10)],
                "category_ids": list(range(1, 11)),
                "checkpoint_file": "best_model.pth",
                "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
            }), encoding="utf-8")
            terminal = io.StringIO()
            with redirect_stdout(terminal):
                result = predict(test_csv, root / "test", root / "submission.csv",
                                 root / "missing_dual.pth", root / "missing_dual.json",
                                 torch.device("cpu"), legacy_model_path=legacy_model,
                                 legacy_config_path=legacy_config)
            with (root / "submission.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(result["study_count"], 1)
            self.assertEqual(result["row_count"], 10)
            self.assertEqual([int(row["Predict_class"]) for row in rows], list(range(1, 11)))
            self.assertIn("单模型预测（图片）", terminal.getvalue())

    def test_cost_uses_only_the_two_sample_folders(self):
        """来源：本项目自行编写；计时只处理抽样单图，不依赖完整测试清单。"""
        from cost import run_cost

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "test"
            study_dir = image_dir / "subject_1" / "study_1"
            study_dir.mkdir(parents=True)
            for index, pixel in enumerate((25, 230), 1):
                Image.new("RGB", (32, 32), (pixel,) * 3).save(study_dir / ("pic_%d.png" % index))
            test_csv = root / "test.csv"
            with test_csv.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Dicom_id", "Subject_id", "Study_id"])
                writer.writerows([("pic_1", "subject_1", "study_1"),
                                  ("pic_2", "subject_1", "study_1")])
            model_path, config_path = root / "dual.pth", root / "dual.json"
            names = ("resnet18", "efficientnet_b0")
            models = {name: ImageModel(architecture=name) for name in names}
            torch.save({"models": {name: model.state_dict() for name, model in models.items()},
                        "blend_weight": 0.6}, model_path)
            config_path.write_text(json.dumps({
                "architectures": list(names), "stem": "standard", "image_size": 32,
                "batch_size": 2, "num_workers": 0, "dropout": 0.2,
                "blend_weight": 0.6, "label_names": [str(i) for i in range(10)],
                "category_ids": list(range(1, 11)), "checkpoint_file": "dual.pth",
                "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
            }), encoding="utf-8")
            output_csv = root / "submission.csv"
            predict(test_csv, image_dir, output_csv, model_path, config_path, torch.device("cpu"))
            samples, warmups = root / "pictures_100", root / "pictures_5"
            for folder in (samples, warmups):
                target_dir = folder / "subject_1" / "study_1"
                target_dir.mkdir(parents=True)
                shutil.copyfile(study_dir / "pic_1.png", target_dir / "pic_1.png")
            result = run_cost(samples, warmups, test_csv=test_csv, image_dir=image_dir,
                              submission_csv=output_csv, model_path=model_path,
                              config_path=config_path, device=torch.device("cpu"),
                              expected_sample_count=1, expected_warmup_count=1,
                              output=lambda message: None)
            self.assertEqual(result["sample_count"], 1)
            self.assertEqual(result["mismatch_count"], 0)
            self.assertEqual(len(result["times"]), 1)
            self.assertGreater(result["times"][0], 0)
            no_full_test = run_cost(samples, warmups, test_csv=root / "missing.csv",
                                    image_dir=root / "missing", submission_csv=output_csv,
                                    model_path=model_path, config_path=config_path,
                                    device=torch.device("cpu"), expected_sample_count=1,
                                    expected_warmup_count=1, output=lambda message: None)
            self.assertIsNone(no_full_test["mismatch_count"])


if __name__ == "__main__":
    unittest.main()
