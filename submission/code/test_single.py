"""单模型 GPU 入口与完整训练/预测流程测试；仅使用临时合成数据。"""

import csv
import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import train_single as single
from model import ImageDataset, ImageModel
from predict import predict


class SingleModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gpu_required_before_data_loading(self):
        with patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(single, "create_dataset") as dataset, \
             patch.object(single, "initialize_model") as initialize, \
             redirect_stderr(io.StringIO()) as terminal:
            with self.assertRaises(SystemExit) as error:
                single.main([])
        self.assertEqual(error.exception.code, 1)
        self.assertIn("未回退到 CPU", terminal.getvalue())
        dataset.assert_not_called()
        initialize.assert_not_called()

    def test_check_only_does_not_train(self):
        with patch.object(single, "require_gpu", return_value=torch.device("cuda:0")), \
             patch.object(single, "create_dataset") as dataset, \
             patch.object(single, "train_single") as train, redirect_stdout(io.StringIO()):
            single.main(["--check"])
        dataset.assert_not_called()
        train.assert_not_called()

    def test_initialization_builds_only_one_pretrained_network(self):
        with patch.object(single, "ImageModel", wraps=ImageModel) as builder:
            model, optimizer, initialization, digest = single.initialize_model(
                "efficientnet_b0", torch.device("cpu"), output=lambda _: None)
        builder.assert_called_once_with(10, single.cfg.DROPOUT, "efficientnet_b0", "standard")
        self.assertEqual(initialization, "ImageNet-1K")
        self.assertEqual(digest, single.cfg.PRETRAIN_SHA256)
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertEqual(optimized, {id(p) for p in model.parameters()})

    def test_resume_convnext_skips_original_pretrain_file(self):
        # 已保存的比赛权重足以继续微调，不应因缺少原始 ImageNet 文件而中断。
        with patch.object(single, "load_convnext_pretrain", side_effect=AssertionError("不应读取原始预训练权重")):
            model, optimizer, initialization, digest = single.initialize_model(
                "convnext_tiny", torch.device("cpu"), output=lambda _: None, resume=True)
        self.assertEqual(initialization, "已有单模型最佳权重")
        self.assertIsNone(digest)
        self.assertEqual(len(optimizer.param_groups), 2)
        del model, optimizer

    def test_convnext_resume_uses_smaller_learning_rates(self):
        model = ImageModel(architecture="convnext_tiny")
        fresh = single.create_convnext_optimizer(model)
        resumed = single.create_convnext_optimizer(model, resume=True)
        self.assertEqual(len(fresh.param_groups), len(resumed.param_groups))
        for new_group, old_group in zip(resumed.param_groups, fresh.param_groups):
            self.assertLess(new_group["lr"], old_group["lr"])

    def test_mixup_only_changes_training_batch_and_preserves_ten_labels(self):
        x = torch.arange(4 * 3 * 4 * 4, dtype=torch.float32).reshape(4, 3, 4, 4)
        y = torch.eye(10, dtype=torch.float32)[:4]
        unchanged_x, unchanged_y = single.mixup_batch(x, y, alpha=0.2, probability=0)
        self.assertIs(unchanged_x, x)
        self.assertIs(unchanged_y, y)
        torch.manual_seed(3)
        mixed_x, mixed_y = single.mixup_batch(x, y, alpha=0.2, probability=1)
        self.assertEqual(mixed_x.shape, x.shape)
        self.assertEqual(mixed_y.shape, y.shape)
        self.assertTrue(torch.all((mixed_y >= 0) & (mixed_y <= 1)))
        self.assertTrue(torch.allclose(mixed_y.sum(dim=1), torch.ones(4)))
        self.assertFalse(torch.equal(mixed_x, x))

    def test_single_checkpoint_predicts_ten_rows_without_dual_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = ImageModel(architecture="efficientnet_b0").eval()
            config = {
                "architecture": "efficientnet_b0", "stem": "standard", "dropout": 0.2,
                "image_size": 32, "label_names": single.LABEL_NAMES,
                "category_ids": single.CATEGORY_IDS, "threshold": 0.5,
            }
            single.save_single_checkpoint(model, config, root / "model")
            # 预测只信任 PTH 内与权重一起原子保存的配置，不依赖外置 JSON。
            (root / "model/config.json").write_text("{}", encoding="utf-8")
            predictor = single.load_single_predictor(root / "model/best_model.pth", torch.device("cpu"))
            self.assertEqual(set(predictor["models"]), {"efficientnet_b0"})
            sample = torch.zeros(1, 3, 32, 32)
            with torch.inference_mode():
                self.assertTrue(torch.equal(model(sample), predictor["models"]["efficientnet_b0"](sample)))
            image_root = root / "test"
            study = image_root / "subject_1/study_1"
            study.mkdir(parents=True)
            Image.new("RGB", (40, 32), (120,) * 3).save(study / "pic_1.png")
            test_csv = root / "test.csv"
            test_csv.write_text("Dicom_id,Subject_id,Study_id\npic_1,subject_1,study_1\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                result = predict(test_csv, image_root, root / "output.csv", predictor=predictor)
            self.assertEqual(result["row_count"], 10)
            with (root / "output.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([int(row["Predict_class"]) for row in rows], list(range(1, 11)))

    def test_single_validation_averages_images_within_study(self):
        class MeanModel(torch.nn.Module):
            def forward(self, x):
                return x.mean((1, 2, 3)).unsqueeze(1).expand(-1, 10)

        with tempfile.TemporaryDirectory() as folder:
            records = []
            for i, pixel in enumerate((0, 255, 255)):
                path = Path(folder) / (str(i) + ".png")
                Image.new("RGB", (32, 32), (pixel,) * 3).save(path)
                records.append({"image_path": path, "subject_id": "subject_1",
                                "study_id": "study_1" if i < 2 else "study_2",
                                "labels": np.full(10, int(i == 2), dtype=np.float32)})
            dataset = ImageDataset(records, 32)
            metrics = single.evaluate_single(MeanModel(), dataset, torch.device("cpu"), 2, 0,
                                             output=lambda _: None)
            self.assertEqual(metrics["study_count"], 2)
            self.assertEqual(metrics["macro_auc"], 1.0)

    def test_training_saves_first_trained_epoch_and_protects_better_checkpoint(self):
        class TinyModel(torch.nn.Module):
            stem = "standard"

            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(3, 10)

            def forward(self, x):
                return self.head(x.mean((2, 3)))

        snapshots = []

        def initialize(_architecture, device, output, *, resume=False):
            model = TinyModel().to(device)
            snapshots.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return model, torch.optim.AdamW(model.parameters(), lr=0.01), "synthetic test", None

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = []
            for i in range(10):
                image = root / (str(i) + ".png")
                Image.new("RGB", (32, 32), (20 * i,) * 3).save(image)
                records.append({"image_path": image, "subject_id": "s" + str(i), "study_id": str(i),
                                "labels": np.eye(10, dtype=np.float32)[i]})
            dataset = ImageDataset(records, 32)
            metrics = {"macro_auc": 0.9, "macro_f1": 0.5, "loss": 0.4, "per_class_auc": [0.9] * 10}
            with patch.object(single, "initialize_model", side_effect=initialize), \
                 patch.object(single, "evaluate_single", return_value=metrics) as evaluate, \
                 patch.multiple(single.cfg, BATCH_SIZE=2, NUM_WORKERS=0, NUM_THREADS=1, IMAGE_SIZE=32), \
                 redirect_stdout(io.StringIO()):
                result = single.train_single(dataset, dataset, torch.device("cpu"),
                                             model_dir=root / "model", record_dir=root / "logs", epochs=1)
                self.assertEqual(evaluate.call_count, 2)  # epoch 0 基线 + epoch 1
                state = single.read_single_checkpoint(result["model_path"])["state_dict"]
                self.assertTrue(any(not torch.equal(state[k], v) for k, v in snapshots[0].items()))
                before = hashlib.sha256(result["model_path"].read_bytes()).hexdigest()
                weaker = dict(metrics, macro_auc=0.8)
                with patch.object(single, "evaluate_single", side_effect=[metrics, weaker]):
                    single.train_single(dataset, dataset, torch.device("cpu"),
                                        model_dir=root / "model", record_dir=root / "logs", epochs=1)
                self.assertEqual(hashlib.sha256(result["model_path"].read_bytes()).hexdigest(), before)
            self.assertTrue(result["history_path"].is_file())


if __name__ == "__main__":
    unittest.main()
