"""双模型合同测试；仅使用临时合成图片，不读取正式比赛数据。"""

import unittest
import tempfile
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from model import ImageDataset, ImageModel
import utils

TEST_TEMP_ROOT = Path(__file__).resolve().parents[2] / "tmp"
TEST_TEMP_ROOT.mkdir(exist_ok=True)


class DualModelTests(unittest.TestCase):
    def test_continued_training_starts_from_saved_dual_weights(self):
        """已有双模型时应继续微调，不再从旧 ResNet 和 ImageNet 重新开始。"""
        from train import prepare_dual_models

        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            root = Path(temp_dir)
            models = {name: ImageModel(architecture=name) for name in ("resnet18", "efficientnet_b0")}
            torch.save({"models": {name: model.state_dict() for name, model in models.items()},
                        "blend_weight": 0.5, "format_version": 2}, root / "dual.pth")
            config = {"architectures": ["resnet18", "efficientnet_b0"], "stem": "standard",
                      "image_size": 224, "dropout": 0.2, "blend_weight": 0.5,
                      "label_names": [str(i) for i in range(10)],
                      "category_ids": list(range(1, 11)), "checkpoint_file": "dual.pth",
                      "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
                      "pretrain_sha256": "1" * 64}
            (root / "dual.json").write_text(json.dumps(config), encoding="utf-8")
            with patch("train.load_previous_resnet", side_effect=AssertionError("不应从旧单模型初始化")), \
                 patch("train.load_public_pretrain", side_effect=AssertionError("不应重新载入 ImageNet")):
                restored, origin, digest = prepare_dual_models(root / "dual.pth", root / "dual.json")
            self.assertEqual(origin, "已有双模型最佳权重")
            self.assertEqual(digest, "1" * 64)
            for name in models:
                self.assertTrue(torch.equal(next(models[name].parameters()), next(restored[name].parameters())))

    def test_pretrained_features_use_lower_lr_than_new_ten_label_head(self):
        """来源：本项目自行编写；防止新分类头的较大学习率破坏 ImageNet 特征层。"""
        from train import create_second_optimizer

        model = ImageModel(architecture="efficientnet_b0")
        optimizer = create_second_optimizer(model, feature_lr=1e-5, head_lr=3e-4,
                                            weight_decay=1e-4)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [1e-5, 3e-4])
        feature_ids = {id(parameter) for parameter in model.backbone.features.parameters()}
        head_ids = {id(parameter) for parameter in model.backbone.classifier.parameters()}
        self.assertEqual({id(parameter) for parameter in optimizer.param_groups[0]["params"]}, feature_ids)
        self.assertEqual({id(parameter) for parameter in optimizer.param_groups[1]["params"]}, head_ids)

    def test_public_imagenet_weight_initializes_second_backbone_only(self):
        """来源：本项目自行编写；发现训练误把第二模型从零开始或覆盖十类分类头。"""
        from settings import PRETRAIN_PATH, PRETRAIN_SHA256
        from train import load_public_pretrain

        model = ImageModel(architecture="efficientnet_b0")
        before_head = model.backbone.classifier[-1].weight.detach().clone()
        source = torch.load(PRETRAIN_PATH, map_location="cpu", weights_only=True)
        loaded_hash = load_public_pretrain(model, PRETRAIN_PATH, PRETRAIN_SHA256, output=lambda _: None)
        self.assertEqual(loaded_hash, PRETRAIN_SHA256)
        self.assertTrue(torch.equal(model.backbone.features[0][0].weight, source["features.0.0.weight"]))
        self.assertTrue(torch.equal(model.backbone.classifier[-1].weight, before_head))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_public_pretrain(model, PRETRAIN_PATH, "0" * 64, output=lambda _: None)

    def test_imagenet_backbone_receives_imagenet_normalization_without_changing_resnet(self):
        """来源：本项目自行编写；防止预训练网络仍接收课堂的0.5均值方差输入。"""
        identity = torch.nn.Identity()
        efficientnet = ImageModel(architecture="efficientnet_b0")
        efficientnet.backbone = identity
        resnet = ImageModel(architecture="resnet18")
        resnet.backbone = identity
        sample = torch.zeros(1, 3, 2, 2)
        expected = [(0.5 - mean) / std for mean, std in zip(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
        result = efficientnet(sample)
        for index, value in enumerate(expected):
            self.assertAlmostEqual(float(result[0, index, 0, 0]), value, places=5)
        self.assertTrue(torch.equal(resnet(sample), sample))

    def test_efficientnet_has_ten_logits(self):
        """来源：本项目自行编写；防止第二模型仍输出 ImageNet 的1000类。"""
        torch.set_num_threads(1)
        model = ImageModel(architecture="efficientnet_b0").eval()
        with torch.no_grad():
            result = model(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tuple(result.shape), (1, 10))

    def test_blend_uses_study_level_macro_auc(self):
        """来源：本项目自行编写；防止误用标签准确率或固定融合权重。"""
        labels = np.tile(np.array([[0], [1], [0], [1]], dtype=np.float32), (1, 10))
        model_a = np.tile(np.array([[0.1], [0.9], [0.2], [0.8]], dtype=np.float32), (1, 10))
        model_b = np.tile(np.array([[0.9], [0.1], [0.8], [0.2]], dtype=np.float32), (1, 10))
        self.assertTrue(callable(getattr(utils, "choose_blend_weight", None)))
        weight, metrics = utils.choose_blend_weight(labels, model_a, model_b)
        self.assertGreater(weight, 0.5)
        self.assertLess(weight, 1.0)
        self.assertAlmostEqual(metrics["macro_auc"], 1.0)

    def test_blend_rejects_unaligned_studies(self):
        """来源：本项目自行编写；防止不同 Study 的概率错位相加。"""
        labels = np.zeros((2, 10), dtype=np.float32)
        self.assertTrue(callable(getattr(utils, "choose_blend_weight", None)))
        with self.assertRaises(ValueError):
            utils.choose_blend_weight(labels, np.zeros((1, 10)), np.zeros((2, 10)))

    def test_blend_can_protect_stronger_model_from_weak_partner(self):
        """来源：本项目自行编写；防止第二模型未学好时固定20%占比拖低已有模型。"""
        labels = np.tile(np.array([[0], [1]], dtype=np.float32), (1, 10))
        model_a = np.tile(np.array([[0.45], [0.55]], dtype=np.float32), (1, 10))
        model_b = np.tile(np.array([[1.0], [0.0]], dtype=np.float32), (1, 10))
        weight, metrics = utils.choose_blend_weight(labels, model_a, model_b)
        self.assertEqual(weight, 0.95)
        self.assertAlmostEqual(metrics["macro_auc"], 1.0)

    def test_blend_skips_class_without_positive_samples(self):
        """来源：本项目自行编写；验证集某类全阴性时仍用其余类别选权重。"""
        labels = np.tile(np.array([[0], [1]], dtype=np.float32), (1, 10))
        labels[:, 0] = 0
        probabilities = np.tile(np.array([[0.1], [0.9]], dtype=np.float32), (1, 10))
        _, metrics = utils.choose_blend_weight(labels, probabilities, probabilities)
        self.assertIn(1, metrics["excluded_auc_classes"])
        self.assertAlmostEqual(metrics["macro_auc"], 1.0)

    def test_evaluate_models_keeps_studies_aligned(self):
        """来源：本项目自行编写；防止两模型预测或标签按图片而非 Study 错位。"""
        from predict import evaluate_models

        class MeanModel(torch.nn.Module):
            def __init__(self, sign):
                super().__init__()
                self.sign = sign

            def forward(self, x):
                return self.sign * x.mean(dim=(1, 2, 3)).unsqueeze(1).repeat(1, 10)

        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            records = []
            for index, value in enumerate((0, 0, 255, 255)):
                path = Path(temp_dir) / ("image%d.png" % index)
                Image.new("RGB", (32, 32), (value, value, value)).save(path)
                study = "study_1" if index < 2 else "study_2"
                records.append({"image_path": path, "subject_id": "patient", "study_id": study,
                                "labels": np.full(10, index >= 2, dtype=np.float32)})
            dataset = ImageDataset(records, image_size=32, labeled=True)
            metrics, studies = evaluate_models(
                {"resnet18": MeanModel(1), "efficientnet_b0": MeanModel(-1)},
                dataset, batch_size=2, device=torch.device("cpu"), output=lambda message: None,
                num_workers=0,
            )
        self.assertEqual(studies["study_ids"], ["study_1", "study_2"])
        self.assertEqual(studies["probabilities"]["resnet18"].shape, (2, 10))
        self.assertGreater(studies["probabilities"]["resnet18"][1, 0], studies["probabilities"]["resnet18"][0, 0])
        self.assertLess(studies["probabilities"]["efficientnet_b0"][1, 0], studies["probabilities"]["efficientnet_b0"][0, 0])
        self.assertAlmostEqual(metrics["resnet18"]["macro_auc"], 1.0)
        self.assertAlmostEqual(metrics["efficientnet_b0"]["macro_auc"], 0.0)

    def test_save_checkpoint_keeps_two_independent_states(self):
        """来源：本项目自行编写；防止只写入一个模型或覆盖旧版单模型。"""
        from train import save_best_checkpoint

        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            model_path = Path(temp_dir) / "best_dual_model.pth"
            config_path = Path(temp_dir) / "dual_config.json"
            states = {"resnet18": {"w": torch.tensor([1.0])},
                      "efficientnet_b0": {"w": torch.tensor([2.0])}}
            save_best_checkpoint(states, {"blend_weight": 0.6}, model_path, config_path)
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            self.assertEqual(float(checkpoint["models"]["resnet18"]["w"][0]), 1.0)
            self.assertEqual(float(checkpoint["models"]["efficientnet_b0"]["w"][0]), 2.0)
            self.assertEqual(checkpoint["blend_weight"], 0.6)
            self.assertTrue(config_path.is_file())

    def test_malformed_dual_checkpoint_is_rejected(self):
        """来源：本项目自行编写；防止第二模型参数缺失时错误生成提交文件。"""
        from predict import validate_dual_checkpoint

        with self.assertRaises(ValueError):
            validate_dual_checkpoint({"models": {"resnet18": {"w": torch.tensor([1.0])}}, "blend_weight": 0.6})

    def test_missing_legacy_weights_starts_random_explicitly(self):
        """来源：本项目自行编写；旧模型缺失时必须提示，而非声称已热启动。"""
        import train

        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            messages = []
            with patch.object(train, "LEGACY_MODEL_PATH", Path(temp_dir) / "missing.pth"), \
                 patch.object(train, "LEGACY_CONFIG_PATH", Path(temp_dir) / "missing.json"):
                loaded = train.load_previous_resnet(None, messages.append)
        self.assertFalse(loaded)
        self.assertIn("随机初始化", messages[0])

    def test_model_best_states_are_independent_snapshots(self):
        """来源：本项目自行编写；防止某模型退步时把另一模型最佳权重一并覆盖。"""
        from train import keep_individual_best

        first = torch.nn.Linear(1, 1, bias=False)
        second = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            first.weight.fill_(1)
            second.weight.fill_(2)
        best = {}
        probabilities = np.ones((2, 10), dtype=np.float32) * 0.5
        keep_individual_best("resnet18", first, {"macro_auc": 0.7}, probabilities, 0, best)
        keep_individual_best("efficientnet_b0", second, {"macro_auc": 0.8}, probabilities, 0, best)
        with torch.no_grad():
            first.weight.fill_(3)
            second.weight.fill_(4)
        self.assertFalse(keep_individual_best("efficientnet_b0", second, {"macro_auc": 0.6}, probabilities, 1, best))
        self.assertTrue(keep_individual_best("resnet18", first, {"macro_auc": 0.9}, probabilities, 1, best))
        self.assertEqual(float(best["resnet18"]["state"]["weight"][0, 0]), 3.0)
        self.assertEqual(float(best["efficientnet_b0"]["state"]["weight"][0, 0]), 2.0)

    def test_ensemble_does_not_overwrite_better_baseline_or_checkpoint(self):
        """来源：本项目自行编写；防止第1轮或重训时把更好的验证结果覆盖。"""
        from train import should_save_ensemble

        self.assertFalse(should_save_ensemble(0.70, baseline_auc=0.75, saved_auc=float("-inf")))
        self.assertFalse(should_save_ensemble(0.76, baseline_auc=0.75, saved_auc=0.80))
        self.assertTrue(should_save_ensemble(0.81, baseline_auc=0.75, saved_auc=0.80))

    def test_existing_dual_checkpoint_score_is_checked(self):
        """来源：本项目自行编写；重训前识别已保存双模型的验证成绩。"""
        from train import read_existing_dual_score

        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            model_path = Path(temp_dir) / "dual.pth"
            config_path = Path(temp_dir) / "dual.json"
            self.assertEqual(read_existing_dual_score(model_path, config_path, 32), float("-inf"))
            torch.save({"models": {"resnet18": {"w": torch.tensor([1.])},
                                   "efficientnet_b0": {"w": torch.tensor([2.])}},
                        "blend_weight": 0.6}, model_path)
            config_path.write_text(json.dumps({"architectures": ["resnet18", "efficientnet_b0"],
                                               "image_size": 32, "blend_weight": 0.6,
                                               "checkpoint_file": "dual.pth", "best_macro_auc": 0.8}), encoding="utf-8")
            self.assertEqual(read_existing_dual_score(model_path, config_path, 32), 0.8)
            with self.assertRaises(ValueError):
                read_existing_dual_score(model_path, config_path, 224)

    def test_training_keeps_all_images_without_singleton_batch(self):
        """来源：本项目自行编写；防止最后一张图因 BatchNorm 报错或被 drop_last 丢弃。"""
        from train import batch_size_without_singleton

        self.assertEqual(batch_size_without_singleton(32, 16), 16)
        self.assertEqual(batch_size_without_singleton(33, 16), 15)
        self.assertEqual(batch_size_without_singleton(2, 16), 2)
        with self.assertRaises(ValueError):
            batch_size_without_singleton(1, 16)

    def test_augmentation_does_not_move_anatomy(self):
        """来源：本项目自行编写；防止训练增强平移、旋转或裁去胸片边缘。"""
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            path = Path(temp_dir) / "border.png"
            pixels = np.zeros((32, 32, 3), dtype=np.uint8)
            pixels[3, 3] = 255
            Image.fromarray(pixels).save(path)
            records = [{"image_path": path, "subject_id": "p", "study_id": "s",
                        "labels": np.zeros(10, dtype=np.float32)}]
            dataset = ImageDataset(records, image_size=32, labeled=True, augment=True)
            for seed in range(5):
                torch.manual_seed(seed)
                image = dataset[0][0]
                location = np.unravel_index(image[0].argmax().item(), (32, 32))
                self.assertEqual(location, (3, 3))

    def test_predict_writes_ten_rows_for_one_study(self):
        """来源：本项目自行编写；防止预测把低于0.5的类别漏写或字段顺序改变。"""
        from predict import predict

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "test"
            image_folder = image_dir / "patient_1" / "study_1"
            image_folder.mkdir(parents=True)
            for index in (1, 2):
                Image.new("RGB", (32, 32), (index * 20,) * 3).save(image_folder / ("dicom_%d.png" % index))
            test_csv = root / "test.csv"
            with test_csv.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Dicom_id", "Subject_id", "Study_id"])
                writer.writerow(["dicom_1", "patient_1", "study_1"])
                writer.writerow(["dicom_2", "patient_1", "study_1"])
            model_path = root / "dual.pth"
            config_path = root / "dual.json"
            output_csv = root / "results" / "submission.csv"
            models = {name: ImageModel(architecture=name) for name in ("resnet18", "efficientnet_b0")}
            torch.save({"models": {name: model.state_dict() for name, model in models.items()},
                        "blend_weight": 0.6, "format_version": 2}, model_path)
            config = {"architectures": ["resnet18", "efficientnet_b0"], "stem": "standard",
                      "image_size": 32, "batch_size": 2, "num_workers": 0, "dropout": 0.2,
                      "blend_weight": 0.6, "label_names": [str(i) for i in range(10)],
                      "category_ids": list(range(1, 11)), "checkpoint_file": "dual.pth",
                      "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"]}
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = predict(test_csv, image_dir, output_csv, model_path, config_path, torch.device("cpu"))
            with output_csv.open("r", encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(result["study_count"], 1)
        self.assertEqual(result["row_count"], 10)
        self.assertEqual(len(rows), 10)
        self.assertEqual(list(rows[0]), ["Subject_id", "Study_id", "Predict_class", "Probability"])
        self.assertEqual([int(row["Predict_class"]) for row in rows], list(range(1, 11)))
        self.assertTrue(all(0 <= float(row["Probability"]) <= 1 for row in rows))


if __name__ == "__main__":
    unittest.main()
