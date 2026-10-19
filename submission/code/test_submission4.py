"""不运行正式训练的数据流与五票规则检查。"""

import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset


CODE_DIR = Path(__file__).resolve().parent


class TinyDataset(Dataset):
    """来源：本版本自写；为训练流程提供四张合成图片。"""

    def __len__(self):
        """来源：本版本自写；返回合成样本数。"""

        return 4

    def __getitem__(self, index):
        """来源：本版本自写；返回多标签样本与检查 ID。"""

        value = float(index % 2)
        return (torch.full((3, 32, 32), value), torch.full((10,), value),
                "subject_%d" % index, "study_%d" % index)


class InterruptedDataset(TinyDataset):
    """来源：本版本自写；模拟第三个模型做训练前验证时中断。"""

    def __init__(self):
        """来源：本版本自写；记录已读取的验证图片数量。"""

        self.calls = 0
        self.fail_after = 8

    def __getitem__(self, index):
        """来源：本版本自写；只在指定读取次数后抛出模拟故障。"""

        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("模拟基线中断")
        return super().__getitem__(index)


class TinyModel(nn.Module):
    """来源：本版本自写；测试用极小十输出网络。"""

    def __init__(self, name):
        """来源：本版本自写；建立线性分类头。"""

        super().__init__()
        self.fc = nn.Linear(3, 10)

    def forward(self, images):
        """来源：本版本自写；合成图均值转十个 logits。"""

        return self.fc(images.mean(dim=(2, 3)))


class FixedScoreModel(nn.Module):
    """来源：本版本自写；固定三票阳性、两票阴性。"""

    def __init__(self, name):
        """来源：本版本自写；按模型名称固定测试概率。"""

        super().__init__()
        score = 2.0 if name in ("cnn_v2", "resnet18", "densenet_lite") else -2.0
        self.logits = nn.Parameter(torch.tensor([score] + [-2.0] * 9))

    def forward(self, images):
        """来源：本版本自写；对一批图返回固定 logits。"""

        return self.logits.expand(len(images), -1)


class Submission4Tests(unittest.TestCase):
    """来源：本版本自写；验证五模型行为，不运行正式训练。"""

    def require_module(self, name):
        """来源：本版本自写；让缺少功能文件时测试明确失败。"""

        self.assertTrue((CODE_DIR / (name + ".py")).is_file(), "缺少 %s.py" % name)

    def test_five_votes_need_three_strict_positives(self):
        """来源：本版本自写；检验三票门槛和恰好0.5的边界。"""

        self.require_module("utils")
        from utils import majority_vote

        scores = np.array([[[0.9, 0.9, 0.5]], [[0.8, 0.5, 0.9]],
                           [[0.7, 0.1, 0.5]], [[0.1, 0.2, 0.2]],
                           [[0.2, 0.3, 0.1]]], dtype=np.float32)
        output = majority_vote(scores)
        np.testing.assert_allclose(output, [[0.7, 0.3, 0.5]])
        self.assertEqual((output > 0.5).tolist(), [[True, False, False]])

    def test_models_each_produce_ten_logits(self):
        """来源：本版本自写；检验五种结构的十维输出。"""

        self.require_module("model")
        from model import MODEL_NAMES, ImageModel

        self.assertEqual(MODEL_NAMES, ("cnn_v2", "resnet18", "densenet_lite",
                                      "efficientnet_b0", "regnet_y_400mf"))
        with torch.inference_mode():
            for name in MODEL_NAMES:
                network = ImageModel(name).eval()
                self.assertEqual(tuple(network(torch.zeros(1, 3, 160, 160)).shape), (1, 10))

    def test_personal_and_ensemble_best_do_not_overwrite_each_other(self):
        """来源：本版本自写；确保个人和整组最佳权重分别维护。"""

        self.require_module("train")
        from train import update_individual_best, update_ensemble_best

        names = ("a", "b", "c", "d", "e")
        models = {name: TinyModel(name) for name in names}
        checkpoint = {"models": {name: {"best_auc": 0.7, "best_state_dict": {}}
                                 for name in names},
                      "ensemble_best_auc": 0.6, "ensemble_best_epoch": 0,
                      "ensemble_best_states": {}}
        self.assertTrue(update_individual_best(checkpoint["models"]["a"], models["a"],
                                               {"macro_auc": 0.8, "macro_f1": 0.2}, 1))
        self.assertFalse(update_individual_best(checkpoint["models"]["b"], models["b"],
                                                {"macro_auc": 0.5, "macro_f1": 0.2}, 1))
        self.assertTrue(update_ensemble_best(checkpoint, models, 0.65, 1))
        self.assertEqual(checkpoint["models"]["a"]["best_auc"], 0.8)
        self.assertEqual(checkpoint["models"]["b"]["best_auc"], 0.7)
        self.assertEqual(set(checkpoint["ensemble_best_states"]), set(names))
        self.assertFalse(update_ensemble_best(checkpoint, models, 0.64, 2))
        self.assertEqual(checkpoint["ensemble_best_epoch"], 1)

    def test_first_training_round_has_pretraining_validation_and_one_pth(self):
        """来源：本版本自写；检验先基线后训练以及统一 PTH。"""

        self.require_module("train")
        from model import MODEL_NAMES
        from train import train_models

        with tempfile.TemporaryDirectory(dir=CODE_DIR.parent) as folder:
            root = Path(folder)
            result = train_models(TinyDataset(), TinyDataset(), epochs=1,
                                  batch_size=2, num_workers=0,
                                  model_path=root / "model" / "best_model.pth",
                                  record_dir=root / "records", model_factory=TinyModel,
                                  device=torch.device("cpu"), warm_start=False)
            checkpoint = torch.load(result["model_path"], map_location="cpu", weights_only=True)
            log = result["record_path"].read_text(encoding="utf-8")
        self.assertEqual(tuple(checkpoint["models"]), MODEL_NAMES)
        self.assertEqual(checkpoint["completed_round"], 1)
        self.assertEqual(checkpoint["ensemble_best_epoch"], 1)
        self.assertTrue(all(checkpoint["models"][name]["last_epoch"] == 1 for name in MODEL_NAMES))
        self.assertLess(log.index("训练前基线验证"), log.index("epoch: 1/1"))
        self.assertIn("组合基线 AUC", log)
        self.assertIn("组合更新判断", log)

    def test_interrupted_baseline_resumes_without_revalidating_finished_models(self):
        """来源：本版本自写；逐模型保存基线并从第三个模型恢复。"""

        self.require_module("train")
        from train import train_models

        valid_dataset = InterruptedDataset()
        with tempfile.TemporaryDirectory(dir=CODE_DIR.parent) as folder:
            root = Path(folder)
            arguments = dict(epochs=0, batch_size=2, num_workers=0,
                             model_path=root / "model" / "best_model.pth",
                             record_dir=root / "records", model_factory=TinyModel,
                             device=torch.device("cpu"), warm_start=False)
            with self.assertRaisesRegex(RuntimeError, "模拟基线中断"):
                train_models(TinyDataset(), valid_dataset, **arguments)
            self.assertTrue(arguments["model_path"].is_file())
            partial = torch.load(arguments["model_path"], map_location="cpu", weights_only=True)
            self.assertEqual(partial["baseline_next_model_index"], 2)
            valid_dataset.fail_after = None
            train_models(TinyDataset(), valid_dataset, **arguments)
            complete = torch.load(arguments["model_path"], map_location="cpu", weights_only=True)
        self.assertEqual(valid_dataset.calls, 21)
        self.assertTrue(complete["baseline_complete"])
        self.assertEqual(complete["baseline_next_model_index"], 5)

    def test_predict_writes_ten_rows_from_three_votes(self):
        """来源：本版本自写；检验完整十类提交格式。"""

        self.require_module("predict")
        from model import MODEL_NAMES
        from predict import predict

        with tempfile.TemporaryDirectory(dir=CODE_DIR.parent) as folder:
            root = Path(folder)
            image_path = root / "test" / "subject_1" / "study_1" / "dicom_1.jpg"
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (32, 32), "gray").save(image_path)
            (root / "test.csv").write_text(
                "Dicom_id,Subject_id,Study_id\ndicom_1,subject_1,study_1\n", encoding="utf-8")
            model_path = root / "best_model.pth"
            torch.save({"image_size": 32, "model_names": MODEL_NAMES,
                        "ensemble_best_epoch": 1,
                        "ensemble_best_states": {
                            name: FixedScoreModel(name).state_dict() for name in MODEL_NAMES}}, model_path)
            result = predict(test_csv=root / "test.csv", image_dir=root / "test",
                             model_path=model_path, output_csv=root / "submission.csv",
                             batch_size=1, num_workers=0, device=torch.device("cpu"),
                             model_factory=FixedScoreModel)
            with result["output_csv"].open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(result["row_count"], 10)
        self.assertEqual(list(rows[0]), ["Subject_id", "Study_id", "Predict_class", "Probability"])
        self.assertEqual([int(row["Predict_class"]) for row in rows], list(range(1, 11)))
        self.assertGreater(float(rows[0]["Probability"]), 0.5)
        self.assertTrue(all(float(row["Probability"]) < 0.5 for row in rows[1:]))

    def test_predict_rejects_random_baseline(self):
        """来源：本版本自写；拒绝未训练组合生成正式答案。"""

        self.require_module("predict")
        from model import MODEL_NAMES
        from predict import predict

        with tempfile.TemporaryDirectory(dir=CODE_DIR.parent) as folder:
            model_path = Path(folder) / "baseline.pth"
            torch.save({"image_size": 160, "model_names": MODEL_NAMES,
                        "ensemble_best_epoch": 0, "ensemble_best_states": {}}, model_path)
            with self.assertRaisesRegex(ValueError, "尚未完成有效训练"):
                predict(model_path=model_path)

    def test_legacy_weights_and_config_load_directly_from_archive(self):
        """来源：本版本自写；迁移目录后旧权重仍可从 ZIP 热启动。"""

        self.require_module("train")
        from train import _load_legacy_member

        with tempfile.TemporaryDirectory(dir=CODE_DIR.parent) as folder:
            archive_path = Path(folder) / "legacy.zip"
            weight_bytes = io.BytesIO()
            torch.save({"weight": torch.tensor([1.25])}, weight_bytes)
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("submission/model/config.json",
                                 '{"architecture":"cnn_v2","image_size":160}')
                archive.writestr("submission/model/best_model.pth", weight_bytes.getvalue())
            config = _load_legacy_member(archive_path, "submission/model/config.json", "json")
            weights = _load_legacy_member(archive_path, "submission/model/best_model.pth", "pth")
        self.assertEqual(config["architecture"], "cnn_v2")
        self.assertEqual(config["image_size"], 160)
        self.assertEqual(float(weights["weight"][0]), 1.25)


if __name__ == "__main__":
    unittest.main()
