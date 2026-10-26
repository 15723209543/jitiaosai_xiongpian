"""ConvNeXt-Tiny 接入检查；只用合成图片，不读取比赛数据或启动正式训练。"""

import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from PIL import Image

import settings as cfg
from model import ImageModel
from predict import predict
from train import CATEGORY_IDS, LABEL_NAMES
from train_single import (create_convnext_optimizer, initialize_model, load_convnext_pretrain,
                          load_single_predictor, save_single_checkpoint)


class ConvNeXtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_pretrain_loads_features_and_norm_but_keeps_new_head(self):
        model = ImageModel(architecture="convnext_tiny")
        head = {k: v.detach().clone() for k, v in model.backbone.classifier[2].state_dict().items()}
        digest = load_convnext_pretrain(model, output=lambda _: None)
        self.assertEqual(digest, cfg.CONVNEXT_PRETRAIN_SHA256)
        source = torch.load(cfg.CONVNEXT_PRETRAIN_PATH, map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(model.backbone.features[0][0].weight, source["features.0.0.weight"]))
        self.assertTrue(torch.equal(model.backbone.classifier[0].weight, source["classifier.0.weight"]))
        self.assertTrue(torch.equal(model.backbone.classifier[0].bias, source["classifier.0.bias"]))
        for key, tensor in head.items():
            self.assertTrue(torch.equal(model.backbone.classifier[2].state_dict()[key], tensor))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_convnext_pretrain(model, expected_sha256="0" * 64, output=lambda _: None)

    def test_imagenet_normalization(self):
        model = ImageModel(architecture="convnext_tiny")
        model.backbone = torch.nn.Identity()
        sample = torch.zeros(1, 3, 2, 2)
        result = model(sample)
        for index, (mean, std) in enumerate(zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
            self.assertAlmostEqual(float(result[0, index, 0, 0]), (0.5 - mean) / std, places=5)

    def test_optimizer_covers_all_parameters_once_and_preserves_norm_lr(self):
        model = ImageModel(architecture="convnext_tiny")
        optimizer = create_convnext_optimizer(model)
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))
        self.assertEqual({id(p) for p in parameters}, {id(p) for p in model.parameters()})
        features, head = optimizer.param_groups
        self.assertEqual(features["lr"], 1e-5)
        self.assertEqual(head["lr"], 1e-4)
        self.assertTrue({id(p) for p in model.backbone.classifier[0].parameters()} <= {id(p) for p in features["params"]})
        self.assertEqual({id(p) for p in head["params"]}, {id(p) for p in model.backbone.classifier[2].parameters()})

    def test_224_input_has_ten_logits_and_finite_backpropagation(self):
        model, optimizer, initialization, digest = initialize_model(
            "convnext_tiny", torch.device("cpu"), output=lambda _: None)
        self.assertEqual(initialization, "ImageNet-1K")
        self.assertEqual(digest, cfg.CONVNEXT_PRETRAIN_SHA256)
        model.train()
        x = torch.rand(2, 3, 224, 224) * 2 - 1
        y = torch.zeros(2, 10)
        y[0, 0], y[1, 9] = 1, 1
        before = model.backbone.classifier[2][1].weight.detach().clone()
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 10))
        loss = torch.nn.BCEWithLogitsLoss()(logits, y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.backbone.features[0][0].weight.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(before, model.backbone.classifier[2][1].weight))

    def test_saved_convnext_uses_single_model_prediction_pipeline(self):
        model = ImageModel(architecture="convnext_tiny").eval()
        config = {"architecture": "convnext_tiny", "stem": "standard", "dropout": 0.2,
                  "image_size": 32, "label_names": LABEL_NAMES, "category_ids": CATEGORY_IDS,
                  "threshold": 0.5}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_single_checkpoint(model, config, root / "model")
            predictor = load_single_predictor(root / "model/best_model.pth", torch.device("cpu"))
            self.assertEqual(set(predictor["models"]), {"convnext_tiny"})
            sample = torch.zeros(1, 3, 32, 32)
            with torch.inference_mode():
                self.assertTrue(torch.equal(model(sample), predictor["models"]["convnext_tiny"](sample)))
            study = root / "test/subject_1/study_1"
            study.mkdir(parents=True)
            Image.new("RGB", (48, 32), (120,) * 3).save(study / "pic_1.png")
            test_csv = root / "test.csv"
            test_csv.write_text("Dicom_id,Subject_id,Study_id\npic_1,subject_1,study_1\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                result = predict(test_csv, root / "test", root / "output.csv", predictor=predictor)
            self.assertEqual(result["row_count"], 10)

    @unittest.skipIf(shutil.which("bash") is None, "仅 Linux bash 启动脚本；Windows 直接运行 train_single.py")
    def test_dedicated_launcher_selects_convnext_and_honors_batch_override(self):
        workspace = cfg.PROJECT_ROOT if (cfg.PROJECT_ROOT / "train_convnext.sh").is_file() else cfg.PROJECT_ROOT.parents[1]
        with tempfile.TemporaryDirectory() as folder:
            interpreter = Path(folder) / "probe.sh"
            interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$CXR_SINGLE_MODEL" "$CXR_BATCH_SIZE" "$CXR_EPOCHS" "$3"\n', encoding="utf-8")
            interpreter.chmod(0o755)
            env = dict(os.environ, CXR_PYTHON=str(interpreter), CXR_SINGLE_MODEL="resnet18")
            env.pop("CXR_BATCH_SIZE", None)
            env.pop("CXR_EPOCHS", None)
            command = ["bash", str(workspace / "train_convnext.sh"), "--check"]
            result = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout.splitlines()[-4:], ["convnext_tiny", "8", "10", "--check"])
            result = subprocess.run(command, env=dict(env, CXR_BATCH_SIZE="4"), check=True,
                                    capture_output=True, text=True)
            self.assertEqual(result.stdout.splitlines()[-4:], ["convnext_tiny", "4", "10", "--check"])


if __name__ == "__main__":
    unittest.main()
