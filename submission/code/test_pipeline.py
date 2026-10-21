"""只用合成图片和标签检查当前 submission 的关键比赛契约，不启动训练。"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from model import ImageDataset, ClassroomCNN  # noqa: E402
from utils import calculate_metrics, parse_target, write_submission_csv  # noqa: E402
from train import should_update  # noqa: E402
from predict import predict  # noqa: E402


class PipelineTest(unittest.TestCase):
    def test_multilabel_target_keeps_all_classes(self):
        self.assertEqual(np.flatnonzero(parse_target("7;6;8")).tolist(), [5, 6, 7])

    def test_letterbox_preserves_entire_rectangular_image(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "wide.png"
            image = Image.new("RGB", (12, 4), "black")
            for x in range(12):
                image.putpixel((x, 1), (255, 0, 0) if x < 2 else (0, 255, 0) if x > 9 else (0, 0, 0))
            image.save(path)
            records = [{"image_path": path, "subject_id": "p", "study_id": "s", "labels": np.zeros(10)}]
            tensor, *_ = ImageDataset(records, image_size=48, mode="letterbox")[0]
            self.assertEqual(tuple(tensor.shape), (3, 48, 48))
            # 左、右边缘的红、绿像素都仍在画面中；没有中心裁切。
            self.assertGreater(float(tensor[0, 20:28, :8].max()), 0.5)
            self.assertGreater(float(tensor[1, 20:28, -8:].max()), 0.5)

    def test_cnn_produces_ten_logits(self):
        import torch
        self.assertEqual(tuple(ClassroomCNN()(torch.zeros(2, 3, 160, 160)).shape), (2, 10))

    def test_submission_has_ten_rows_per_study(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "answer.csv"
            rows = write_submission_csv(["p"], ["study"], np.zeros((1, 10)), path)
            with path.open(encoding="utf-8", newline="") as file:
                data = list(csv.DictReader(file))
            self.assertEqual(rows, 10)
            self.assertEqual([int(row["Predict_class"]) for row in data], list(range(1, 11)))
            self.assertEqual(set(data[0]), {"Subject_id", "Study_id", "Predict_class", "Probability"})

    def test_best_checkpoint_requires_higher_auc(self):
        self.assertTrue(should_update(0.781, 0.760))
        self.assertFalse(should_update(0.759, 0.760))
        self.assertFalse(should_update(float("nan"), 0.760))

    def test_metrics_report_perfect_multilabel_f1(self):
        truth = np.asarray([[0] * 10, [1] * 10], dtype=np.float32)
        probability = np.asarray([[0.1] * 10, [0.9] * 10], dtype=np.float32)
        result = calculate_metrics(truth, probability)
        self.assertEqual(result["macro_auc"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)

    def test_bundled_cnn_seed_loads_strictly(self):
        import torch
        seed = Path(__file__).resolve().parents[1] / "model" / "seed_cnn.pth"
        model = ClassroomCNN()
        model.load_state_dict(torch.load(seed, map_location="cpu", weights_only=True), strict=True)

    def test_predict_writes_official_columns_from_checkpoint(self):
        import torch
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            image_dir = root / "test" / "p" / "s"
            image_dir.mkdir(parents=True)
            Image.new("RGB", (96, 64), "gray").save(image_dir / "d.png")
            listing = root / "test.csv"
            with listing.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Dicom_id", "Subject_id", "Study_id"])
                writer.writerow(["d", "p", "s"])
            checkpoint = root / "model.pth"
            torch.save({"architecture": "cnn_v2", "state_dict": ClassroomCNN().state_dict(),
                        "image_size": 64, "mode": "letterbox"}, checkpoint)
            output = root / "submission.csv"
            predict(listing, root / "test", checkpoint, output, batch_size=1, num_workers=0)
            with output.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 10)
            self.assertEqual([int(row["Predict_class"]) for row in rows], list(range(1, 11)))


if __name__ == "__main__":
    unittest.main()
