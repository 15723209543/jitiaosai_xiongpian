import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission" / "code"))
from utils import AsymmetricLoss, class_balanced_positive_weights, parse_gpu_memory_fraction, parse_min_free_gpu_mb


class ClassBalancedAsymmetricLossTests(unittest.TestCase):
    def test_gpu_memory_cap_rejects_invalid_values(self):
        self.assertIsNone(parse_gpu_memory_fraction(None))
        self.assertAlmostEqual(parse_gpu_memory_fraction("0.45"), 0.45)
        for value in ("0", "1.1", "bad"):
            with self.assertRaises(ValueError):
                parse_gpu_memory_fraction(value)

    def test_gpu_free_memory_floor_rejects_invalid_values(self):
        self.assertEqual(parse_min_free_gpu_mb("5000"), 5000)
        for value in ("-1", "abc"):
            with self.assertRaises(ValueError):
                parse_min_free_gpu_mb(value)

    def test_study_counts_ignore_duplicate_views(self):
        records = [
            {"subject_id": "a", "study_id": "1", "labels": [1, 0]},
            {"subject_id": "a", "study_id": "1", "labels": [1, 0]},
            {"subject_id": "b", "study_id": "2", "labels": [1, 1]},
            {"subject_id": "c", "study_id": "3", "labels": [1, 0]},
        ]
        weights = class_balanced_positive_weights(records, beta=0.9)
        self.assertEqual(tuple(weights.shape), (2,))
        self.assertGreater(weights[1].item(), weights[0].item())
        self.assertAlmostEqual(weights.mean().item(), 1.0, places=6)

    def test_positive_weight_increases_rare_positive_loss(self):
        logits = torch.zeros((1, 2), requires_grad=True)
        targets = torch.tensor([[1.0, 0.0]])
        baseline = AsymmetricLoss()(logits, targets)
        weighted = AsymmetricLoss(pos_weight=torch.tensor([2.0, 1.0]))(logits, targets)
        self.assertGreater(weighted.item(), baseline.item())
        weighted.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
