"""本地数据定位与未下载的 LFS 权重处理，不启动正式训练。"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import settings
from settings import resolve_data_root
from utils import is_lfs_pointer


class LocalStartupTests(unittest.TestCase):
    def test_data_search_supports_path_parents_without_slice(self):
        """旧版 pathlib.parents 不能切片时，仍应找到同级官方数据目录。"""
        class LegacyParents:
            def __init__(self, path):
                self.path = path

            def __getitem__(self, index):
                if isinstance(index, slice):
                    raise TypeError("'< ' not supported between instances of 'slice' and 'int'")
                return self.path.parents[index]

        class LegacyPath:
            def __init__(self, path):
                self.path = Path(path)
                self.parents = LegacyParents(self.path)

            def __truediv__(self, name):
                return self.path / name

            @property
            def parent(self):
                return self.path.parent

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            project = root / "nested" / "project"
            project.mkdir(parents=True)
            dataset = self.make_dataset(project / "dataset")
            with patch.object(settings, "Path", LegacyPath), patch.dict(os.environ):
                os.environ.pop("CXR_DATA_ROOT", None)
                self.assertEqual(settings.resolve_data_root(project), dataset)

    def make_dataset(self, root):
        root.mkdir(parents=True)
        for split in ("train", "valid", "test"):
            (root / (split + ".csv")).touch()
        return root

    def test_finds_dataset_beside_submission(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            project = workspace / "project"
            project.mkdir(parents=True)
            (project / "submission").mkdir()
            data = self.make_dataset(project / "dataset")
            with patch.dict(os.environ):
                os.environ.pop("CXR_DATA_ROOT", None)
                self.assertEqual(resolve_data_root(project), data)
                official = self.make_dataset(project / "cxr_first")
                self.assertEqual(resolve_data_root(project), official)

    def test_does_not_load_unrelated_parent_dataset(self):
        """项目同级没有数据时，不得误读上级其他项目的数据。"""
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            project = workspace / "project"
            project.mkdir(parents=True)
            self.make_dataset(workspace / "dataset")
            with patch.dict(os.environ):
                os.environ.pop("CXR_DATA_ROOT", None)
                self.assertEqual(resolve_data_root(project), project / "cxr_first")

    def test_explicit_dataset_override_takes_priority(self):
        with tempfile.TemporaryDirectory() as folder:
            override = Path(folder) / "custom"
            with patch.dict(os.environ, {"CXR_DATA_ROOT": str(override)}):
                self.assertEqual(resolve_data_root(Path(folder)), override.resolve())

    def test_lfs_pointer_starts_resnet_randomly_without_loading_pointer(self):
        import train

        with tempfile.TemporaryDirectory() as folder:
            pointer = Path(folder) / "best_model.pth"
            pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 44805387\n")
            config = Path(folder) / "config.json"
            config.write_text("{}", encoding="utf-8")
            messages = []
            with patch.object(train, "LEGACY_MODEL_PATH", pointer), \
                 patch.object(train, "LEGACY_CONFIG_PATH", config), \
                 patch.object(train.torch, "load") as loader:
                self.assertFalse(train.load_previous_resnet(None, messages.append))
                loader.assert_not_called()
            self.assertIn("随机初始化", messages[0])
            self.assertTrue(is_lfs_pointer(pointer))
            self.assertTrue(pointer.read_bytes().startswith(b"version "))

    def test_predict_reports_unavailable_legacy_weights(self):
        from predict import load_predictor

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pointer = root / "best_model.pth"
            pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
            config = root / "config.json"
            config.write_text(json.dumps({
                "label_names": [str(i) for i in range(10)],
                "category_ids": list(range(1, 11)),
                "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
                "checkpoint_file": pointer.name,
            }), encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "Git LFS"):
                load_predictor(root / "dual.pth", root / "dual.json", "cpu", pointer, config)


if __name__ == "__main__":
    unittest.main()
