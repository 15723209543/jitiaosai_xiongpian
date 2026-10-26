from pathlib import Path
import os
import re

EXPERIMENT_NAME = "dual_resnet18_efficientnet_b0"
ARCHITECTURE = "resnet18"
SECOND_ARCHITECTURE = "efficientnet_b0"
SINGLE_ARCHITECTURE = os.environ.get("CXR_SINGLE_MODEL", "efficientnet_b0")
if SINGLE_ARCHITECTURE not in {"efficientnet_b0", "resnet18", "convnext_tiny"}:
    raise ValueError("CXR_SINGLE_MODEL 必须为 efficientnet_b0、resnet18 或 convnext_tiny。")
STEM = "standard"
IMAGE_SIZE = 224
BATCH_SIZE = int(os.environ.get("CXR_BATCH_SIZE", "8" if SINGLE_ARCHITECTURE == "convnext_tiny" else "16"))
NUM_WORKERS = int(os.environ.get("CXR_NUM_WORKERS", "2"))
NUM_THREADS = int(os.environ.get("CXR_NUM_THREADS", str(min(8, os.cpu_count() or 1))))
EPOCHS = int(os.environ.get("CXR_EPOCHS", "30"))
LEARNING_RATE = 3e-5
SCRATCH_LEARNING_RATE = 1e-4
SECOND_LEARNING_RATE = 3e-4
SECOND_FEATURE_LEARNING_RATE = 1e-5
CONVNEXT_FEATURE_LEARNING_RATE = 1e-5
CONVNEXT_HEAD_LEARNING_RATE = 1e-4
MIXUP_ALPHA = 0.2
MIXUP_PROBABILITY = float(os.environ.get("CXR_MIXUP_PROB", "0.25"))
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
LOSS = "weighted_bce"
AUGMENT = True
USE_AMP = True
GRADIENT_CLIP_NORM = 5.0
EARLY_STOPPING_PATIENCE = 5
THRESHOLD = 0.5
SEED = 0

if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", EXPERIMENT_NAME):
    raise ValueError("EXPERIMENT_NAME 只能包含字母、数字、下划线、点和连字符。")
if ARCHITECTURE not in {"resnet18", "resnet34", "resnet50"}:
    raise ValueError("ARCHITECTURE 必须为 resnet18、resnet34 或 resnet50。")
if STEM not in {"standard", "small"} or LOSS not in {"bce", "weighted_bce"}:
    raise ValueError("STEM 必须为 standard/small，LOSS 必须为 bce/weighted_bce。")
if IMAGE_SIZE < 32 or BATCH_SIZE < 2 or NUM_WORKERS < 0 or NUM_THREADS < 1 or EPOCHS < 1:
    raise ValueError("输入尺寸至少32，批量至少2，进程数非负，线程数和轮数大于0。")
if not 0 <= DROPOUT < 1 or not 0 < THRESHOLD < 1:
    raise ValueError("DROPOUT 必须位于 [0,1)，THRESHOLD 必须位于 (0,1)。")
if MIXUP_ALPHA <= 0 or not 0 <= MIXUP_PROBABILITY <= 1:
    raise ValueError("MixUp alpha 必须大于0，概率必须位于 [0,1]。")
if LEARNING_RATE <= 0 or SECOND_LEARNING_RATE <= 0 or SECOND_FEATURE_LEARNING_RATE <= 0 or WEIGHT_DECAY < 0 or GRADIENT_CLIP_NORM <= 0 or EARLY_STOPPING_PATIENCE < 4:
    raise ValueError("学习率和梯度上限必须大于0，权重衰减非负，早停耐心至少4轮。")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION_DIR = Path(__file__).resolve().parents[1]


def resolve_data_root(project_root=PROJECT_ROOT):
    """从代码所在项目向上定位官方数据；也可用环境变量指定。"""
    project_root = Path(project_root)
    override = os.environ.get("CXR_DATA_ROOT")
    if override:
        data_path = Path(override).expanduser()
        # 修改：相对路径以项目根目录为基准，与从 PyCharm 或终端启动的位置无关。
        return (data_path if data_path.is_absolute() else project_root / data_path).resolve()
    # 修改：兼容数据目录在项目内、项目旁或上两级；不用旧版 pathlib 不支持的切片。
    roots = (project_root, project_root.parent, project_root.parent.parent)
    candidates = [root / name for root in roots for name in ("cxr_first", "dataset")]
    candidates.extend(roots)
    for candidate in candidates:
        if all((candidate / name).is_file() for name in ("train.csv", "valid.csv", "test.csv")):
            return candidate
    return project_root / "cxr_first"


DATA_ROOT = resolve_data_root()
MODEL_DIR = SUBMISSION_DIR / "model"
MODEL_PATH = MODEL_DIR / "best_dual_model.pth"
CONFIG_PATH = MODEL_DIR / "dual_config.json"
LEGACY_MODEL_PATH = MODEL_DIR / "best_model.pth"
LEGACY_CONFIG_PATH = MODEL_DIR / "config.json"
OUTPUT_CSV = SUBMISSION_DIR / "submission.csv"
RECORD_DIR = PROJECT_ROOT / "说明文档" / "训练记录" / EXPERIMENT_NAME
SINGLE_EXPERIMENT_NAME = "single_" + SINGLE_ARCHITECTURE
SINGLE_MODEL_DIR = MODEL_DIR / SINGLE_EXPERIMENT_NAME
SINGLE_RECORD_DIR = PROJECT_ROOT / "说明文档" / "训练记录" / SINGLE_EXPERIMENT_NAME
SINGLE_OUTPUT_CSV = SUBMISSION_DIR / (SINGLE_EXPERIMENT_NAME + "_submission.csv")
PRETRAIN_PATH = SUBMISSION_DIR / "pretrain_model" / "efficientnet_b0_rwightman-7f5810bc.pth"
PRETRAIN_URL = "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth"
PRETRAIN_SHA256 = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"
CONVNEXT_PRETRAIN_PATH = SUBMISSION_DIR / "pretrain_model" / "convnext_tiny-983f1562.pth"
CONVNEXT_PRETRAIN_URL = "https://download.pytorch.org/models/convnext_tiny-983f1562.pth"
CONVNEXT_PRETRAIN_SHA256 = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"
