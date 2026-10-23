from pathlib import Path
import re

EXPERIMENT_NAME = "dual_resnet18_efficientnet_b0"
ARCHITECTURE = "resnet18"
SECOND_ARCHITECTURE = "efficientnet_b0"
STEM = "standard"
IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 2
EPOCHS = 12
LEARNING_RATE = 3e-5
SECOND_LEARNING_RATE = 3e-4
SECOND_FEATURE_LEARNING_RATE = 1e-5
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
if IMAGE_SIZE < 32 or BATCH_SIZE < 2 or NUM_WORKERS < 0 or EPOCHS < 1:
    raise ValueError("输入尺寸至少32，批量至少2，进程数非负，轮数大于0。")
if not 0 <= DROPOUT < 1 or not 0 < THRESHOLD < 1:
    raise ValueError("DROPOUT 必须位于 [0,1)，THRESHOLD 必须位于 (0,1)。")
if LEARNING_RATE <= 0 or SECOND_LEARNING_RATE <= 0 or SECOND_FEATURE_LEARNING_RATE <= 0 or WEIGHT_DECAY < 0 or GRADIENT_CLIP_NORM <= 0 or EARLY_STOPPING_PATIENCE < 4:
    raise ValueError("学习率和梯度上限必须大于0，权重衰减非负，早停耐心至少4轮。")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "cxr_first"
MODEL_DIR = SUBMISSION_DIR / "model"
MODEL_PATH = MODEL_DIR / "best_dual_model.pth"
CONFIG_PATH = MODEL_DIR / "dual_config.json"
LEGACY_MODEL_PATH = MODEL_DIR / "best_model.pth"
LEGACY_CONFIG_PATH = MODEL_DIR / "config.json"
OUTPUT_CSV = SUBMISSION_DIR / "submission.csv"
RECORD_DIR = PROJECT_ROOT / "说明文档" / "训练记录" / EXPERIMENT_NAME
PRETRAIN_PATH = SUBMISSION_DIR / "pretrain_model" / "efficientnet_b0_rwightman-7f5810bc.pth"
PRETRAIN_URL = "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth"
PRETRAIN_SHA256 = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"
