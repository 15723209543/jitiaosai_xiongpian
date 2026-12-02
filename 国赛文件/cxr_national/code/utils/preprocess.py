import cv2
import numpy as np

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize_bgr_to_rgb(img_bgr: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """Resize BGR image to (img_size, img_size) RGB uint8."""
    img = cv2.resize(img_bgr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def normalize_rgb_to_chw(img_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 (H, W, 3) RGB image to normalized float32 (3, H, W) CHW tensor."""
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def preprocess_bgr(img_bgr: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """Deterministic per-image preprocessing matching training and inference."""
    return normalize_rgb_to_chw(resize_bgr_to_rgb(img_bgr, img_size=img_size))


def augment_train_rgb(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast training-only augmentation on uint8 (H, W, 3) RGB images."""
    out = img_rgb
    h, w, _ = out.shape

    # Random horizontal flip
    if rng.random() < 0.5:
        out = out[:, ::-1, :]

    # Random crop and resize (mild scale jitter)
    if rng.random() < 0.7:
        scale = float(rng.uniform(0.88, 1.0))
        ch = max(1, int(h * scale))
        cw = max(1, int(w * scale))
        y0 = int(rng.integers(0, h - ch + 1))
        x0 = int(rng.integers(0, w - cw + 1))
        out = cv2.resize(out[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)

    # Random brightness and contrast jitter
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-15.0, 15.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    else:
        out = out.copy()

    # Random erasing / cutout
    if rng.random() < 0.25:
        eh = int(rng.uniform(0.10, 0.22) * h)
        ew = int(rng.uniform(0.10, 0.22) * w)
        ey = int(rng.integers(0, h - eh + 1))
        ex = int(rng.integers(0, w - ew + 1))
        out[ey:ey + eh, ex:ex + ew, :] = int(rng.integers(0, 256))

    return out
