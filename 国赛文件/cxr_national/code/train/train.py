import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from model import CXRNet
from utils.metrics import compute_study_metrics, search_best_gate
from utils.preprocess import IMG_SIZE, augment_train_rgb, normalize_rgb_to_chw, resize_bgr_to_rgb


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_labels(label_str: str, num_classes: int = 10) -> np.ndarray:
    vec = np.zeros(num_classes, dtype=np.float32)
    for part in str(label_str).split(";"):
        part = part.strip()
        if part.isdigit():
            c = int(part)
            if 1 <= c <= num_classes:
                vec[c - 1] = 1.0
    return vec


def load_split_metadata(data_roots, split: str) -> pd.DataFrame:
    frames = []
    for root in data_roots:
        root_path = Path(root)
        csv_path = root_path / f"{split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing CSV: {csv_path}")
        df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
        df["image_path"] = [
            str(root_path / split / str(r["Subject_id"]).strip() / str(r["Study_id"]).strip() / f"{Path(str(r['Dicom_id']).strip()).stem}.jpg")
            for _, r in df.iterrows()
        ]
        df["source_root"] = root_path.name
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    return merged


def select_stratified_train_studies(df: pd.DataFrame, max_images: int, seed: int) -> pd.DataFrame:
    if max_images <= 0 or len(df) <= max_images:
        return df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    study_groups = list(df.groupby("Study_id", sort=False))
    rare_studies = []
    other_studies = []
    for sid, g in study_groups:
        lbls = parse_labels(g["Predict_class"].iloc[0])
        # Prioritize keeping studies containing rare classes 1..4
        if lbls[:4].sum() > 0:
            rare_studies.append((sid, g))
        else:
            other_studies.append((sid, g))

    rng.shuffle(other_studies)
    selected_frames = [g for _, g in rare_studies]
    cur_count = sum(len(g) for g in selected_frames)

    for _, g in other_studies:
        if cur_count >= max_images:
            break
        selected_frames.append(g)
        cur_count += len(g)

    sub = pd.concat(selected_frames, ignore_index=True)
    return sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def decode_one_image(path: str, img_size: int = IMG_SIZE, reduced: bool = True) -> np.ndarray:
    buf = np.fromfile(path, dtype=np.uint8)
    flag = cv2.IMREAD_REDUCED_COLOR_4 if reduced else cv2.IMREAD_COLOR
    img = cv2.imdecode(buf, flag)
    if img is None:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    return resize_bgr_to_rgb(img, img_size=img_size)


def preload_images(paths, img_size: int = IMG_SIZE, reduced: bool = True, workers: int = 16):
    n = len(paths)
    arr = np.empty((n, img_size, img_size, 3), dtype=np.uint8)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(decode_one_image, p, img_size, reduced) for p in paths]
        for i, fut in enumerate(futures):
            arr[i] = fut.result()
            if (i + 1) % 3000 == 0 or (i + 1) == n:
                print(f"[preload] {i + 1}/{n} images decoded ({time.time() - t0:.1f}s)", flush=True)
    return arr


class InMemoryCXRDataset(Dataset):
    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray, is_train: bool, seed: int = 2026):
        self.images = images_uint8
        self.labels = labels
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.is_train:
            img = augment_train_rgb(img, self.rng)
        x = normalize_rgb_to_chw(img)
        return torch.from_numpy(x), torch.from_numpy(self.labels[idx])


def evaluate(model: nn.Module, valid_loader: DataLoader, valid_df: pd.DataFrame, device: torch.device, gate: float = 0.5):
    model.eval()
    all_probs = []
    with torch.inference_mode():
        for xb, _ in valid_loader:
            logits = model(xb.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
    img_probs = np.concatenate(all_probs, axis=0)

    study_order = []
    study_indices = {}
    for i, sid in enumerate(valid_df["Study_id"].astype(str).str.strip()):
        if sid not in study_indices:
            study_order.append(sid)
            study_indices[sid] = []
        study_indices[sid].append(i)

    y_true_study = np.zeros((len(study_order), 10), dtype=np.float32)
    y_prob_study = np.zeros((len(study_order), 10), dtype=np.float32)
    for s_idx, sid in enumerate(study_order):
        idxs = study_indices[sid]
        y_prob_study[s_idx] = img_probs[idxs].mean(axis=0)
        y_true_study[s_idx] = parse_labels(valid_df["Predict_class"].iloc[idxs[0]])

    metrics = compute_study_metrics(y_true_study, y_prob_study, gate=gate)
    return metrics, y_true_study, y_prob_study


def main():
    parser = argparse.ArgumentParser(description="Train lightweight CXR multi-label CNN")
    parser.add_argument("--data_roots", nargs="+", default=["cxr_first", "人工智能_决赛"])
    parser.add_argument("--out_dir", type=str, default="cxr_national")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_train_images", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_threads", type=int, default=14)
    parser.add_argument("--no_pretrained", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    model_dir = out_dir / "model"
    log_dir = out_dir / "train_logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[init] device={device}, threads={args.num_threads}, epochs={args.epochs}, max_train_images={args.max_train_images}", flush=True)

    train_df_full = load_split_metadata(args.data_roots, "train")
    valid_df = load_split_metadata(args.data_roots, "valid")
    train_df = select_stratified_train_studies(train_df_full, args.max_train_images, args.seed)

    print(f"[data] train_full={len(train_df_full)}, train_selected={len(train_df)} ({train_df['Study_id'].nunique()} studies), "
          f"valid={len(valid_df)} ({valid_df['Study_id'].nunique()} studies)", flush=True)

    train_labels = np.stack([parse_labels(s) for s in train_df["Predict_class"]])
    valid_labels = np.stack([parse_labels(s) for s in valid_df["Predict_class"]])

    # Compute mild clipped pos_weight purely from training labels
    pos_counts = train_labels.sum(axis=0)
    neg_counts = len(train_labels) - pos_counts
    pos_weight = np.sqrt(np.maximum(neg_counts, 1.0) / np.maximum(pos_counts, 1.0))
    pos_weight = np.clip(pos_weight, 1.0, 4.0).astype(np.float32)
    print(f"[data] pos_weight={np.round(pos_weight, 2).tolist()}", flush=True)

    train_imgs = preload_images(train_df["image_path"].tolist(), img_size=IMG_SIZE, reduced=True, workers=16)
    valid_imgs = preload_images(valid_df["image_path"].tolist(), img_size=IMG_SIZE, reduced=False, workers=16)

    train_ds = InMemoryCXRDataset(train_imgs, train_labels, is_train=True, seed=args.seed)
    valid_ds = InMemoryCXRDataset(valid_imgs, valid_labels, is_train=False, seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    valid_loader = DataLoader(valid_ds, batch_size=128, shuffle=False, num_workers=0)

    model = CXRNet(num_classes=10, pretrained=not args.no_pretrained, dropout=0.2).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pos_weight).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs * len(train_loader)), eta_min=1e-5)

    best_score = -1.0
    best_path = model_dir / "best_model.pth"
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        n_batches = len(train_loader)
        for step, (xb, yb) in enumerate(train_loader, 1):
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            if step % 50 == 0 or step == n_batches:
                elapsed = time.time() - t0
                print(f"[epoch {epoch}/{args.epochs}] step {step}/{n_batches} loss={running_loss/step:.4f} ({elapsed:.1f}s)", flush=True)

        val_metrics, _, _ = evaluate(model, valid_loader, valid_df, device, gate=0.5)
        ep_time = time.time() - t0
        print(
            f"[valid epoch {epoch}] main_score={val_metrics['main_score']:.4f} "
            f"(macro_auc={val_metrics['macro_auc']:.4f}, macro_pr_auc={val_metrics['macro_pr_auc']:.4f}, "
            f"weighted_f1@0.5={val_metrics['support_weighted_f1']:.4f}) time={ep_time:.1f}s",
            flush=True,
        )
        history.append({
            "epoch": epoch,
            "train_loss": running_loss / max(1, n_batches),
            "main_score": val_metrics["main_score"],
            "macro_auc": val_metrics["macro_auc"],
            "macro_pr_auc": val_metrics["macro_pr_auc"],
            "support_weighted_f1_0.5": val_metrics["support_weighted_f1"],
            "epoch_sec": round(ep_time, 1),
        })
        if val_metrics["main_score"] > best_score:
            best_score = val_metrics["main_score"]
            torch.save(model.state_dict(), best_path)
            print(f"[save] New best model saved to {best_path} (main_score={best_score:.4f})", flush=True)

    # Final evaluation on best checkpoint + search optimal gate solely on valid set
    state = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    _, y_true_val, y_prob_val = evaluate(model, valid_loader, valid_df, device, gate=0.5)
    best_gate, best_f1 = search_best_gate(y_true_val, y_prob_val)
    final_metrics = compute_study_metrics(y_true_val, y_prob_val, gate=best_gate)

    print(
        f"[final] best_main_score={final_metrics['main_score']:.4f}, "
        f"macro_auc={final_metrics['macro_auc']:.4f}, macro_pr_auc={final_metrics['macro_pr_auc']:.4f}, "
        f"best_gate={best_gate:.2f}, weighted_f1={final_metrics['support_weighted_f1']:.4f}",
        flush=True,
    )

    config_out = {
        "backbone": "torchvision.models.mobilenet_v3_small",
        "pretrained_weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1" if not args.no_pretrained else "None",
        "img_size": IMG_SIZE,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_train_images": args.max_train_images,
        "actual_train_images": len(train_df),
        "actual_train_studies": int(train_df["Study_id"].nunique()),
        "valid_images": len(valid_df),
        "valid_studies": int(valid_df["Study_id"].nunique()),
        "seed": args.seed,
        "pos_weight": pos_weight.tolist(),
        "best_gate": best_gate,
    }
    (log_dir / "train_config.json").write_text(json.dumps(config_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (log_dir / "train_metrics.json").write_text(
        json.dumps({"history": history, "final_valid_metrics": final_metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
