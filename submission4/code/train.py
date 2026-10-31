"""Train submission4 only on official train; select by independent valid Study AUC."""
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import StudyDataset, StudyModel, collate_studies, pool_logits
from utils import AsymmetricLoss, calculate_metrics, load_records, parse_gpu_memory_fraction, parse_min_free_gpu_mb

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parent
DATA = Path(os.environ.get('CXR_DATA_ROOT', str(ROOT / 'cxr_first')))
SOURCE = PACKAGE / 'pretrain_model' / 'convnext_tiny_cxr_source.pth'
MODEL = PACKAGE / 'model' / 'best_study_query.pth'
CONFIG = PACKAGE / 'model' / 'study_query_config.json'
IMAGE_SIZE = int(os.environ.get('CXR_S4_IMAGE_SIZE', '320'))
EPOCHS = int(os.environ.get('CXR_S4_EPOCHS', '4'))
BATCH = int(os.environ.get('CXR_S4_STUDY_BATCH', '2'))
WORKERS = int(os.environ.get('CXR_NUM_WORKERS', '2'))
SEED = int(os.environ.get('CXR_S4_SEED', '42'))


def verify_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError('submission4 training requires CUDA.')
    free, _ = torch.cuda.mem_get_info()
    minimum = parse_min_free_gpu_mb(os.environ.get('CXR_MIN_FREE_GPU_MB', '5000'))
    if free < minimum * 1024**2:
        raise RuntimeError(f'Free CUDA memory {free // 1024**2} MiB < {minimum} MiB.')
    fraction = parse_gpu_memory_fraction(os.environ.get('CXR_GPU_MEMORY_FRACTION', '0.40'))
    if fraction is not None:
        torch.cuda.set_per_process_memory_fraction(fraction)
    print(f'GPU free={free // 1024**2} MiB; fraction={fraction}', flush=True)
    return torch.device('cuda')


def evaluate(model, loader, device):
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for x, y, _, _, index in loader:
            x, index = x.to(device), index.to(device)
            logits = pool_logits(model(x), index, len(y))
            probabilities.append(torch.sigmoid(logits).float().cpu().numpy())
            labels.append(y.numpy())
    return calculate_metrics(np.concatenate(labels), np.concatenate(probabilities))['macro_auc']


def main():
    if EPOCHS < 1 or BATCH < 1 or IMAGE_SIZE < 224:
        raise ValueError('Invalid training epochs, study batch or image size.')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = verify_gpu()
    train_records = load_records(DATA / 'train.csv', DATA / 'train', labeled=True)
    valid_records = load_records(DATA / 'valid.csv', DATA / 'valid', labeled=True)
    training = StudyDataset(train_records, IMAGE_SIZE, train=True)
    validation = StudyDataset(valid_records, IMAGE_SIZE)
    print(f'submission4 split: train={len(training)} Study/{len(train_records)} images, '
          f'valid={len(validation)} Study/{len(valid_records)} images; '
          f'epochs={EPOCHS}, study_batch={BATCH}, max_train_views=2', flush=True)
    train_loader = DataLoader(training, batch_size=BATCH, shuffle=True, num_workers=WORKERS,
                              collate_fn=collate_studies, pin_memory=True)
    valid_loader = DataLoader(validation, batch_size=1, shuffle=False, num_workers=WORKERS,
                              collate_fn=collate_studies, pin_memory=True)
    model = StudyModel()
    if not SOURCE.is_file() or SOURCE.stat().st_size < 1_000_000:
        raise FileNotFoundError('Missing real source ConvNeXt checkpoint.')
    model.initialize_from_cxr(SOURCE)
    for parameter in list(model.base_norm.parameters()) + list(model.base_head.parameters()):
        parameter.requires_grad = False
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.features[-1].parameters():
        parameter.requires_grad = True
    model.to(device)
    optimizer = torch.optim.AdamW([
        {'params': model.features[-1].parameters(), 'lr': float(os.environ.get('CXR_S4_BACKBONE_LR', '1e-6'))},
        {'params': list(model.project.parameters()) + [model.queries, model.class_weight, model.class_bias]
                   + list(model.attention.parameters()) + list(model.norm.parameters()),
         'lr': float(os.environ.get('CXR_S4_HEAD_LR', '1e-4'))}], weight_decay=1e-4)
    criterion = AsymmetricLoss()
    scaler = torch.amp.GradScaler('cuda')
    best = -math.inf
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        started = time.time()
        total, seen = 0.0, 0
        for x, y, _, _, index in train_loader:
            x, y, index = x.to(device), y.to(device), index.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = pool_logits(model(x), index, len(y))
                loss = criterion(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss.')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            total += loss.item() * len(y); seen += len(y)
            if seen % 1000 < len(y):
                print(f'epoch {epoch}/{EPOCHS}: {seen}/{len(training)} Study, loss={total/seen:.5f}', flush=True)
        auc = evaluate(model, valid_loader, device)
        print(f'epoch {epoch}/{EPOCHS}: loss={total/seen:.6f}, valid Study macro AUC={auc:.8f}, '
              f'seconds={time.time()-started:.0f}', flush=True)
        if math.isfinite(auc) and auc > best:
            best = auc
            temporary = MODEL.with_suffix('.pth.tmp')
            state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            torch.save({'architecture': 'convnext_tiny_study_queries', 'state_dict': state}, temporary)
            temporary.replace(MODEL)
            config = {'architecture': 'convnext_tiny_study_queries', 'image_size': IMAGE_SIZE,
                      'study_pool': 'mean_logits', 'max_train_views': 2,
                      'best_macro_auc': best, 'best_epoch': epoch,
                      'selection_metric': 'independent_valid_study_macro_auc',
                      'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                      'seed': SEED, 'saved_at': datetime.now().astimezone().isoformat(timespec='seconds')}
            CONFIG.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
            print(f'Saved {MODEL} with AUC={best:.8f}', flush=True)
    print(f'Finished; best independent valid Study macro AUC={best:.8f}', flush=True)


if __name__ == '__main__':
    main()
