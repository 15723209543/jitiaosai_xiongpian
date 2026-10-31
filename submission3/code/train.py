"""Train a Swin-T local branch with a frozen ConvNeXt global branch.

Only independent valid Study macro AUC selects checkpoints. Test labels are never read.
"""
import hashlib
import json
import math
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from model import ImageDataset, ImageModel, LocalGlobalModel, create_dataset
from utils import (AsymmetricLoss, CLASS_NUM, DATA_ROOT, NUM_THREADS, NUM_WORKERS,
                   PROJECT_ROOT, SUBMISSION_DIR, TrainingLogger,
                   aggregate_study_probabilities, calculate_metrics, load_records)

RECORD_DIR = PROJECT_ROOT / '项目文档' / '训练记录' / 'submission3'
CNN_PATH = SUBMISSION_DIR / 'model' / 'candidate_convnext_tiny.pth'
SWIN_SOURCE = SUBMISSION_DIR / 'pretrain_model' / 'swin_t-704ceda3.pth'
SWIN_SHA256 = '704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b'
TRIAL_PATH = RECORD_DIR / 'local_global_candidate.pth'
TRIAL_CONFIG = RECORD_DIR / 'local_global_candidate.json'


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def create_model(device, alpha, candidate=False):
    cnn = ImageModel(CLASS_NUM, 0.2, 'convnext_tiny')
    cnn_checkpoint = torch.load(CNN_PATH, map_location='cpu', weights_only=True)
    if cnn_checkpoint.get('architecture') != 'convnext_tiny':
        raise ValueError('ConvNeXt candidate architecture mismatch.')
    cnn.load_state_dict(cnn_checkpoint['state_dict'], strict=True)
    model = LocalGlobalModel(cnn, alpha=alpha)
    if candidate:
        state = torch.load(TRIAL_PATH, map_location='cpu', weights_only=True)
        if state.get('cnn_sha256') != file_hash(CNN_PATH):
            raise ValueError('Candidate uses a different ConvNeXt global branch.')
        model.swin.load_state_dict(state['swin'], strict=True)
        model.local_head.load_state_dict(state['local_head'], strict=True)
        model.alpha = float(state['alpha'])
    else:
        if file_hash(SWIN_SOURCE) != SWIN_SHA256:
            raise ValueError('Official Swin-T weight SHA-256 mismatch.')
        source = torch.load(SWIN_SOURCE, map_location='cpu', weights_only=True)
        source = {key: value for key, value in source.items() if not key.startswith('head.')}
        model.swin.load_state_dict(source, strict=True)
    return model.to(device)


def evaluate(model, dataset, batch_size, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    probabilities, labels, subjects, studies = [], [], [], []
    with torch.inference_mode():
        for x, y, batch_subjects, batch_studies in loader:
            with torch.autocast(device_type='cuda', enabled=device.type == 'cuda' and isinstance(model, LocalGlobalModel)):
                output = model(x.to(device))
            probabilities.append(torch.sigmoid(output.float()).cpu().numpy())
            labels.append(y.numpy())
            subjects.extend(map(str, batch_subjects))
            studies.extend(map(str, batch_studies))
    grouped = aggregate_study_probabilities(subjects, studies,
                                            np.concatenate(probabilities), np.concatenate(labels))
    metrics = calculate_metrics(grouped['labels'], grouped['probabilities'], 0.5)
    return float(metrics['macro_auc']), grouped


def train():
    epochs = int(os.environ.get('CXR_S3_EPOCHS', '1'))
    batch = int(os.environ.get('CXR_S3_BATCH_SIZE', '2'))
    alpha = float(os.environ.get('CXR_S3_ALPHA', '0.3'))
    backbone_lr = float(os.environ.get('CXR_S3_BACKBONE_LR', '1e-6'))
    head_lr = float(os.environ.get('CXR_S3_HEAD_LR', '1e-4'))
    init_mode = os.environ.get('CXR_S3_INIT', 'resume').lower()
    fraction = float(os.environ.get('CXR_GPU_MEMORY_FRACTION', '0.40'))
    min_free = int(os.environ.get('CXR_MIN_FREE_GPU_MB', '5000'))
    if epochs < 1 or batch < 2 or not 0 < fraction <= 1 or min(backbone_lr, head_lr) <= 0 or init_mode not in {'resume','imagenet'}:
        raise ValueError('Invalid submission3 training parameters.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for submission3 training.')
    device = torch.device('cuda:0')
    free = torch.cuda.mem_get_info(device)[0] // (1024 * 1024)
    print(f'Free GPU memory: {free} MiB; required: {min_free} MiB', flush=True)
    if free < min_free:
        raise RuntimeError('GPU free memory is below the safety threshold.')
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.set_num_threads(NUM_THREADS)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    training, validation = create_dataset(DATA_ROOT/'train.csv', DATA_ROOT/'valid.csv',
                                          DATA_ROOT/'train', DATA_ROOT/'valid',
                                          image_size=384, augment=True)
    if len(training) % batch == 1:
        raise ValueError('Batch size would leave a one-image final batch.')
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    logger = TrainingLogger(RECORD_DIR)
    logger.write(f'Swin-T local + frozen ConvNeXt global: train={len(training)} images; valid={len(validation)} images; epochs={epochs}; batch={batch}; alpha={alpha}; GPU cap={fraction:.0%}')
    logger.write(f'Learning rates: Swin last stage={backbone_lr}; local head={head_lr}')
    resume = init_mode == 'resume' and TRIAL_PATH.is_file() and TRIAL_CONFIG.is_file()
    prior = json.loads(TRIAL_CONFIG.read_text(encoding='utf-8')) if resume else None
    if prior is not None and float(prior['alpha']) != alpha:
        raise ValueError('Change CXR_S3_INIT to imagenet when changing alpha.')
    model = create_model(device, alpha, candidate=resume)
    parameters = [
        {'params': [p for p in model.swin.parameters() if p.requires_grad], 'lr': backbone_lr},
        {'params': model.local_head.parameters(), 'lr': head_lr},
    ]
    optimizer = AdamW(parameters, weight_decay=1e-4)
    criterion = AsymmetricLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    loader = DataLoader(training, batch_size=batch, shuffle=True, num_workers=NUM_WORKERS,
                        persistent_workers=NUM_WORKERS > 0, pin_memory=True,
                        generator=torch.Generator().manual_seed(0))
    best_auc = float(prior['best_macro_auc']) if prior else float('-inf')
    previous_epoch = int(prior['best_epoch']) if prior else 0
    logger.write(f'Initialization={"previous candidate" if resume else "official ImageNet Swin-T"}; prior best AUC={best_auc:.8f}')
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.time()
        seen, loss_sum = 0, 0.0
        for x, y, _subjects, _studies in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss.')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            seen += len(y)
            loss_sum += float(loss.item()) * len(y)
            if seen % 1000 < batch:
                logger.write(f'epoch {epoch}/{epochs}: {seen}/{len(training)} images; loss={loss_sum/seen:.5f}')
        auc, _ = evaluate(model, validation, batch, device)
        logger.write(f'epoch {epoch}/{epochs}: train loss={loss_sum/seen:.6f}; independent valid Study macro AUC={auc:.8f}; seconds={time.time()-started:.0f}')
        if math.isfinite(auc) and auc > best_auc:
            best_auc = auc
            payload = {'swin': {k: v.detach().cpu() for k,v in model.swin.state_dict().items()},
                       'local_head': {k: v.detach().cpu() for k,v in model.local_head.state_dict().items()},
                       'alpha': alpha, 'cnn_sha256': file_hash(CNN_PATH)}
            temporary = TRIAL_PATH.with_suffix('.pth.tmp')
            torch.save(payload, temporary)
            temporary.replace(TRIAL_PATH)
            config = {'architecture': 'swin_t_local_convnext_tiny_global',
                      'input_size': 384, 'swin_input_size': 224, 'alpha': alpha,
                      'best_epoch': previous_epoch + epoch, 'best_macro_auc': auc,
                      'cnn_sha256': payload['cnn_sha256'], 'swin_pretrain_sha256': SWIN_SHA256,
                      'selection_metric': 'independent_valid_study_macro_auc',
                      'saved_at': datetime.now().astimezone().isoformat(timespec='seconds')}
            TRIAL_CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
            logger.write('Saved new local-global candidate outside the official submission package.')
    logger.write(f'Finished; best local-global Study macro AUC={best_auc:.8f}.')


def finalize():
    """Enable the new branch only if it improves the existing independent-valid AUC."""
    from predict import predict
    if not TRIAL_PATH.is_file() or not TRIAL_CONFIG.is_file():
        raise FileNotFoundError('Train the local-global candidate before finalizing.')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        free = torch.cuda.mem_get_info(device)[0] // (1024 * 1024)
        if free < int(os.environ.get('CXR_MIN_FREE_GPU_MB', '5000')):
            raise RuntimeError('GPU free memory is below the safety threshold.')
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CXR_GPU_MEMORY_FRACTION', '0.40')), device)
    torch.set_num_threads(NUM_THREADS)
    records = load_records(DATA_ROOT/'valid.csv', DATA_ROOT/'valid', labeled=True)
    names = ('efficientnet_b3', 'convnext_tiny', 'densenet121')
    config = json.loads((SUBMISSION_DIR/'model'/'three_model_config.json').read_text(encoding='utf-8'))
    grouped_by_name = {}
    for name in names:
        checkpoint = torch.load(SUBMISSION_DIR/'model'/config['checkpoint_files'][name], map_location='cpu', weights_only=True)
        if checkpoint.get('architecture') != name:
            raise ValueError(f'Baseline checkpoint architecture mismatch: {name}')
        branch = ImageModel(CLASS_NUM, 0.2, name)
        branch.load_state_dict(checkpoint['state_dict'], strict=True)
        branch.to(device).eval()
        size = int(config['image_sizes'][name])
        dataset = ImageDataset(records, image_size=size, labeled=True)
        _, grouped = evaluate(branch, dataset, 2, device)
        grouped_by_name[name] = grouped
        print(f'Validated {name}', flush=True)
        del branch, checkpoint
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    prior = grouped_by_name[names[0]]
    for name in names[1:]:
        item = grouped_by_name[name]
        if item['subject_ids'] != prior['subject_ids'] or item['study_ids'] != prior['study_ids'] or not np.array_equal(item['labels'], prior['labels']):
            raise ValueError('Independent valid Study alignment mismatch.')
    baseline_probs = sum(float(config['blend_weights'][name]) * grouped_by_name[name]['probabilities'] for name in names)
    baseline_auc = float(calculate_metrics(prior['labels'], baseline_probs, 0.5)['macro_auc'])
    local_cfg = json.loads(TRIAL_CONFIG.read_text(encoding='utf-8'))
    local_model = create_model(device, float(local_cfg['alpha']), candidate=True)
    _, local = evaluate(local_model, ImageDataset(records, image_size=384, labeled=True), 2, device)
    if local['subject_ids'] != prior['subject_ids'] or local['study_ids'] != prior['study_ids'] or not np.array_equal(local['labels'], prior['labels']):
        raise ValueError('Local-global valid Study alignment mismatch.')
    del local_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    choices = [float(item) for item in os.environ.get('CXR_S3_BLEND_WEIGHTS', '0.1,0.2,0.3,0.4').split(',')]
    if not choices or any(not 0 < item < 1 for item in choices):
        raise ValueError('CXR_S3_BLEND_WEIGHTS must contain values in (0,1).')
    outcomes = [(float(calculate_metrics(prior['labels'], (1-w)*baseline_probs+w*local['probabilities'], 0.5)['macro_auc']),w) for w in choices]
    best_auc, selected = max(outcomes)
    original_auc = float(config['best_macro_auc'])
    selected_config = SUBMISSION_DIR/'model'/'local_global_config.json'
    previous_auc = float(json.loads(selected_config.read_text(encoding='utf-8'))['best_macro_auc']) if selected_config.is_file() else original_auc
    print(f'Original AUC={original_auc:.8f}; recomputed baseline={baseline_auc:.8f}; best local fusion={best_auc:.8f} at weight={selected:.2f}', flush=True)
    if abs(baseline_auc-original_auc) > 1e-4:
        raise ValueError('Stored and recomputed baseline AUC disagree.')
    if not math.isfinite(best_auc) or best_auc <= max(original_auc, previous_auc):
        print('Independent valid AUC did not improve beyond the current selected CSV; keeping it unchanged.', flush=True)
        return best_auc
    selected_path = SUBMISSION_DIR/'model'/'local_global_candidate.pth'
    prior_model = RECORD_DIR/'local_global_prior.pth'
    prior_config = RECORD_DIR/'local_global_prior.json'
    if selected_path.is_file() != selected_config.is_file():
        raise FileNotFoundError('Existing local-global model and config must either both exist or both be absent.')
    had_previous = selected_path.is_file()
    if had_previous:
        shutil.copy2(selected_path, prior_model)
        shutil.copy2(selected_config, prior_config)
    temporary = selected_path.with_suffix('.pth.tmp')
    temporary.write_bytes(TRIAL_PATH.read_bytes())
    temporary.replace(selected_path)
    all_names = (*names, 'local_global')
    fusion = {
        'architectures': list(all_names),
        'image_sizes': {**config['image_sizes'], 'local_global':384},
        'blend_weights': {**{name:(1-selected)*float(config['blend_weights'][name]) for name in names}, 'local_global':selected},
        'category_ids': config['category_ids'], 'label_names': config['label_names'],
        'submission_columns': config['submission_columns'], 'threshold':0.5,
        'best_macro_auc':best_auc, 'baseline_macro_auc':original_auc,
        'selection_metric':'independent_valid_study_macro_auc',
        'saved_at':datetime.now().astimezone().isoformat(timespec='seconds'),
    }
    selected_config.write_text(json.dumps(fusion, ensure_ascii=False, indent=2), encoding='utf-8')
    trial_csv = RECORD_DIR/'submission3_trial.csv'
    try:
        result = predict(output_csv=trial_csv, device=device)
        if result['row_count'] != 14140 or result['study_count'] != 1414:
            raise ValueError('Unexpected competition CSV dimensions.')
        trial_csv.replace(SUBMISSION_DIR/'submission.csv')
    except Exception:
        if had_previous:
            shutil.copy2(prior_model, selected_path)
            shutil.copy2(prior_config, selected_config)
        else:
            selected_config.unlink(missing_ok=True)
            selected_path.unlink(missing_ok=True)
        raise
    finally:
        prior_model.unlink(missing_ok=True)
        prior_config.unlink(missing_ok=True)
    print(f'Promoted local-global fusion with AUC={best_auc:.8f}; CSV={SUBMISSION_DIR/"submission.csv"}', flush=True)
    return best_auc


if __name__ == '__main__':
    finalize() if os.environ.get('CXR_S3_ACTION', 'train').lower() == 'finalize' else train()
