import json
import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model import ImageDataset, ImageModel, LocalGlobalModel
from utils import ProgressReporter, aggregate_study_probabilities, calculate_metrics, load_records, write_submission_csv, is_lfs_pointer
from utils import (DATA_ROOT, MODEL_PATH, CONFIG_PATH, OUTPUT_CSV, NUM_WORKERS, SUBMISSION_DIR,
                      LEGACY_MODEL_PATH, LEGACY_CONFIG_PATH)

TEST_CSV = DATA_ROOT / 'test.csv'
TEST_IMAGE_DIR = DATA_ROOT / 'test'


def evaluate_models(models, valid_dataset, batch_size=16, device=None, threshold=0.5, output=print, num_workers=NUM_WORKERS):
    """来源：单模型 evaluate 的验证流程复用；两网络共用图片读取，分别统计 Study 级指标。"""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataloader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=device.type == 'cuda')
    if set(models) not in ({'resnet18', 'efficientnet_b0'},
                           {'densenet121', 'efficientnet_b0'}):
        raise ValueError('验证必须包含模型 A（ResNet18 或 DenseNet121）和 EfficientNet-B0。')
    first_name = next(name for name in models if name != 'efficientnet_b0')
    for model in models.values():
        model.to(device).eval()
    criterion = nn.BCEWithLogitsLoss()
    predictions = {name: [] for name in models}
    losses = {name: 0.0 for name in models}
    correct = {name: 0 for name in models}  # 修改：进度中实时显示已完成图片的十标签准确率。
    subject_ids, study_ids, labels = [], [], []
    completed = 0
    reporter = ProgressReporter('双模型验证（图片）', len(valid_dataset), output=output,
                                initial_detail='A acc=待计算, B acc=待计算').start()
    try:
        with torch.inference_mode():
            for x, y, batch_subjects, batch_studies in dataloader:
                x = x.to(device, non_blocking=device.type == 'cuda')
                y = y.to(device, non_blocking=device.type == 'cuda')
                for name, model in models.items():
                    logits = model(x)
                    losses[name] += criterion(logits, y).item() * len(y)
                    probabilities = torch.sigmoid(logits)
                    correct[name] += ((probabilities >= threshold) == (y >= 0.5)).sum().item()
                    predictions[name].append(probabilities.cpu().numpy())
                labels.append(y.cpu().numpy())
                subject_ids.extend(map(str, batch_subjects))
                study_ids.extend(map(str, batch_studies))
                completed += len(y)
                reporter.update(completed, 'A loss=%.5f, acc=%.5f | B loss=%.5f, acc=%.5f（图片级累计）' %
                                (losses[first_name] / completed, correct[first_name] / (completed * y.shape[1]),
                                 losses['efficientnet_b0'] / completed,
                                 correct['efficientnet_b0'] / (completed * y.shape[1])))
    finally:
        reporter.stop()
    if not labels:
        raise ValueError('验证集中没有可预测的图片。')
    image_labels = np.concatenate(labels, axis=0)
    results, studies = {}, None
    for name in models:
        aggregated = aggregate_study_probabilities(
            subject_ids, study_ids, np.concatenate(predictions[name], axis=0), image_labels)
        if studies is None:
            studies = {key: aggregated[key] for key in ('subject_ids', 'study_ids', 'labels')}
            studies['probabilities'] = {}
        elif (studies['subject_ids'] != aggregated['subject_ids'] or
              studies['study_ids'] != aggregated['study_ids'] or
              not np.array_equal(studies['labels'], aggregated['labels'])):
            raise ValueError('两个模型的 Study 顺序或验证标签不一致。')
        studies['probabilities'][name] = aggregated['probabilities']
        results[name] = calculate_metrics(aggregated['labels'], aggregated['probabilities'], threshold)
        results[name]['loss'] = losses[name] / completed
        results[name]['study_count'] = len(aggregated['study_ids'])
    return results, studies


def validate_dual_checkpoint(checkpoint):
    """来源：本项目自行编写；禁止缺失或格式错误的双模型权重生成比赛答案。"""
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get('models'), Mapping):
        raise ValueError('双模型参数文件缺少 models。')
    if set(checkpoint['models']) not in ({'resnet18', 'efficientnet_b0'},
                                          {'densenet121', 'efficientnet_b0'}):
        raise ValueError('双模型参数必须包含 resnet18/densenet121 之一及 efficientnet_b0。')
    if any(not isinstance(state, Mapping) or not state for state in checkpoint['models'].values()):
        raise ValueError('双模型参数不能为空。')
    try:
        weight = float(checkpoint['blend_weight'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('双模型参数缺少有效的融合权重。') from error
    if not np.isfinite(weight) or not 0 < weight < 1:
        raise ValueError('双模型融合权重必须在 (0,1) 内。')
    return weight


def load_predictor(model_path=MODEL_PATH, config_path=CONFIG_PATH, device=None,
                   legacy_model_path=LEGACY_MODEL_PATH, legacy_config_path=LEGACY_CONFIG_PATH):
    """来源：原预测模型加载流程复用；双模型缺席时读取已训练的旧单模型。"""
    ensemble_config_path = SUBMISSION_DIR / 'model' / 'three_model_config.json'
    if ensemble_config_path.is_file():
        with ensemble_config_path.open('r', encoding='utf-8') as file:
            config = json.load(file)
        names = ('efficientnet_b3', 'convnext_tiny', 'densenet121')
        if (tuple(config.get('architectures', ())) != names or
                config.get('category_ids') != list(range(1, 11)) or
                config.get('submission_columns') != ['Subject_id', 'Study_id', 'Predict_class', 'Probability']):
            raise ValueError('三模型配置与比赛输出格式不一致。')
        device = torch.device(device) if device is not None else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        models = {}
        for name in names:
            path = SUBMISSION_DIR / 'model' / config['checkpoint_files'][name]
            if not path.is_file() or is_lfs_pointer(path):
                raise FileNotFoundError('三模型权重缺失: %s' % path)
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if checkpoint.get('architecture') != name:
                raise ValueError('三模型权重名称不一致: %s' % name)
            model = ImageModel(10, float(config.get('dropout', 0.2)), name)
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            models[name] = model.to(device).eval()
        local_config_path = SUBMISSION_DIR / 'model' / 'local_global_config.json'
        if local_config_path.is_file():
            with local_config_path.open('r', encoding='utf-8') as file:
                fusion = json.load(file)
            expected_names = (*names, 'local_global')
            if tuple(fusion.get('architectures', ())) != expected_names:
                raise ValueError('四模型配置的分支顺序不一致。')
            checkpoint_path = SUBMISSION_DIR / 'model' / 'local_global_candidate.pth'
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
            cnn_path = SUBMISSION_DIR / 'model' / config['checkpoint_files']['convnext_tiny']
            if hashlib.sha256(cnn_path.read_bytes()).hexdigest() != checkpoint.get('cnn_sha256'):
                raise ValueError('局部全局模型与 ConvNeXt 全局分支不匹配。')
            local_model = LocalGlobalModel(models['convnext_tiny'], alpha=float(checkpoint['alpha']))
            local_model.swin.load_state_dict(checkpoint['swin'], strict=True)
            local_model.local_head.load_state_dict(checkpoint['local_head'], strict=True)
            models['local_global'] = local_model.to(device).eval()
            config = fusion
        return {'models': models, 'config': config,
                'blend_weight': 1.0, 'device': device}
    model_path, config_path = Path(model_path), Path(config_path)
    has_dual_model, has_dual_config = model_path.is_file(), config_path.is_file()
    if has_dual_model != has_dual_config:
        raise FileNotFoundError('双模型参数与配置只有一个存在，拒绝混用: %s, %s' %
                                (model_path, config_path))
    use_dual = has_dual_model
    if not use_dual:
        model_path, config_path = Path(legacy_model_path), Path(legacy_config_path)
        if not model_path.is_file() or not config_path.is_file():
            raise FileNotFoundError('双模型尚未训练，且旧单模型参数或配置不存在: %s, %s' %
                                    (model_path, config_path))
    with config_path.open('r', encoding='utf-8') as file:
        config = json.load(file)
    names = tuple(config.get('architectures') or ())
    category_ids = list(config.get('category_ids') or [])
    expected_columns = ['Subject_id', 'Study_id', 'Predict_class', 'Probability']
    if (len(config.get('label_names') or []) != 10 or
            category_ids != list(range(1, 11)) or
            config.get('submission_columns') != expected_columns or
            config.get('checkpoint_file') != model_path.name):
        raise ValueError('模型配置的标签顺序、参数文件名或2026提交字段不一致。')

    device = torch.device(device) if device is not None else torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    if not use_dual:
        if is_lfs_pointer(model_path):
            raise FileNotFoundError('旧单模型文件只是 Git LFS 指针。请先训练生成双模型，或下载实际旧模型权重: %s' % model_path)
        if config.get('architecture') != 'resnet18' or config.get('stem') not in {'standard', 'small'}:
            raise ValueError('旧单模型配置不是可用的 ResNet18。')
        model = ImageModel(10, float(config.get('dropout', 0.2)), 'resnet18',
                           config['stem'])
        model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True), strict=True)
        model.to(device).eval()
        return {'models': {'resnet18': model}, 'config': config,
                'blend_weight': 1.0, 'device': device}

    if names not in (('resnet18', 'efficientnet_b0'),
                     ('densenet121', 'efficientnet_b0')):
        raise ValueError('双模型配置的网络结构不一致。')

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    blend_weight = validate_dual_checkpoint(checkpoint)
    if set(checkpoint['models']) != set(names):
        raise ValueError('双模型参数和配置的网络名称不一致。')
    if abs(blend_weight - float(config.get('blend_weight', -1))) > 1e-6:
        raise ValueError('双模型参数与配置的融合权重不一致。')
    models = {
        names[0]: ImageModel(10, float(config.get('dropout', 0.2)), names[0],
                               config.get('stem', 'standard'),
                               input_normalization=config.get('input_normalization', {}).get(names[0], 'legacy')),
        'efficientnet_b0': ImageModel(10, float(config.get('dropout', 0.2)),
                                      'efficientnet_b0', 'standard'),
    }
    for name in names:
        models[name].load_state_dict(checkpoint['models'][name], strict=True)
        models[name].to(device).eval()
    del checkpoint

    return {'models': models, 'config': config, 'blend_weight': blend_weight,
            'device': device}


def predict_study(records, predictor):
    """来源：原逐图预测与 Study 概率平均逻辑复用；比赛耗时与正式预测共用此函数。"""
    if not records:
        raise ValueError('Study 中没有图片。')
    device = predictor['device']
    names = tuple(predictor['models'])
    if len(names) >= 3:
        outputs = []
        for name in names:
            size = int(predictor['config']['image_sizes'][name])
            dataset = ImageDataset(records, image_size=size, labeled=False)
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
            image_probabilities = []
            with torch.inference_mode():
                for x, _batch_subjects, _batch_studies in loader:
                    logits = predictor['models'][name](x.to(device))
                    image_probabilities.append(torch.sigmoid(logits).cpu().numpy())
            outputs.append(np.concatenate(image_probabilities).mean(axis=0))
        weights = predictor['config']['blend_weights']
        return records[0]['subject_id'], records[0]['study_id'], sum(
            float(weights[name]) * output for name, output in zip(names, outputs))
    dataset = ImageDataset(records, image_size=int(predictor['config']['image_size']), labeled=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                            pin_memory=device.type == 'cuda')
    predictions = {name: [] for name in names}
    subject_ids, study_ids = [], []
    with torch.inference_mode():
        for x, batch_subjects, batch_studies in dataloader:
            x = x.to(device, non_blocking=device.type == 'cuda')
            for name in names:
                logits = predictor['models'][name](x)
                predictions[name].append(torch.sigmoid(logits).cpu().numpy())
            subject_ids.extend(map(str, batch_subjects))
            study_ids.extend(map(str, batch_studies))
    study_outputs = {
        name: aggregate_study_probabilities(
            subject_ids, study_ids, np.concatenate(predictions[name], axis=0))
        for name in names
    }
    a = study_outputs[names[0]]
    if len(a['study_ids']) != 1:
        raise ValueError('单次推理必须仅包含一个相同的 Study。')
    probabilities = a['probabilities']
    if len(names) == 2:
        b = study_outputs[names[1]]
        if a['subject_ids'] != b['subject_ids'] or a['study_ids'] != b['study_ids']:
            raise ValueError('双模型的 Study 顺序不一致。')
        weight = predictor['blend_weight']
        probabilities = weight * probabilities + (1 - weight) * b['probabilities']
    return a['subject_ids'][0], a['study_ids'][0], probabilities[0]


def predict(test_csv=TEST_CSV, image_dir=TEST_IMAGE_DIR, output_csv=OUTPUT_CSV,
            model_path=MODEL_PATH, config_path=CONFIG_PATH, device=None,
            legacy_model_path=LEGACY_MODEL_PATH, legacy_config_path=LEGACY_CONFIG_PATH,
            predictor=None):
    """来源：原单模型预测主流程复用；只在此入口写正式提交 CSV。"""
    if predictor is None:
        predictor = load_predictor(model_path, config_path, device,
                                   legacy_model_path, legacy_config_path)
    test_records = load_records(Path(test_csv), Path(image_dir), labeled=False)
    studies = {}
    for record in test_records:
        studies.setdefault((record['subject_id'], record['study_id']), []).append(record)
    subject_ids, study_ids, probabilities = [], [], []
    completed = 0
    stage = '%d 模型预测（图片）' % len(predictor['models'])
    reporter = ProgressReporter(stage, len(test_records)).start()
    try:
        for records in studies.values():
            subject_id, study_id, result = predict_study(records, predictor)
            subject_ids.append(subject_id)
            study_ids.append(study_id)
            probabilities.append(result)
            completed += len(records)
            reporter.update(completed)
    finally:
        reporter.stop()
    row_count = write_submission_csv(
        subject_ids, study_ids, np.asarray(probabilities), output_csv,
        threshold=float(predictor['config'].get('threshold', 0.5)),
        category_ids=predictor['config']['category_ids'])
    blend_weight = predictor['blend_weight']
    if len(predictor['models']) == 2:
        first_name = next(name for name in predictor['models'] if name != 'efficientnet_b0')
        print('双模型预测完成，融合权重: %s=%.1f, EfficientNet-B0=%.1f' %
              (first_name, blend_weight, 1 - blend_weight), flush=True)
    elif len(predictor['models']) == 1:
        print('单模型预测完成：%s。' % next(iter(predictor['models'])), flush=True)
    else:
        print('%d 模型预测完成：验证集选权融合。' % len(predictor['models']), flush=True)
    print('结果文件: %s' % output_csv, flush=True)
    print('测试图片: %d, Study: %d, CSV结果行: %d' %
          (len(test_records), len(study_ids), row_count), flush=True)
    return {'output_csv': Path(output_csv), 'image_count': len(test_records),
            'study_count': len(study_ids), 'row_count': row_count}


if __name__ == '__main__':
    predict()
