import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model import ImageDataset, ImageModel
from utils import ProgressReporter, aggregate_study_probabilities, calculate_metrics, load_records, write_submission_csv
from settings import DATA_ROOT, MODEL_PATH, CONFIG_PATH, OUTPUT_CSV, NUM_WORKERS
TEST_CSV = DATA_ROOT / 'test.csv'
TEST_IMAGE_DIR = DATA_ROOT / 'test'

def evaluate(model, valid_dataset, batch_size=16, device=None, threshold=0.5, output=print):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataloader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=device.type == 'cuda')
    model = model.to(device)
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss, total_samples = (0.0, 0)
    probabilities, labels, subject_ids, study_ids = ([], [], [], [])
    reporter = ProgressReporter('验证（图片）', len(valid_dataset), output=output).start()
    try:
        with torch.no_grad():
            for batch_idx, (x, y, batch_subjects, batch_studies) in enumerate(dataloader, start=1):
                x, y = (x.to(device), y.to(device))
                y_pred = model(x)
                loss = criterion(y_pred, y)
                probability = torch.sigmoid(y_pred).cpu().numpy()
                probabilities.append(probability)
                labels.append(y.cpu().numpy())
                subject_ids.extend((str(value) for value in batch_subjects))
                study_ids.extend((str(value) for value in batch_studies))
                total_loss += loss.item() * len(y)
                total_samples += len(y)
                reporter.update(total_samples, 'batch: %d/%d, loss: %.5f' % (batch_idx, len(dataloader), total_loss / total_samples))
    finally:
        reporter.stop()
    if not probabilities:
        raise ValueError('验证集中没有可预测的图片。')
    aggregated = aggregate_study_probabilities(subject_ids, study_ids, np.concatenate(probabilities, axis=0), np.concatenate(labels, axis=0))
    metrics = calculate_metrics(aggregated['labels'], aggregated['probabilities'], threshold)
    metrics['loss'] = total_loss / total_samples
    metrics['study_count'] = len(aggregated['study_ids'])
    if metrics['excluded_auc_classes']:
        output('验证 AUC 跳过类别（缺少正样本或负样本）: %s' % metrics['excluded_auc_classes'])
    return metrics

def predict(test_csv=TEST_CSV, image_dir=TEST_IMAGE_DIR, output_csv=OUTPUT_CSV, model_path=MODEL_PATH, config_path=CONFIG_PATH, device=None):
    test_csv, image_dir = (Path(test_csv), Path(image_dir))
    output_csv, model_path, config_path = (Path(output_csv), Path(model_path), Path(config_path))
    if not config_path.is_file():
        raise FileNotFoundError('模型配置不存在，请先运行 train.py: %s' % config_path)
    if not model_path.is_file():
        raise FileNotFoundError('模型参数不存在，请先运行 train.py: %s' % model_path)
    with config_path.open('r', encoding='utf-8') as file:
        config = json.load(file)
    label_names = list(config.get('label_names') or [])
    category_ids = list(config.get('category_ids') or [])
    expected_columns = ['Subject_id', 'Study_id', 'Predict_class', 'Probability']
    if len(label_names) != 10 or category_ids != list(range(1, 11)):
        raise ValueError('config.json 必须包含顺序固定的10个标签和类别编号1-10。')
    if config.get('submission_columns') != expected_columns:
        raise ValueError('config.json 的 submission_columns 与2026规程不一致。')
    test_records = load_records(test_csv, image_dir, labeled=False)
    test_dataset = ImageDataset(test_records, image_size=int(config.get('image_size', 160)), labeled=False)
    dataloader = DataLoader(test_dataset, batch_size=int(config.get('batch_size', 16)), shuffle=False, num_workers=NUM_WORKERS, pin_memory=(device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')).type == 'cuda')
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    model = ImageModel(len(label_names), float(config.get('dropout', 0.2)), architecture=config.get('architecture', 'resnet18'), stem=config.get('stem', 'standard')).to(device)
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    probabilities, subject_ids, study_ids = ([], [], [])
    completed_images = 0
    reporter = ProgressReporter('预测（图片）', len(test_dataset)).start()
    try:
        with torch.no_grad():
            for batch_idx, (x, batch_subjects, batch_studies) in enumerate(dataloader, start=1):
                x = x.to(device, non_blocking=device.type == 'cuda')
                y_pred = model(x)
                probabilities.append(torch.sigmoid(y_pred).cpu().numpy())
                subject_ids.extend((str(value) for value in batch_subjects))
                study_ids.extend((str(value) for value in batch_studies))
                completed_images += len(x)
                reporter.update(completed_images, 'batch: %d/%d' % (batch_idx, len(dataloader)))
    finally:
        reporter.stop()
    if not probabilities:
        raise ValueError('测试集中没有可预测的图片。')
    aggregated = aggregate_study_probabilities(subject_ids, study_ids, np.concatenate(probabilities, axis=0))
    row_count = write_submission_csv(aggregated['subject_ids'], aggregated['study_ids'], aggregated['probabilities'], output_csv, threshold=float(config.get('threshold', 0.5)), category_ids=category_ids)
    print('预测完成，结果文件: %s' % output_csv, flush=True)
    print('测试图片: %d, Study: %d, CSV结果行: %d' % (len(test_dataset), len(aggregated['study_ids']), row_count), flush=True)
    return {'output_csv': output_csv, 'image_count': len(test_dataset), 'study_count': len(aggregated['study_ids']), 'row_count': row_count}
if __name__ == '__main__':
    predict()
