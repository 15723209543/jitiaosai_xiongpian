"""Generate competition CSV from the selected Study-level query model."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import StudyDataset, StudyModel, collate_studies, pool_logits, transform
from utils import load_records, read_image, write_submission_csv

PACKAGE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('CXR_DATA_ROOT', str(PACKAGE.parent / 'cxr_first')))
MODEL = PACKAGE / 'model' / 'best_study_query.pth'
CONFIG = PACKAGE / 'model' / 'study_query_config.json'
OUTPUT = PACKAGE / 'submission.csv'


def load_predictor(device=None):
    if not MODEL.is_file() or not CONFIG.is_file():
        raise FileNotFoundError('Train submission4 before prediction; model/config missing.')
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    checkpoint = torch.load(MODEL, map_location='cpu', weights_only=True)
    if config.get('architecture') != 'convnext_tiny_study_queries' or checkpoint.get('architecture') != config['architecture']:
        raise ValueError('Model and config architecture mismatch.')
    device = device or torch.device(os.environ.get('CXR_S4_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
    model = StudyModel()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(device).eval(), config, device


def predict_study(model, images, device):
    with torch.inference_mode():
        x = images.to(device)
        index = torch.zeros(len(x), device=device, dtype=torch.long)
        logits = pool_logits(model(x), index, 1)
        return torch.sigmoid(logits).float().cpu().numpy()[0]


def predict(output=OUTPUT):
    model, config, device = load_predictor()
    records = load_records(DATA / 'test.csv', DATA / 'test', labeled=False)
    dataset = StudyDataset(records, image_size=int(config['image_size']))
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=int(os.environ.get('CXR_NUM_WORKERS', '2')),
                        collate_fn=collate_studies, pin_memory=device.type == 'cuda')
    owners, studies, predictions = [], [], []
    with torch.inference_mode():
        for count, (x, _, batch_owners, batch_studies, index) in enumerate(loader, 1):
            x, index = x.to(device), index.to(device)
            probabilities = torch.sigmoid(pool_logits(model(x), index, len(batch_studies))).float().cpu().numpy()
            owners.extend(batch_owners); studies.extend(batch_studies)
            predictions.extend(probabilities)
            if count % 100 == 0:
                print(f'Predicted {count}/{len(dataset)} Study', flush=True)
    probabilities = np.asarray(predictions, dtype=np.float32)
    if len(studies) != 1414 or probabilities.shape != (1414, 10):
        raise ValueError(f'Unexpected test shape: {probabilities.shape}')
    write_submission_csv(owners, studies, probabilities, output)
    print(f'Wrote {output}: {len(studies)} Study, {len(studies)*10} rows', flush=True)
    return output


if __name__ == '__main__':
    predict()
