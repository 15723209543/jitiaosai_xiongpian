"""Measure end-to-end single-image inference with the selected submission4 model."""
import argparse
import time
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))
from predict import load_predictor
from model import transform
from utils import read_image


def images_in(folder, count):
    paths = sorted(p for p in Path(folder).rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if len(paths) != count:
        raise ValueError(f'{folder}: expected {count} images, found {len(paths)}')
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pictures_100')
    parser.add_argument('pictures_5')
    args = parser.parse_args()
    model, config, device = load_predictor()
    preprocess = transform(int(config['image_size']))
    def run(path):
        started = time.perf_counter()
        x = preprocess(read_image(path)).unsqueeze(0).to(device)
        with torch.inference_mode():
            probability = torch.sigmoid(model(x)).float().cpu()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        if probability.shape != (1, 10):
            raise ValueError('Unexpected output shape')
        return (time.perf_counter() - started) * 1000
    for path in images_in(args.pictures_5, 5):
        run(path)
    times = [run(path) for path in images_in(args.pictures_100, 100)]
    print(f'Mean end-to-end single-image latency: {sum(times)/len(times):.2f} ms')


if __name__ == '__main__':
    main()
