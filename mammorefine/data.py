import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from .device import device, autocast


def read_cases(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Expected a nonempty list of unique examination IDs')
    for row in rows:
        if len(row['views']) != 4:
            raise ValueError('Expected LCC, LMLO, RCC, RMLO')
        row['views'] = [path.parent / item for item in row['views']]
        if 'draft' in row:
            draft = np.asarray(row['draft'])
            if draft.shape != (2, 2) or not np.isin(draft, [0, 1]).all():
                raise ValueError('Invalid initial assessment')
    return rows


def pictures(paths):
    images = []
    for path in paths:
        with Image.open(path) as image:
            if image.size != (912, 1520) or image.mode != 'L':
                raise ValueError('Expected a preprocessed 912 x 1520 grayscale PNG')
            images.append(image.copy())
    return images


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def load_vision(args):
    from .localization import Vision, load_mammofm
    encoder = load_mammofm(args.mammofm, args.encoder)
    queries = load(args.queries)['language'].to(device)
    return Vision(encoder, queries)


@torch.no_grad()
def encode(encoder, rows, precision):
    dtype = getattr(torch, precision)
    features = []
    for row in rows:
        images = pictures(row['views'])
        pixels = torch.from_numpy(np.stack([np.asarray(image, dtype=np.float32) / 255. for image in images]))
        pixels = (pixels[:, None].repeat(1, 3, 1, 1) - .3089279) / .25053555408335154
        with torch.no_grad(), autocast(dtype):
            maps = encoder.extract_endpoints(pixels.to(device))['reduction_6']
        pooled = torch.nn.functional.adaptive_avg_pool2d(maps.float(), (4, 4)).flatten(2).transpose(1, 2)
        features.append(pooled.cpu())
    return torch.stack(features).reshape(-1, 2, 32, 2048)


def texture_features(tokens, rows):
    from .attributes import tissue_summary
    texture = torch.tensor([tissue_summary(path) for row in rows for path in row['views']], dtype=torch.float32)
    spatial = tokens.reshape(-1, 16, 2048).float().mean(1)
    return torch.cat((spatial, texture), dim=-1).reshape(-1, 2, 2, 2070)


def arguments(parser):
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--mammofm', type=Path, required=True)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--precision', choices=['bfloat16', 'float16', 'float32'], default='bfloat16')
    parser.add_argument('--seed', type=int, default=10086)
    parser.add_argument('--output', type=Path, required=True)
