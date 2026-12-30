import copy
import numpy as np
import torch
from torch import nn
from PIL import Image
from .device import device, autocast

config = dict(crop_scales=[.5, 1., 2.], start_block=36)


def crop_window(box, scale, size):
    left, top, right, bottom = box
    width, height = round((right-left)*scale), round((bottom-top)*scale)
    left = max(0, min(size[0]-width, (left+right-width)//2))
    top = max(0, min(size[1]-height, (top+bottom-height)//2))
    assert 0 < width <= size[0] and 0 < height <= size[1]
    return (left, top, left+width, top+height)


class Tail(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.blocks = nn.Sequential(*encoder._blocks[config['start_block']:])
        self.head = nn.Sequential(encoder._conv_head, encoder._bn1, encoder._swish)

    def forward(self, features):
        maps = self.head(self.blocks(features))
        return maps.float().mean((-1,-2))


def prefix(encoder, pixels):
    values = ((pixels.to(device, non_blocking=True).float()/255-.3089279)/.25053555408335154)
    values = values[:,None].expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
    hidden = encoder._swish(encoder._bn0(encoder._conv_stem(values)))
    for index in range(config['start_block']):
        hidden = encoder._blocks[index](hidden)
    return hidden, values


class LocalVerifier(nn.Module):
    def __init__(self, tail):
        super().__init__()
        self.tail = copy.deepcopy(tail).requires_grad_(True).eval()
        self.readout = nn.Sequential(nn.LayerNorm(6144),nn.Linear(6144,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,2))

    def forward(self, split, indices):
        feature = torch.from_numpy(split['bank'][indices]).view(torch.bfloat16).flatten(0, 1)
        feature = feature.to(device).contiguous(memory_format=torch.channels_last)
        if device.type == 'cpu':
            feature = feature.float()
        with autocast():
            pooled = self.tail(feature)
        return self.readout(pooled.reshape(len(indices), 4, 6144))


def new_model(tail, channel, seed):
    torch.manual_seed(seed)
    model = LocalVerifier(tail)
    original = model.readout[-1]
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        layer = nn.Linear(original.in_features,1)
        layer.weight.copy_(original.weight[channel:channel+1])
        layer.bias.copy_(original.bias[channel:channel+1])
    model.readout[-1] = layer
    return model.to(device)


@torch.no_grad()
def make_bank(encoder, pictures, boxes):
    patches = []
    for image, proposals in zip(pictures, boxes, strict=True):
        if len(proposals) != 4 or image.size != (912, 1520) or image.mode != 'L':
            raise ValueError('Expected four boxes per 912 x 1520 grayscale view')
        for box in proposals:
            for scale in config['crop_scales']:
                patch = image.crop(crop_window(box, scale, image.size))
                patches.append(np.asarray(patch.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.uint8))
    with autocast():
        batch = torch.from_numpy(np.stack(patches))
        features = torch.cat([prefix(encoder, part)[0] for part in batch.split(6 if device.type == 'cpu' else len(batch))])
    return features.bfloat16().contiguous().view(torch.uint16).cpu().numpy().reshape(len(pictures), 12, 304, 12, 12)


def decide(dual, active, scores, centers):
    dual, active = np.asarray(dual, bool), np.asarray(active, bool)
    scores, centers = np.asarray(scores), np.asarray(centers)
    if dual.shape != active.shape or scores.shape != (*dual.shape, 2) or centers.shape != (2,):
        raise ValueError('Expected [exam, side, finding, view] scores and two thresholds')
    if not np.isfinite(scores[active]).all() or not np.isfinite(centers).all():
        raise ValueError('Invalid verification scores')
    cutoff = centers[:, None]
    reverse = np.where(dual, (scores < cutoff).all(-1), (scores > cutoff).all(-1))
    return dual ^ (active & reverse)
