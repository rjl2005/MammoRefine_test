import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional
from .device import device, autocast


def load_mammofm(model_source, weights):
    from safetensors.torch import load_file
    sys.path.insert(0, str(Path(model_source) / "src" / "codebase" / "breastclip" / "model"))
    from modules.efficientnet_custom import EfficientNet

    state = load_file(str(weights), device="cpu")
    model = EfficientNet.from_name("efficientnet-b5", num_classes=1)
    model.load_state_dict(
        {key.removeprefix("image_encoder."): value for key, value in state.items() if key.startswith("image_encoder.")},
        strict=True,
    )
    return model.to(device).eval()


class Grounder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 128), nn.GELU(), nn.Linear(128, 128))
        self.query = nn.Linear(768, 128)
        self.scale = nn.Parameter(torch.tensor(2.302585093))

    def forward(self, tokens, queries):
        visual = functional.normalize(self.visual(tokens.float()), dim=-1)
        query = functional.normalize(self.query(queries.float()), dim=-1)
        return self.scale.clamp(0, 4.605170186).exp() * torch.einsum('bnd,qd->bqn', visual, query)


def stitch(logits):
    reduced=torch.nn.functional.avg_pool2d(logits.reshape(4,3,20,20),2)
    return torch.cat((torch.cat((reduced[0],reduced[1]),-1),torch.cat((reduced[2],reduced[3]),-1)),-2).reshape(3,400)


def fixed_box(center, size):
    width, height = size
    extent_x, extent_y = width // 4, height // 4
    start_x = min(max(int(round(center[0] - extent_x / 2)), 0), width - extent_x)
    start_y = min(max(int(round(center[1] - extent_y / 2)), 0), height - extent_y)
    return [start_x, start_y, start_x + extent_x, start_y + extent_y]


def intersection_over_union(first, second):
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(0, min(first[3], second[3]) - max(first[1], second[1]))
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(first_area + second_area - intersection, 1e-12)


def select_boxes(scores, centers, size, count=2):
    scores = np.asarray(scores)
    assert scores.ndim == 1 and len(scores) == len(centers) and np.isfinite(scores).all()
    chosen = []
    for position in np.argsort(-scores, kind='stable'):
        box = fixed_box(centers[position], size)
        if all(intersection_over_union(box, previous) <= .3 for previous in chosen):
            chosen.append(box)
        if len(chosen) == count:
            break
    assert len(chosen) == count, 'insufficient distinct candidates'
    return chosen


class Vision:
    def __init__(self, encoder, queries):
        self.encoder = encoder.eval().requires_grad_(False)
        self.queries = queries
        self.windows = [(0, 0, 912, 1520), (0, 0, 456, 760), (456, 0, 912, 760),
                        (0, 760, 456, 1520), (456, 760, 912, 1520)]
        self.centers = [((cell % 20 + .5)*912/20, (cell // 20 + .5)*1520/20) for cell in range(400)]

    @torch.no_grad()
    def maps(self,pictures,windows):
        crops = [image.crop(box).resize((640,640),Image.Resampling.BILINEAR)
                 for image,boxes in zip(pictures,windows) for box in boxes]
        values = torch.from_numpy(np.stack([np.asarray(crop,dtype=np.uint8) for crop in crops]))
        outputs = []
        for batch in values.split(16):
            pixels = ((batch.to(device).float()/255.-.3089279)/.25053555408335154)[:,None].repeat(1,3,1,1)
            with autocast():
                outputs.append(self.encoder.extract_endpoints(pixels)['reduction_6'].float())
        return torch.cat(outputs).reshape(len(pictures),-1,2048,20,20)

    def locate(self,model,maps,query=0):
        tokens = maps.reshape(-1,2048,400).transpose(1,2)
        raw = model(tokens,self.queries[query]).reshape(-1,5,3,400)
        stitched = torch.stack([stitch(item[1:])[1] for item in raw])
        return torch.stack((raw[:,0,0],stitched),dim=1)

    @torch.no_grad()
    def proposals(self, model, pictures):
        maps = self.maps(pictures, [self.windows] * len(pictures))
        pairs = self.locate(model, maps).cpu().numpy()
        return np.asarray([[box for scores in pair for box in select_boxes(scores, self.centers, (912, 1520))]
                           for pair in pairs], dtype=np.int32)
