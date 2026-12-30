import numpy as np
import torch
from torch import nn
from torch.nn import functional


class BiradsReader(nn.Module):
    def __init__(self, hidden=2048, width=128):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU())
        self.coordinates = nn.Linear(2, width, bias=False)
        self.score = nn.Linear(width, 1)
        self.view = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.LayerNorm(width))
        self.classifier = nn.Sequential(nn.Linear(4*width, width), nn.GELU(), nn.Linear(width, 5))
        self.register_buffer('grid', torch.tensor([[(column+.5)/4, (row+.5)/4] for row in range(4) for column in range(4)]))

    def forward(self, tokens):
        assert tokens.ndim == 4 and tokens.shape[1:3] == (2, 16)
        values = self.trunk(tokens.float())
        weights = self.score(torch.tanh(values+self.coordinates(self.grid)[None, None])).squeeze(-1).softmax(-1)
        average = values.mean(-2)
        detail = (values*weights.unsqueeze(-1)).sum(-2)
        views = self.view(torch.cat((average, detail), dim=-1))
        cc, mlo = views.unbind(1)
        combined = torch.cat((cc, mlo, cc*mlo, (cc-mlo).abs()), dim=-1)
        return self.classifier(combined)


class OrderedDensity(nn.Module):
    def __init__(self):
        super().__init__()
        self.deep = nn.Sequential(nn.Dropout(.4), nn.Linear(2048, 48), nn.LayerNorm(48), nn.GELU())
        self.texture = nn.Sequential(nn.Linear(22, 16), nn.GELU())
        self.rating = nn.Linear(64, 1)
        self.gaps = nn.Parameter(torch.tensor([2.5, 3.5]))
        self.asymmetry = nn.Parameter(torch.tensor(-2.))

    def forward(self, data):
        features = torch.cat([self.deep(data[..., :2048]), self.texture(data[..., 2048:])], -1)
        own = self.rating(features).mean(2)
        shared = own.mean(1, keepdim=True)
        rating = shared + self.asymmetry.sigmoid() * (own-shared)
        lower, upper = functional.softplus(self.gaps).unbind()
        boundaries = torch.stack([-lower, lower.new_zeros(()), upper])
        cumulative = torch.sigmoid(boundaries-rating)
        return torch.diff(functional.pad(cumulative, (1,0,0,0), value=0).contiguous(), dim=-1,
                          append=torch.ones_like(cumulative[..., :1]))


def tissue_summary(relative):
    import cv2
    original = cv2.imread(str(relative), cv2.IMREAD_GRAYSCALE)
    assert original.shape == (1520, 912)
    image = cv2.resize(original, (228, 380), interpolation=cv2.INTER_AREA)
    count, regions, stats, _ = cv2.connectedComponentsWithStats((image > 10).astype('uint8'))
    assert count > 1
    main = regions == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    interior = cv2.erode(main.astype('uint8'), np.ones((9, 9), 'uint8')).astype(bool)
    assert interior.sum() > 100
    image = image.astype('float32')
    quantiles = np.quantile(image[interior], [.05, .25, .5, .75, .95])
    normalized = (image - quantiles[2]) / max(float(quantiles[-1]-quantiles[0]), 1.)
    result = [main.mean(), *quantiles, normalized[interior].std()]
    for size in (3, 9, 21):
        local = cv2.blur(normalized, (size, size))
        inside = cv2.erode(main.astype('uint8'), np.ones((size, size), 'uint8')).astype(bool)
        if inside.sum() < 100:
            inside = interior
        contrast = np.abs(normalized-local)[inside]
        result.extend([contrast.mean(), contrast.std(), *np.quantile(contrast, [.5, .9, .99])])
    return result
