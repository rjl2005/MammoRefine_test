import json

import numpy as np
import torch

from .attributes import BiradsReader, OrderedDensity
from .data import load, pictures, texture_features
from .experts import LesionReader, ViewReader, routing
from .localization import Grounder
from .device import device
from .verification import Tail, decide, make_bank, new_model


def weights(root, seed):
    direct = root / str(seed)
    if (direct / 'expert_lock.json').is_file():
        return direct, direct, direct, direct
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    lesion = root / manifest['lesion_snapshot']
    readers = root / manifest['birads'].format(seed=seed)
    density = root / manifest['density'].split(' + ')[0].format(seed=seed)
    expert = lesion / readers.parent.relative_to(root)
    candidates = list(lesion.glob(f'*/{seed}/mass_verifier.pt'))
    folders = [path.parent for path in candidates if (path.parent / 'model_lock.json').is_file()
               and 'center' in json.loads((path.parent / 'model_lock.json').read_text())]
    if len(folders) != 1:
        raise ValueError('Expected a unique final verifier checkpoint folder with calibrated centers')
    return expert, folders[0], readers.parent, density.parent


@torch.inference_mode()
def expert_decisions(folder, seed, tokens, draft):
    lock = json.loads((folder / 'expert_lock.json').read_text())
    if lock['seed'] != seed or sorted(rule['fold'] for rule in lock['thresholds']) != list(range(5)):
        raise ValueError('Invalid expert ensemble')
    margins = []
    for rule in lock['thresholds']:
        pair = []
        for view, key in [(False, 'local'), (True, 'cross_view')]:
            model = ViewReader(2048) if view else LesionReader(True, 2048)
            state = load(folder / f"{rule['fold']}_spatial_{view}.pt")['state']
            model.load_state_dict(state)
            model.to(device).eval()
            scores = torch.cat([model(batch.to(device)).sigmoid() for batch in tokens.split(32)])
            pair.append(scores.cpu().numpy() - np.asarray(rule[key]))
        margins.append(pair)
    votes = (np.asarray(margins) >= 0).sum(0) >= 3
    dual, masks = routing(draft, votes)
    return dual, masks.any(0)


@torch.inference_mode()
def verify(vision, rows, expert, folder, seed, dual, active):
    if not active.any():
        return dual.copy()
    locator = Grounder()
    locator.load_state_dict(load(expert / 'locator.pt'))
    locator.to(device).eval()
    lock = json.loads((folder / 'model_lock.json').read_text())
    tail = Tail(vision.encoder.to(memory_format=torch.channels_last)).eval()
    models = []
    for channel, field in enumerate(('mass', 'calcification')):
        model = new_model(tail, channel, seed)
        state = load(folder / f'{field}_verifier.pt')
        if state['field'] != field:
            raise ValueError('Mismatched verification checkpoint')
        model.load_state_dict(state['model'])
        models.append(model.eval())
    paths = [path for row in rows for path in row['views']]
    scores = np.full((len(paths), 2), np.nan)
    indices = np.flatnonzero(np.repeat(active.any(-1).ravel(), 2))
    for start in range(0, len(indices), 4):
        selected = indices[start:start+4]
        images = pictures([paths[index] for index in selected])
        boxes = vision.proposals(locator, images)
        batch = {'bank': make_bank(vision.encoder, images, boxes)}
        logits = torch.cat([model(batch, np.arange(len(selected))) for model in models], dim=-1)
        scores[selected] = logits.amax(1).cpu().numpy()
    return decide(dual, active, scores.reshape(-1, 2, 2, 2).swapaxes(2, 3), lock['center'])


@torch.inference_mode()
def attributes(tokens, rows, birads, density, seed):
    grade = BiradsReader()
    grade.load_state_dict(load(birads / 'birads.pt')['state'])
    grade.to(device).eval()
    grades = torch.cat([grade(batch.to(device).reshape(-1, 2, 16, 2048)).argmax(-1) for batch in tokens.split(32)])
    reader = OrderedDensity().eval()
    checkpoint = load(density / f'{seed}.pt')
    if checkpoint['seed'] != seed:
        raise ValueError('Mismatched density seed')
    reader.load_state_dict(checkpoint['state'])
    norm = load(density / 'normalization.pt')
    data = ((texture_features(tokens, rows) - norm['center']) / norm['deviation']).clamp(-5, 5)
    return grades.cpu().reshape(-1, 2).numpy() + 1, reader(data).argmax(-1).numpy()
