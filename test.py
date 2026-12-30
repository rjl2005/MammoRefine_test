"""Run the final frozen assessment pipeline on a four-view case manifest."""
import argparse
import json
from pathlib import Path

import numpy as np

from mammorefine.data import arguments, encode, load_vision, read_cases
from mammorefine.inference import attributes, expert_decisions, verify, weights


def metrics(rows, prediction, grades, density):
    results = {}
    for channel, name in enumerate(('mass', 'calcification')):
        labels = np.array([row.get('truth', [[None, None], [None, None]]) for row in rows], dtype=object)
        if labels.shape != prediction.shape:
            raise ValueError('Invalid reference shape')
        label = labels[..., channel]
        known = np.not_equal(label, None)
        if not np.isin(label[known], [0, 1]).all():
            raise ValueError('Labels must be 0, 1 or null')
        if not known.any():
            continue
        truth, pred = label[known].astype(bool), prediction[..., channel][known]
        tp = int((pred & truth).sum())
        total = int(pred.sum() + truth.sum())
        results[name] = dict(known=len(truth), accuracy=float((pred == truth).mean()),
                             precision=tp / int(pred.sum()) if pred.any() else None,
                             recall=tp / int(truth.sum()) if truth.any() else None,
                             f1=2 * tp / total if total else None)
    scores = [results.get(name, {}).get('f1') for name in ('mass', 'calcification')]
    if None not in scores:
        results['macro_f1'] = sum(scores) / 2
    for name, values in [('birads', grades), ('density', np.array(list('ABCD'))[density])]:
        labels = np.array([row.get(name, [None, None]) for row in rows], dtype=object)
        known = np.not_equal(labels, None)
        if known.any():
            results[name + '_accuracy'] = float((values[known] == labels[known]).mean())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--qwen', type=Path)
    parser.add_argument('--projector', type=Path)
    args = parser.parse_args()
    rows = read_cases(args.cases)
    fixed = ['draft' in row for row in rows]
    if any(fixed) != all(fixed) or (not all(fixed) and not (args.qwen and args.projector)):
        parser.error('Supply a draft for each case, or --qwen and --projector for the entire cohort')
    expert, verifier, birads, density = weights(args.weights, args.seed)
    vision = load_vision(args)
    tokens = encode(vision.encoder, rows, args.precision)
    if all(fixed):
        draft = np.asarray([row['draft'] for row in rows], dtype=bool)
    else:
        from mammorefine.initial import generate
        draft = np.asarray(generate(tokens, args.qwen, args.projector), dtype=bool)
    dual, active = expert_decisions(expert, args.seed, tokens, draft)
    prediction = verify(vision, rows, expert, verifier, args.seed, dual, active)
    grades, densities = attributes(tokens, rows, birads, density, args.seed)
    cases = []
    for index, row in enumerate(rows):
        case = {'id': row['id']}
        for side, key in enumerate(('left', 'right')):
            case[key] = dict(mass=bool(prediction[index, side, 0]), calcification=bool(prediction[index, side, 1]),
                             density='ABCD'[densities[index, side]], birads=int(grades[index, side]),
                             verified=active[index, side].tolist())
        cases.append(case)
    result = dict(seed=args.seed, cases=cases, metrics=metrics(rows, prediction, grades, densities))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
