"""Build a private four-exam manifest from an authorized local VinDr-Mammo copy."""
import argparse
import ast
import csv
import json
import re
from pathlib import Path

from PIL import Image


POSITIONS = (0, 54, 141, 6)
VIEWS = ('LCC', 'LMLO', 'RCC', 'RMLO')
FINDINGS = ('Mass', 'Suspicious Calcification')


def read_test_split(annotations):
    studies = {}
    with annotations.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['split'] != 'test':
                continue
            study, image = row['study_id'], row['image_id']
            if not all(re.fullmatch(r'[A-Za-z0-9_-]+', value) for value in (study, image)):
                raise ValueError('Invalid study or image identifier')
            view = row['laterality'] + row['view_position']
            if view not in VIEWS:
                raise ValueError('Unexpected test view')
            views = studies.setdefault(study, {})
            if views.setdefault(view, []) and views[view][0]['image_id'] != image:
                raise ValueError('Multiple images for one view')
            views[view].append(row)
    if len(studies) != 1000 or any(set(views) != set(VIEWS) for views in studies.values()):
        raise ValueError('Expected all 1,000 four-view test studies in finding_annotations.csv')
    return studies


def validate_views(paths):
    if len(paths) != 4 or len(set(paths)) != 4:
        raise ValueError('Expected four distinct views')
    for path in paths:
        with Image.open(path) as image:
            if (image.format, image.mode, image.size) != ('PNG', 'L', (912, 1520)):
                raise ValueError('Expected preprocessed grayscale 912 x 1520 PNGs')
            image.load()


def build(annotations, images):
    studies = read_test_split(annotations)
    ordered = sorted(studies)
    cases = []
    for number, position in enumerate(POSITIONS, 1):
        study = ordered[position]
        views = studies[study]
        paths = [images.resolve() / study / (views[view][0]['image_id'] + '.png') for view in VIEWS]
        validate_views(paths)
        case = dict(id=f'case_{number:02d}', views=list(map(str, paths)), truth=[], density=[], birads=[])
        for side in ('L', 'R'):
            rows = views[side + 'CC'] + views[side + 'MLO']
            attributes = {(row['breast_density'][-1], int(row['breast_birads'][-1])) for row in rows}
            if len(attributes) != 1:
                raise ValueError('Conflicting breast-level annotations')
            density, grade = attributes.pop()
            categories = {item for row in rows for item in ast.literal_eval(row['finding_categories'])}
            case['truth'].append([int(item in categories) for item in FINDINGS])
            case['density'].append(density)
            case['birads'].append(grade)
        cases.append(case)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', required=True, type=Path)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('sample/cases.jsonl'))
    args = parser.parse_args()
    cases = build(args.annotations, args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        for case in cases:
            print(json.dumps(case), file=stream)
    print('Prepared 4 exams / 16 views. Keep this manifest private:', args.output)


if __name__ == '__main__':
    main()
