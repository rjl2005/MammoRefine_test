"""Check a local four-exam sample or run inference using separately obtained weights."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from build_sample import validate_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=Path('sample/cases.jsonl'))
    parser.add_argument('--check-only', action='store_true', help='Validate inputs without running a model')
    parser.add_argument('--weights', type=Path, default=Path('weights'))
    parser.add_argument('--mammofm', type=Path, default=Path('backbone'))
    parser.add_argument('--qwen', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/sample.json'))
    args = parser.parse_args()
    if not args.cases.is_file():
        parser.error('Missing manifest. Run build_sample.py first, or supply --cases.')
    cases = [json.loads(line) for line in args.cases.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if len(cases) != 4 or len({case['id'] for case in cases}) != 4:
        parser.error('Expected four unique exams')
    paths = set()
    for case in cases:
        views = [(args.cases.parent / view).resolve() for view in case['views']]
        validate_views(views)
        paths.update(views)
    if len(paths) != 16:
        parser.error('A view is shared between exams')
    fixed = ['draft' in case for case in cases]
    if any(fixed) != all(fixed):
        parser.error('Supply initial predictions for every case or none')
    print('Validated 4 exams / 16 images.', flush=True)
    if args.check_only:
        return
    if all(fixed) == bool(args.qwen):
        parser.error('Use --qwen only for a manifest without drafts. Never use truth as a draft.')
    if args.output.exists():
        parser.error('Output already exists; choose a new --output path')
    command = [sys.executable, Path(__file__).with_name('test.py'), '--cases', args.cases,
               '--weights', args.weights, '--mammofm', args.mammofm, '--output', args.output,
               '--encoder', args.weights / 'encoder.safetensors', '--queries', args.weights / 'queries.pt']
    if args.qwen:
        command.extend(['--qwen', args.qwen, '--projector', args.weights / 'projector.pt'])
    subprocess.run(command, check=True)
    print('Four-case inference complete:', args.output)


if __name__ == '__main__':
    main()
