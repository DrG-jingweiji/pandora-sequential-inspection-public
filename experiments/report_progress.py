"""Summarize experiment checkpoint/progress files.

Examples:
    python -m experiments.report_progress output/paper_shared_full/option_1/.checkpoints
    python -m experiments.report_progress modal_outputs/paper_full_shared_64cpu/option_1/.checkpoints
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _read_checkpoint(path: Path):
    meta_total = None
    counts = Counter()
    completed = 0
    bad = 0
    if not path.exists():
        return meta_total, counts, completed, bad

    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            key = entry['key']
            if key == '__meta__':
                meta_total = entry.get('result', {}).get('total_tasks')
                continue
            completed += 1
            counts[str(key).split('_', 1)[0]] += 1
        except Exception:
            bad += 1
    return meta_total, counts, completed, bad


def _read_progress(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def _fmt_seconds(seconds):
    if seconds is None:
        return '?'
    seconds = int(max(seconds, 0))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f'{h}h{m:02d}m'
    if m:
        return f'{m}m{s:02d}s'
    return f'{s}s'


def report(path: Path):
    paths = []
    if path.is_dir():
        paths = sorted(path.glob('*.jsonl'))
    elif path.suffix == '.jsonl':
        paths = [path]
    else:
        raise ValueError(f'Expected a checkpoint directory or .jsonl file: {path}')

    if not paths:
        print(f'No checkpoint files found in {path}')
        return

    for checkpoint in paths:
        total, counts, completed, bad = _read_checkpoint(checkpoint)
        progress = _read_progress(checkpoint.with_suffix('.progress.json'))
        shown_total = total or (progress or {}).get('total') or completed
        percent = 100.0 * completed / shown_total if shown_total else 100.0
        eta = _fmt_seconds((progress or {}).get('eta_seconds'))
        rate = (progress or {}).get('rate_per_second')
        rate_text = f'{rate:.2f}/s' if isinstance(rate, (int, float)) else '?'
        print(f'\n{checkpoint.name}')
        print(f'  completed: {completed}/{shown_total} ({percent:.1f}%)')
        print(f'  by N: {dict(sorted(counts.items(), key=lambda item: item[0]))}')
        print(f'  bad trailing lines: {bad}')
        print(f'  rate: {rate_text}, ETA: {eta}')
        latest = (progress or {}).get('latest_key')
        if latest:
            print(f'  latest key: {latest}')


def main():
    parser = argparse.ArgumentParser(description='Summarize checkpoint progress.')
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    report(args.path)


if __name__ == '__main__':
    main()
