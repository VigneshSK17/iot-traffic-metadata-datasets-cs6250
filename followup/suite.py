"""Execute a resumable, time-bounded matrix and summarize completed evidence."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd
import polars as pl

from .data import PRODUCT_OVERRIDES, checksum, write_json


def jobs(cic, unsw, legacy):
    matrix = []

    def add(dataset, path, protocol, feature, seed=42, **extra):
        name = f'{dataset}_{protocol}_{feature}_{seed}'
        name += ''.join('_' + (str(v) if k == 'model' else k) for k, v in extra.items() if v)
        matrix.append({'name': name, 'dataset': dataset, 'input': str(path), 'protocol': protocol,
                       'features': feature, 'seed': seed, **extra})

    for feature in ['legacy', 'no_identifiers', 'rich']:
        add('cic_legacy', legacy, 'audit_random', feature)
    # First complete both datasets at seed 42, then repeat assignments.
    for seed in [42, 43, 44]:
        for dataset, path in [('unsw', unsw), ('cic', cic)]:
            for protocol in ['random', 'future', 'unseen']:
                for feature in ['compact', 'rich']:
                    add(dataset, path, protocol, feature, seed)
    for dataset, path in [('unsw', unsw), ('cic', cic)]:
        for protocol in ['future', 'unseen']:
            add(dataset, path, protocol, 'rich', pca=True)
        add(dataset, path, 'unseen', 'rich', original_labels=True)
    add('unsw', unsw, 'unseen', 'rich', history=True)
    for model in ['cnn', 'lstm']:
        add('unsw', unsw, 'unseen', 'rich', model=model)
    return matrix


def summarize(root):
    rows = []
    for path in sorted(Path(root).glob('runs/*/result.json')):
        r = json.loads(path.read_text())
        split = json.loads((path.parent / 'split.json').read_text())
        for unit in ['record', 'observation_60s']:
            rows.append({**{k: r[k] for k in ['dataset', 'protocol', 'features', 'model', 'pca',
                         'history', 'original_labels', 'assignment_seed']}, 'unit': unit,
                         'macro_f1': r[unit]['macro_f1'], 'accuracy': r[unit]['accuracy'],
                         'categories': ', '.join(r['categories']), 'seconds': r['seconds'],
                         'held_out_products': json.dumps(split.get('held_out_products', {}), sort_keys=True),
                         'run': path.parent.name})
    data = pd.DataFrame(rows)
    if data.empty:
        return
    data.to_csv(Path(root) / 'summary.csv', index=False)
    grouping = ['dataset', 'protocol', 'features', 'model', 'pca', 'history', 'original_labels', 'unit', 'categories']
    aggregates = data.groupby(grouping, dropna=False)['macro_f1'].agg(['mean', 'min', 'max', 'count']).reset_index()
    aggregates.to_csv(Path(root) / 'aggregate.csv', index=False)
    lines = ['# Fingerprinting follow-up results', '',
             'Exploratory evaluation; earlier test results were already inspected. '
             'High F1 is not an acceptance criterion.', '',
             '## Completed experiments', '',
             '| Dataset | Protocol | Features | Model | Seed | Record F1 | 60s F1 |',
             '|---|---|---|---|---:|---:|---:|']
    for name, group in data.groupby('run', sort=True):
        r = group.iloc[0]
        record = group[group['unit'] == 'record'].iloc[0]
        observation = group[group['unit'] == 'observation_60s'].iloc[0]
        feature = r['features'] + (' + PCA' if r['pca'] else '') + (' + history' if r['history'] else '')
        if r['original_labels']:
            feature += ' (original labels)'
        lines.append(f'| {r["dataset"]} | {r["protocol"]} | {feature} | {r["model"]} | '
                     f'{r["assignment_seed"]} | {record["macro_f1"]:.4f} | {observation["macro_f1"]:.4f} |')
    lines += ['', '## Interpretation limits', '',
              '- Random records share products and may share captures; future and unseen-product protocols answer different questions.',
              '- The CIC legacy audit uses original labels and the old 80/20 split. It is not directly comparable to the reconstructed-flow matrix.',
              '- Feature changes on a fixed split test shortcut sensitivity. Importance scores alone do not establish causation.',
              '- Unseen-product validation contains known training products. Small product counts limit conclusions about generalization.',
              '- Repeated assignments share training data; mean/range describe sensitivity, not independent confidence intervals.',
              '- Fixed 60s bins average available record probabilities and are bounded by capture/session; they are not a live latency guarantee.',
              '- CIC covers scripted power/interaction traffic. Action labels and product categories can be confounded.',
              '- UNSW payload sizes differ from CIC IP-byte sizes. Datasets are evaluated separately.',
              '- This experiment does not establish that any named earlier study was misleading. That requires matching its task, features, and protocol.',
              '', '## Reproducibility', '',
              'Each run stores source hashes, product assignments, membership, feature quality, model settings, '
              'versions, probabilities, and confusion matrices. See `status.json` for skipped, duplicate, failed, '
              'or budget-limited jobs. `aggregate.csv` reports mean/range over completed assignments only.', '']
    (Path(root) / 'REPORT.md').write_text('\n'.join(lines))


def assignment_key(job):
    if job['protocol'] != 'unseen':
        return None
    # Only device/category metadata are needed to detect duplicate product assignments.
    import hashlib
    frame = pl.scan_parquet(job['input']).select('device_id', 'device_type').unique().collect().to_pandas()
    frame['category'] = frame['device_type']
    if not job.get('original_labels'):
        frame['category'] = frame['category'].replace({'IP Camera': 'Camera', 'Smart Camera': 'Camera'})
    frame['product_group'] = frame['device_id'].map(lambda x: PRODUCT_OVERRIDES.get(x, x))
    selected = {}
    for c, group in frame.groupby('category'):
        products = sorted(group['product_group'].unique())
        if len(products) >= 2:
            selected[c] = min(products, key=lambda p: hashlib.sha256(f'{job["seed"]}:{p}'.encode()).digest())
    return (job['dataset'], job['features'], job.get('model', 'rf'), job.get('pca', False),
            job.get('history', False), job.get('original_labels', False), json.dumps(selected, sort_keys=True))


def execute(args):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    matrix = jobs(args.cic, args.unsw, args.legacy)
    inputs = {str(p.resolve()): checksum(p) for p in [args.cic, args.unsw, args.legacy]}
    specification = {'schema_version': 1, 'inputs': inputs, 'jobs': matrix,
                     'code_hashes': {str(p): checksum(p) for p in sorted(Path('followup').glob('*.py'))},
                     'train_per_category': 20000, 'validation_per_category': 4000,
                     'model_seed': 42, 'rf_trees': 100, 'neural_epochs': 5}
    manifest_path = root / 'suite.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != specification:
        raise ValueError('Existing suite differs from requested inputs/matrix; choose a new output directory')
    write_json(manifest_path, specification)
    status_path = root / 'status.json'
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    deadline = time.monotonic() + args.budget_hours * 3600
    seen = set()
    for job in matrix:
        destination = root / 'runs' / job['name']
        key = assignment_key(job)
        if key is not None and key in seen:
            statuses[job['name']] = {'status': 'duplicate_assignment'}
            write_json(status_path, statuses)
            continue
        if key is not None:
            seen.add(key)
        if (destination / 'result.json').exists():
            statuses[job['name']] = {'status': 'complete'}
            continue
        if destination.exists():
            statuses[job['name']] = {'status': 'incomplete_existing_output',
                'reason': 'Preserved for diagnosis; use a new suite directory to retry.'}
            write_json(status_path, statuses)
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            statuses[job['name']] = {'status': 'budget_not_started'}
            continue
        command = [sys.executable, '-m', 'followup.experiment', '--output', str(destination)]
        for option in ['dataset', 'input', 'protocol', 'features', 'seed', 'model']:
            if option in job:
                command += ['--' + option, str(job[option])]
        for option in ['pca', 'history', 'original_labels']:
            if job.get(option):
                command.append('--' + option.replace('_', '-'))
        statuses[job['name']] = {'status': 'running', 'command': command}
        write_json(status_path, statuses)
        print(f'Starting {job["name"]} ({remaining / 60:.1f} budget minutes left)', flush=True)
        with (root / (job['name'] + '.log')).open('w') as log:
            try:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                           timeout=remaining, env={**os.environ, 'OMP_NUM_THREADS': '4'})
                statuses[job['name']] = {'status': 'complete' if completed.returncode == 0 else 'failed',
                                        'returncode': completed.returncode}
            except subprocess.TimeoutExpired:
                statuses[job['name']] = {'status': 'budget_terminated'}
        write_json(status_path, statuses)
        summarize(root)
    write_json(status_path, statuses)
    summarize(root)
    print('Suite finished; see status.json and REPORT.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cic', type=Path, required=True)
    parser.add_argument('--unsw', type=Path, default=Path('processed/unsw_iot_dataset.parquet'))
    parser.add_argument('--legacy', type=Path, default=Path('processed/cic_iot_dataset2022.parquet'))
    parser.add_argument('--output', type=Path, default=Path('results/followup_v1'))
    parser.add_argument('--budget-hours', type=float, default=3)
    args = parser.parse_args()
    if args.budget_hours <= 0:
        parser.error('Budget must be positive')
    execute(args)
