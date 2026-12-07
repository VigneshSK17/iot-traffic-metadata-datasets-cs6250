"""Run the fixed UNSW width comparison; never select a width using test scores."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .data import write_json
from .experiment import parser, run


def sha256(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=Path('results/neural_capacity_check'))
    options = cli.parse_args()
    root = options.output
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for model in ('cnn', 'lstm'):
        baseline = Path(f'results/neural_budget_check/runs/unsw_unseen_rich_42_{model}_30')
        reference = json.loads((baseline / 'result.json').read_text())
        state = torch.load(baseline / 'ordered.pt', weights_only=True)
        rows.append({'model': model, 'width_multiplier': 1,
                     'trainable_parameters': sum(p.numel() for p in state.values()),
                     'result_path': str(baseline / 'result.json'),
                     'validation_macro_f1': reference['neural_training']['validation_macro_f1'],
                     'record_macro_f1': reference['record']['macro_f1'],
                     'observation_macro_f1': reference['observation_60s']['macro_f1']})
        for width in (2, 4):
            output = root / 'runs' / f'unsw_unseen_rich_42_{model}_w{width}'
            args = parser().parse_args([
                '--input', 'processed/unsw_iot_dataset.parquet', '--dataset', 'unsw',
                '--protocol', 'unseen', '--features', 'rich', '--seed', '42',
                '--model', model, '--neural-epochs', '30',
                '--neural-width-multiplier', str(width), '--output', str(output)])
            result = run(args)
            matched = {name: sha256(output / name) == sha256(baseline / name)
                       for name in ('source.json', 'split.json', 'membership.parquet')}
            if not all(matched.values()):
                raise ValueError(f'Baseline mismatch: {matched}')
            training = result['neural_training']
            rows.append({'model': model, 'width_multiplier': width,
                         'trainable_parameters': training['architecture']['trainable_parameters'],
                         'result_path': str(output / 'result.json'),
                         'validation_macro_f1': training['validation_macro_f1'],
                         'record_macro_f1': result['record']['macro_f1'],
                         'observation_macro_f1': result['observation_60s']['macro_f1'],
                         'record_f1_delta': result['record']['macro_f1'] - reference['record']['macro_f1'],
                         'best_epoch': training['best_epoch'], 'epochs_completed': len(training['epochs']),
                         'matched_baseline_artifacts': matched})
            write_json(root / 'comparison.json', {'comparisons': rows})
    write_json(root / 'comparison.json', {
        'selection': 'Known-product validation macro-F1; all predefined widths reported.',
        'maximum_epochs': 30, 'early_stopping_patience': 2, 'model_seed': 42,
        'assignment_seed': 42, 'comparisons': rows,
        'code_sha256': {str(p): sha256(p) for p in map(Path, [
            'followup/capacity.py', 'followup/experiment.py', 'models/cnn.py', 'models/lstm.py'])}})


if __name__ == '__main__':
    main()
