"""Prespecified training-seed and history sensitivity checks; reuse saved controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import checksum, write_json
from .experiment import parser, run


def summarize(rows):
    output = {}
    for model in ('cnn', 'lstm'):
        seeds = [r for r in rows if r['model'] == model and r['history_length'] == 20]
        histories = [r for r in rows if r['model'] == model and r['model_seed'] == 42]
        scores = [r['record_macro_f1'] for r in seeds]
        output[model] = {
            'training_seeds': [r['model_seed'] for r in seeds],
            'seed_test_mean': float(np.mean(scores)), 'seed_test_min': float(min(scores)),
            'seed_test_max': float(max(scores)),
            'seed_test_sample_std': float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
            'history_selected_by_validation': max(histories, key=lambda r: r['validation_macro_f1']),
        }
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=Path('results/neural_seed_history_check'))
    options = cli.parse_args()
    root = options.output
    root.mkdir(parents=True, exist_ok=False)
    baseline = {m: Path(f'results/neural_budget_check/runs/unsw_unseen_rich_42_{m}_30')
                for m in ('cnn', 'lstm')}
    paths = [Path('processed/unsw_iot_dataset.parquet')]
    for directory in baseline.values():
        paths += [directory / name for name in ('result.json', 'source.json', 'split.json',
                                               'membership.parquet', 'ordered.pt')]
    original = {str(p): checksum(p) for p in paths}
    settings = [(43, 20), (44, 20), (42, 5), (42, 10)]
    write_json(root / 'plan.json', {
        'dataset': 'unsw', 'assignment_seed': 42, 'training_endpoint_sampling_seed': 42,
        'validation_endpoint_sampling_seed': 43, 'model_seed_history_pairs': [(42, 20), *settings],
        'reused_controls': {m: str(p) for m, p in baseline.items()},
        'fixed': {'features': 'rich', 'width_multiplier': 1, 'learning_rate': .001,
                  'weight_decay': 0., 'maximum_epochs': 30, 'early_stopping_patience': 2},
        'design': 'One factor at a time; not a full seed-by-history grid.',
        'seed_effect': 'Initialization and minibatch ordering; split and endpoint samples fixed.',
        'history_effect': 'Most recent records including target; session boundaries and gap feature fixed. Padding stays at 20.',
        'selection': 'Checkpoint by known-product validation. All predefined tests reported. History ties retain baseline first, then grid order.',
        'limitations': ['Exploratory after prior test inspection.', 'One product assignment; seeds are not new product replications.',
                        'Validation contains familiar products.', 'No history-by-seed or optimizer-by-history interaction tested.'],
        'source_sha256': original,
    })
    rows = []
    for model, directory in baseline.items():
        reference = json.loads((directory / 'result.json').read_text())
        training = reference['neural_training']
        rows.append({'model': model, 'model_seed': 42, 'history_length': 20, 'reused': True,
                     'record_macro_f1': reference['record']['macro_f1'],
                     'observation_macro_f1': reference['observation_60s']['macro_f1'],
                     'validation_macro_f1': training['validation_macro_f1'],
                     'best_epoch': training['best_epoch'], 'epochs_completed': len(training['epochs']),
                     'result_path': str(directory / 'result.json')})
    for model, directory in baseline.items():
        for seed, length in settings:
            output = root / 'runs' / f'unsw_unseen_rich_42_{model}_s{seed}_h{length}'
            args = parser().parse_args([
                '--input', str(paths[0]), '--dataset', 'unsw', '--protocol', 'unseen',
                '--features', 'rich', '--seed', '42', '--model', model, '--neural-epochs', '30',
                '--neural-model-seed', str(seed), '--neural-history-length', str(length), '--output', str(output)])
            result = run(args)
            matched = {name: checksum(output / name) == checksum(directory / name)
                       for name in ('source.json', 'split.json', 'membership.parquet')}
            if not all(matched.values()):
                raise ValueError(f'Data partition changed: {matched}')
            training = result['neural_training']
            rows.append({'model': model, 'model_seed': seed, 'history_length': length, 'reused': False,
                         'record_macro_f1': result['record']['macro_f1'],
                         'observation_macro_f1': result['observation_60s']['macro_f1'],
                         'validation_macro_f1': training['validation_macro_f1'],
                         'best_epoch': training['best_epoch'], 'epochs_completed': len(training['epochs']),
                         'result_path': str(output / 'result.json'), 'matched_baseline_artifacts': matched})
            write_json(root / 'comparison.json', {'runs': rows, 'summary': summarize(rows)})
    assert all(checksum(path) == value for path, value in original.items()), 'Original inputs changed'
    write_json(root / 'provenance.json', {
        'original_inputs_unchanged': True, 'source_sha256': original,
        'code_sha256': {str(p): checksum(p) for p in map(Path, [
            'followup/seed_history.py', 'followup/experiment.py', 'followup/tune_neural.py', 'models/lstm.py', 'models/cnn.py'])},
    })


if __name__ == '__main__':
    main()
