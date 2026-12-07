"""Validate saved follow-up predictions and product separation, independently of fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl


def validate(root):
    checked = []
    for path in sorted(Path(root).glob('runs/*/result.json')):
        result = json.loads(path.read_text())
        membership = pl.scan_parquet(path.parent / 'membership.parquet')
        if result['protocol'] == 'unseen':
            roles = membership.group_by('product_group').agg(
                (pl.col('split') == 'test').any().alias('test'),
                (pl.col('split') != 'test').any().alias('fit'))
            assert not roles.filter(pl.col('test') & pl.col('fit')).collect().height, path.parent
        categories = result['categories']
        for split in ['train', 'test'] + ([] if result['protocol'] == 'audit_random' else ['validation']):
            found = membership.filter(pl.col('split') == split).select(pl.col('category').unique()).collect()
            assert set(found['category']) == set(categories), (path.parent, split)
        predictions = pl.scan_parquet(path.parent / 'predictions.parquet')
        probability_names = ['probability:' + c for c in categories]
        check = predictions.select(
            pl.len().alias('rows'), pl.col('record_id').n_unique().alias('unique'),
            (pl.sum_horizontal(probability_names) - 1).abs().max().alias('sum_error'),
            pl.all_horizontal([pl.col(c).is_finite() & pl.col(c).is_between(0, 1)
                               for c in probability_names]).all().alias('valid'))
        rows, unique, error, valid = check.collect().row(0)
        assert rows == unique and error < 1e-5 and valid, path.parent
        counts = predictions.group_by('actual', 'predicted').len().collect()
        matrix = np.zeros((len(categories), len(categories)), dtype=np.int64)
        for actual, predicted, count in counts.iter_rows():
            matrix[categories.index(actual), categories.index(predicted)] = count
        np.testing.assert_array_equal(matrix, result['record']['confusion_matrix'])
        denom = matrix.sum(0) + matrix.sum(1)
        f1 = np.divide(2 * matrix.diagonal(), denom, out=np.zeros(len(categories)), where=denom > 0)
        assert np.isclose(f1.mean(), result['record']['macro_f1']), path.parent
        observations = pl.scan_parquet(path.parent / 'observations.parquet')
        assert observations.select(pl.col('record_count').sum()).collect().item() == rows, path.parent
        checked.append(path.parent.name)
    return {'completed_runs_checked': len(checked), 'checks': [
        'unique prediction IDs', 'finite normalized probabilities', 'declared category support',
        'unseen product separation', 'prediction/confusion-matrix agreement',
        'independent macro-F1 calculation', 'observation record-count reconciliation'], 'runs': checked}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.results), indent=2))
