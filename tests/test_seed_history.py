"""Seeds must not change partitions; history clipping must preserve target alignment."""
from argparse import Namespace
from pathlib import Path
from contextlib import redirect_stdout
import io
import tempfile
import unittest

import numpy as np
import polars as pl
import torch

from followup.experiment import run
from models.lstm import Flows, make_batch
from test_followup import frame


class SeedHistoryTests(unittest.TestCase):
    def test_seed_and_history_leave_data_and_endpoint_samples_fixed(self):
        captured = []

        def inspect(train, validation, test, train_ids, val_ids, count, model, output, *settings):
            captured.append((train, validation, test, train_ids, val_ids, settings[-1]))
            return np.full((len(test.labels), count), 1 / count), None

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = root / 'flows.parquet'
            pl.from_pandas(frame()).write_parquet(source)
            for seed, length in [(42, 20), (43, 5)]:
                args = Namespace(input=source, dataset='cic', protocol='unseen', features='compact',
                                 seed=42, model='cnn', pca=False, history=False, original_labels=False,
                                 output=root / f's{seed}', neural_model_seed=seed, neural_history_length=length)
                result = run(args, neural_runner=inspect)
                self.assertEqual(result['model_seed'], seed)
                self.assertEqual(result['assignment_seed'], 42)
                self.assertEqual(result['settings']['history_length'], length)
            for a, b in zip(captured[0][:3], captured[1][:3]):
                for name in ['features', 'labels', 'flow_ids']:
                    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
                np.testing.assert_array_equal(b.lengths, a.lengths.clip(max=5))
            for i in [3, 4]:
                np.testing.assert_array_equal(captured[0][i], captured[1][i])
            self.assertEqual([c[-1] for c in captured], [42, 43])

    def test_short_history_keeps_latest_records_and_zero_padding(self):
        features = np.arange(30, dtype=np.float32).reshape(10, 3)
        flows = Flows(features, np.zeros(10, dtype=np.int64),
                      np.arange(1, 11).clip(max=3), np.arange(10))
        values, lengths, _ = make_batch(flows, np.array([5, 9]), None, torch.device('cpu'))
        np.testing.assert_array_equal(values[0, :3], features[3:6])
        np.testing.assert_array_equal(values[1, :3], features[7:10])
        self.assertTrue((values[:, 3:] == 0).all())
        np.testing.assert_array_equal(lengths, [3, 3])


if __name__ == '__main__':
    unittest.main()
