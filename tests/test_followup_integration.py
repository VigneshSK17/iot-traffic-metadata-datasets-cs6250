"""Small end-to-end checks for the optional experiment paths."""

from argparse import Namespace
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import polars as pl

from followup.experiment import run
from test_followup import frame


class ExperimentIntegrationTests(unittest.TestCase):
    def test_pca_history_cnn_and_lstm_artifacts(self):
        with tempfile.TemporaryDirectory(prefix='iot-followup-test-') as directory:
            root = Path(directory)
            source = root / 'fixture.parquet'
            pl.from_pandas(frame()).write_parquet(source)
            variants = [('pca', 'rf', True, False), ('history', 'rf', False, True),
                        ('cnn', 'cnn', False, False), ('lstm', 'lstm', False, False),
                        ('cnn_w4', 'cnn', False, False), ('lstm_w4', 'lstm', False, False)]
            for name, model, pca, history in variants:
                with self.subTest(variant=name), redirect_stdout(io.StringIO()):
                    args = Namespace(input=source, dataset='cic', protocol='unseen', features='compact',
                                     seed=42, model=model, pca=pca, history=history,
                                     original_labels=False, output=root / name)
                    args.neural_width_multiplier = 4 if name.endswith('_w4') else 1
                    result = run(args)
                    if model != 'rf':
                        architecture = result['neural_training']['architecture']
                        self.assertEqual(architecture['width_multiplier'], args.neural_width_multiplier)
                        self.assertGreater(architecture['trainable_parameters'], 0)
                    self.assertTrue((root / name / 'predictions.parquet').exists())
                    self.assertTrue((root / name / 'membership.parquet').exists())
                    self.assertEqual(sum(v['support'] for v in result['record']['per_category'].values()), 60)
                    with self.assertRaises(FileExistsError):
                        run(args)


if __name__ == '__main__':
    unittest.main()
