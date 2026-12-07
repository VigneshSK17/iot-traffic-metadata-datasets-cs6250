"""Validation selection must ignore test outcomes and use deterministic ties."""
import unittest

from followup.tune_neural import choose


class TuningSelectionTests(unittest.TestCase):
    def test_validation_selects_even_when_test_ranking_disagrees(self):
        a={'validation_macro_f1':.9,'test_macro_f1':.1}
        b={'validation_macro_f1':.8,'test_macro_f1':.9}
        self.assertIs(choose([a,b]),a)

    def test_ties_keep_prespecified_grid_order(self):
        a={'validation_macro_f1':.9,'learning_rate':.0003}
        b={'validation_macro_f1':.9,'learning_rate':.003}
        self.assertIs(choose([a,b]),a)


if __name__=='__main__': unittest.main()
