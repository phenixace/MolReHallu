"""Run with: python -m unittest discover -s figures -p 'test_fig4_data.py'."""

import unittest
from pathlib import Path

from fig4_data import eligible_records, exact_mcnemar, fig4_statistics, paired_summary


class Fig4DataTests(unittest.TestCase):
    def test_pairing_excludes_missing_conditions_and_original_errors(self):
        rows = [
            {"uid": "a", "task": "cap2mol", "base_correct": 1,
             "wrong_input_dperf": -1, "all_wrong_cot_dperf": 0},
            {"uid": "b", "task": "cap2mol", "base_correct": 1,
             "all_wrong_cot_dperf": -1},
            {"uid": "c", "task": "cap2mol", "base_correct": 1,
             "wrong_input_dperf": None, "all_wrong_cot_dperf": 0},
            {"uid": "d", "task": "cap2mol", "base_correct": 0,
             "wrong_input_dperf": 0, "all_wrong_cot_dperf": 0},
        ]
        summary = paired_summary(rows, "translate")
        self.assertEqual(summary["n_paired"], 1)
        self.assertEqual(summary["input"]["flips"], 1)
        self.assertEqual(summary["trace"]["flips"], 0)

    def test_missing_condition_is_not_zero(self):
        with self.assertRaises(ValueError):
            eligible_records([], "translate", ("wrong_input",))

    def test_invalid_correctness_change_is_rejected(self):
        with self.assertRaises(ValueError):
            eligible_records([{"uid": "bad", "task": "cap2mol", "base_correct": 1,
                               "wrong_input_dperf": 1}], "translate", ("wrong_input",))

    def test_exact_test_boundaries(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(5, 5), 1)
        self.assertEqual(exact_mcnemar(5, 0), 0.0625)
        self.assertEqual(exact_mcnemar(0, 5), 0.0625)

    def test_released_counts(self):
        stats = fig4_statistics(Path(__file__).resolve().parents[1] / "data" / "raw")
        expected = [(669, 276, 34), (642, 269, 29), (973, 395, 20),
                    (599, 230, 33), (432, 71, 4), (612, 475, 70)]
        for row, (n, input_flips, trace_flips) in zip(stats["panel_d"], expected):
            self.assertEqual((row["n_paired"], row["input"]["flips"], row["trace"]["flips"]),
                             (n, input_flips, trace_flips))
            self.assertLess(row["mcnemar_p_two_sided"], 1e-15)
        synonyms = [row for row in stats["panel_b"] if row["condition"] == "syn_cot"]
        self.assertEqual([row["n"] for row in synonyms], [4936, 4149])


if __name__ == "__main__":
    unittest.main()
