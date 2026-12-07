"""Tests for the public Python hybrid-matrix API.

Run after building or installing the Python extension:
    python3 scripts/test_hybrid_matrix.py
"""

import unittest

import numpy as np

from oligomatrix import EnergyCalculator, hybrid_matrix


SEQUENCES = [
    "GGACCAGATGCGGTGCCCAGG",
    "TAGTACCTACAAGTCA",
    "CCCTACTGTGTGCATGGG",
    "TCAACTGACAGAAGTGC",
    "CACGGATTCT",
]


class HybridMatrixTests(unittest.TestCase):
    def setUp(self):
        self.settings = {"model": "mathews2004", "threads": 2}

    def test_function_returns_symmetric_contiguous_float32_matrix(self):
        matrix = hybrid_matrix(SEQUENCES, **self.settings)

        self.assertIsInstance(matrix, np.ndarray)
        self.assertEqual(matrix.shape, (len(SEQUENCES), len(SEQUENCES)))
        self.assertEqual(matrix.dtype, np.float32)
        self.assertTrue(matrix.flags.c_contiguous)
        np.testing.assert_array_equal(matrix, matrix.T)

    def test_adjacent_entries_match_full_mfe_matrix(self):
        hybrid = hybrid_matrix(SEQUENCES, **self.settings)
        calculator = EnergyCalculator(**self.settings)

        for i in range(len(SEQUENCES) - 1):
            exact = calculator.matrix([SEQUENCES[i]], [SEQUENCES[i + 1]])
            self.assertEqual(hybrid[i, i + 1], exact[0, 0])
            self.assertEqual(hybrid[i + 1, i], exact[0, 0])

    def test_gap_can_retain_simplified_energy_when_neighbor_checks_pass(self):
        recalculated = hybrid_matrix(SEQUENCES, gap=0.0, **self.settings)
        simplified = hybrid_matrix(SEQUENCES, gap=5.0, **self.settings)
        calculator = EnergyCalculator(**self.settings)
        exact = calculator.matrix([SEQUENCES[0]], [SEQUENCES[3]])[0, 0]

        self.assertEqual(recalculated[0, 3], exact)
        self.assertNotEqual(simplified[0, 3], exact)
        self.assertEqual(simplified[0, 3], simplified[3, 0])

    def test_calculator_method_matches_function(self):
        expected = hybrid_matrix(SEQUENCES, gap=4.0, **self.settings)
        calculator = EnergyCalculator(**self.settings)
        actual = calculator.hybrid_matrix(SEQUENCES, gap=4.0)

        np.testing.assert_array_equal(actual, expected)

    def test_empty_input_returns_empty_square_matrix(self):
        matrix = hybrid_matrix([], **self.settings)

        self.assertEqual(matrix.shape, (0, 0))
        self.assertEqual(matrix.dtype, np.float32)

    def test_invalid_gap_and_sequence_raise_value_error(self):
        for gap in (-1.0, float("nan")):
            with self.subTest(gap=gap):
                with self.assertRaises(ValueError):
                    hybrid_matrix(SEQUENCES, gap=gap, **self.settings)

        with self.assertRaises(ValueError):
            hybrid_matrix(["ACGN"], **self.settings)


if __name__ == "__main__":
    unittest.main()
