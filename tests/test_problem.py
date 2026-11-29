import unittest
from src.optimization.problem import NumberGuessingProblem


class TestNumberGuessingProblem(unittest.TestCase):
    def test_balanced_tree_identifies_all_numbers(self):
        problem = NumberGuessingProblem(16)
        metrics = problem.evaluate(problem.balanced_solution())
        self.assertTrue(metrics["feasible"])
        self.assertEqual(metrics["average_questions"], 4.0)
        self.assertEqual(metrics["max_questions"], 4)
        self.assertEqual(metrics["nodes"], 31)

    def test_invalid_chromosome_size(self):
        with self.assertRaises(ValueError):
            NumberGuessingProblem(8).decode([0.2, 0.3])

    def test_all_genes_decode_to_valid_tree(self):
        for n in (4, 8, 16):
            problem = NumberGuessingProblem(n)
            for value in (0.0, 0.2, 0.5, 0.9, 1.0):
                metrics = problem.evaluate([value] * (n - 1))
                self.assertTrue(metrics["feasible"])


if __name__ == "__main__":
    unittest.main()
