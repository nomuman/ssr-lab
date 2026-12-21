import json
import unittest
from pathlib import Path

from ssr_metrics import average_ranks, spearman


class RankCorrelationTest(unittest.TestCase):
    def test_tied_ratings_share_their_average_rank(self):
        self.assertEqual(average_ranks([4, 2, 2, 1, 4]), [4.5, 2.5, 2.5, 1, 4.5])
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [1, 2, 2, 3]), (9 / 10) ** 0.5)

    def test_changing_the_order_of_reviews_does_not_change_the_result(self):
        rows = [(1, 1.2), (1, 2.4), (4, 4.4), (2, 3.6), (4, 3.3)]
        expected = spearman(*zip(*rows))
        self.assertAlmostEqual(expected, spearman(*zip(*reversed(rows))))
        self.assertAlmostEqual(expected, spearman(*zip(*sorted(rows))))

    def test_undefined_coefficient_has_a_json_null_representation(self):
        self.assertIsNone(spearman([1, 1, 1], [2, 3, 4]))
        self.assertIsNone(spearman([1], [5]))
        with self.assertRaises(ValueError):
            spearman([1, 2], [1])
        with self.assertRaises(ValueError):
            spearman([1, float("nan")], [2, 3])

    def test_each_published_coefficient_matches_the_underlying_scores(self):
        path = Path(__file__).resolve().parents[1] / "benchmark_results.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        for method, scores in result["scores"].items():
            self.assertEqual(len(scores), len(result["items"]))
            for concept in [None, *result["per_concept"]]:
                with self.subTest(method=method, concept=concept):
                    ratings = [
                        (item["gold"], value)
                        for item, value in zip(result["items"], scores)
                        if concept is None or item["concept"] == concept
                    ]
                    group = result["methods"] if concept is None else result["per_concept"][concept]
                    self.assertEqual(group[method]["spearman"], round(spearman(*zip(*ratings)), 3))

    def test_public_review_summary_contains_sampling_parameters_and_no_review_ids(self):
        root = Path(__file__).resolve().parents[1] / "validation"
        report = json.loads((root / "marc_ja_results.json").read_text(encoding="utf-8"))
        self.assertNotIn("sample_ids", report)
        self.assertEqual(report["sampling"], {"seed": 42, "reviews_per_star": 200})

    def test_early_experiments_use_the_published_two_decimal_scores_for_ranking(self):
        path = Path(__file__).resolve().parents[1] / "legacy/methods_results.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        labels = [x["gold"] for x in report["items"]]
        for method in report["results"]:
            with self.subTest(method=method["method"]):
                self.assertEqual(method["spearman"], round(spearman(method["scores"], labels), 3))
