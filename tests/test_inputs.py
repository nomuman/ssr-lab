import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ssr_data import read_concept


class InputTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "concept.json"
        self.extracts = Path(tmp.name) / "extracts.json"
        self.labels = Path(tmp.name) / "labels.json"
        self.data = {
            "concept": "デモ",
            "prices": [300, 500],
            "personas": [{"id": 1, "segment": "a"}],
            "responses": [
                {"persona_id": 1, "price": 300, "text": "試したい。"},
                {"persona_id": 1, "price": 500, "text": "高いです。"},
            ],
        }
        self.write()
        self.extracts.write_text(json.dumps({"1@300": "試す", "1@500": "見送る"}), encoding="utf-8")
        self.labels.write_text(json.dumps({"1@300": 4, "1@500": 2}), encoding="utf-8")

    def write(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")

    def test_both_prices_and_optional_companions(self):
        self.assertEqual(read_concept(self.path), (self.data, None, None))
        data, extracts, labels = read_concept(self.path, self.extracts, self.labels)
        self.assertEqual((data["prices"], extracts["1@500"], labels["1@300"]), ([300, 500], "見送る", 4))

    def test_duplicate_or_partial_responses_fail_before_embedding(self):
        for rows in [[], [self.data["responses"][0]] * 2, [self.data["responses"][0]]]:
            self.data["responses"] = rows
            self.write()
            with self.assertRaises(ValueError):
                read_concept(self.path)

    def test_missing_extractions_cannot_silently_change_the_scoring_method(self):
        for extracts in [{"1@300": "試す"}, {"1@300": "試す", "1@500": " "}, []]:
            self.extracts.write_text(json.dumps(extracts), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_concept(self.path, self.extracts)

    def test_labels_must_be_integers_from_one_to_five(self):
        for label in [True, 6, "4", 2.5]:
            self.labels.write_text(json.dumps({"1@300": label, "1@500": 2}), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_concept(self.path, self.extracts, self.labels)

    def test_every_included_concept_is_accepted_by_the_same_reader(self):
        paths = Path(__file__).resolve().parents[1] / "data"
        for file in paths.glob("*.gold.json"):
            name = file.name.removesuffix(".gold.json")
            with self.subTest(name=name):
                read_concept(paths / (name + ".json"), paths / (name + ".extracts.json"), file)
