import contextlib
import io
import json
import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / "skills/semantic-similarity-rating"
spec = spec_from_file_location("ssr_score", SKILL / "scripts" / "ssr_score.py")
scorer = module_from_spec(spec)
spec.loader.exec_module(scorer)


class SkillOutputTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.responses = self.directory / "responses.json"
        self.output = self.directory / "results.json"
        self.first = {"id": "one", "text": "I might try it. It costs a lot.", "extract": "Unlikely to buy."}
        self.write([self.first, {"id": "two", "text": "Maybe"}])

    def write(self, items):
        self.responses.write_text(json.dumps(items), encoding="utf-8")

    def invoke(self, *args):
        command = ["ssr_score", str(self.responses), "--out", str(self.output), *args]
        with (
            patch.object(sys, "argv", command),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            scorer.main()

    def test_ensemble_scores_match_the_exported_distribution(self):
        vectors = {
            self.first["text"]: [0, 0, 0, 0, 1],
            self.first["extract"]: [1, 0, 0, 0, 0],
            "I might try it": [0, 0, 0, 1, 0],
            "It costs a lot": [0.5, 0.5, 0, 0, 0],
            "Maybe": [0, 0, 1, 0, 0],
        }
        with patch.object(scorer, "make_pmf_fn", return_value=vectors.__getitem__):
            self.invoke("--mode", "ensemble")
        raw = self.output.read_text(encoding="utf-8")
        self.assertNotIn("I might", raw)
        out = json.loads(raw)
        self.assertEqual(out["summary"]["all"]["n"], 2)
        first, second = out["items"]
        self.assertEqual(first["mode_used"], "ensemble")
        self.assertEqual(second["mode_used"], "whole (no extract)")
        self.assertEqual(first["score"], round((5 + 1 + (4 + 0.75) / 1.5) / 3, 3))
        for item in [first, second]:
            self.assertAlmostEqual(sum(item["pmf"]), 1, delta=0.00001)
            self.assertAlmostEqual(item["score"], sum(i * p for i, p in enumerate(item["pmf"], 1)), delta=0.00051)

    def test_invalid_input_does_not_initialize_a_model_or_touch_the_output(self):
        self.output.write_text("keep me", encoding="utf-8")
        invalid = [
            [],
            {},
            [self.first, self.first],
            [{"text": "   "}],
            [{"text": "yes", "extract": []}],
            [{"text": "ok", "group": {}}],
            {"responses": [{"text": "no"}]},
        ]
        with patch.object(scorer, "make_pmf_fn", side_effect=AssertionError("model requested")):
            for value in invalid:
                with self.subTest(data_type=type(value).__name__):
                    self.write(value)
                    with self.assertRaises(SystemExit) as error:
                        self.invoke()
                    self.assertEqual(error.exception.code, 2)
                    self.assertEqual(self.output.read_text(encoding="utf-8"), "keep me")

    def test_invalid_anchors_and_temperature_fail_before_model_loading(self):
        custom = self.directory / "bad.json"
        with patch.object(scorer, "make_pmf_fn", side_effect=AssertionError("model requested")):
            for option in ("0", "-1", "nan", "inf"):
                with self.assertRaises(SystemExit):
                    self.invoke("--temperature", option)
            for group in [[], [" "], "bad", [4]]:
                custom.write_text(json.dumps({str(i): group for i in range(1, 6)}), encoding="utf-8")
                with self.assertRaises(SystemExit):
                    self.invoke("--anchors", str(custom))

    def test_out_must_never_replace_the_original_answers(self):
        original = self.responses.read_bytes()
        for destination in [self.responses, self.directory / "link.json"]:
            if destination != self.responses:
                destination.symlink_to(self.responses)
            with patch.object(scorer, "make_pmf_fn", side_effect=AssertionError("model requested")):
                with self.assertRaises(SystemExit) as error:
                    self.invoke("--out", str(destination))
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(self.responses.read_bytes(), original)

    def test_lab_and_plain_list_use_the_same_scales(self):
        for preset in scorer.PRESETS:
            self.assertEqual(set(scorer.load_anchors(preset)), set(range(1, 6)))
        sample = json.loads((SKILL / "assets" / "example_responses.json").read_text(encoding="utf-8"))
        self.write(sample)
        with patch.object(scorer, "make_pmf_fn", return_value=lambda _: [0, 0, 1, 0, 0]):
            self.invoke("--mode", "extract")
        rows = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual({g: summary["n"] for g, summary in rows["summary"].items()}, {"price:300": 3, "price:800": 3})
        self.assertTrue(all(x["mode_used"] == "extract" for x in rows["items"]))
