import unittest
from copy import deepcopy
from statistics import geometric_mean as gm

import reproduce as run
from agent import math_graph


class Checks(unittest.TestCase):
    def test_catalog(self):
        run.verify()
        s, rows = run.catalog()
        self.assertEqual((s["coverage"]["cuda"], s["coverage"]["p800"]), (2245, 866))
        for k, n, g, w, l in [
            ("cuda", 1504, 1.5123, 1214, 82),
            ("p800", 473, 1.8057, 442, 23),
            ("initial", 473, 1.1917, 351, 111),
            ("evolution", 473, 1.5153, 183, 0),
            ("slow", 126, 0.8090, 23, 75),
            ("strict", 463, 1.8175, 435, 21),
            ("retrieval_paired", 99, 1.0105, 2, 0),
        ]:
            z = s["groups"][k]
            self.assertEqual(
                (z["n"], round(z["gm"], 4), z["wins"], z["losses"]), (n, g, w, l)
            )
        self.assertEqual(s["transitions"]["loss"], {"win": 80, "mixed": 8, "loss": 23})
        self.assertEqual(s["identical_pairs"], 246)
        self.assertEqual(
            (s["coverage"]["on_attempts"], s["coverage"]["off_attempts"]), (120, 110)
        )
        self.assertAlmostEqual(s["groups"]["retrieval_on_parent"]["gm"], 1.11101842)
        self.assertAlmostEqual(s["groups"]["retrieval_off_parent"]["gm"], 1.09948645)

    def test_thresholds_are_strict(self):
        self.assertEqual(run.classify(1.05, 1.08), "mixed")
        self.assertEqual(run.classify(0.94, 0.95), "mixed")
        self.assertEqual(run.classify(0.93, 1.07), "mixed")

    def test_protocol(self):
        plan = run.obj("protocol")
        self.assertEqual(plan["logical"]["S029"], plan["logical"]["S064"])
        task = plan["tasks"]["S029"]
        with self.assertRaises(ValueError):
            math_graph.build(dict(task, hint="a third input"))
        corrupt = deepcopy(plan["logical"]["S029"])
        corrupt["reduction"] = ["j"]
        with self.assertRaises(ValueError):
            math_graph.verify(task, corrupt)
        with self.assertRaises(ValueError):
            math_graph.project(
                {"steps": [{"implements": [0, 1, 2]}]}, plan["logical"]["S029"]
            )
        for v in run.obj("kernel_index").values():
            self.assertEqual([t["shape"] for t in v["inputs"]], plan["shapes"])
            self.assertEqual(
                [v["image_sha256"]], plan["freeze"][v["spec"]][v["role"]]["images"]
            )

    def test_rounds(self):
        s, graphs, trials = run.replay()
        for arm, correct, cross, tokens in [
            ("off", 22, 4, 345840),
            ("on", 24, 6, 320558),
        ]:
            b = s["budget"][arm]
            self.assertEqual(
                (b["slots"], b["correct"], b["cross"], b["total"], b["promotions"]),
                (24, correct, cross, tokens, 0),
            )
            for case in s["final"].values():
                self.assertTrue(case[arm]["vendor_stable"])
        self.assertEqual((len(graphs), len(trials), len(s["reviews"])), (12, 46, 3))
        self.assertEqual((s["forecasts_met"], s["feedback_links"]), (0, 30))
        (saved,) = [v for v in s["reviews"] if v["slot"] == "archive"]
        self.assertFalse(saved["stable"])
        self.assertAlmostEqual(saved["per_process"][1]["gap"], -0.07425)
        final = s["final"]["S064"]["retained"]["vs_start"]
        self.assertTrue(final["stable"])
        for v, n in [(saved, 84), (final, 46)]:
            self.assertEqual(sum(t["won"] for t in v["per_process"]), n)

    def test_fresh_process_and_integrity_checks(self):
        with self.assertRaises(AssertionError):
            run.pair("s", "test", ["p", "p"], [2, 2], [1, 1], gm)
        with self.assertRaises(AssertionError):
            run.pair("s", "test", ["p", "q"], [2, 2], [1, float("nan")], gm)
        t = run.packed("bmm_blocks")["test"]
        t[0]["data"]["S029"]["on"]["position"] = t[0]["data"]["S029"]["off"]["position"]
        with self.assertRaises(AssertionError):
            run.validate_runs(t, 11, {24})
