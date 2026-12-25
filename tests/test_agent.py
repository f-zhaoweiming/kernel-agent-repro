from statistics import geometric_mean
from unittest import TestCase

from agent import confirmation as gate
from agent import periodic


def effect(start=1, ratios=(1.0153, 1.00576), quartiles=(1.006, 0.9969)):
    pairs = [
        dict(process=start + i, old=64 * r, new=64, ratio=r, q=q, won=16, blocks=20)
        for i, (r, q) in enumerate(zip(ratios, quartiles, strict=True))
    ]
    return dict(
        per_process=pairs,
        noise=0.0001,
        speedup=geometric_mean(ratios),
        stable=all(t["ratio"] > 1.0001 and t["q"] > 1 for t in pairs),
    )


class Confirmation(TestCase):
    def setUp(self):
        self.t = dict(identity="T", effect=effect(), screen_parent="P")
        self.review = effect(3, quartiles=(1.004, 1.002))

    def apply(self, t=None, **overrides):
        args = dict(measured=self.review, parent="P", candidate="T", enabled=True)
        return gate.confirm(t or self.t, **dict(args, **overrides))

    def test_recovered_without_rewriting_training(self):
        self.assertIsNone(gate.winner({"T": self.t}))
        self.assertEqual(gate.nominate({"T": self.t}), "T")
        new = self.apply()
        self.assertIs(new["effect"], self.t["effect"])
        self.assertFalse(new["effect"]["stable"])
        self.assertEqual(gate.winner({"T": new}), "T")
        self.assertNotIn("confirmation", self.t)
        self.assertIsNone(gate.winner({"T": self.apply(enabled=False)}))
        self.assertIsNone(gate.winner({"T": self.apply(measured=effect(3))}))
        self.assertIsNone(gate.nominate({"T": new}))

    def test_challenger_and_incumbent_are_bound(self):
        for args in (
            dict(parent="Q"),
            dict(candidate="Q"),
            dict(measured=effect(2)),
            dict(measured=dict(self.review, noise=0.0002)),
            dict(measured=dict(self.review, speedup=5)),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.apply(**args)
        with self.assertRaises(ValueError):
            self.apply(self.apply())
        with self.assertRaises(ValueError):
            gate.winner({"T": dict(self.apply(), identity="Z")})

    def test_invalid_or_inconsistent_candidates_do_not_use_rechecks(self):
        split = effect(ratios=(1.02, 0.997))
        tied = effect()
        tied["per_process"][0]["won"] = 10
        bad = [
            dict(error="validation"),
            dict(probe_only=True),
            dict(effect=self.review),
            dict(effect=split),
            dict(effect=tied),
            dict(effect=effect(ratios=(1.00001, 1.00002))),
        ]
        self.assertIsNone(
            gate.nominate({str(i): dict(self.t, **row) for i, row in enumerate(bad)})
        )
        self.assertEqual(
            gate.winner(
                {"a": self.apply(), "b": {"effect": dict(self.review, speedup=1.5)}}
            ),
            "b",
        )


class Schedule(TestCase):
    def test_normalize_origin_and_distinguish_coissue(self):
        def test(a, b, ii):
            return periodic.issue_profile(["a", "b"], {"a": a, "b": b, periodic.II: ii})

        self.assertEqual(test(100, 105, 6), test(0, 5, 6))
        self.assertFalse(test(5, 6, 6)["cross_iteration"])
        self.assertFalse(test(6, 6, 6)["cross_iteration"])
        self.assertTrue(test(5, 11, 6)["cross_iteration"])
        self.assertEqual(test(1, 7, 6)["next_iteration_coissue"], 1)
        self.assertEqual(test(1, 8, 6)["next_iteration_coissue"], 0)
        self.assertEqual(test(1, 14, 6)["max_lag"], 2)
