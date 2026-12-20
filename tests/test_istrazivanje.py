import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from istrazivanje.ablacija import combinations_of_scores
from istrazivanje.ciklusi import crossings, cycles, history, targets
from istrazivanje.laboratorija import force_windows, imu_signals, reference_events
from istrazivanje.nagib import cross_fit
from istrazivanje.prelazi import expand_turn, neighborhoods, pair_times
from istrazivanje.zajednicko import MODES, fold_ids
from project_locoD.gait.data import SENSORS, channels
from project_locoD.gait.metrics import match_events


class Experiments(unittest.TestCase):
    def test_all_seven_ablations(self):
        groups = dict(combinations_of_scores())
        self.assertEqual(len(groups), 7)
        self.assertEqual(groups["TPDS+KAT+CPO"], list(range(15)))
        self.assertEqual(groups["TPDS+CPO"], list(range(5)) + list(range(10, 15)))
        self.assertEqual(len({tuple(v) for v in groups.values()}), 7)

    def test_same_training_sample(self):
        people = np.repeat(["a", "b", "c"], 100)
        y = np.tile(MODES, 60)
        a, b = fold_ids(people, "b", y, 12, 50)
        np.testing.assert_array_equal(a, fold_ids(people, "b", y, 12, 50)[0])
        self.assertEqual(len(a), 50)
        self.assertNotIn("b", people[a])
        self.assertEqual(set(people[b]), {"b"})

    def test_cross_fitted_slope_never_sees_source_or_test_person(self):
        class Regressor:
            def __init__(self, **kw):
                pass

            def fit(self, x, y):
                self.trained = set(x.ravel())

            def predict(self, x):
                if self.trained.intersection(x.ravel()):
                    raise AssertionError("Ponovljen ispitanik")
                return np.full(len(x), sum(self.trained))

        people = np.repeat(["a", "b", "c"], 3)
        x = np.repeat([1.0, 2.0, 4.0], 3)[:, None]
        with patch("istrazivanje.nagib.ExtraTreesRegressor", Regressor):
            preds, audit = cross_fit(
                x, people, np.tile(["RA", "LW", "RD"], 3), np.tile([5.0, 0, -5.0], 3), ["a", "b", "c"], 42
            )
        np.testing.assert_array_equal(preds["b"], np.repeat([4, 5, 1], 3))
        self.assertEqual(len(audit), 9)
        for row in audit.itertuples():
            self.assertFalse({row.test, row.predicted_for} & set(row.trained_on.split()))


class Laboratory(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(300) / 200
        self.fp = pd.DataFrame(
            {"Header": np.arange(1496) / 1000, "FP1_vy": 12.0, "FP2_vy": 11.0, "FP1_py": 50.0}
        )

    def test_force_windows_do_not_see_future_or_plate_number(self):
        expected = force_windows(self.fp, self.time)
        self.assertEqual(expected.shape, (4, 6))
        np.testing.assert_allclose(expected[0], [23, 23, 0, 1, 23, 23])
        self.fp.loc[1196:, "FP2_vy"] = 100.0
        self.fp["FP1_py"] = -3.0
        changed = force_windows(self.fp, self.time)
        np.testing.assert_array_equal(changed[0], expected[0])
        self.assertGreater(changed[1, 0], expected[1, 0])

    def test_allow_one_ms_edge_but_reject_gaps(self):
        expected = force_windows(self.fp, self.time)
        for frame in [self.fp.iloc[1:], self.fp.iloc[:-1]]:
            np.testing.assert_allclose(force_windows(frame, self.time), expected)
        for frame in [self.fp.drop(index=55), self.fp.iloc[2:], self.fp.assign(FP1_vy=np.nan)]:
            with self.assertRaises(ValueError):
                force_windows(frame, self.time)

    def test_cycles_use_percent_wrap_not_peak(self):
        t = np.arange(5) / 200
        gc = pd.DataFrame({"Header": t, "HeelStrike": [80, 100, 0, 10, 20], "ToeOff": [0, 50, 80, 100, 0]})
        hs, to = reference_events(gc, t)
        np.testing.assert_array_equal(hs, [2])
        np.testing.assert_array_equal(to, [4])
        with self.assertRaises(ValueError):
            reference_events(gc, t + 0.01)
        y = targets(10, {"HeelStrike": [5]})
        np.testing.assert_array_equal(y, [0, 0, 1, 1, 1, 1, 0, 0, 0, 0])

    def test_signal_prefix_and_trial_reset(self):
        rng = np.random.default_rng(7)
        frame = pd.DataFrame({c: rng.normal(size=900) for s in SENSORS for c in channels(s)})
        x = imu_signals(frame)
        np.testing.assert_allclose(x[:100], imu_signals(frame.iloc[:400]))
        starts = np.repeat([0, 100], [100, len(x) - 100])
        hist = history(x, starts, np.array([100]))
        np.testing.assert_allclose(hist.reshape(-1, 9), np.tile(x[100], (hist.size // 9, 1)))

    def test_one_toe_off_and_normalization(self):
        sig = np.arange(600).reshape(100, 6)
        det = {"HeelStrike": np.array([0, 50, 90]), "ToeOff": np.array([30, 60, 62])}
        rows = list(cycles(sig, det))
        self.assertEqual(len(rows), 1)
        a, b, c, v = rows[0]
        self.assertEqual((a, b, c), (0, 30, 50))
        self.assertEqual(v.shape, (3, 101))
        np.testing.assert_array_equal(v[:, [0, -1]], sig[[0, 50], :][:, [1, 3, 5]].T)

    def test_crossings_causal_and_refractory(self):
        p = np.zeros((60, 3))
        p[[1, 2, 3, 8, 17, 50], 1] = 0.9
        np.testing.assert_array_equal(crossings(p)["HeelStrike"], [1, 17, 50])
        np.testing.assert_array_equal(crossings(p[:18])["HeelStrike"], [1, 17])


class Transitions(unittest.TestCase):
    def test_turn_preserves_other_labels(self):
        y = expand_turn(["OTHER"] * 4 + ["LW"], ["turn1", "turn2", "idle", "stand", "walk"])
        np.testing.assert_array_equal(y, ["TURN", "TURN", "OTHER", "OTHER", "LW"])

    def test_timing_and_bounds(self):
        y = ["TRANS"] * 2 + ["LW"] * 10 + ["TRANS"] * 3 + ["RA"] * 6
        g = pd.DataFrame(
            {"truth": y, "state": y, "time_s": np.arange(len(y)) / 10, "label": ["walk-rampascent"] * len(y)}
        )
        events, context = neighborhoods(g)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["delay_s"], 0.2)
        self.assertEqual(len(context), 4)
        self.assertTrue(all(r["accuracy"] == 1 for r in context))

    def test_pairing_agrees_with_original(self):
        refs = [1.0, 1.2, 2.4, 3.9, 4.4]
        pred = [0.3, 0.5, 0.8, 1.4, 2.95, 3.5, 4.7]
        result = list(pair_times(refs, pred))
        self.assertEqual([d for _, d in result], match_events(refs, pred))
        self.assertEqual(len({i for i, _ in result}), len(result))

    def test_entry_point_keeps_outputs_separate(self):
        from istrazivanje import __main__ as cli

        with (
            TemporaryDirectory() as tmp,
            patch.object(cli, "original") as old,
            patch.object(cli, "run_all") as execute,
        ):
            target = Path(tmp) / "report"

            def run(cache, out):
                (out / "izvestaj.md").write_text("test")

            execute.side_effect = run
            with patch("sys.argv", ["istrazivanje", "--out", str(target)]):
                cli.main()
            old.assert_not_called()
            self.assertEqual((target / "izvestaj.md").read_text(), "test")
            with patch("sys.argv", ["istrazivanje", "--sve", "--out", str(target)]):
                cli.main()
            old.assert_called_once()
