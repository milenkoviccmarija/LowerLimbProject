import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from project_locoD import loco
from project_locoD.gait.angles import angle_splits
from project_locoD.gait.context import history
from project_locoD.gait.data import SENSORS, channels, reference, windows
from project_locoD.gait.experiment import inner_split, splits
from project_locoD.gait.holdout import verify_independent
from project_locoD.gait.metrics import confirmed_onsets, match_events, onsets, segments
from project_locoD.gait.model import matrix, phase_features, smooth


def synthetic(n=800):
    rng = np.random.default_rng(16)
    return pd.DataFrame({"time_s": np.arange(n) / 200,
                         **{k: rng.normal(size=n) for s in SENSORS for k in channels(s)}})


class GaitFeatures(unittest.TestCase):
    def test_prefix_has_no_future_or_label_dependency(self):
        data = synthetic()
        _, end, full = windows(data, SENSORS)
        self.assertEqual(end[:2].tolist(), [239, 259])
        prefix = data.iloc[:520].copy()
        prefix["label"] = "rampascent"
        prefix["rampIncline"] = 12.4
        _, few, partial = windows(prefix, SENSORS)
        a, b = matrix(full, "full"), matrix(partial, "full")
        np.testing.assert_allclose(a[:len(few)], b, atol=1e-6)
        np.testing.assert_allclose(history(a, np.zeros(len(a)))[:len(b)],
                                   history(b, np.zeros(len(b))), atol=1e-6)

    def test_thigh_alone(self):
        data = synthetic()
        thigh_only = data[["time_s", *channels("thigh")]]
        _, _, one = windows(thigh_only, ["thigh"])
        _, _, full = windows(data, SENSORS)
        np.testing.assert_array_equal(matrix(one, "thigh"), matrix(full, "thigh"))
        with self.assertRaisesRegex(ValueError, "Missing"):
            windows(thigh_only, SENSORS)

    def test_quality_checks(self):
        for value in (np.nan, np.inf):
            data = synthetic()
            data.loc[8, "thigh_Gyro_X"] = value
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                windows(data, SENSORS)
        with self.assertRaisesRegex(ValueError, "200 Hz"):
            windows(synthetic().drop(index=500), SENSORS)
        with self.assertRaisesRegex(ValueError, "240"):
            windows(synthetic(239), SENSORS)
        data = synthetic()
        data[channels("thigh")] = 0
        with self.assertRaisesRegex(ValueError, "Constant"):
            windows(data, SENSORS)

    def test_reference_uses_measured_angle_and_never_labels_stairs_as_flat(self):
        t = np.arange(5)/200
        labels = ["walk", "rampascent", "rampdescent", "walk-stairascent", "stairascent"]
        info = dict(labels=pd.DataFrame({"Header": t, "Label": labels}), file=r"X:\a\ramp_2_l_01.mat",
                    rampIncline=7.795, labelError=np.zeros(3))
        with patch("project_locoD.gait.data.matio.load_from_mat", return_value=info):
            source, _, target, angle = reference("source.mat", t)
            self.assertEqual(source, "ramp_2_l_01")
            self.assertEqual(target.tolist(), ["LW", "RA", "RD", "TRANS", "SA"])
            np.testing.assert_allclose(angle, [0, 7.795, -7.795, np.nan, np.nan])
            with self.assertRaisesRegex(ValueError, "timestamps"):
                reference("source.mat", t + 1)
            info["rampIncline"] = np.nan
            with self.assertRaisesRegex(ValueError, "rampIncline"):
                reference("source.mat", t)


class Independence(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(dict(subject=np.repeat(["A", "B", "C"], 20),
                                    recording=np.repeat(np.arange(30), 2),
                                    truth=np.tile(["LW", "RA"], 30)))

    def test_no_overlap_in_test_and_calibration(self):
        tested = []
        for fold, (train, test) in enumerate(splits(self.df, "loso")):
            a, b = inner_split(self.df, train, fold)
            parts = [set(self.df.subject.iloc[idx]) for idx in (a, b, test)]
            self.assertEqual(sum(map(len, parts)), len(set.union(*parts)))
            tested.extend(test)
        self.assertEqual(sorted(tested), list(range(len(self.df))))
        with self.assertRaisesRegex(ValueError, "two real subjects"):
            list(splits(self.df.iloc[:20], "loso"))

    def test_source_groups_never_split(self):
        for train, test in splits(self.df, "recording"):
            self.assertFalse(set(self.df.recording.iloc[train]) & set(self.df.recording.iloc[test]))

    def test_no_repeated_subject_or_renamed_file(self):
        model = dict(subjects=["AB06"], train_hashes={"known"})
        with self.assertRaises(ValueError):
            verify_independent(model, ["AB06"], [])
        with self.assertRaises(ValueError):
            verify_independent(model, ["AB07"], ["known"])
        verify_independent(model, ["AB07"], ["new"])

    def test_joint_holdout(self):
        people = np.repeat(["a", "b"], 3)
        degrees = np.tile([5., 8., 12.], 2)
        seen = []
        for who, angle, train, test in angle_splits(people, degrees):
            self.assertNotIn(angle, degrees[train])
            self.assertNotIn(who, people[train])
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(6)))


class ProjectLayout(unittest.TestCase):
    def test_training_and_final_test_use_separate_subjects(self):
        with patch("sys.argv", ["loco.py", "run"]), patch.object(loco, "benchmark") as train:
            loco.main()
        roots, cache, out, models = train.call_args.args
        self.assertEqual(roots, [Path(__file__).resolve().parents[1] / "Ispitanici/Obuka"])
        self.assertEqual((out, models), (loco.PROJECT / "Rezultati", loco.PROJECT / "Modeli"))
        self.assertFalse(cache.exists())
        with patch("sys.argv", ["loco.py", "holdout"]), patch.object(loco, "holdout") as test:
            loco.main()
        roots, cache, source, target = test.call_args.args
        self.assertEqual(roots, [Path(__file__).resolve().parents[1] / "Ispitanici/Zavrsni_test"])
        self.assertEqual((source, target), (models, out / "Zavrsni_test"))
        self.assertFalse(cache.exists())

    def test_custom_training_leaves_final_models_alone(self):
        args = ["loco.py", "run", "--roots", "Ispitanici/Obuka/AB06"]
        with patch("sys.argv", args), patch.object(loco, "benchmark") as train:
            loco.main()
        _, _, out, models = train.call_args.args
        self.assertNotEqual(out, loco.REPORTS)
        self.assertNotEqual(models, loco.MODELS)
        self.assertEqual(models.parent, out)


class TemporalLogic(unittest.TestCase):
    def test_reset_at_trial_start(self):
        x = np.repeat([[1., 0.], [0., 1.]], 3, axis=0)
        trial = np.repeat(["a", "b"], 3)
        np.testing.assert_array_equal(smooth(x, trial), x)
        np.testing.assert_array_equal(phase_features(x, trial), np.column_stack([x, x]))
        z = np.repeat(x[:, :1], 3*26, axis=1)
        np.testing.assert_array_equal(history(z, trial)[3], np.zeros(3*16*7))

    def test_confirmation_is_not_backdated_or_double_counted(self):
        y = np.array(["LW", "TRANS", "LW", "TRANS", "TRANS", "TRANS", "LW", "TRANS"])
        t = np.arange(len(y)) / 10
        np.testing.assert_array_equal(confirmed_onsets(t, y), [.5])
        np.testing.assert_array_equal(onsets(t, y), [.1, .3, .7])
        self.assertEqual(len(match_events([.2], [.1, .2, .4])), 1)
        self.assertEqual(len(match_events([.2], [.8])), 0)
        self.assertEqual(len(confirmed_onsets(t, ["TRANS"]*len(t))), 0)
        self.assertEqual(segments(t, y).windows.sum(), len(t))


if __name__ == "__main__":
    unittest.main()
