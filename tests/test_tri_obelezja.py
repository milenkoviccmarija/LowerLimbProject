import unittest
import numpy as np
import pandas as pd
from tri_obelezja.obelezja import smooth, trajectories, fit_templates, inputs, CYCLE
from tri_obelezja.model import describe, fold_assignment, decision_rows
from tri_obelezja.priprema import MODES


class ThreeFeatures(unittest.TestCase):
    def test_linear_fit(self):
        line = np.linspace(-40, 70, 190)
        for n in [20,40]:
            np.testing.assert_allclose(smooth(line,n)[n:], line[n:],atol=1e-10)

    def test_no_future(self):
        a = np.random.default_rng(12).normal(size=(1100,6))
        z = trajectories(a)
        np.testing.assert_allclose(z[:400], trajectories(a[:800]),atol=1e-10)
        np.testing.assert_allclose(describe(z,[399]),describe(z[:400],[399]),atol=1e-10)
        self.assertEqual(describe(z,[399]).shape,(1,110))

    def test_formula(self):
        from scipy.stats import multivariate_normal
        rng = np.random.default_rng(42)
        z = rng.normal(size=(5000,6))
        z[:,5] %= 2*np.pi
        t = fit_templates(z, np.repeat(MODES,1000))
        x = inputs(z, np.array([119,299]), t)
        np.testing.assert_allclose(x.reshape(2,3,5).sum(2), 1.)
        mu, inv, _ = t[2]
        d = np.array([multivariate_normal.pdf(z[119,3:5],m,np.linalg.inv(c)) for m,c in zip(mu,inv)])
        np.testing.assert_allclose(x[0,10:],d/d.sum())
        for i in range(2):
            mu, inv, _ = t[i]
            scores = []
            for m in range(5):
                score = 0.
                for row in z[70:120]:
                    idx = 36*m+int(36*row[5]/(2*np.pi))
                    score += multivariate_normal.pdf(row[2:3] if i else row[:2],mu[idx],np.linalg.inv(inv[idx]))
                scores.append(score)
            np.testing.assert_allclose(x[0,5*i:5*i+5],np.array(scores)/sum(scores))

    def test_groups(self):
        meta = pd.DataFrame({'sample': np.tile(np.arange(150),50), 'truth':np.repeat(list(MODES)*10,150),
                             'recording':np.repeat(np.arange(10),750)})
        meta['f'] = fold_assignment(meta)
        self.assertEqual(meta.f.nunique(),5)
        self.assertEqual(meta.groupby('recording').f.nunique().max(),1)
        self.assertTrue((meta['sample'].to_numpy()[decision_rows(meta)] >= CYCLE-1).all())

    def test_flat(self):
        z = trajectories(np.zeros((600,6)))
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue(np.isfinite(describe(z,[119])).all())
