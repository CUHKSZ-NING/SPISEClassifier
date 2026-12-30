import random
import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from spise import SPISEClassifier


class LabelTests(unittest.TestCase):
    def test_majority_one_preserves_input_and_reverses_probabilities(self):
        X = np.random.default_rng(4).normal(size=(24, 5))
        y = np.array([0] * 6 + [1] * 18)
        y.setflags(write=False)
        model = SPISEClassifier(DecisionTreeClassifier(random_state=7), n_estimators=2)
        random.seed(19)
        model.fit(X, y)
        reversed_prob = model.predict_proba(X)
        random.seed(19)
        model.fit(X, 1 - y)
        np.testing.assert_allclose(reversed_prob.sum(axis=1), 1)
        np.testing.assert_allclose(reversed_prob, model.predict_proba(X)[:, ::-1])

    def test_identical_candidates_are_tied(self):
        X = np.tile(np.arange(5), (12, 1))
        y = np.array([0, 1] * 6)
        model = SPISEClassifier(DecisionTreeClassifier(), n_estimators=2)
        with np.errstate(invalid="raise", divide="raise"):
            model.fit(X, y)
        np.testing.assert_allclose(model.predict_proba(X), .5)
