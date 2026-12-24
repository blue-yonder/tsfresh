# -*- coding: utf-8 -*-
# This file as well as the whole tsfresh package are licenced under the MIT licence (see the LICENCE.txt)
# Maximilian Christ (maximilianchrist.com), Blue Yonder Gmbh, 2016

from builtins import range
from unittest import TestCase

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from tsfresh.transformers.feature_selector import FeatureSelector


class FeatureSelectorTestCase(TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_not_fitted(self):
        selector = FeatureSelector()

        X = pd.DataFrame()

        self.assertRaises(RuntimeError, selector.transform, X)

    def test_extract_relevant_features(self):
        selector = FeatureSelector()
        np.random.seed(42)
        y = pd.Series(np.random.binomial(1, 0.5, 1000))
        X = pd.DataFrame(index=list(range(1000)))

        z = y - np.random.binomial(1, 0.1, 1000) + np.random.binomial(1, 0.1, 1000)
        z[z == -1] = 0
        z[z == 2] = 1

        X["rel1"] = z
        X["rel2"] = y * np.abs(np.random.normal(0, 1, 1000)) + np.random.normal(
            0, 0.1, 1000
        )
        X["rel3"] = y + np.random.normal(0, 1, 1000)
        X["rel4"] = y**2 + np.random.normal(0, 1, 1000)
        X["rel5"] = np.sqrt(y) + np.random.binomial(2, 0.1, 1000)

        X["irr_constant"] = 1.113344

        X["irr1"] = np.random.normal(0, 1, 1000)
        X["irr2"] = np.random.poisson(1, 1000)
        X["irr3"] = np.random.binomial(1, 0.3, 1000)
        X["irr4"] = np.random.normal(0, 1, 1000)
        X["irr5"] = np.random.poisson(1, 1000)
        X["irr6"] = np.random.binomial(1, 0.3, 1000)
        X["irr7"] = np.random.normal(0, 1, 1000)
        X["irr8"] = np.random.poisson(1, 1000)
        X["irr9"] = np.random.binomial(1, 0.3, 1000)

        returned_selector = selector.fit(X, y)
        self.assertIs(returned_selector, selector)
        self.assertEqual(
            sorted(selector.relevant_features), ["rel1", "rel2", "rel3", "rel4", "rel5"]
        )

        new_X = X.copy()

        selected_X = selector.transform(new_X)

        self.assertEqual(
            sorted(selector.relevant_features), sorted(list(selected_X.columns))
        )
        self.assertEqual(len(selector.features), len(X.columns))

    def test_nothing_relevant(self):
        selector = FeatureSelector()

        y = pd.Series(np.random.binomial(1, 0.5, 1000))
        X = pd.DataFrame(index=list(range(1000)))

        X["irr1"] = np.random.normal(0, 1, 1000)
        X["irr2"] = np.random.normal(2, 1, 1000)

        selector.fit(X, y)

        transformed_X = selector.transform(X.copy())

        self.assertEqual(list(transformed_X.columns), [])
        self.assertEqual(list(transformed_X.index), list(X.index))

    def test_with_numpy_array(self):
        selector = FeatureSelector()

        y = pd.Series(np.random.binomial(1, 0.5, 1000))
        X = pd.DataFrame(index=list(range(1000)))

        X["irr1"] = np.random.normal(0, 1, 1000)
        X["rel1"] = y

        y_numpy = y.values
        X_numpy = X.values

        selector.fit(X, y)
        selected_X = selector.transform(X)

        selector.fit(X_numpy, y_numpy)
        selected_X_numpy = selector.transform(X_numpy)

        self.assertTrue((selected_X_numpy == selected_X.values).all())

        self.assertTrue(selected_X_numpy.shape, (1, 1000))

    def test_numpy_target_preserves_dataframe_row_order(self):
        y = np.tile([0, 1], 30)
        for index in [np.arange(60) + 100, np.random.RandomState(42).permutation(60)]:
            with self.subTest(index=index):
                X = pd.DataFrame(
                    {"signal": y, "noise": np.tile([0, 0, 1, 1], 15)}, index=index
                )
                selector = FeatureSelector(n_jobs=0).fit(X, y)
                self.assertEqual(selector.relevant_features, ["signal"])
                pd.testing.assert_frame_equal(selector.transform(X), X[["signal"]])

                # Explicit Series targets retain their label-based alignment.
                target = pd.Series(y, index=X.index).sort_index()
                aligned = FeatureSelector(n_jobs=0).fit(X, target)
                self.assertEqual(aligned.relevant_features, selector.relevant_features)
                np.testing.assert_array_equal(aligned.p_values, selector.p_values)

    def test_numpy_target_in_cross_validation(self):
        y = np.tile([0, 1], 30)
        X = pd.DataFrame(
            {"signal": y, "noise": np.tile([0, 0, 1, 1], 15)},
            index=np.arange(60) + 100,
        )
        pipeline = make_pipeline(
            FeatureSelector(n_jobs=0), DecisionTreeClassifier(random_state=0)
        )
        scores = cross_val_score(
            pipeline, X, y, cv=StratifiedKFold(3), n_jobs=1, error_score="raise"
        )
        np.testing.assert_array_equal(scores, np.ones(3))

    def test_feature_importance(self):
        selector = FeatureSelector()
        self.assertIsNone(selector.feature_importances_)

        y = pd.Series(np.random.binomial(1, 0.5, 1000))
        X = pd.DataFrame(index=list(range(1000)))

        X["irr1"] = np.random.normal(0, 1, 1000)
        X["rel1"] = y

        selector.fit(X, y)

        self.assertEqual(selector.feature_importances_.shape, (2,))

    def test_feature_importance(self):
        selector = FeatureSelector()
        self.assertIsNone(selector.p_values)

        y = pd.Series(np.random.binomial(1, 0.5, 1000))
        X = pd.DataFrame(index=list(range(1000)))

        X["irr1"] = np.random.normal(0, 1, 1000)
        X["rel1"] = y

        selector.fit(X, y)

        self.assertEqual(selector.p_values.shape, (2,))
        np.testing.assert_almost_equal(
            selector.p_values, 1.0 - selector.feature_importances_
        )

    def test_multiclass_relevant_features_selected(self):
        y0 = np.zeros(100)
        y1 = np.repeat(1, 100)
        y2 = np.repeat(2, 100)
        y_multi = pd.Series(np.uint8(np.concatenate([y0, y1, y2])))
        X_multi = pd.DataFrame()
        X_multi["irrelevant"] = np.concatenate([np.zeros(298), np.array([0.01, -0.01])])
        X_multi["relevant"] = X_multi["irrelevant"].copy()
        X_multi.loc[y_multi == 0, "relevant"] = np.random.uniform(2, 3, 100)

        selector = FeatureSelector(
            multiclass=True, n_significant=3, ml_task="classification"
        )

        selector.fit(X_multi, y_multi)

        self.assertEqual(selector.relevant_features, ["relevant"])

    def test_multiclass_importance_p_values(self):
        y0 = np.zeros(100)
        y1 = np.repeat(1, 100)
        y2 = np.repeat(2, 100)
        y = pd.Series(np.uint8(np.concatenate([y0, y1, y2])))
        X = pd.DataFrame(index=list(range(300)))

        X["irr1"] = np.random.normal(0, 1, 300)
        X["rel1"] = y

        selector = FeatureSelector(
            multiclass=True,
            ml_task="classification",
            n_significant=2,
            multiclass_p_values="all",
        )
        selector.fit(X, y)

        self.assertEqual(selector.p_values.shape, (2, 3))
        self.assertEqual(selector.feature_importances_.shape, (2, 3))

        selector = FeatureSelector(
            multiclass=True,
            ml_task="classification",
            n_significant=2,
            multiclass_p_values="min",
        )
        selector.fit(X, y)

        self.assertEqual(selector.p_values.shape, (2,))
        self.assertEqual(selector.feature_importances_.shape, (2,))

    def test_multiclass_importance_names_keep_class_labels(self):
        rng = np.random.default_rng(42)
        y = pd.Series(["apple", "pea", "versicolor"] * 50)
        X = pd.DataFrame({"rel": y.map(len), "irr": rng.normal(size=len(y))})
        X["rel"] += rng.normal(size=len(y))

        selector = FeatureSelector(
            multiclass=True, ml_task="classification", multiclass_p_values="all"
        )
        selector.fit(X, y)

        assert set(selector.feature_importances_.columns) == {
            "importance_apple",
            "importance_pea",
            "importance_versicolor",
        }
        for label in y.unique():
            pd.testing.assert_series_equal(
                selector.feature_importances_[f"importance_{label}"],
                1.0 - selector.p_values[f"p_value_{label}"],
                check_names=False,
            )

    def test_multiclass_max_avg_p_values(self):
        y0 = np.zeros(100)
        y1 = np.repeat(1, 100)
        y2 = np.repeat(2, 100)
        y = pd.Series(np.uint8(np.concatenate([y0, y1, y2])))
        X = pd.DataFrame(index=list(range(300)))

        X["irr1"] = np.random.normal(0, 1, 300)
        X["rel1"] = y

        selector = FeatureSelector(
            multiclass=True,
            ml_task="classification",
            n_significant=2,
            multiclass_p_values="max",
        )
        selector.fit(X, y)

        assert (selector.p_values > 0.1).all()
        selector = FeatureSelector(
            multiclass=True,
            ml_task="classification",
            n_significant=2,
            multiclass_p_values="avg",
        )
        selector.fit(X, y)

        assert (selector.p_values > 0.1).all()
