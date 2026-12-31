# -*- coding: utf-8 -*-
# This file as well as the whole tsfresh package are licenced under the MIT licence (see the LICENCE.txt)
# Maximilian Christ (maximilianchrist.com), Blue Yonder Gmbh, 2016

import warnings
from builtins import range
from unittest import TestCase

import numpy as np
import numpy.testing as npt
import pandas as pd
import pandas.testing as pdt
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from tsfresh.transformers.per_column_imputer import PerColumnImputer


class PerColumnImputerTestCase(TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_not_fitted(self):
        imputer = PerColumnImputer()

        X = pd.DataFrame()

        self.assertRaises(NotFittedError, imputer.transform, X)

    def test_pipeline_fitted_state(self):
        data = np.array([[-np.inf], [np.inf], [np.nan], [1.0], [3.0]])
        expected = np.array([[1.0], [3.0], [2.0], [1.0], [3.0]])

        for X in (pd.DataFrame(data, columns=["a"]), data):
            with self.subTest(input_type=type(X).__name__):
                pipeline = Pipeline([("imputer", PerColumnImputer())])
                with self.assertRaises(NotFittedError):
                    check_is_fitted(pipeline.named_steps["imputer"])
                with self.assertRaises(NotFittedError):
                    pipeline.transform(X.copy())

                pipeline.fit(X.copy())
                check_is_fitted(pipeline.named_steps["imputer"])
                result = pipeline.transform(X.copy())
                self.assertTrue(np.isfinite(result.to_numpy()).all())
                npt.assert_array_equal(result.to_numpy(), expected)

                cloned = clone(pipeline)
                with self.assertRaises(NotFittedError):
                    check_is_fitted(cloned.named_steps["imputer"])
                with self.assertRaises(NotFittedError):
                    cloned.transform(X.copy())

    def test_failed_fit_is_not_fitted(self):
        X = pd.DataFrame({"a": [1.0]})
        for preset in (
            "col_to_NINF_repl_preset",
            "col_to_PINF_repl_preset",
            "col_to_NAN_repl_preset",
        ):
            with self.subTest(preset=preset):
                imputer = PerColumnImputer(**{preset: {"missing": 0}})
                with self.assertRaises(ValueError):
                    imputer.fit(X)
                with self.assertRaises(NotFittedError):
                    check_is_fitted(imputer)
                with self.assertRaises(NotFittedError):
                    imputer.transform(X.copy())

    def test_only_nans_and_infs(self):
        imputer = PerColumnImputer()

        X = pd.DataFrame(index=list(range(100)))

        X["NaNs"] = np.nan * np.ones(100)
        X["PINF"] = np.inf * np.ones(100)
        X["NINF"] = -np.inf * np.ones(100)

        with warnings.catch_warnings(record=True) as w:
            imputer.fit(X)
            self.assertEqual(len(w), 1)
            warning_msg = str(w[0].message)
            self.assertIn("'NaNs'", warning_msg)
            self.assertIn("'PINF'", warning_msg)
            self.assertIn("'NINF'", warning_msg)
            self.assertIn(
                "did not have any finite values. Filling with zeros.", warning_msg
            )

        selected_X = imputer.transform(X)

        self.assertTrue((selected_X.values == 0).all())

    def test_with_numpy_array(self):
        imputer = PerColumnImputer()

        X = pd.DataFrame(index=list(range(100)))

        X["NaNs"] = np.nan * np.ones(100)
        X["PINF"] = np.inf * np.ones(100)
        X["NINF"] = -np.inf * np.ones(100)

        X_numpy = X.values.copy()

        with warnings.catch_warnings(record=True) as w:
            imputer.fit(X)
            self.assertEqual(len(w), 1)
            warning_msg = str(w[0].message)
            self.assertIn("'NaNs'", warning_msg)
            self.assertIn("'PINF'", warning_msg)
            self.assertIn("'NINF'", warning_msg)
            self.assertIn(
                "did not have any finite values. Filling with zeros.", warning_msg
            )

        selected_X = imputer.transform(X)

        # re-initialize for new dicts
        imputer = PerColumnImputer()
        with warnings.catch_warnings(record=True) as w:
            imputer.fit(X_numpy)
            self.assertEqual(len(w), 1)
            warning_msg = str(w[0].message)
            self.assertIn("0", warning_msg)
            self.assertIn("1", warning_msg)
            self.assertIn("2", warning_msg)
            self.assertIn(
                "did not have any finite values. Filling with zeros.", warning_msg
            )

        selected_X_numpy = imputer.transform(X_numpy)

        npt.assert_array_equal(selected_X.values, selected_X_numpy.values)

        self.assertTrue(selected_X_numpy.shape, (1, 100))

    def test_standard_replacement_behavior(self):
        imputer = PerColumnImputer()

        data = [-np.inf, np.inf, np.nan, 100.0, -100.0, 1.0, 1.0]
        truth = [-100.0, 100.0, 1.0, 100.0, -100.0, 1.0, 1.0]
        X = pd.DataFrame({"a": data})
        true_X = pd.DataFrame({"a": truth})

        imputer.fit(X)
        selected_X = imputer.transform(X)

        pdt.assert_frame_equal(selected_X, true_X)

    def test_partial_preset_col_to_NINF_given(self):
        data = [-np.inf, np.inf, np.nan, 100.0, -100.0, 1.0, 1.0]
        truth = [-100.0, 100.0, 1.0, 100.0, -100.0, 1.0, 1.0]
        X = pd.DataFrame({"a": data})
        true_X = pd.DataFrame({"a": truth})

        col_to_min = {"a": -100}
        imputer = PerColumnImputer(col_to_NINF_repl_preset=col_to_min)

        imputer.fit(X)
        selected_X = imputer.transform(X)

        pdt.assert_frame_equal(selected_X, true_X)

    def test_partial_preset_col_to_PINF_given(self):
        data = [-np.inf, np.inf, np.nan, 100.0, -100.0, 1.0, 1.0]
        truth = [-100.0, 100.0, 1.0, 100.0, -100.0, 1.0, 1.0]
        X = pd.DataFrame({"a": data})
        true_X = pd.DataFrame({"a": truth})

        col_to_max = {"a": 100}
        imputer = PerColumnImputer(col_to_PINF_repl_preset=col_to_max)

        imputer.fit(X)
        selected_X = imputer.transform(X)

        pdt.assert_frame_equal(selected_X, true_X)

    def test_partial_preset_col_to_NAN_given(self):
        data = [-np.inf, np.inf, np.nan, 100.0, -100.0, 1.0, 1.0]
        truth = [-100.0, 100.0, 1.0, 100.0, -100.0, 1.0, 1.0]
        X = pd.DataFrame({"a": data})
        true_X = pd.DataFrame({"a": truth})

        col_to_median = {"a": 1}
        imputer = PerColumnImputer(col_to_NAN_repl_preset=col_to_median)

        imputer.fit(X)
        selected_X = imputer.transform(X)

        pdt.assert_frame_equal(selected_X, true_X)

    def test_different_shapes_fitted_and_transformed(self):
        imputer = PerColumnImputer()

        X = pd.DataFrame(index=list(range(10)))
        X["a"] = np.ones(10)

        imputer.fit(X)
        X["b"] = np.ones(10)

        self.assertRaises(ValueError, imputer.transform, X)

    def test_preset_has_higher_priority_than_fit(self):
        data = [-np.inf, np.inf, np.nan, 100.0, -100.0, 1.0, 1.0]
        truth = [-100.0, 100.0, 0.0, 100.0, -100.0, 1.0, 1.0]

        X = pd.DataFrame({"a": data})
        true_X = pd.DataFrame({"a": truth})

        col_to_median = {"a": 0}
        imputer = PerColumnImputer(col_to_NAN_repl_preset=col_to_median)
        imputer.fit(X)

        selected_X = imputer.transform(X)

        pdt.assert_frame_equal(selected_X, true_X)

    def test_only_parameters_of_last_fit_count(self):
        data = [-np.inf, np.inf, np.nan, 100.0, -100.0, 1.0, 1.0]
        data_2 = [-np.inf, np.inf, np.nan, 10.0, -10.0, 3.0, 3.0]
        truth_a = [-10.0, 10.0, 3.0, 10.0, -10.0, 3.0, 3.0]
        truth_b = [-10.0, 10.0, 3.0, 10.0, -10.0, 3.0, 3.0]

        X = pd.DataFrame({"a": data, "b": data})
        X_2 = pd.DataFrame({"a": data_2, "b": data_2})
        true_X = pd.DataFrame({"a": truth_a, "b": truth_b})

        imputer = PerColumnImputer()

        imputer.fit(X)
        imputer.fit(X_2)

        selected_X = imputer.transform(X_2)

        pdt.assert_frame_equal(selected_X, true_X)

    def test_only_subset_of_columns_given(self):
        data = [-np.inf, np.inf, np.nan, 100.0, -100.0, 1.0, 1.0]
        truth_a = [-100.0, 100.0, 0.0, 100.0, -100.0, 1.0, 1.0]
        truth_b = [-100.0, 100.0, 1.0, 100.0, -100.0, 1.0, 1.0]
        X = pd.DataFrame({"a": data, "b": data})
        true_X = pd.DataFrame({"a": truth_a, "b": truth_b})

        col_to_median = {"a": 0}
        imputer = PerColumnImputer(col_to_NAN_repl_preset=col_to_median)

        imputer.fit(X)
        selected_X = imputer.transform(X)

        pdt.assert_frame_equal(selected_X, true_X)

    def test_NINF_preset_contains_more_columns_than_dataframe_to_fit(self):
        X = pd.DataFrame(index=list(range(10)))
        X["a"] = np.ones(10)

        col_to_min = {"a": 0, "b": 0}

        imputer = PerColumnImputer(col_to_NINF_repl_preset=col_to_min)

        self.assertRaises(ValueError, imputer.fit, X)

    def test_PINF_preset_contains_more_columns_than_dataframe_to_fit(self):
        X = pd.DataFrame(index=list(range(10)))
        X["a"] = np.ones(10)

        col_to_max = {"a": 0, "b": 0}

        imputer = PerColumnImputer(col_to_PINF_repl_preset=col_to_max)

        self.assertRaises(ValueError, imputer.fit, X)

    def test_NAN_preset_contains_more_columns_than_dataframe_to_fit(self):
        X = pd.DataFrame(index=list(range(10)))
        X["a"] = np.ones(10)

        col_to_median = {"a": 0, "b": 0}

        imputer = PerColumnImputer(col_to_NAN_repl_preset=col_to_median)

        self.assertRaises(ValueError, imputer.fit, X)
