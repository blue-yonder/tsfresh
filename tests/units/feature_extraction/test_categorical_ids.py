"""Feature extraction must not invent time series for unused ID categories."""

import pandas as pd
import pytest

from tsfresh import extract_features


@pytest.mark.parametrize("data_format", ["wide", "long", "dict"])
@pytest.mark.parametrize("column_sort", [None, "time"])
@pytest.mark.parametrize("id_type", ["integer", "categorical", "unused_category"])
def test_extract_features_only_observed_ids(data_format, column_sort, id_type):
    """Filtering categorical IDs must produce the same rows as integer IDs."""
    df = pd.DataFrame({"id": [1, 3, 1, 3], "time": [2, 2, 1, 1], "value": [4, 8, 2, 6]})
    if id_type != "integer":
        categories = [1, 2, 3] if id_type == "unused_category" else [1, 3]
        df["id"] = pd.Categorical(df["id"], categories=categories)

    kwargs = {}
    if data_format == "dict":
        data = {"value": df}
        kwargs["column_value"] = "value"
    elif data_format == "long":
        data = df.assign(kind="value")
        kwargs.update(column_kind="kind", column_value="value")
    else:
        data = df
        kwargs["column_value"] = "value"

    result = extract_features(
        data,
        column_id="id",
        column_sort=column_sort,
        default_fc_parameters={"length": None, "sum_values": None},
        n_jobs=1,
        disable_progressbar=True,
        **kwargs,
    )
    expected = pd.DataFrame(
        {"value__length": [2.0, 2.0], "value__sum_values": [6.0, 14.0]},
        index=pd.Index([1, 3], dtype=df["id"].dtype),
    )
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("id_type", ["integer", "categorical"])
def test_dict_preserves_ids_across_kinds(id_type):
    """Each kind can have its own ID range or categories."""
    a = pd.DataFrame({"id": [2, 257], "value": [4, 8]})
    b = pd.DataFrame({"id": [1, 2], "value": [3, 6]})
    if id_type == "categorical":
        a["id"] = a["id"].astype("category")
        b["id"] = b["id"].astype("category")
    else:
        b["id"] = b["id"].astype("uint8")

    expected = pd.DataFrame(
        {"a__sum_values": [None, 4.0, 8.0], "b__sum_values": [3.0, 6.0, None]},
        index=[1, 2, 257],
    )
    for data in ({"a": a, "b": b}, {"b": b, "a": a}):
        result = extract_features(
            data,
            column_id="id",
            column_value="value",
            default_fc_parameters={"sum_values": None},
            n_jobs=1,
            disable_progressbar=True,
        )
        pd.testing.assert_frame_equal(result, expected)
