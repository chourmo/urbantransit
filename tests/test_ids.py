import numpy as np
import pandas as pd
import pytest

from urbantransit.utils.ids import id_array, map_ids, random_ids

# above 2**63 (no int64) and 2**53 (no exact float64)
BIG = [18_000_000_000_000_000_001, 9_131_594_419_841_974_273]
NEW = 17_999_999_999_999_999_999


def test_random_ids_retries_on_small_range():
    # 15 draws among 10 values miss some of them: the retry draws more
    ids = random_ids(10, low=0, high=10, seed=1)
    assert sorted(ids.to_pylist()) == list(range(10))


def test_random_ids_excludes_values():
    ids = random_ids(5, exclude=[0, 1, 2, 3, 4], low=0, high=10, seed=1)
    assert sorted(ids.to_pylist()) == [5, 6, 7, 8, 9]


@pytest.mark.parametrize("as_dict", [True, False])
def test_map_ids_is_exact_with_unmapped_ids(as_dict):
    ids = pd.Series(BIG, dtype="uint64[pyarrow]", index=[5, 7], name="stop_gid")
    mapping = (
        {BIG[0]: NEW}
        if as_dict
        else pd.Series([NEW], index=pd.Index([BIG[0]], dtype="uint64[pyarrow]"))
    )
    result = map_ids(ids, mapping)
    assert result.dtype == "uint64[pyarrow]"
    assert result.tolist() == [NEW, BIG[1]]
    assert result.index.tolist() == [5, 7] and result.name == "stop_gid"
    assert map_ids(ids, mapping, keep_unmapped=False).isna().tolist() == [False, True]


def test_map_ids_with_empty_mapping_keeps_ids():
    ids = pd.Series(BIG, dtype="uint64[pyarrow]")
    assert map_ids(ids, {}).tolist() == BIG


def test_id_array_compares_large_ids():
    ids = pd.Series(BIG, dtype="uint64[pyarrow]")
    assert (id_array(ids) == np.uint64(BIG[0])).tolist() == [True, False]
    assert ids.isin(id_array([BIG[1]])).tolist() == [False, True]
    assert id_array(pd.Series(BIG, dtype=object)).tolist() == BIG


@pytest.mark.parametrize(
    "values",
    [pd.Series([1.0]), pd.Series([1.0], dtype="double[pyarrow]"), [1.5]],
)
def test_id_array_refuses_floats(values):
    with pytest.raises(TypeError, match="floats"):
        id_array(values)


def test_id_array_refuses_missing_ids():
    with pytest.raises(ValueError, match="missing"):
        id_array(pd.Series([BIG[0], None], dtype="uint64[pyarrow]"))
