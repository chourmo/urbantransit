import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

# Ids (agency_gid, stop_gid, route_gid, line_gid...) are 64-bit unsigned
# integers. Common pandas operations silently corrupt them or fail:
# - float64 holds integers exactly only up to 2**53: a map with a dict, or a
#   map leaving missing values, returns float64 and changes the ids;
# - comparing with a Python int of 2**63 or more (==, isin with a list)
#   raises OverflowError.
# id_array and map_ids avoid both.
# Ids are below 2**63 (at most MAX_ID): they also fit a signed int64, and a
# Python int id can be compared with them.
ID_DTYPE = pd.ArrowDtype(pa.uint64())
MAX_ID = np.iinfo(np.int64).max


def hash_to_id(hashes) -> np.ndarray:
    """64-bit hashes as ids below 2**63: the highest bit is cleared.

    Hashes already below 2**63 are unchanged."""
    return np.asarray(hashes, dtype=np.uint64) & np.uint64(MAX_ID)


def id_array(values) -> np.ndarray:
    """Ids as an exact numpy uint64 array.

    ``values`` can be a Series or Index of any integer dtype (numpy, pyarrow
    or object holding Python ints), an array or a list. Use it to compare
    ids, or as the argument of ``isin``. Floats are refused: they can not
    hold 64-bit ids exactly, so the ids are already wrong. Missing values are
    refused too.
    """
    if isinstance(values, pd.Series | pd.Index) and pd.api.types.is_float_dtype(
        values.dtype
    ):
        raise TypeError("ids must be integers, not floats")
    array = np.asarray(values)
    if array.size == 0:
        return np.empty(0, dtype=np.uint64)
    if pd.isna(array).any():
        raise ValueError("ids must not be missing")
    if array.dtype.kind == "f" or (
        array.dtype == object and any(isinstance(v, float) for v in array)
    ):
        raise TypeError("ids must be integers, not floats")
    return array.astype(np.uint64)


def map_ids(ids, mapping, keep_unmapped: bool = True) -> pd.Series:
    """Replace ids using mapping, exactly, as a uint64[pyarrow] Series.

    ``mapping`` is a dict or a Series (index: old ids, values: new ids).
    Ids without a match keep their value if ``keep_unmapped`` (the default),
    else become missing. Unlike ``Series.map``, the result never goes
    through float64, whatever the mapping type or missing matches.
    """
    if isinstance(mapping, dict):
        old, new = list(mapping.keys()), list(mapping.values())
    else:
        old, new = mapping.index, mapping.to_numpy(dtype=object)
    old = pa.array(id_array(old), type=pa.uint64())
    new = pa.array(id_array(new), type=pa.uint64())

    index = ids.index if isinstance(ids, pd.Series) else None
    name = ids.name if isinstance(ids, pd.Series) else None
    values = pa.array(id_array(ids), type=pa.uint64())

    mapped = pc.take(new, pc.index_in(values, value_set=old))
    if keep_unmapped:
        mapped = pc.coalesce(mapped, values)
    return pd.Series(mapped, index=index, name=name, dtype=ID_DTYPE)


def random_ids(
    size: int,
    exclude=None,
    low: int = 0,
    high: int = 9_000_000_000_000_000,
    seed=None,
    multiplier: float = 1.5,
) -> np.ndarray:
    """Generate unique random int64 values, excluding provided values.

    ``seed`` is anything ``np.random.default_rng`` accepts: None for fresh
    randomness, an int or SeedSequence for repeatable ids, or a Generator,
    which is used as is (successive calls then draw different ids).
    """
    if size < 0:
        raise ValueError("size must be >= 0")
    if size == 0:
        return np.array([], dtype=np.int64)
    if low >= high:
        raise ValueError("low must be < high")

    excluded = (
        np.array([], dtype=np.int64)
        if exclude is None
        else np.asarray(exclude, dtype=np.int64).ravel()
    )
    excluded = excluded[(excluded >= low) & (excluded < high)]
    excluded = np.unique(excluded)

    available = (high - low) - excluded.size
    if available < size:
        raise ValueError("Not enough available integers in range after exclusions")

    rng = np.random.default_rng(seed)

    # create random integers of 1.5 * (size + excluded) to ensure we have
    # enough unique values after exclusions
    random_ints = rng.integers(
        low, high, int(multiplier * (size + excluded.size)), dtype=np.int64
    )

    # create
    random_ints = np.unique(random_ints)
    random_ints = np.delete(random_ints, np.where(np.isin(random_ints, excluded)))

    # not enough distinct values drawn (small range): draw twice as many
    if random_ints.size < size:
        return random_ids(
            size,
            exclude=exclude,
            low=low,
            high=high,
            seed=seed,
            multiplier=multiplier * 2,
        )
    # select unique random integers of the requested size
    return pa.array(rng.choice(random_ints, size=size, replace=False))


def hash_ids(
    df: pd.DataFrame | pd.Series,
    columns: list[str],
    sep: str = "_",
    dtype: str = "uint64[pyarrow]",
) -> pd.Series:
    """Create a unique id of a Series or a Dataframe columns, below 2**63."""

    gid = df[columns].T.agg(sep.join)
    hashes = pd.util.hash_pandas_object(gid, index=False)
    return pd.Series(hash_to_id(hashes), index=hashes.index).astype(dtype)


def intersect_ids(
    df1: pd.Series,
    df2: pd.Series,
    left_id: str | None = None,
    right_id: str | None = None,
    drop_left: bool = True,
    drop_right: bool = True,
) -> tuple[pd.Series, pd.Series]:
    """
    Return the subset of df1 and df2 where values in left_id and right_id
    columns both exist

    Arguments :
        df1, df2 :
            left and right dataframes
        left_id, right_id:
            left and right column names containing the ids, if None, use index
        drop_left, drop_right: boolean, default True:
            if True, drop the rows, else replace id values by NA

    Returns :
        two new dataframes
    """

    def _input(df, id):
        if id is None:
            return df.index.drop_duplicates()
        elif id in df.columns:
            return pd.Index(df[id].drop_duplicates())
        else:
            raise ValueError(f"{id} must be in columns")

    def _results(df, subset, id, drop):
        if drop and id is None:
            return df.loc[df.index.isin(subset)].copy()
        elif drop:
            return df.loc[df[id].isin(subset)].copy()
        elif id is None:
            res = df.copy()
            res.loc[(res.index.isna()) | (~res.index.isin(subset)), id] = pd.NA
            return res
        else:
            res = df.copy()
            res.loc[(res[id].isna()) | (~res[id].isin(subset)), id] = pd.NA
            return res

    uniques_left = _input(df1, left_id)
    uniques_right = _input(df2, right_id)

    subset = uniques_left.intersection(uniques_right)

    lenLeft, lenRight = len(uniques_left), len(uniques_right)
    if (lenLeft == lenRight) and (lenLeft == len(subset)):
        return df1, df2

    left = _results(df1, subset, left_id, drop_left)
    right = _results(df2, subset, right_id, drop_right)

    return left, right


def renumber_ids(ids, to_renumber, seed=None):
    """Return a mapper Series with new ids for to_renumber values.

    ``seed`` is passed to random_ids.
    """

    if isinstance(ids, pd.Series):
        values = ids.loc[ids.isin(to_renumber)].drop_duplicates()
    elif isinstance(ids, pd.Index):
        values = ids[ids.isin(to_renumber)].drop_duplicates()
    else:
        values = pd.Series(ids).loc[pd.Series(ids).isin(to_renumber)].drop_duplicates()

    if len(values) == 0:
        return values

    new_values = random_ids(size=len(values), exclude=values, seed=seed)

    return pd.Series(new_values, index=values.values, dtype=ids.dtype)


def filter_ids(df, gids):
    """Filter dataframe to only include gids"""
    length = len(df)

    if length == 0:
        raise ValueError("No gids found in data")

    return df.loc[df.index.isin(gids)].copy()
