from typing import Any

import pandas as pd
import pyarrow as pa


class GTFSFileParser:
    """Base class for GTFS parsers"""

    def __init__(
        self,
        df: pd.DataFrame | None,
        filename: str,
        spec: dict[str, Any],
        defaults: dict[str, Any] | None = None,
        boolean_cols: dict[str, tuple[Any, Any, Any]] | None = None,
        is_required: bool = True,
        unique_id: str | tuple[str, ...] | None = None,
        file_type='csv',
        base_name: str | None = None,
    ):
        """Init from a dataframe, drop columns not in spec or defaults
            - if is_required is True and df is None, raise an error
            - if not required and df is None, return an empty dataframe with spec columns and defaults values
            - check unicity of unique_id column if specified,
            - map boolean columns if specified,
            - set defaults values for missing columns

        Arguments:
            df : dataframe
            filename : GTFS name of a file, without .txt
            spec : dictionary of column name : Arrow Type
            defaults : optional defaults values column name : optional value
            boolean_cols : optional dict of columns names to replace by optional booleans (True Value, False Value)
            is_required : file must exist if True
            unique_id : optional column name that must exist and be unique in file
            file_type : str of file_type
            base_name : optional name of the base file

        """

        self.filename = filename
        self.spec = spec
        self.defaults = defaults
        self.boolean_cols = boolean_cols
        self.is_required = is_required
        self.unique_id = unique_id
        self.file_type = file_type
        self.base_name = base_name

        if df is None:
            if is_required:
                raise ValueError(f'{filename} is required but missing')
            else:
                self.empty = True
                df = self.empty_frame()
        else:
            self.empty = False

        # drop columns not in spec and without defaults, add missing columns
        # with defaults (before the checks and conversions below)
        df = self.set_defaults(df, spec, defaults)

        # check unicity of unique_ids
        if unique_id is not None:
            unique_columns = (
                (unique_id,) if isinstance(unique_id, str) else unique_id
            )
            missing = set(unique_columns) - set(df.columns)
            if missing:
                raise ValueError(f'{missing} is missing in {filename}')
            if df.duplicated(list(unique_columns)).any():
                raise ValueError(
                    f'{", ".join(unique_columns)} is not unique in {filename}'
                )

        # parse booleans, remember columns with values outside the mapping
        self._invalid_booleans: list[str] = []
        if boolean_cols is not None:
            df = df.copy()
            cols = df.columns
            for col, (is_true, is_false, is_empty) in (
                x for x in boolean_cols.items() if x[0] in cols
            ):
                allowed = df[col].isna() | df[col].isin([is_true, is_false, is_empty])
                if not allowed.all():
                    self._invalid_booleans.append(col)
                df[col] = self.to_boolean(df[col], is_true, is_false, is_empty)

        self.data = df

    # validation rules, overridden by each file parser
    required_fields: tuple[str, ...] = ()
    enum_fields: dict[str, Any] = {}
    range_fields: dict[str, tuple[float, float | None]] = {}

    def validate(self) -> None:
        """Validate the file content, raise a ValueError if invalid.

        Checks that required fields have no null values, that enumerated fields
        only contain allowed values and that numeric fields are in their range.
        Parsers add their own rules by overriding `validate_custom`.
        """

        if self.empty:
            return

        self._validate_required()
        if self._invalid_booleans:
            raise ValueError(
                f"invalid {', '.join(self._invalid_booleans)} values in {self.filename}"
            )
        for field, values in self.enum_fields.items():
            if self.boolean_cols and field in self.boolean_cols:
                continue  # already checked before the boolean conversion
            self._validate_enum(field, values)
        for field, (minimum, maximum) in self.range_fields.items():
            self._validate_range(field, minimum, maximum)
        self.validate_custom()

    def validate_custom(self) -> None:
        """Hook for file specific validation rules."""

    def _validate_required(self) -> None:
        data = self.data
        missing = [f for f in self.required_fields if f not in data.columns]
        if missing:
            raise ValueError(f"{', '.join(missing)} missing in {self.filename}")
        nulls = [f for f in self.required_fields if data[f].isna().any()]
        if nulls:
            raise ValueError(
                f"{', '.join(nulls)} contains null values in {self.filename}"
            )

    def _validate_enum(self, field: str, values) -> None:
        if field not in self.data.columns:
            return
        data = self.data[field].dropna()
        if not data.isin(values).all():
            raise ValueError(f"invalid {field} values in {self.filename}")

    def _validate_range(
        self, field: str, minimum: float, maximum: float | None
    ) -> None:
        if field not in self.data.columns:
            return
        data = self.data[field].dropna()
        invalid = data < minimum
        if maximum is not None:
            invalid = invalid | (data > maximum)
        if invalid.any():
            raise ValueError(f"invalid {field} values in {self.filename}")

    def empty_frame(self):
        """return an empty dataframe with spec columns and defaults values"""

        schema = pa.schema(self.spec)
        return schema.empty_table().to_pandas(types_mapper=pd.ArrowDtype)

    def set_defaults(
        self, df: pd.DataFrame, spec: dict[str, Any], defaults: dict[str, Any] | None
    ) -> pd.DataFrame:
        """Set options for the DataFrame based on options and dtypes"""

        res = df.copy()
        if defaults is not None:
            res = res.loc[:, res.columns.isin(spec.keys() | defaults.keys())]
        else:
            return res.loc[:, res.columns.isin(spec.keys())]

        new_cols = [col for col in defaults if col not in res.columns]

        for col in new_cols:
            res[col] = pd.Series(defaults[col], index=res.index, dtype=object).astype(
                pd.ArrowDtype(spec[col])
            )

        return res

    @staticmethod
    def to_boolean(df: pd.Series, trueValue: Any, falseValue: Any, emptyValue: Any):
        """Map file values to a nullable boolean: trueValue to True,
        falseValue to False, emptyValue, missing or other values to NA"""
        res = pd.Series(pd.NA, index=df.index, dtype=pd.ArrowDtype(pa.bool_()))
        res[(df == trueValue).fillna(False).astype(bool)] = True
        res[(df == falseValue).fillna(False).astype(bool)] = False
        return res

    @staticmethod
    def bool_to_value(
        df: pd.Series, dtype, trueValue: Any, falseValue: Any, emptyValue: Any
    ) -> pd.Series:
        """Map a nullable boolean back to file values: True to trueValue,
        False to falseValue and NA to emptyValue"""

        res = pd.Series(emptyValue, index=df.index).astype(dtype)
        res[(df == True).fillna(False).astype(bool)] = trueValue  # noqa: E712
        res[(df == False).fillna(False).astype(bool)] = falseValue  # noqa: E712
        return res

    def to_file(self, path_or_buf, sep=','):
        """save to csv to path of buffer, convert boolean columns to values"""

        df = self.data.copy()
        boolean_cols = self.boolean_cols or {}

        # map booleans to 0 / 1 if not in boolean_cols (simple case)
        for col in df.columns:
            if col not in boolean_cols and pd.api.types.is_bool_dtype(df[col]):
                df[col] = df[col].astype(pd.ArrowDtype(pa.uint8()))

        # map booleans for cols in boolean_cols
        for col, (trueValue, falseValue, emptyValue) in boolean_cols.items():
            if col in df.columns:
                dtype = pd.ArrowDtype(self.spec[col])
                df[col] = self.bool_to_value(
                    df[col], dtype, trueValue, falseValue, emptyValue
                )

        # GTFS dates are written YYYYMMDD
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]) or (
                isinstance(df[col].dtype, pd.ArrowDtype)
                and pa.types.is_timestamp(df[col].dtype.pyarrow_dtype)
            ):
                df[col] = df[col].dt.strftime("%Y%m%d")

        if self.file_type == 'csv':
            df.to_csv(path_or_buf, sep=sep, index=False)


class _ConfiguredGTFSFileParser(GTFSFileParser):
    filename: str = ''
    is_required: bool = True
    unique_id: str | tuple[str, ...] | None = None
    file_type = 'csv'
    spec: dict[str, Any] = {}
    defaults: dict[str, Any] | None = None
    boolean_cols: dict[str, tuple[Any, Any, Any]] | None = None

    def __init__(self, df: pd.DataFrame | None, base_name: str | None = None):
        super().__init__(
            df,
            filename=self.filename,
            spec=self.spec,
            defaults=self.defaults,
            boolean_cols=self.boolean_cols,
            is_required=self.is_required,
            unique_id=self.unique_id,
            file_type=self.file_type,
            base_name=base_name,
        )
        self.base_name = base_name
