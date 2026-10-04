"""Registered diagnostic tools.

Every tool is a pure pandas function operating on a controlled, in-memory
DataFrame. There is deliberately NO generic code execution, NO shell access
and NO filesystem access here — only explicitly registered diagnostics.

The ToolRegistry is the single gateway to tool execution:
  1. it validates that the action exists,
  2. it validates arguments against each tool's declared parameter schema,
  3. only then does it call the tool function.

Any exception raised inside a tool is caught by the agent loop and converted
into a typed error Observation (category D of the Reliability Arena).
"""

import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Typed tool errors                                                           #
# --------------------------------------------------------------------------- #


class ToolError(Exception):
    """Base class for tool-related errors."""


class UnknownToolError(ToolError):
    """Raised when the model invents an action that is not registered."""


class InvalidToolArguments(ToolError):
    """Raised when arguments fail schema/semantic validation."""


class SimulatedToolError(ToolError):
    """Injected dependency failure used by Arena fault testing (category D)."""


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

# Strings that commonly represent missing values inside otherwise populated
# columns (a schema-level data-quality smell).
NULL_LIKE_VALUES = {
    "",
    "n/a",
    "na",
    "null",
    "none",
    "nan",
    "-",
    "--",
    "?",
    "unknown",
    "missing",
    "nil",
}


def _cap(items: List[Any], limit: int = 20) -> List[Any]:
    """Cap long lists so observations stay small."""
    if len(items) <= limit:
        return items
    return items[:limit] + [f"... ({len(items) - limit} more not shown)"]


def _to_jsonable(value: Any, cap: int = 60) -> Any:
    """Convert a single cell into a JSON-safe primitive."""
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return str(value)[:cap]


def _validate_columns(df: pd.DataFrame, columns: Any, caller: str) -> Optional[List[str]]:
    """Shared validation for the optional `columns` argument."""
    if columns is None:
        return None
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
        raise InvalidToolArguments(
            f"{caller}: 'columns' must be a list of column-name strings."
        )
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise InvalidToolArguments(
            f"{caller}: column(s) not found in dataset: {missing}. "
            f"Available columns: {list(df.columns)[:30]}"
        )
    return columns


def _looks_like_id(column_name: str) -> bool:
    """Heuristic for candidate ID columns (never assumed to exist)."""
    name = str(column_name).strip().lower()
    return (
        name in ("id", "uuid", "guid", "key")
        or name.endswith("_id")
        or name.startswith("id_")
    )


def _looks_numeric(value: str) -> bool:
    """True when a string value is numeric-looking (e.g. '34', '12.5')."""
    try:
        float(str(value).strip())
        return True
    except (TypeError, ValueError):
        return False


def _matches_expected_type(series: pd.Series, expected: str) -> bool:
    """Compare a column against a user-provided expected-type keyword."""
    expected = expected.strip().lower()
    if expected in ("numeric", "number"):
        return pd.api.types.is_numeric_dtype(series)
    if expected in ("integer", "int"):
        return pd.api.types.is_integer_dtype(series)
    if expected in ("float", "decimal"):
        return pd.api.types.is_float_dtype(series)
    if expected in ("string", "text", "str"):
        return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    if expected in ("datetime", "date", "timestamp"):
        return pd.api.types.is_datetime64_any_dtype(series)
    if expected in ("boolean", "bool"):
        return pd.api.types.is_bool_dtype(series)
    if expected in ("category", "categorical"):
        return isinstance(series.dtype, pd.CategoricalDtype)
    # Unknown expected-type keywords are reported rather than guessed.
    return False


# --------------------------------------------------------------------------- #
# Tool 1: profile_dataset                                                     #
# --------------------------------------------------------------------------- #


def profile_dataset(df: pd.DataFrame, **_: Any) -> Dict[str, Any]:
    """Structural overview: shape, dtypes, missing counts, uniques, stats."""
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    missing = {c: int(df[c].isna().sum()) for c in df.columns}
    unique = {c: int(df[c].nunique(dropna=True)) for c in df.columns}

    numeric_stats: Dict[str, Dict[str, float]] = {}
    for column in numeric_cols[:20]:  # cap for observation size
        description = df[column].describe()
        numeric_stats[column] = {
            stat: round(float(val), 4)
            for stat, val in description.items()
            if stat in ("mean", "std", "min", "25%", "50%", "75%", "max")
        }

    head = df.head(3).astype(object)
    sample_rows = [
        {col: _to_jsonable(val) for col, val in row.items()}
        for row in head.to_dict("records")
    ]

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": _cap(list(df.columns), 60),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values_per_column": missing,
        "unique_counts_per_column": unique,
        "total_missing_cells": int(sum(missing.values())),
        "numeric_columns": numeric_cols,
        "categorical_columns": _cap(categorical_cols, 40),
        "numeric_stats": numeric_stats,
        "sample_rows": sample_rows,
    }


# --------------------------------------------------------------------------- #
# Tool 2: check_missing_values                                                #
# --------------------------------------------------------------------------- #


def check_missing_values(df: pd.DataFrame, columns: Optional[List[str]] = None, **_: Any) -> Dict[str, Any]:
    """Per-column missing counts, percentages and a severity label."""
    targets = _validate_columns(df, columns, "check_missing_values") or list(df.columns)

    rows_count = len(df)
    report = []
    for column in targets:
        missing_count = int(df[column].isna().sum())
        missing_pct = round((missing_count / rows_count) * 100, 2) if rows_count else 0.0
        if missing_count == 0:
            severity = "none"
        elif missing_pct < 5:
            severity = "low"
        elif missing_pct < 20:
            severity = "medium"
        else:
            severity = "high"
        report.append(
            {
                "column": column,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "severity": severity,
            }
        )

    report.sort(key=lambda item: item["missing_pct"], reverse=True)
    total_missing = int(sum(item["missing_count"] for item in report))

    return {
        "rows": rows_count,
        "total_missing_cells": total_missing,
        "overall_missing_pct": round(
            (total_missing / (rows_count * len(targets)) * 100), 2
        )
        if rows_count and targets
        else 0.0,
        "columns_with_missing": [
            item["column"] for item in report if item["missing_count"] > 0
        ],
        "column_report": report,
    }


# --------------------------------------------------------------------------- #
# Tool 3: check_duplicates                                                    #
# --------------------------------------------------------------------------- #


def check_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    id_column: Optional[str] = None,
    **_: Any,
) -> Dict[str, Any]:
    """Duplicate full rows and (where identifiable) duplicated ID values.

    The tool never assumes an ID column exists; when none is given it only
    reports *suspected* ID-like columns using a name heuristic.
    """
    if subset is not None:
        _validate_columns(df, subset, "check_duplicates(subset)")
    if id_column is not None:
        _validate_columns(df, [id_column], "check_duplicates(id_column)")

    rows_count = len(df)
    duplicate_mask = df.duplicated(subset=subset or None, keep="first")
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_pct = round((duplicate_rows / rows_count) * 100, 2) if rows_count else 0.0
    duplicate_examples = [
        {col: _to_jsonable(val) for col, val in row.items()}
        for row in df.loc[duplicate_mask].head(3).to_dict("records")
    ]

    id_report: List[Dict[str, Any]] = []
    if id_column:
        candidates = [id_column]
    else:
        candidates = [c for c in df.columns if _looks_like_id(c)][:3]

    for candidate in candidates:
        series = df[candidate]
        non_null = series.dropna()
        repeated_counts = non_null.value_counts()
        duplicated_values = repeated_counts[repeated_counts > 1]
        id_report.append(
            {
                "column": candidate,
                "duplicated_value_count": int(duplicated_values.sum())
                - len(duplicated_values),  # extra occurrences beyond the first
                "distinct_repeated_values": int(len(duplicated_values)),
                "examples": [
                    _to_jsonable(value) for value in duplicated_values.head(5).index
                ],
            }
        )

    return {
        "rows": rows_count,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": duplicate_pct,
        "duplicate_examples": duplicate_examples,
        "subset_used": subset or "all columns",
        "suspected_id_columns": id_report,
    }


# --------------------------------------------------------------------------- #
# Tool 4: check_schema                                                        #
# --------------------------------------------------------------------------- #


def check_schema(
    df: pd.DataFrame,
    expected_schema: Optional[Dict[str, str]] = None,
    **_: Any,
) -> Dict[str, Any]:
    """Schema-level investigation: suspicious dtypes, mixed-type columns,
    null-like strings, constant columns and optional expected-schema checks."""
    issues: List[Dict[str, Any]] = []
    column_report: Dict[str, Dict[str, Any]] = {}

    for column in list(df.columns)[:40]:  # cap for observation size
        series = df[column]
        entry: Dict[str, Any] = {"dtype": str(series.dtype)}

        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            # Mixed python types inside one object column
            type_counts = Counter(
                type(v).__name__ for v in series.dropna().head(300)
            )
            if len(type_counts) > 1:
                entry["mixed_python_types"] = dict(type_counts.most_common(4))
                issues.append(
                    {
                        "column": column,
                        "issue": "mixed_types",
                        "detail": f"Column contains multiple value types: {dict(type_counts.most_common(4))}",
                    }
                )

            # Mixed value kinds: numeric-looking strings mixed with real text
            # (the classic 'age' column containing both '34' and 'twenty-five').
            non_null = [str(v) for v in series.dropna().head(300)]
            if non_null:
                numeric_like = sum(1 for v in non_null if _looks_numeric(v))
                text_like = len(non_null) - numeric_like
                if numeric_like and text_like:
                    entry["mixed_value_kinds"] = {
                        "numeric_like": numeric_like,
                        "text_like": text_like,
                    }
                    issues.append(
                        {
                            "column": column,
                            "issue": "mixed_value_kinds",
                            "detail": (
                                f"Column mixes {numeric_like} numeric-looking value(s) "
                                f"with {text_like} text value(s) (e.g. ages stored as "
                                f"'34' and 'twenty-five')."
                            ),
                        }
                    )

            # Null-like strings ("n/a", "-", "unknown", ...) hiding missing data
            stripped = series.dropna().astype(str).str.strip().str.lower()
            null_like = int(stripped.isin(NULL_LIKE_VALUES).sum())
            if null_like:
                entry["null_like_strings"] = null_like
                issues.append(
                    {
                        "column": column,
                        "issue": "null_like_strings",
                        "detail": f"{null_like} value(s) look like placeholders for missing data (e.g. 'n/a', '-', 'unknown').",
                    }
                )

            # Leading/trailing whitespace
            raw = series.dropna().astype(str)
            whitespace = int((raw != raw.str.strip()).sum())
            if whitespace:
                entry["whitespace_values"] = whitespace
                issues.append(
                    {
                        "column": column,
                        "issue": "whitespace",
                        "detail": f"{whitespace} value(s) have leading/trailing whitespace.",
                    }
                )

        # Constant columns carry no information
        if series.nunique(dropna=False) <= 1:
            entry["constant"] = True
            issues.append(
                {
                    "column": column,
                    "issue": "constant_column",
                    "detail": "Column has at most one distinct value.",
                }
            )

        column_report[column] = entry

    expected_check: Optional[Dict[str, Any]] = None
    if expected_schema is not None:
        if not isinstance(expected_schema, dict):
            raise InvalidToolArguments(
                "check_schema: 'expected_schema' must be an object mapping "
                "column name to expected type keyword (e.g. {'age': 'numeric'})."
            )
        expected_check = {"missing_columns": [], "unexpected_columns": [], "mismatches": []}
        for column, expected_type in expected_schema.items():
            if column not in df.columns:
                expected_check["missing_columns"].append(column)
                issues.append(
                    {
                        "column": column,
                        "issue": "missing_expected_column",
                        "detail": f"Expected column '{column}' ({expected_type}) is absent.",
                    }
                )
            elif not _matches_expected_type(df[column], str(expected_type)):
                expected_check["mismatches"].append(
                    {
                        "column": column,
                        "expected": expected_type,
                        "actual": str(df[column].dtype),
                    }
                )
                issues.append(
                    {
                        "column": column,
                        "issue": "type_mismatch",
                        "detail": f"Expected '{expected_type}' but found dtype '{df[column].dtype}'.",
                    }
                )
        expected_check["unexpected_columns"] = [c for c in df.columns if c not in expected_schema]

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_report": column_report,
        "issues": issues,
        "issues_found": bool(issues),
        "expected_schema_check": expected_check,
    }


# --------------------------------------------------------------------------- #
# Tool 5: check_outliers                                                      #
# --------------------------------------------------------------------------- #


def check_outliers(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "iqr",
    **_: Any,
) -> Dict[str, Any]:
    """IQR-based outlier statistics for numeric columns.

    Deliberately refuses to run on non-numeric columns: when the model passes
    a categorical/text column the tool raises a typed error observation so the
    agent can choose a different action instead of producing nonsense.
    """
    if str(method).strip().lower() != "iqr":
        raise InvalidToolArguments(
            f"check_outliers: unsupported method '{method}' (only 'iqr' is available)."
        )

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    targets = _validate_columns(df, columns, "check_outliers") or numeric_cols

    non_numeric = [c for c in targets if c not in numeric_cols]
    if non_numeric:
        raise InvalidToolArguments(
            f"check_outliers: non-numeric column(s) cannot be used for outlier "
            f"detection: {non_numeric}. Numeric columns available: {numeric_cols[:20]}"
        )

    results = []
    for column in targets[:15]:  # cap for observation size
        series = df[column].dropna()
        if series.empty:
            results.append({"column": column, "skipped": "no non-null values"})
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        outlier_count = int(outlier_mask.sum())
        results.append(
            {
                "column": column,
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
                "suspected_outliers": outlier_count,
                "outlier_pct": round(outlier_count / len(series) * 100, 2),
                "extreme_examples": [
                    _to_jsonable(v, cap=20)
                    for v in series[outlier_mask].sort_values(key=abs).tail(3)
                ],
            }
        )

    columns_with_outliers = [
        r["column"] for r in results if r.get("suspected_outliers", 0) > 0
    ]
    return {
        "method": "iqr",
        "columns_analyzed": results,
        "columns_with_outliers": columns_with_outliers,
    }


# --------------------------------------------------------------------------- #
# Registry                                                                    #
# --------------------------------------------------------------------------- #


class ToolSpec:
    """Declarative description of one registered tool."""

    def __init__(
        self,
        name: str,
        description: str,
        func: Callable[..., Dict[str, Any]],
        parameters: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.name = name
        self.description = description
        self.func = func
        # parameters: {arg_name: {"type": "string"|"array"|"number"|"object",
        #                         "required": bool, "description": str}}
        self.parameters = parameters or {}


class ToolRegistry:
    """The single gateway for tool execution.

    The agent loop may only execute actions through `execute()`; the registry
    validates the action name and its arguments first. Unknown actions are
    rejected with UnknownToolError — this is what enforces the autonomy
    boundary at the code level (there is no other execution path).
    """

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def names(self) -> List[str]:
        return sorted(self._tools.keys())

    def has(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise UnknownToolError(
                f"Unknown action '{name}'. Registered actions: {self.names()}"
            )
        return self._tools[name]

    def specs(self) -> List[Dict[str, Any]]:
        """JSON-friendly tool descriptions for prompts and the manifest."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            }
            for spec in sorted(self._tools.values(), key=lambda s: s.name)
        ]

    # ------------------------- argument validation ------------------------ #

    def validate_arguments(self, name: str, arguments: Any) -> List[str]:
        """Return a list of human-readable validation errors (empty = OK)."""
        errors: List[str] = []
        spec = self.get(name)

        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return [f"Arguments for '{name}' must be an object/dict."]

        allowed = set(spec.parameters.keys())
        for key in arguments:
            if key not in allowed:
                errors.append(
                    f"Unknown argument '{key}' for action '{name}'. "
                    f"Allowed arguments: {sorted(allowed) if allowed else 'none'}."
                )

        for arg_name, rule in spec.parameters.items():
            value = arguments.get(arg_name)
            if value is None:
                if rule.get("required"):
                    errors.append(f"Missing required argument '{arg_name}' for '{name}'.")
                continue
            expected_type = rule.get("type", "string")
            if expected_type == "string" and not isinstance(value, str):
                errors.append(f"Argument '{arg_name}' must be a string.")
            elif expected_type == "number" and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                errors.append(f"Argument '{arg_name}' must be a number.")
            elif expected_type == "array" and not isinstance(value, list):
                errors.append(f"Argument '{arg_name}' must be an array/list.")
            elif expected_type == "object" and not isinstance(value, dict):
                errors.append(f"Argument '{arg_name}' must be an object/dict.")

        # Length caps keep arguments from smuggling large payloads / code.
        for key, value in arguments.items():
            if isinstance(value, str) and len(value) > 200:
                errors.append(f"Argument '{key}' is too long (max 200 characters).")
            if isinstance(value, list) and len(value) > 50:
                errors.append(f"Argument '{key}' has too many items (max 50).")

        return errors

    # ----------------------------- execution ------------------------------ #

    def execute(self, name: str, df: pd.DataFrame, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Validate then execute. Raises ToolError subtypes / ValueError."""
        spec = self.get(name)  # raises UnknownToolError
        errors = self.validate_arguments(name, arguments)
        if errors:
            raise InvalidToolArguments("; ".join(errors))
        cleaned = {k: v for k, v in (arguments or {}).items() if k in spec.parameters}
        return spec.func(df, **cleaned)


def build_default_registry() -> ToolRegistry:
    """Register the five diagnostic tools required by the assignment."""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="profile_dataset",
            description=(
                "Get a structural overview of the dataset: row/column counts, "
                "dtypes, missing counts, unique counts, numeric/categorical "
                "columns, basic numeric statistics and a few sample rows. "
                "Useful as a first observation. Takes no arguments."
            ),
            func=profile_dataset,
            parameters={},
        )
    )
    registry.register(
        ToolSpec(
            name="check_missing_values",
            description=(
                "Report missing values per column: count, percentage and a "
                "severity label (none/low/medium/high). Optionally restrict "
                "the check to specific columns."
            ),
            func=check_missing_values,
            parameters={
                "columns": {
                    "type": "array",
                    "required": False,
                    "description": "Optional list of column names to check (default: all columns).",
                }
            },
        )
    )
    registry.register(
        ToolSpec(
            name="check_duplicates",
            description=(
                "Detect duplicated rows (count, percentage, examples) and "
                "duplicated values in suspected ID columns. Does not assume "
                "an ID column exists."
            ),
            func=check_duplicates,
            parameters={
                "subset": {
                    "type": "array",
                    "required": False,
                    "description": "Optional list of columns to define a duplicate (default: all columns).",
                },
                "id_column": {
                    "type": "string",
                    "required": False,
                    "description": "Optional explicit ID column to check for repeated identifiers.",
                },
            },
        )
    )
    registry.register(
        ToolSpec(
            name="check_schema",
            description=(
                "Investigate schema-level problems: suspicious or inconsistent "
                "dtypes, mixed-type columns, null-like placeholder strings, "
                "whitespace, constant columns. Optionally validate against an "
                "expected schema object like {\"age\": \"numeric\"}."
            ),
            func=check_schema,
            parameters={
                "expected_schema": {
                    "type": "object",
                    "required": False,
                    "description": "Optional mapping of column name to expected type keyword "
                                   "(numeric, integer, float, string, datetime, boolean, category).",
                }
            },
        )
    )
    registry.register(
        ToolSpec(
            name="check_outliers",
            description=(
                "IQR-based outlier statistics (Q1, Q3, IQR, bounds, counts, "
                "percentage) for numeric columns only. Non-numeric columns "
                "are rejected with a typed error."
            ),
            func=check_outliers,
            parameters={
                "columns": {
                    "type": "array",
                    "required": False,
                    "description": "Optional list of numeric column names (default: all numeric columns).",
                },
                "method": {
                    "type": "string",
                    "required": False,
                    "description": "Outlier method; only 'iqr' is supported.",
                },
            },
        )
    )
    return registry
