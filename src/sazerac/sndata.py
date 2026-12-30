"""Core SN dataset: observables with per-SN covariance, redshift and survey labels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table
from pandas import DataFrame, isna

__all__ = ["SNData"]


def _column(table: Table, name: str) -> np.ndarray:
    """Return a table column as a float array (masked entries become NaN)."""
    if name not in table.colnames:
        raise ValueError(
            f"Column '{name}' not found; available columns: {list(table.colnames)}"
        )
    try:
        arr = np.ma.asarray(table[name]).astype(float)
    except (TypeError, ValueError) as err:
        raise ValueError(f"Column '{name}' is not numeric") from err
    return np.asarray(np.ma.filled(arr, np.nan), dtype=float)


def _check_finite(table: Table, name: str) -> np.ndarray:
    arr = _column(table, name)
    bad = np.flatnonzero(~np.isfinite(arr))
    if bad.size:
        raise ValueError(f"Column '{name}' has NaN or inf at SN index {bad[0]}")
    return arr


def _check_type_probability(table: Table, name: str) -> np.ndarray | None:
    """Return the probabilities, NaN where blank, or None if every one is blank."""
    if name in table.colnames:
        # A reader cannot infer the type of a blank column, which need not be numeric.
        column = table[name]
        blank = np.ma.getmaskarray(column)
        if column.dtype == object:
            blank = blank | np.array([v is np.ma.masked or isna(v) for v in column])
            # A blank such as None cannot be converted to a float.
            values = np.array(column, dtype=object)
            values[blank] = np.nan
            table = Table({name: values})
        if blank.all():
            return None
    arr = _column(table, name)
    bad = np.flatnonzero((arr < 0) | (arr > 1))
    if bad.size:
        raise ValueError(
            f"Type probability column '{name}' is {arr[bad[0]]}, outside [0, 1], "
            f"at SN index {bad[0]}"
        )
    return None if np.isnan(arr).all() else arr


def is_photometric(type_probability: np.ndarray | None) -> bool:
    """Tell whether some type probability is present and below 1."""
    return type_probability is not None and bool(np.any(type_probability < 1))


def _check_covariance(cov: np.ndarray, n_sn: int, k: int) -> np.ndarray:
    if cov.shape != (n_sn, k, k):
        raise ValueError(f"covariance has shape {cov.shape}, expected {(n_sn, k, k)}")
    bad = np.flatnonzero(~np.isfinite(cov).all(axis=(1, 2)))
    if bad.size:
        raise ValueError(f"covariance has NaN or inf at SN index {bad[0]}")
    scale = np.abs(cov).max(axis=(1, 2))
    dev = np.abs(cov - cov.transpose(0, 2, 1)).max(axis=(1, 2))
    asym = np.flatnonzero(dev > 1e-10 * scale)
    if asym.size:
        raise ValueError(f"covariance is not symmetric at SN index {asym[0]}")
    cov = 0.5 * (cov + cov.transpose(0, 2, 1))
    eig_min = np.linalg.eigvalsh(cov).min(axis=1)
    notpd = np.flatnonzero(eig_min <= 0)
    if notpd.size:
        raise ValueError(f"covariance is not positive definite at SN index {notpd[0]}")
    return cov


class SNData:
    """Observables with a K by K covariance per SN, redshift and survey labels.

    ``type_probability`` names an optional column with each SN's probability of being
    a SN Ia; leave it blank for SNe without one, such as spectroscopically typed ones.
    """

    def __init__(
        self,
        table: Table,
        observables: Sequence[str],
        covariance: np.ndarray,
        redshift: str = "z",
        survey: str | None = None,
        type_probability: str | None = None,
    ) -> None:
        obs = tuple(observables)
        if len(set(obs)) != len(obs):
            raise ValueError(f"Duplicate observables in {list(obs)}")
        if not obs:
            raise ValueError("At least one observable is required")
        n_sn = len(table)
        self._values = np.column_stack([_check_finite(table, o) for o in obs])
        self._z = _check_finite(table, redshift)
        bad_z = np.flatnonzero(self._z <= 0)
        if bad_z.size:
            raise ValueError(
                f"Redshift column '{redshift}' is not positive at SN index {bad_z[0]}"
            )
        if survey is None:
            self._survey = np.full(n_sn, "default")
        else:
            if survey not in table.colnames:
                raise ValueError(
                    f"Column '{survey}' not found; "
                    f"available columns: {list(table.colnames)}"
                )
            col = table[survey]
            masked = np.flatnonzero(np.ma.getmaskarray(col))
            if masked.size:
                raise ValueError(
                    f"Survey column '{survey}' is masked at SN index {masked[0]}"
                )
            self._survey = np.asarray(col).astype(str)
        self._type_probability = (
            None
            if type_probability is None
            else _check_type_probability(table, type_probability)
        )
        if self._type_probability is not None:
            self._type_probability.flags.writeable = False
        cov = np.array(covariance, dtype=float, copy=True)
        self._covariance = _check_covariance(cov, n_sn, len(obs))
        self._observables = obs
        self._table = Table(table, copy=True)
        for arr in (self._values, self._z, self._survey, self._covariance):
            arr.flags.writeable = False
        self._redshift = redshift

    @classmethod
    def from_table(
        cls,
        data: str | Path | dict | DataFrame | Table,
        observables: Sequence[str],
        errors: Mapping[str, str],
        covariances: Mapping[tuple[str, str], str] | None = None,
        redshift: str = "z",
        survey: str | None = None,
        type_probability: str | None = None,
        **read_kwargs: Any,
    ) -> SNData:
        """Build from a path, dict, DataFrame or Table and a column-role mapping."""
        if isinstance(data, str | Path):
            table = Table.read(data, **read_kwargs)
        elif isinstance(data, Table):
            table = Table(data, copy=True)
        elif isinstance(data, dict):
            table = Table(data, copy=True)
        elif isinstance(data, DataFrame):
            table = Table.from_pandas(data, **read_kwargs)
        else:
            raise TypeError(
                f"Unsupported data type {type(data)}; "
                "need str | Path | dict | DataFrame | Table."
            )
        obs = tuple(observables)
        if len(set(obs)) != len(obs):
            raise ValueError(f"Duplicate observables in {list(obs)}")
        missing = [o for o in obs if o not in errors]
        if missing:
            raise ValueError(f"No error column given for observable(s) {missing}")
        extra = [o for o in errors if o not in obs]
        if extra:
            raise ValueError(f"errors key(s) {extra} are not observables {list(obs)}")

        k = len(obs)
        cov = np.zeros((len(table), k, k))
        for i, o in enumerate(obs):
            err = _check_finite(table, errors[o])
            bad = np.flatnonzero(err <= 0)
            if bad.size:
                raise ValueError(
                    f"Error column '{errors[o]}' is not positive at SN index {bad[0]}"
                )
            cov[:, i, i] = err**2

        seen: set[frozenset[str]] = set()
        for (a, b), col in (covariances or {}).items():
            if a not in obs or b not in obs or a == b:
                raise ValueError(
                    f"covariances key {(a, b)} must be two distinct observables "
                    f"from {list(obs)}"
                )
            pair = frozenset((a, b))
            if pair in seen:
                raise ValueError(f"covariances given twice for pair {(a, b)}")
            seen.add(pair)
            vals = _check_finite(table, col)
            i, j = obs.index(a), obs.index(b)
            cov[:, i, j] = vals
            cov[:, j, i] = vals
        return cls(
            table,
            obs,
            cov,
            redshift=redshift,
            survey=survey,
            type_probability=type_probability,
        )

    @property
    def n_sn(self) -> int:
        """Number of supernovae."""
        return self._values.shape[0]

    @property
    def observables(self) -> tuple[str, ...]:
        """Observable names, in the order of `values` columns."""
        return self._observables

    @property
    def values(self) -> np.ndarray:
        """Observed values, shape (n_sn, k)."""
        return self._values

    @property
    def covariance(self) -> np.ndarray:
        """Per-SN measurement covariance, shape (n_sn, k, k)."""
        return self._covariance

    @property
    def z(self) -> np.ndarray:
        """Redshifts, shape (n_sn,)."""
        return self._z

    @property
    def survey_labels(self) -> np.ndarray:
        """Survey label per SN as strings ("default" when no survey column)."""
        return self._survey

    @property
    def type_probability(self) -> np.ndarray | None:
        """Probability that each SN is a SN Ia, NaN where an SN has none.

        None without a column, or if the whole column is blank.
        """
        return self._type_probability

    @property
    def is_photometric(self) -> bool:
        """Whether some type probability is present and below 1."""
        return is_photometric(self._type_probability)

    @property
    def table(self) -> Table:
        """A copy of the input table."""
        return Table(self._table, copy=True)

    def save(self, path: str | Path, **kwargs: Any) -> None:
        """Write the input table with `astropy.table.Table.write`."""
        self._table.write(path, **kwargs)
