"""Test cases for the sndata module."""

import numpy as np
import pytest
from astropy.table import Table
from pandas import NA, DataFrame, Series, read_csv

from sazerac import SNData

CSV = "tests/data/test_data.csv"
OBS = ["m_B", "x1", "c"]
ERR = {"m_B": "m_B_err", "x1": "x1_err", "c": "c_err"}


def test_from_csv_diagonal_covariance():
    d = SNData.from_table(CSV, OBS, errors=ERR)
    assert d.covariance.shape == (3, 3, 3)
    assert d.covariance[0, 1, 1] == pytest.approx(0.1**2)
    assert d.covariance[0, 1, 2] == 0.0
    assert d.n_sn == 3
    assert d.observables == ("m_B", "x1", "c")
    assert d.values.shape == (3, 3)
    assert list(d.survey_labels) == ["default"] * 3


def test_pairwise_covariance_column():
    t = Table.read(CSV)
    t["cov_x1_c"] = [0.001, 0.0, -0.002]
    d = SNData.from_table(t, OBS, errors=ERR, covariances={("x1", "c"): "cov_x1_c"})
    assert d.covariance[0, 1, 2] == d.covariance[0, 2, 1] == pytest.approx(0.001)


def test_pairwise_key_order_is_irrelevant_but_both_raise():
    t = Table.read(CSV)
    t["cov"] = [0.001, 0.0, 0.0]
    a = SNData.from_table(t, OBS, errors=ERR, covariances={("c", "x1"): "cov"})
    assert a.covariance[0, 1, 2] == pytest.approx(0.001)
    with pytest.raises(ValueError, match="twice"):
        SNData.from_table(
            t, OBS, errors=ERR, covariances={("c", "x1"): "cov", ("x1", "c"): "cov"}
        )


@pytest.mark.parametrize("bad", [np.nan, 0.0, -0.1])
def test_bad_error_value_raises(bad):
    t = Table.read(CSV)
    t["x1_err"][1] = bad
    with pytest.raises(ValueError, match="x1_err"):
        SNData.from_table(t, OBS, errors=ERR)


def test_non_positive_definite_raises():
    t = Table.read(CSV)
    t["cov_x1_c"] = [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="positive.definite.*index 0"):
        SNData.from_table(t, OBS, errors=ERR, covariances={("x1", "c"): "cov_x1_c"})


def test_direct_covariance_validation():
    t = Table.read(CSV)
    good = np.tile(np.eye(3) * 0.01, (3, 1, 1))
    SNData(t, OBS, good)
    with pytest.raises(ValueError, match="shape"):
        SNData(t, OBS, good[:2])
    asym = good.copy()
    asym[2, 0, 1] = 0.005
    with pytest.raises(ValueError, match="symmetric.*2"):
        SNData(t, OBS, asym)


def test_missing_error_for_observable_raises():
    with pytest.raises(ValueError, match=r"No error column.*\['c'\]"):
        SNData.from_table(CSV, OBS, errors={"m_B": "m_B_err", "x1": "x1_err"})


def test_errors_key_not_an_observable_raises():
    with pytest.raises(ValueError, match="host_mass"):
        SNData.from_table(CSV, ["m_B"], errors={"m_B": "m_B_err", "host_mass": "z"})


def test_duplicate_observables_raises():
    with pytest.raises(ValueError, match="Duplicate"):
        SNData.from_table(CSV, ["m_B", "m_B"], errors=ERR)


def test_missing_column_lists_available():
    with pytest.raises(ValueError, match="nope.*available"):
        SNData.from_table(CSV, ["nope"], errors={"nope": "m_B_err"})


def test_nan_in_observable_raises():
    t = Table.read(CSV)
    t["x1"][2] = np.nan
    with pytest.raises(ValueError, match="x1.*2"):
        SNData.from_table(t, OBS, errors=ERR)


def test_nonpositive_redshift_raises():
    t = Table.read(CSV)
    t["z"][0] = 0.0
    with pytest.raises(ValueError, match="z"):
        SNData.from_table(t, OBS, errors=ERR)


def test_accepts_dataframe_and_dict():
    ref = SNData.from_table(CSV, OBS, errors=ERR)
    df = read_csv(CSV)
    from_df = SNData.from_table(df, OBS, errors=ERR)
    from_dict = SNData.from_table(df.to_dict("list"), OBS, errors=ERR)
    for d in (from_df, from_dict):
        np.testing.assert_allclose(d.values, ref.values)
        np.testing.assert_allclose(d.covariance, ref.covariance)
        np.testing.assert_allclose(d.z, ref.z)


def test_input_table_is_copied():
    t = Table.read(CSV)
    d = SNData.from_table(t, OBS, errors=ERR)
    t["x1"][0] = 99.0
    assert d.values[0, 1] == pytest.approx(1.0)


def test_survey_labels():
    t = Table.read(CSV)
    t["survey"] = ["A", "A", "B"]
    d = SNData.from_table(t, OBS, errors=ERR, survey="survey")
    assert list(d.survey_labels) == ["A", "A", "B"]


def test_bad_input_type():
    with pytest.raises(TypeError):
        SNData.from_table([1, 2, 3], OBS, errors=ERR)


def test_save_roundtrip(tmp_path):
    d = SNData.from_table(CSV, OBS, errors=ERR)
    out = tmp_path / "out.csv"
    d.save(out)
    d2 = SNData.from_table(out, OBS, errors=ERR)
    np.testing.assert_allclose(d2.values, d.values)
    np.testing.assert_allclose(d2.covariance, d.covariance)
    np.testing.assert_allclose(d2.z, d.z)


def test_caller_mutation_has_no_effect():
    t = Table.read(CSV)
    cov = np.tile(np.eye(3) * 0.01, (3, 1, 1))
    d = SNData(t, OBS, cov)
    cov[0, 0, 0] = 99.0
    t["x1"][0] = 99.0
    assert d.covariance[0, 0, 0] == pytest.approx(0.01)
    assert d.table["x1"][0] == pytest.approx(1.0)
    d.table["x1"][0] = -5.0
    assert d.table["x1"][0] == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["values", "covariance", "z", "survey_labels"])
def test_arrays_are_read_only(name):
    d = SNData.from_table(CSV, OBS, errors=ERR)
    arr = getattr(d, name)
    with pytest.raises(ValueError, match="read-only"):
        arr[0] = arr[1]


def test_numerically_rotated_covariance_accepted():
    rng = np.random.default_rng(1)
    t = Table.read(CSV)
    cov = np.empty((3, 3, 3))
    for i in range(3):
        p, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        cov[i] = p @ np.diag([1e-2, 4e-4, 1e-6]) @ p.T
    d = SNData(t, OBS, cov)
    assert d.covariance.shape == (3, 3, 3)


def test_masked_survey_raises():
    t = Table.read(CSV)
    t["survey"] = np.ma.masked_array(["A", "B", "C"], mask=[False, True, False])
    with pytest.raises(ValueError, match="survey.*1"):
        SNData.from_table(t, OBS, errors=ERR, survey="survey")


def typed(values: object, **options: object) -> SNData:
    """Build from the test table with a type probability column."""
    t = Table.read(CSV)
    t["p_ia"] = values
    return SNData.from_table(t, OBS, errors=ERR, type_probability="p_ia", **options)


def test_type_probability_column():
    d = typed([0.0, 0.3, 1.0])
    np.testing.assert_array_equal(d.type_probability, [0.0, 0.3, 1.0])
    assert d.is_photometric
    with pytest.raises(ValueError, match="read-only"):
        d.type_probability[0] = 0.5
    direct = SNData(d.table, OBS, d.covariance, type_probability="p_ia")
    np.testing.assert_array_equal(direct.type_probability, d.type_probability)
    with pytest.raises(ValueError, match="'nope' not found"):
        SNData(d.table, OBS, d.covariance, type_probability="nope")


@pytest.mark.parametrize("bad", [-0.01, 1.01, np.inf, -np.inf])
def test_type_probability_outside_zero_and_one_raises(bad):
    with pytest.raises(ValueError, match=r"'p_ia'.*\[0, 1\].*index 1"):
        typed([np.nan, bad, 0.5])


def test_blank_type_probability_means_none():
    masked = np.ma.masked_array([0.2, 5.0, 0.4], mask=[False, True, False])
    for values in ([0.2, np.nan, 0.4], masked):
        d = typed(values)
        np.testing.assert_array_equal(d.type_probability, [0.2, np.nan, 0.4])
        assert d.is_photometric


@pytest.mark.parametrize("blank", [None, NA, np.nan, np.ma.masked])
def test_blank_in_an_object_column_of_type_probabilities(blank):
    values = np.empty(3, dtype=object)
    values[:] = [0.2, blank, 0.4]
    frame = read_csv(CSV)
    frame["p_ia"] = Series(values, dtype=object)
    for source in (frame, Table.read(CSV)):
        if not isinstance(source, DataFrame):
            source["p_ia"] = values
        d = SNData.from_table(source, OBS, errors=ERR, type_probability="p_ia")
        np.testing.assert_array_equal(d.type_probability, [0.2, np.nan, 0.4])


@pytest.mark.parametrize("bad", ["abc", "", "0.5x"])
def test_non_number_among_blank_type_probabilities_raises(bad):
    values = np.empty(3, dtype=object)
    values[:] = [0.2, None, bad]
    with pytest.raises(ValueError, match="'p_ia' is not numeric"):
        typed(values)


def test_all_blank_type_probabilities_behave_as_no_column(tmp_path):
    blank = np.ma.masked_array([1.0, 2.0, 3.0], mask=True)
    for values in ([np.nan] * 3, blank):
        d = typed(values)
        assert d.type_probability is None
        assert not d.is_photometric
    # Readers give a blank column another type, such as integer or string.
    t = Table.read(CSV)
    t["p_ia"] = blank
    t.write(tmp_path / "blank.csv")
    frame = read_csv(CSV)
    frame["p_ia"] = [None] * 3
    for source in (tmp_path / "blank.csv", frame):
        d = SNData.from_table(source, OBS, errors=ERR, type_probability="p_ia")
        assert d.type_probability is None


@pytest.mark.parametrize("values", [None, [1.0, 1.0, 1.0], [1.0, np.nan, 1.0]])
def test_spectroscopic_samples_are_not_photometric(values):
    d = SNData.from_table(CSV, OBS, errors=ERR) if values is None else typed(values)
    assert d.is_photometric is False
    assert (d.type_probability is None) == (values is None)
