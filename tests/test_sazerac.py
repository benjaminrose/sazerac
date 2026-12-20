"""Test cases for the Sazerac module."""

import pytest

from sazerac import Sazerac, SNData, SNTheory, FlatLambdaCDM


def test_construction():
    data = {
        "x1": [1.0, -2.3, 0.01],
        "c": [0.3, -0.2, 0.02],
        "z": [0.01, 0.1, 0.5],
        "m": [14.0, 19.0, 22.5],
        "m_err": [0.1, 0.1, 0.1],
    }

    Sazerac(
        SNData(data),
        SNTheory(["c"], ["linear"], ["normal"]),
        FlatLambdaCDM(H0=70, Om0=0.3),
    )


def test_construction_without_SNData_object():
    data = {
        "x1": [1.0, -2.3, 0.01],
        "c": [0.3, -0.2, 0.02],
        "z": [0.01, 0.1, 0.5],
        "m": [14.0, 19.0, 22.5],
        "m_err": [0.1, 0.1, 0.1],
    }

    Sazerac(
        data,
        SNTheory(["c"], ["linear"], ["normal"]),
        FlatLambdaCDM(H0=70, Om0=0.3),
    )


def test_construction_with_data_path():
    Sazerac(
        "tests/data/test_data.csv",
        SNTheory(["c"], ["linear"], ["normal"]),
        FlatLambdaCDM(H0=70, Om0=0.3),
    )


@pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="'broken linear' standardization not implemented",
)
def test_updating_sntheory():
    v1 = Sazerac(
        "tests/data/test_data.csv",
        SNTheory(["c"], ["linear"], ["normal"]),
        FlatLambdaCDM(H0=70, Om0=0.3),
    )
    new_theory = SNTheory(["x1"], ["broken linear"], ["normal"])
    v1.sntheory = new_theory
    assert v1.sntheory == new_theory


def test_updating_cosmology():
    v1 = Sazerac(
        "tests/data/test_data.csv",
        SNTheory(["c"], ["linear"], ["normal"]),
        FlatLambdaCDM(H0=70, Om0=0.3),
    )
    new_cosmo = FlatLambdaCDM(H0=75, Om0=0.25)
    v1.cosmology = new_cosmo
    print(v1.cosmology)
    print(new_cosmo)
    assert v1.cosmology == new_cosmo


def test_str():
    data = {
        "x1": [1.0, -2.3, 0.01],
        "x1_err": [0.3, -0.2, 0.02],
        "z": [0.01, 0.1, 0.5],
        "m": [14.0, 19.0, 22.5],
        "m_err": [0.1, 0.1, 0.1],
    }

    str(
        Sazerac(
            SNData(data),
            SNTheory(["x1"], ["linear"], ["normal"]),
            FlatLambdaCDM(H0=70, Om0=0.3),
        )
    )


def test_repr():
    data = {
        "x1": [1.0, -2.3, 0.01],
        "x1_err": [0.3, -0.2, 0.02],
        "z": [0.01, 0.1, 0.5],
        "m": [14.0, 19.0, 22.5],
        "m_err": [0.1, 0.1, 0.1],
    }

    repr(
        Sazerac(
            SNData(data),
            SNTheory(["x1"], ["linear"], ["normal"]),
            FlatLambdaCDM(H0=70, Om0=0.3),
        )
    )


#
#
# def test_save_model_plot():
#     pass
#
#
# def test_sample():
#     pass
