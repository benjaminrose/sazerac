"""Test cases for the sntheory module."""

import pytest

from sazerac import SNTheory


def test_not_available_parent_population():
    with pytest.raises(RuntimeError):
        SNTheory(["c"], ["linear"], ["bad"])


def test_not_available_standardization():
    with pytest.raises(RuntimeError):
        SNTheory(["c"], ["bad"], ["normal"])


def test_bad_object_types():
    with pytest.raises(RuntimeError):
        SNTheory(["c"], ["linear"], "normal")
    with pytest.raises(RuntimeError):
        SNTheory(["c"], "linear", ["normal"])
    with pytest.raises(RuntimeError):
        SNTheory(["c"], 1, ["normal"])
    with pytest.raises(RuntimeError):
        SNTheory(["c"], ["linear"], 1)


def test_mismatch_lenth():
    with pytest.raises(AssertionError):
        SNTheory([1, 3], ["string"], ["bad"])


def test_construction():
    SNTheory(["c"], ["linear"], ["normal"])


def test_inequality():
    v1 = SNTheory(["c"], ["linear"], ["normal"])
    v2 = SNTheory(["x1"], ["broken linear"], ["normal"])
    with pytest.raises(AssertionError):
        assert v1 == v2


# test all _obs_partent_populations and _standardizations


@pytest.mark.xfail
def test_append():
    raise Exception
