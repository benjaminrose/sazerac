"""Test cases for the sndata module."""

from astropy.table import Table
from pandas import DataFrame
import pytest

from sazerac import SNData


def test_read_in_file():
    SNData("tests/data/test_data.csv")


def test_data_from_pandas():
    data = DataFrame(
        {"x1": [1.0, -2.3, 0.01], "c": [0.3, -0.2, 0.02], "z": [0.01, 0.1, 0.5]}
    )
    SNData(data)


def test_data_from_table():
    data = Table(
        {"x1": [1.0, -2.3, 0.01], "c": [0.3, -0.2, 0.02], "z": [0.01, 0.1, 0.5]}
    )
    SNData(data)


def test_data_from_dict():
    data = {"x1": [1.0, -2.3, 0.01], "c": [0.3, -0.2, 0.02], "z": [0.01, 0.1, 0.5]}
    SNData(data)


def test_data_bad_input():
    with pytest.raises(TypeError):
        SNData([1, 2, 3])


def test_data_saving(tmp_path):
    data = SNData("tests/data/test_data.csv")
    data.save(tmp_path / "output.csv")
