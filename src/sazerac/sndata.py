from dataclasses import dataclass

from astropy.table import Table
from pandas import DataFrame

__all__ = ["SNData"]


@dataclass()
class SNData:
    """Storing SN datasets.

    This does not seem to be adding anything beyond something that can be called by
    name (dictionary of NumPy arrays, DataFrame, AstroPy Table, xArray)

    kwargs: dict
        Keywords passed to `astropy.table.Table.read()`. (or Table.from_pandas if
        `data` is a DataFrame)
    """

    data: str | dict | DataFrame | Table
    m: str = "m"
    survey: str | None = None
    pIa: str | None = None
    # move sntheory.variables?

    def __init__(
        self,
        data: str | dict | DataFrame | Table,
        m: str = "m",
        m_err: str = "m_err",
        survey: str | None = None,
        pIa: str | None = None,
        **kwargs,
    ):
        if isinstance(data, Table):
            self.data = data
        elif isinstance(data, dict):
            self.data = Table(data)
        elif isinstance(data, DataFrame):
            self.data = Table.from_pandas(data, **kwargs)
        elif isinstance(data, str):
            self.data = Table.read(data, **kwargs)
        else:
            raise TypeError(
                f"{data} is an un supported object type, {type(data)}. "
                "Needs to be str | dict | DataFrame | Table."
            )

        self.m = m
        self.m_err = m_err
        self.survey = survey
        self.pIa = pIa

    def save(self, filepath, **kwargs):
        """
        kwargs: dict
            Keywords passed to `astropy.table.Table.write()`.
        """
        self.data.write(filepath, **kwargs)

    # def __add__(self, other):
    #     pass
