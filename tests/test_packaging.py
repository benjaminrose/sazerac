import importlib.metadata
import importlib.resources

import sazerac


def test_version_matches_metadata() -> None:
    assert sazerac.__version__ == importlib.metadata.version("sazerac")


def test_py_typed_shipped() -> None:
    assert importlib.resources.files("sazerac").joinpath("py.typed").is_file()
