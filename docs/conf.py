"""Sphinx configuration."""

project = "Sazerac"
author = "Benjamin Rose"
copyright = "2025, Benjamin Rose"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_click",
    "myst_parser",
]
autodoc_typehints = "description"
html_theme = "furo"
