"""Test cases for the sntheory module."""

import pytest

from sazerac import FlatLambdaCDM, LambdaCDM, w0waCDM, wCDM


def test_subclasses_existance():
    FlatLambdaCDM(H0=70, Om0=0.3)
    LambdaCDM(H0=70, Om0=0.3, Ode0=0.7)
    wCDM(H0=70, Om0=0.3, Ode0=0.7, w0=-1.0)
    w0waCDM(H0=70, Om0=0.3, Ode0=0.7, w0=-1.0, wa=0.001)


def test_distmod():
    mu = FlatLambdaCDM(H0=70, Om0=0.3).distmod(1.0)
    assert mu.value == pytest.approx(44.1002376)
