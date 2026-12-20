"""Tests for the sampled, in-graph cosmology components."""

import astropy.cosmology
import astropy.units as u
import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

from sazerac import components
from sazerac.cosmology import Cosmology, Fixed, FlatLambdaCDM


@pytest.mark.parametrize("Om0", [0.1, 0.3, 0.5])
def test_flat_lcdm_matches_astropy(Om0):
    z = np.geomspace(0.01, 2.5, 50)
    mu = FlatLambdaCDM().distmod(z, Om0=pt.constant(Om0)).eval()
    ref = FlatLambdaCDM().astropy(Om0=Om0).distmod(z).value
    assert np.max(np.abs(mu - ref)) < 1e-4


def test_distmod_unsorted_duplicates_and_single():
    z = np.array([1.0, 0.1, 1.0, 2.5, 0.5])
    mu = FlatLambdaCDM().distmod(z, Om0=pt.constant(0.3)).eval()
    ref = astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3).distmod(z).value
    assert np.max(np.abs(mu - ref)) < 1e-6
    assert mu.shape == z.shape


@pytest.mark.parametrize("bad", [0.0, -0.1, np.nan, np.inf])
def test_distmod_rejects_bad_z(bad):
    with pytest.raises(ValueError, match="z"):
        FlatLambdaCDM().distmod(np.array([bad, 0.1]), Om0=pt.constant(0.3))


def test_distmod_gradient_finite():
    Om0 = pt.scalar("Om0")
    mu = FlatLambdaCDM().distmod(np.array([0.1, 1.0]), Om0=Om0).sum()
    assert np.isfinite(pytensor.grad(mu, Om0).eval({Om0: 0.3}))


def test_E_matches_formula():
    E = FlatLambdaCDM().E(pt.constant(np.array([0.5])), Om0=pt.constant(0.3)).eval()
    assert E == pytest.approx(np.sqrt(0.3 * 1.5**3 + 0.7))


def test_flat_lcdm_default_prior_and_spec():
    c = FlatLambdaCDM()
    assert c.kind == "cosmology"
    assert set(c.params) == {"Om0"}
    assert set(components.registered("cosmology")) >= {"Fixed", "FlatLambdaCDM"}
    rebuilt = components.from_spec("cosmology", c.to_spec())
    assert isinstance(rebuilt, FlatLambdaCDM)


def test_cosmology_base_is_abstract():
    with pytest.raises(ValueError, match="abstract"):
        components.from_spec(
            "cosmology", {"type": "sazerac.cosmology:Cosmology", "priors": {}}
        )
    assert issubclass(FlatLambdaCDM, Cosmology)


def test_fixed_matches_astropy():
    c = astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3)
    assert np.allclose(Fixed(c).distmod(np.array([1.0])).eval(), 44.1002376, atol=1e-6)


def test_fixed_E_and_astropy():
    c = astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3)
    f = Fixed(c)
    z = np.array([0.5, 1.0])
    assert np.allclose(f.E(z).eval(), c.efunc(z))
    assert f.astropy() is c
    assert f.params == {}


def test_fixed_spec_round_trip():
    c = astropy.cosmology.w0waCDM(H0=67.4, Om0=0.3, Ode0=0.7, w0=-0.9, wa=0.1)
    spec = Fixed(c).to_spec()
    assert spec["astropy_class"] == "w0waCDM"
    assert spec["H0"] == pytest.approx(67.4)
    rebuilt = components.from_spec("cosmology", spec)
    assert isinstance(rebuilt, Fixed)
    z = np.array([0.1, 1.0, 2.0])
    assert np.allclose(rebuilt.distmod(z).eval(), Fixed(c).distmod(z).eval())


def test_fixed_spec_round_trip_with_neutrinos():
    c = astropy.cosmology.FlatLambdaCDM(
        H0=70, Om0=0.3, Tcmb0=2.725, m_nu=[0, 0, 0.06] * u.eV
    )
    rebuilt = components.from_spec("cosmology", Fixed(c).to_spec())
    z = np.array([0.5, 1.5])
    assert np.allclose(rebuilt.distmod(z).eval(), c.distmod(z).value)


def test_fixed_requires_exactly_one_source():
    c = astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3)
    with pytest.raises(ValueError):
        Fixed()
    with pytest.raises(ValueError):
        Fixed(c, astropy_class="FlatLambdaCDM", H0=70.0, Om0=0.3)
    with pytest.raises(ValueError, match="astropy_class"):
        Fixed(astropy_class="NotACosmology", H0=70.0)


def test_fixed_spec_rejects_unknown_parameter():
    spec = Fixed(astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3)).to_spec()
    spec["bogus"] = 1.0
    with pytest.raises(ValueError, match="bogus"):
        components.from_spec("cosmology", spec)


def test_fixed_distmod_uses_reference_h0():
    z = np.geomspace(0.01, 2.5, 20)
    fixed = Fixed(astropy.cosmology.FlatLambdaCDM(H0=67.4, Om0=0.3))
    sampled = FlatLambdaCDM().distmod(z, Om0=pt.constant(0.3)).eval()
    assert np.max(np.abs(fixed.distmod(z).eval() - sampled)) < 1e-4


def test_distmod_gradient_matches_finite_difference():
    z = np.array([0.1, 0.7, 1.5])
    Om0 = pt.scalar("Om0")
    mu = FlatLambdaCDM().distmod(z, Om0=Om0).sum()
    grad = pytensor.grad(mu, Om0).eval({Om0: 0.3})
    f = pytensor.function([Om0], mu)
    h = 1e-5
    fd = (f(0.3 + h) - f(0.3 - h)) / (2 * h)
    assert grad == pytest.approx(fd, rel=1e-5)
