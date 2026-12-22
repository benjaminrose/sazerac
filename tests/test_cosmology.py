"""Tests for the sampled, in-graph cosmology components."""

import astropy.cosmology
import astropy.units as u
import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.compile.mode import Mode
from scipy import integrate

from sazerac import Flatw0waCDM, FlatwCDM, LambdaCDM, components, priors
from sazerac.cosmology import Cosmology, Fixed, FlatLambdaCDM

SAMPLES = [np.array([2.5]), np.array([0.05, 0.08, 2.0]), np.geomspace(0.01, 2.5, 50)]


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


@pytest.mark.parametrize("z", SAMPLES)
@pytest.mark.parametrize("w0", [-10.0, -1.0, -0.36, 5.0])
@pytest.mark.parametrize("wa", [-20.0, -8.8, 0.0, 10.0])
def test_w0wa_matches_astropy(z, w0, wa):
    values = {"Om0": 0.3, "w0": w0, "wa": wa}
    c = Flatw0waCDM()
    mu = c.distmod(z, **{k: pt.constant(v) for k, v in values.items()}).eval()
    np.testing.assert_allclose(
        mu, c.astropy(**values).distmod(z).value, rtol=0, atol=2e-6
    )


# One SN, so no neighbor shortens a step; z = 0.3 exposes a _MAX_STEP above 0.25.
@pytest.mark.parametrize("z", [0.25, 0.3, 2.5])
def test_w0wa_single_sn_at_extreme_dark_energy(z):
    values = {"Om0": 0.01, "w0": -10.0, "wa": -20.0}
    c = Flatw0waCDM()
    params = {k: pt.dscalar(k) for k in values}
    mu = c.distmod(np.array([z]), **params)
    at = {params[k]: v for k, v in values.items()}
    ref = c.astropy(**values).distmod(np.array([z])).value
    np.testing.assert_allclose(mu.eval(at), ref, rtol=0, atol=1.5e-5)
    for g in pytensor.grad(mu.sum(), list(params.values())):
        assert np.isfinite(g.eval(at))


@pytest.mark.parametrize("z", SAMPLES)
@pytest.mark.parametrize("w0", [-2.0, -0.8, 0.0])
def test_wcdm_matches_astropy(z, w0):
    values = {"Om0": 0.3, "w0": w0}
    c = FlatwCDM()
    mu = c.distmod(z, **{k: pt.constant(v) for k, v in values.items()}).eval()
    np.testing.assert_allclose(
        mu, c.astropy(**values).distmod(z).value, rtol=0, atol=2e-6
    )


def test_flat_models_reduce_to_lcdm():
    z = np.array([0.1, 1.0, 2.5])
    ref = FlatLambdaCDM().distmod(z, Om0=pt.constant(0.3)).eval()
    w = FlatwCDM().distmod(z, Om0=pt.constant(0.3), w0=pt.constant(-1.0)).eval()
    np.testing.assert_allclose(w, ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "cls, expected",
    [
        (FlatwCDM, {"Om0": priors.Uniform(0, 1), "w0": priors.Uniform(-2, 0)}),
        (
            Flatw0waCDM,
            {
                "Om0": priors.Uniform(0, 1),
                "w0": priors.Uniform(-10, 5),
                "wa": priors.Uniform(-20, 10),
            },
        ),
        (LambdaCDM, {"Om0": priors.Uniform(0, 1), "Ok0": priors.Uniform(-1.2, 2)}),
    ],
)
def test_default_priors_and_spec_round_trip(cls, expected):
    c = cls()
    assert dict(c.resolved_priors()) == expected
    rebuilt = components.from_spec("cosmology", c.to_spec())
    assert type(rebuilt) is cls and rebuilt.to_spec() == c.to_spec()


# (0.1, 0.85) has small, and (0.5, 1.8) negative, Omega_Lambda.
CURVED = [(0.3, 0.16), (0.3, -0.5), (0.1, 0.85), (0.5, 1.8), (0.9, -1.0)]


def curved_mu(Om0, Ok0, z):
    """Distance modulus at H0 = 70 by adaptive integration of 1/E for each z."""

    def inv_e(x):
        a = 1.0 + x
        return 1.0 / np.sqrt(Om0 * a**3 + Ok0 * a**2 + 1.0 - Om0 - Ok0)

    z_min = -2.0 * Ok0 / (3.0 * Om0) - 1.0  # where E^2 is smallest
    root = np.sqrt(abs(Ok0))
    mu = []
    for zi in z:
        points = [z_min] if 0.0 < z_min < zi else None
        integral, _ = integrate.quad(
            inv_e, 0.0, zi, points=points, epsabs=1e-12, epsrel=1e-12, limit=500
        )
        if Ok0 > 0:
            integral = np.sinh(root * integral) / root
        elif Ok0 < 0:
            integral = np.sin(root * integral) / root
        d_l = (1.0 + zi) * 299792.458 / 70.0 * integral
        mu.append(5.0 * np.log10(d_l) + 25.0)
    return np.array(mu)


@pytest.mark.parametrize("Om0, Ok0", CURVED)
@pytest.mark.parametrize("z", SAMPLES)
def test_curved_matches_direct_integration(Om0, Ok0, z):
    mu = LambdaCDM().distmod(z, Om0=pt.constant(Om0), Ok0=pt.constant(Ok0)).eval()
    np.testing.assert_allclose(mu, curved_mu(Om0, Ok0, z), rtol=0, atol=1e-6)


@pytest.mark.parametrize("Om0, Ok0", [(0.3, 0.16), (0.3, -0.5)])
def test_curved_matches_astropy_for_nonnegative_lambda(Om0, Ok0):
    z = np.geomspace(0.01, 2.5, 50)
    c = LambdaCDM()
    mu = c.distmod(z, Om0=pt.constant(Om0), Ok0=pt.constant(Ok0)).eval()
    ref = c.astropy(Om0=Om0, Ok0=Ok0).distmod(z).value
    np.testing.assert_allclose(mu, ref, rtol=0, atol=1e-6)


@pytest.mark.parametrize("Ok0", [0.0, 1e-12, -1e-12, 1e-5, -1e-5])
def test_curved_is_smooth_through_flat(Ok0):
    z = np.array([0.1, 1.0, 2.5])
    k = pt.dscalar("Ok0")
    mu = LambdaCDM().distmod(z, Om0=pt.constant(0.3), Ok0=k)
    grad = pytensor.grad(mu.sum(), k)
    flat = FlatLambdaCDM().distmod(z, Om0=pt.constant(0.3)).eval()
    np.testing.assert_allclose(mu.eval({k: Ok0}), flat, rtol=0, atol=1e-4)
    assert grad.eval({k: Ok0}) == pytest.approx(grad.eval({k: 1e-3}), rel=1e-2)


@pytest.mark.parametrize(
    "Om0, Ok0, z_max",
    [
        (0.1, -1.1, 2.5),  # E^2 is about -7 at z = 2.5
        # E^2 < 0 at z = 0.5; the floored integral stays short of the antipode, so
        # only the E^2 check rules this one out.
        (0.1, -0.991, 0.5),
        # E^2 < 0 near z = 1.3 but not at z = 2.5; the antipode check alone would
        # also rule this one out.
        (0.3, -1.05, 2.5),
        (0.3, -0.99, 2.5),  # E^2 > 0 everywhere, but z = 2.5 is past the antipode
        (0.3, -1.013, 2.5),  # 2.6 pi around, where the sine is positive again
    ],
)
def test_impossible_universe_gives_infinite_distance_modulus(Om0, Ok0, z_max):
    om, ok = pt.dscalar("Om0"), pt.dscalar("Ok0")
    mu = LambdaCDM().distmod(np.array([0.1, z_max]), Om0=om, Ok0=ok)
    at = {om: Om0, ok: Ok0}
    assert np.all(np.isposinf(mu.eval(at)))
    for g in pytensor.grad(mu.sum(), [om, ok]):
        assert np.isfinite(g.eval(at))


@pytest.mark.parametrize(
    "Om0, Ok0, possible",
    [
        (0.1, -1.1, False),  # no Big Bang: the floored integral is about 2e6
        (0.3, -0.99, False),  # past the antipode
        (0.3, 0.16, True),
        (0.3, -0.5, True),
        (0.3, 0.0, True),
    ],
)
def test_curved_gradient_is_finite_without_graph_rewrites(Om0, Ok0, possible):
    # Rewrites can drop a 0 * inf from an unselected branch; other backends may not.
    om, ok = pt.dscalar("Om0"), pt.dscalar("Ok0")
    mu = LambdaCDM().distmod(np.array([0.1, 2.5]), Om0=om, Ok0=ok)
    f = pytensor.function(
        [om, ok], [mu, *pytensor.grad(mu.sum(), [om, ok])], mode=Mode("py", None)
    )
    value, *gradient = f(Om0, Ok0)
    assert np.all(np.isfinite(value) if possible else np.isposinf(value))
    assert np.all(np.isfinite(gradient))


def test_impossible_only_within_the_data_redshift_range():
    # E^2 stays positive up to z = 0.5 and is negative only at higher redshifts.
    z = np.array([0.1, 0.5])
    mu = LambdaCDM().distmod(z, Om0=pt.constant(0.3), Ok0=pt.constant(-1.05)).eval()
    np.testing.assert_allclose(mu, curved_mu(0.3, -1.05, z), rtol=0, atol=1e-6)
