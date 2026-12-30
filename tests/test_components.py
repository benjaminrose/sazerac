import base64
import subprocess
import sys

import cloudpickle
import numpy as np
import pytest

from sazerac import components, populations, priors, standardizations


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    snapshot = components._snapshot_registry()
    monkeypatch.delitem(sys.modules, "userpkg", raising=False)
    yield
    components._restore_registry(snapshot)


def test_unknown_prior_override_raises():
    with pytest.raises(ValueError, match="mean"):
        populations.Normal(priors={"mean": priors.Normal(0, 1)})


def test_override_replaces_default():
    p = populations.Normal(priors={"sigma": priors.HalfNormal(0.5)})
    assert p.resolved_priors()["sigma"] == priors.HalfNormal(0.5)
    assert p.resolved_priors()["mu"] == priors.Normal(0.0, 1.0)


def test_normal_form_and_draw():
    f = populations.Normal().form(mu=0.5, sigma=2.0)
    assert (f.mean, f.sigma) == (0.5, 2.0)
    x = populations.Normal().draw(np.random.default_rng(1), 100_000, mu=0.5, sigma=2.0)
    assert abs(x.mean() - 0.5) < 0.05 and abs(x.std() - 2.0) < 0.05


def _form_shift(form, t):
    if isinstance(form, standardizations.LinearShift):
        return form.slope * t
    b = form.break_point
    return np.where(
        t < b,
        form.slope_low * t,
        form.slope_low * b + form.slope_high * (t - b),
    )


@pytest.mark.parametrize(
    "std, params",
    [
        (standardizations.Linear(), {"slope": 0.2}),
        (
            standardizations.BrokenLinear(),
            {"slope_low": 0.1, "slope_high": 0.3, "break_point": 0.5},
        ),
        (
            standardizations.BrokenLinear(break_point=0.5),
            {"slope_low": 0.1, "slope_high": 0.3},
        ),
    ],
)
def test_shift_matches_marginal_form(std, params):
    t = np.linspace(-3, 3, 61)
    form = std.marginal_form(**params)
    assert np.allclose(std.magnitude_shift(t, **params), _form_shift(form, t))


def test_shift_accepts_pytensor_inputs():
    import pytensor.tensor as pt

    t = pt.vector("t")
    s = standardizations.BrokenLinear().magnitude_shift(
        t, slope_low=0.1, slope_high=0.3, break_point=0.5
    )
    tv = np.linspace(-3, 3, 7)
    expected = standardizations.BrokenLinear().magnitude_shift(
        tv, slope_low=0.1, slope_high=0.3, break_point=0.5
    )
    assert np.allclose(s.eval({t: tv}), expected)


def test_broken_linear_equal_slopes_is_linear():
    t = np.linspace(-3, 3, 61)
    b = standardizations.BrokenLinear().magnitude_shift(
        t, slope_low=0.2, slope_high=0.2, break_point=0.7
    )
    assert np.allclose(b, 0.2 * t)


def test_fixed_break_not_a_parameter():
    s = standardizations.BrokenLinear(break_point=0.0)
    assert "break_point" not in s.resolved_priors()
    assert s.settings() == {"break_point": 0.0}


def test_free_break_has_no_settings():
    assert standardizations.BrokenLinear().settings() == {}


def test_fixed_break_with_prior_override_raises():
    with pytest.raises(ValueError, match="break_point"):
        standardizations.BrokenLinear(
            priors={"break_point": priors.Normal(0, 1)}, break_point=0.0
        )


def test_kinks():
    assert standardizations.Linear().kinks(slope=0.1) == ()
    assert standardizations.Quadratic().kinks(slope=0.1, curvature=0.05) == ()
    fixed = standardizations.BrokenLinear(break_point=0.3)
    assert fixed.kinks(slope_low=0.1, slope_high=0.2) == (0.3,)
    free = standardizations.BrokenLinear()
    assert free.kinks(slope_low=0.1, slope_high=0.2, break_point=-1.0) == (-1.0,)


def test_quadratic_has_no_closed_form():
    q = standardizations.Quadratic()
    assert q.marginal_form(slope=0.1, curvature=0.05) is None
    assert np.allclose(
        q.magnitude_shift(np.array([2.0]), slope=0.1, curvature=0.05), 0.2 + 0.2
    )


def test_component_spec_roundtrip():
    c = standardizations.BrokenLinear(
        priors={"slope_low": priors.TanAngle(-1.0, 1.0)}, break_point=0.0
    )
    assert components.from_spec("standardization", c.to_spec()).to_spec() == c.to_spec()


def test_builtin_spec_uses_registered_name():
    assert standardizations.Linear().to_spec()["type"] == "Linear"
    assert "Linear" in components.registered("standardization")
    assert components.registered("population") == ["Normal"]


def test_unknown_component_name_raises():
    with pytest.raises(ValueError, match="Cubic"):
        components.from_spec("standardization", {"type": "Cubic", "priors": {}})


def test_unknown_spec_key_raises():
    with pytest.raises(ValueError, match="extra"):
        components.from_spec(
            "standardization", {"type": "Linear", "priors": {}, "extra": 1}
        )


def test_setting_key_on_class_without_it_raises():
    with pytest.raises(ValueError, match="break_point"):
        components.from_spec(
            "standardization", {"type": "Linear", "priors": {}, "break_point": 0.0}
        )


def _write_userpkg(tmp_path, monkeypatch):
    (tmp_path / "userpkg.py").write_text(
        "from sazerac.standardizations import Standardization\n"
        "class Cubic(Standardization):\n"
        "    params = {}\n"
        "    def magnitude_shift(self, t, **p): return 0.01 * t**3\n"
        "    def marginal_form(self, **p): return None\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))


def test_import_path_component(tmp_path, monkeypatch):
    _write_userpkg(tmp_path, monkeypatch)
    c = components.from_spec("standardization", {"type": "userpkg:Cubic", "priors": {}})
    assert c.to_spec()["type"] == "userpkg:Cubic"
    assert "Cubic" in components.registered("standardization")


def test_import_path_wrong_kind_raises(tmp_path, monkeypatch):
    _write_userpkg(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="userpkg:Cubic"):
        components.from_spec("population", {"type": "userpkg:Cubic", "priors": {}})


def test_bad_import_path_raises():
    with pytest.raises(ValueError, match="nopkg:Thing"):
        components.from_spec("standardization", {"type": "nopkg:Thing", "priors": {}})


def test_duplicate_registration_raises():
    with pytest.raises(ValueError, match="Linear"):

        class Linear(standardizations.Standardization):  # noqa: F811
            params = {}

    assert components._REGISTRY[("standardization", "Linear")] is (
        standardizations.Linear
    )


def test_name_keyword_registers_under_alias():
    class Thing(standardizations.Standardization, name="Alias"):
        params = {}

        def magnitude_shift(self, true_value, **params):
            return true_value

        def marginal_form(self, **params):
            return None

    assert "Alias" in components.registered("standardization")


@pytest.mark.parametrize("bad", [":X", "sazerac.nope:X", "sazerac.populations:Nope"])
def test_malformed_import_paths_raise_naming_path(bad):
    with pytest.raises(ValueError, match=bad):
        components.from_spec("population", {"type": bad, "priors": {}})


def test_non_string_type_raises():
    with pytest.raises(ValueError, match="42"):
        components.from_spec("population", {"type": 42, "priors": {}})


def test_module_raising_on_import_is_value_error(tmp_path, monkeypatch):
    (tmp_path / "badpkg.py").write_text("raise RuntimeError('boom')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "badpkg", raising=False)
    with pytest.raises(ValueError, match="badpkg:X"):
        components.from_spec("population", {"type": "badpkg:X", "priors": {}})


def test_abstract_base_by_import_path_raises():
    path = "sazerac.standardizations:Standardization"
    with pytest.raises(ValueError, match=path):
        components.from_spec("standardization", {"type": path, "priors": {}})


def test_user_subclass_of_builtin_roundtrips(tmp_path, monkeypatch):
    (tmp_path / "userpkg.py").write_text(
        "from sazerac.populations import Normal\nclass MyNormal(Normal):\n    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    c = components.from_spec("population", {"type": "userpkg:MyNormal", "priors": {}})
    spec = c.to_spec()
    assert spec["type"] == "userpkg:MyNormal"
    assert components.from_spec("population", spec).to_spec() == spec
    assert "MyNormal" in components.registered("population")


COMPONENT_BODY = """
    params = {"mu": priors.Normal(0.0, 1.0)}
    def form(self, **params):
        return populations.GaussianForm(mean=params["mu"], sigma=1.0)
    def draw(self, rng, size, **params):
        return rng.normal(params["mu"], 1.0, size)
"""


def _script_class(statement):
    """Define a population at the top level of a script, where cloudpickle copies it."""
    namespace = {"__name__": "__main__", "populations": populations, "priors": priors}
    exec(statement + COMPONENT_BODY, namespace)
    return next(v for v in namespace.values() if isinstance(v, type))


def _local_class():
    class Loc(populations.Normal):
        pass

    return Loc


@pytest.mark.parametrize(
    "define, name",
    [
        (_local_class, "Loc"),
        (lambda: _script_class("class Loc(populations.Population):"), "Loc"),
        (
            lambda: _script_class("class Normal(populations.Population, name='mine'):"),
            "mine",
        ),
    ],
    ids=["in-function", "script-top-level", "name-keyword"],
)
def test_cloudpickle_rebuild_leaves_registry_unchanged(define, name):
    cls = define()
    before = components._snapshot_registry()
    assert before[("population", name)] is cls
    rebuilt = cloudpickle.loads(cloudpickle.dumps(cls()))
    assert type(rebuilt) is cls
    assert components._snapshot_registry() == before
    spec = {"type": name, "priors": {}}
    assert type(components.from_spec("population", spec)) is cls


def test_cloudpickle_loads_named_component_in_new_process():
    cls = _script_class("class Normal(populations.Population, name='mine'):")
    payload = base64.b64encode(cloudpickle.dumps(cls())).decode()
    code = (
        "import base64, pickle\n"
        "from sazerac import components, populations\n"
        f"loaded = pickle.loads(base64.b64decode({payload!r}))\n"
        "assert loaded._name == 'mine'\n"
        "assert loaded.form(mu=0.5).mean == 0.5\n"
        "assert components._REGISTRY[('population', 'Normal')] is populations.Normal\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_different_class_with_same_name_still_raises_after_rebuild():
    cls = _local_class()
    cloudpickle.loads(cloudpickle.dumps(cls))
    # An empty top-level class resembles the skeleton that cloudpickle creates.
    with pytest.raises(ValueError, match="already registered"):
        exec(
            "class Loc(Normal): pass",
            {"__name__": "__main__", "Normal": populations.Normal},
        )
    assert components._REGISTRY[("population", "Loc")] is cls
