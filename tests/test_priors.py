import numpy as np
import pytest

import fantasy_agn as fa

CTX = {"medium": "vacuum"}


def _model():
    return fa.Model(fa.PowerLaw(), fa.Lines("narrow", ["Hb", "[OIII]5007"], fwhm=(400., 100., 1200.)),
                    fa.Lines("broad", ["Hb"], role="broad", fwhm=(4000., 1000., 15000.)), wave_range=(4600, 5200))


def _spectrum(seed=0, fwhm=4000., noise=1.0, scale=1.0, flux=600., mjd=None):
    wave = np.arange(4600., 5200., 1.5)
    m = _model()
    for name, v in {"continuum.amp": 10., "narrow.Hb.flux": 60., "narrow.[OIII]5007.flux": 400.,
                    "broad.Hb.flux": flux, "broad.fwhm": fwhm}.items():
        m.set(name, v)
    f = m.evaluate(wave, CTX) * scale + np.random.default_rng(seed).normal(0, noise, wave.size)
    return fa.Spectrum(wave, f, np.full(wave.size, noise), rest_frame=True, mjd=mjd)


def _cost(r):
    """chi2 of the data plus that of the priors."""
    from fantasy_agn.fitting import Problem
    s, g = r.spectrum, r.mask
    p = Problem(r.model, s.wave[g], s.flux[g], s.err[g], s.context)
    return float(np.sum(p.residuals(p.theta_from_model()) ** 2))


def test_jacobian_of_the_priors_is_exact():
    from fantasy_agn.fitting import Problem
    s, m = _spectrum(), _model()
    m.add_prior(fa.Prior(["broad.fwhm", "broad.shift"], [3.6, 50.], [[0.01, 3.], [3., 1e4]], [True, False]))
    m.tie("narrow.shift", "broad.shift", factor=0.5)
    m.set_prior("narrow.shift", 10., 40.)
    p = Problem(m, s.wave, s.flux, s.err, s.context)
    t = p.theta_from_model()
    J = p.jacobian(t)
    assert J.shape[0] == s.wave.size + 3
    for k in np.flatnonzero(~p.linear):
        h = 1e-4 * max(abs(t[k]), 1)
        a, b = t.copy(), t.copy()
        a[k] += h
        b[k] -= h
        num = (p.residuals(a) - p.residuals(b))[-3:] / (2 * h)
        assert np.allclose(J[-3:, k], num, rtol=1e-5, atol=1e-10)


def test_a_wide_prior_changes_nothing_and_a_narrow_one_decides():
    s = _spectrum(noise=2.0)
    free = fa.fit(s, _model(), verbose=False)
    wide = fa.fit(s, _model().set_prior("broad.fwhm", 4000, 20., log=True), verbose=False)
    narrow = fa.fit(s, _model().set_prior("broad.fwhm", 8000, 0.0005, log=True), verbose=False)
    f = lambda r: r.model.params["broad.fwhm"].value
    assert f(wide) == pytest.approx(f(free), rel=1e-3)
    assert f(narrow) == pytest.approx(8000, rel=5e-3)
    assert narrow.chi2 > free.chi2                          # chi2 is that of the data
    t = narrow.prior_table().iloc[0]
    assert t["from_data"] < 0.05 and wide.prior_table().iloc[0]["from_data"] > 0.99


def test_errors_with_a_prior_combine_both_sources_and_agree_between_methods():
    s = _spectrum(noise=3.0, seed=3)
    free = fa.fit(s, _model(), scale_errors=False, verbose=False)
    m = _model()
    e0 = free.params.set_index("parameter").loc["broad.fwhm", "error"]
    m.set_prior("broad.fwhm", 4000, e0)                     # as informative as the data
    cov = fa.fit(s, m, scale_errors=False, verbose=False)
    err = lambda r: r.params.set_index("parameter").loc["broad.fwhm", "error"]
    assert err(cov) == pytest.approx(e0 / np.sqrt(2), rel=0.1)
    mc = fa.fit(s, m, scale_errors=False, errors="mc", n_mc=200, seed=1, n_jobs=1, verbose=False)
    hmc = fa.fit(s, m, scale_errors=False, errors="mcmc", seed=1, n_jobs=1, verbose=False)
    assert err(mc) == pytest.approx(err(cov), rel=0.2)
    assert err(hmc) == pytest.approx(err(cov), rel=0.2)


def test_the_fit_minimises_data_and_prior_together():
    s = _spectrum(noise=4.0, seed=5)
    m = _model().set_prior("broad.fwhm", 7000, 0.05, log=True)
    r = fa.fit(s, m, verbose=False)
    best = _cost(r)
    for d in (-200., 200.):
        other = fa.fit(s, m.copy(), guess=False, verbose=False)
        t = r.model.copy()
        t.params["broad.fwhm"].value += d
        other.model = t
        assert _cost(other) > best


def test_priors_are_saved_with_the_model_and_follow_its_components(tmp_path):
    m = _model().set_prior("*.fwhm", 3000, 0.2, log=True)
    d = m.to_dict()
    assert d["fantasy_model"] == 2 and _model().to_dict()["fantasy_model"] == 1
    back = fa.load_model(m.save(str(tmp_path / "m.json")))
    assert [p.names for p in back.priors] == [p.names for p in m.priors]
    assert len(m.copy().priors) == 2
    m.remove("broad")
    assert [p.names for p in m.priors] == [["narrow.fwhm"]]
    m.set_prior("narrow.fwhm", 500, 50)                    # replaces
    assert len(m.priors) == 1 and not m.priors[0].log[0]
    assert m.clear_priors().priors == []


def test_priors_that_make_no_sense_are_refused():
    m = _model()
    with pytest.raises(ValueError, match="amplitudes"):
        m.set_prior("broad.Hb.flux", 100, 10)
    with pytest.raises(ValueError, match="positive definite"):
        fa.Prior(["a", "b"], [0, 0], [[1, 1], [1, 1]])
    with pytest.raises(ValueError, match="in common"):
        m.add_prior(fa.Prior("other.fwhm", 1, [1]))
    m.set_prior("broad.fwhm", 4000, 100)
    with pytest.raises(ValueError, match="does not support priors"):
        fa.robustness(fa.fit(_spectrum(), m, verbose=False))
    with pytest.raises(ValueError, match="does not support priors"):
        fa.profile_likelihood(_spectrum(), m, "broad.fwhm", [3000, 4000])
    with pytest.raises(ValueError, match="does not support priors"):
        fa.link_test(_spectrum(), m, m)


def test_learned_prior_recovers_the_population(tmp_path):
    rng = np.random.default_rng(1)
    logw = rng.normal(3.6, 0.1, 40)
    fits = [fa.fit(_spectrum(i, fwhm=10 ** w, noise=0.5), _model(), verbose=False) for i, w in enumerate(logw)]
    p = fa.learn_prior(fits, names=["broad.fwhm", "broad.shift"])
    assert p.mean[0] == pytest.approx(3.6, abs=0.05) and p.sigma[0] == pytest.approx(0.1, rel=0.4)
    q = fa.load_prior(p.save(str(tmp_path / "p.json")))
    assert np.allclose(q.cov, p.cov) and list(q.log) == [True, False]
    with pytest.raises(ValueError, match="too few"):
        fa.learn_prior(fits[:5])


def _epochs(fwhm, noise):
    return [_spectrum(10 + k, fwhm=w, noise=noise, flux=500 + 60 * k, mjd=57000. + 10 * k) for k, w in enumerate(fwhm)]


def test_joint_fit_applies_the_prior_once_to_the_object():
    s = _epochs([4000.] * 6, 4.0)
    plain = fa.fit_epochs(s, _model(), n_jobs=1, verbose=False)
    err0 = np.array([e.params.set_index("parameter").loc["broad.fwhm", "error"] for e in plain.epochs])
    m = _model().set_prior("broad.fwhm", 6000, 0.1, log=True)
    me = fa.fit_epochs(s, m, n_jobs=1, verbose=False)
    w = np.array([e.model.params["broad.fwhm"].value for e in me.epochs])
    err = np.array([e.params.set_index("parameter").loc["broad.fwhm", "error"] for e in me.epochs])
    obj = me.shared.set_index("parameter").loc["object.broad.fwhm"]
    # one wrong prior against six epochs: the object stays near the data, not half way to 6000
    assert 10 ** obj["value"] == pytest.approx(4000, rel=0.15) and 0 < obj["error"] < 0.1
    assert (err < err0).all() and w.std() < np.std([e.model.params["broad.fwhm"].value for e in plain.epochs])
    assert me.chi2 >= plain.chi2 - 1e-3 and me.dof == plain.dof - 1
    assert len(me.light_curve()) == 6
    me.quantity_covariance(lambda r, full: r._line_flux_func("Hb", ["broad"])(full))


def test_joint_fit_gradient_with_priors_is_exact():
    s = _epochs([4000., 4500., 5000.], 2.0)
    m = _model()
    m.add_prior(fa.Prior(["broad.fwhm", "broad.shift", "narrow.fwhm"], [3.6, 0., 2.6],
                         [[0.01, 1., 0.002], [1., 1e4, 1.], [0.002, 1., 0.01]], [True, False, True]))
    _gradient_is_exact(fa.fit_epochs(s, m, n_jobs=1, verbose=False)._prob)


def _gradient_is_exact(prob):
    t = np.array([p.value for p in prob.free])
    r, g, d, items = prob.normal(t)
    N = np.zeros((t.size,) * 2)
    for fc, M in items:
        N[np.ix_(fc, fc)] += M
    J = np.zeros((r.size, t.size))
    for k in range(t.size):
        h = 1e-5 * max(abs(t[k]), 1)
        a, b = t.copy(), t.copy()
        a[k] += h
        b[k] -= h
        J[:, k] = (prob.normal(a)[0] - prob.normal(b)[0]) / (2 * h)
    sc = np.sqrt(d)
    assert np.allclose(np.diag(N), d)
    assert np.allclose((J.T @ J) / np.outer(sc, sc), N / np.outer(sc, sc), atol=1e-4)
    assert np.allclose(J.T @ r / sc, g / sc, atol=1e-3 * np.linalg.norm(r))


def test_known_flux_calibration_steadies_the_scales():
    s = _epochs([4000.] * 4, 4.0)
    scale = lambda me: np.array([e.scale for e in me.epochs])
    free = fa.fit_epochs(s, _model(), n_jobs=1, verbose=False)
    known = fa.fit_epochs(s, _model(), n_jobs=1, verbose=False, calibration_sigma=0.02)
    # relative to the reference, two errors of 2% each
    assert np.all(np.abs(np.log(scale(known))) < 4 * 0.02 * np.sqrt(2))
    assert np.std(scale(known)) < np.std(scale(free))
    errs = [e.scale_err for k, e in enumerate(known.epochs) if k != known.reference]
    assert 0 < max(errs) < 1.05 * 0.02 * np.sqrt(2)
    # a very uncertain calibration gives the fit without one
    loose = fa.fit_epochs(s, _model(), n_jobs=1, verbose=False, calibration_sigma=100.)
    assert np.allclose(scale(loose), scale(free), rtol=1e-2)
    _gradient_is_exact(fa.fit_epochs(s, _model().set_prior("broad.fwhm", 4000, 0.1, log=True), n_jobs=1,
                                     verbose=False, calibration_sigma=0.05)._prob)
    with pytest.raises(ValueError, match="calibration_sigma"):
        fa.fit_epochs(s, _model(), intercalibrate=False, calibration_sigma=0.05)


def test_epoch_scatter_sets_how_far_epochs_move():
    s = _epochs([3000., 4000., 5000., 6000.], 3.0)
    m = _model().set_prior("broad.fwhm", 4000, 0.2, log=True)
    spread = [np.ptp([e.model.params["broad.fwhm"].value for e in
                      fa.fit_epochs(s, m, epoch_scatter=x, n_jobs=1, verbose=False).epochs]) for x in (0.02, 3.)]
    assert spread[0] < 0.5 * spread[1]
    shared = fa.fit_epochs(s, m, shared=("narrow.*", "broad.fwhm"), n_jobs=1, verbose=False)
    assert "object.broad.fwhm" not in set(shared.shared.parameter)


def test_a_width_resting_on_its_limit_has_no_error():
    s = _spectrum(noise=0.5, fwhm=6000.)
    m = _model()
    m.set("broad.fwhm", value=3000, max=4000)
    m.fix("broad.shift", 0)
    h = fa.fit(s, m, verbose=False).measure("Hb", ["broad"])
    assert h["at_limit"] == ["broad.fwhm"] and h["fwhm"] == pytest.approx(4000, rel=1e-3)
    assert np.isnan(h["fwhm_err"]) and h["flux_err"] > 0
    m = _model()
    m.fix("broad.fwhm", 6000)                               # fixed by the user: an error near zero is right
    h = fa.fit(s, m, verbose=False).measure("Hb", ["broad"])
    assert h["at_limit"] == [] and h["fwhm_err"] < 0.1
