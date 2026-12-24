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


def test_cut_gaussian_is_unbiased():
    from fantasy_agn.marginal import cut_gaussian
    rng = np.random.default_rng(0)
    M = rng.normal(size=(6, 3))
    G = M.T @ M
    mu, lb, ub = np.array([0.3, -0.5, 0.4]), np.zeros(3), np.array([np.inf, np.inf, 1.0])
    x = rng.multivariate_normal(mu, np.linalg.inv(G), 400000)
    inside = np.all((x > lb) & (x < ub), axis=1)
    d, logw = cut_gaussian(mu, np.linalg.cholesky(G), lb, ub, rng.normal(size=(100000, 3)))
    p = np.exp(logw)
    assert p.mean() == pytest.approx(inside.mean(), rel=0.03)
    assert np.allclose(p @ d / p.sum(), x[inside].mean(axis=0), atol=0.02)
    assert d.min() >= 0 and d[:, 2].max() <= 1
    # far outside the box the draws follow the exponential tail
    d, logw = cut_gaussian(np.array([-40.]), np.eye(1), np.zeros(1), np.array([np.inf]), rng.normal(size=(50000, 1)))
    assert d.mean() == pytest.approx(1 / 40, rel=0.03) and np.ptp(logw) == 0


def test_log_density_of_a_log_prior():
    from fantasy_agn.fitting import Problem
    m = _model().set_prior("broad.fwhm", 4000, 0.2, log=True)
    s = _spectrum()
    prob = Problem(m, s.wave, s.flux, s.err, s.context)
    t = prob.theta_from_model()
    k = [p.name for p in prob.free].index("broad.fwhm")
    v = np.linspace(1500, 11000, 4000)
    lp = np.array([prob.prior.log_density(np.r_[t[:k], q, t[k + 1:]]) for q in v])
    p = np.exp(lp - lp.max())
    assert v[np.searchsorted(np.cumsum(p) / p.sum(), 0.5)] == pytest.approx(4000, rel=0.01)     # the median
    g, h = prob.prior.log_density(t, gradient=True)[1], 1e-2
    a, b = t.copy(), t.copy()
    a[k] += h
    b[k] -= h
    assert g[k] == pytest.approx((prob.prior.log_density(a) - prob.prior.log_density(b)) / (2 * h), rel=1e-4)


def test_marginal_sampler_is_exact_for_correlated_parameters_at_a_limit():
    """Two correlated parameters cut at a limit: reflecting proposals there would shift the one that is not cut."""
    from types import SimpleNamespace
    from fantasy_agn.marginal import _chain
    cov = np.array([[1.0, 0.9], [0.9, 1.0]])
    P = np.linalg.inv(cov)

    class Target:
        N, lin, theta = np.array([0, 1]), np.array([2]), np.zeros(3)
        prob = SimpleNamespace(lb=np.array([0., -50., 0.]), ub=np.array([50., 50., 9.]),
                               free=[SimpleNamespace(name=n) for n in ("a.x", "b.y", "a.amp")])

        def __call__(self, u, w):
            return -0.5 * u @ P @ u, np.ones((len(w), 1)), np.zeros(len(w))

    draws = np.concatenate([_chain((Target(), cov, 2000, 8000, 5, 1, k))[0] for k in range(4)])
    # x is half-normal: mean sqrt(2 / pi); y follows it with slope 0.9
    assert draws[:, 0].mean() == pytest.approx(np.sqrt(2 / np.pi), abs=0.025)
    assert draws[:, 1].mean() == pytest.approx(0.9 * np.sqrt(2 / np.pi), abs=0.03)


def test_marginal_sampler_gives_the_posterior_of_hmc():
    m = _model().set_prior("broad.fwhm", 5000, 0.1, log=True)
    s = _spectrum(noise=20.0)
    a = fa.fit(s, m, errors="mcmc", seed=1, n_jobs=1, mcmc={"n_samples": 1500}, verbose=False)
    b = fa.fit(s, m, errors="mcmc", seed=1, n_jobs=1, mcmc={"sampler": "marginal", "n_samples": 1000}, verbose=False)
    assert a.mcmc_info["converged"] and b.mcmc_info["converged"]
    for i, p in enumerate(b.model.params):
        if p.free:
            qa, qb = (np.percentile(r.samples[:, i], [16, 50, 84]) for r in (a, b))
            assert np.allclose(qa, qb, atol=0.2 * a.samples[:, i].std()), p.name
    with pytest.raises(ValueError, match="sampler"):
        fa.fit(s, m, errors="mcmc", mcmc={"sampler": "gibbs"}, verbose=False)


def _strengths(level=1.0):
    return fa.StrengthPrior(["narrow.Hb.flux", "narrow.[OIII]5007.flux", "broad.Hb.flux"], [3., 10., 60.],
                            [[4., 5., 0.], [5., 25., 0.], [0., 0., 900.]], level=level)


def test_strength_prior_enters_every_solver(tmp_path):
    from fantasy_agn.fitting import Problem
    m = _model().add_prior(_strengths()).set_prior("broad.fwhm", 4000, 0.1, log=True)
    s = _spectrum(noise=10.0)
    prob = Problem(m, s.wave, s.flux, s.err, s.context)
    t = prob.theta_from_model()
    chi2, best = prob.solve_linear(t)
    assert chi2 == pytest.approx(prob.scan_chi2(prob.residuals(best)))
    # the exact solution: no small change of an amplitude does better
    for k in np.nonzero(prob.linear)[0]:
        for h in (-1e-3, 1e-3):
            q = best.copy()
            q[k] = max(q[k] * (1 + h), 0.0)
            assert prob.scan_chi2(prob.residuals(q)) >= chi2 - 1e-8 * chi2
    k = [p.name for p in prob.free].index("broad.fwhm")
    q = best.copy()
    q[k] = 3100.0
    assert prob.scanner(best, [k])(np.array([3100.0])) == pytest.approx(prob.solve_linear(q)[0], rel=1e-6)
    J = prob.jacobian(best)
    for i in range(best.size):
        h = 1e-5 * max(abs(best[i]), 1)
        a, b = best.copy(), best.copy()
        a[i] += h
        b[i] -= h
        assert np.allclose((prob.residuals(a) - prob.residuals(b))[-4:] / (2 * h), J[-4:, i], atol=1e-5)
    # kept in a file; gone with its component
    m.priors[0].save(tmp_path / "p.json")
    again = fa.load_prior(tmp_path / "p.json")
    assert again.names == m.priors[0].names and np.allclose(again.cov, m.priors[0].cov) and again.level == 1.0
    assert len(fa.Model.from_dict(m.to_dict()).priors) == 2
    assert all(n.startswith("narrow") for n in m.copy().remove("broad").priors[0].names)
    assert not any(hasattr(p, "reference") for p in m.copy().remove("continuum").priors)
    with pytest.raises(ValueError, match="amplitude"):
        _model().add_prior(fa.StrengthPrior(["broad.fwhm"], [1.], [1.]))


def test_strength_prior_holds_a_line_the_data_do_not_show():
    s = _spectrum(noise=300.0)
    wide = fa.fit(s, _model(), verbose=False)
    r = fa.fit(s, _model().add_prior(_strengths()), verbose=False)
    t = r.prior_table().set_index("parameter")
    assert t.loc["narrow.Hb.flux", "from_data"] < 0.3 and abs(t.loc["narrow.Hb.flux", "pull"]) < 1.5
    assert r.chi2 >= wide.chi2 - 1e-3
    # and leaves a bright one alone
    s = _spectrum(noise=1.0)
    a, b = (fa.fit(s, x, verbose=False).measure("Hb", "broad")["flux"] for x in (_model(), _model().add_prior(_strengths())))
    assert a == pytest.approx(b, rel=0.01)


def test_samplers_agree_with_a_strength_prior():
    m = _model().add_prior(_strengths()).set_prior("broad.fwhm", 4000, 0.1, log=True)
    s = _spectrum(noise=40.0)
    a = fa.fit(s, m, errors="mcmc", seed=1, n_jobs=1, mcmc={"n_samples": 1500}, verbose=False)
    b = fa.fit(s, m, errors="mcmc", seed=1, n_jobs=1, mcmc={"sampler": "marginal", "n_samples": 1000}, verbose=False)
    for i, p in enumerate(b.model.params):
        if p.free:
            qa, qb = (np.percentile(r.samples[:, i], [16, 50, 84]) for r in (a, b))
            assert np.allclose(qa, qb, atol=0.2 * a.samples[:, i].std()), p.name


def test_learned_strengths():
    rng = np.random.default_rng(0)
    fits = []
    for k in range(12):
        s = _spectrum(k, noise=1.0, flux=rng.uniform(300, 900))
        fits.append(fa.fit(s, _model(), errors=None, verbose=False))
    p = fa.learn_strength_prior(fits)
    ew = [r.model.params["broad.Hb.flux"].value / r.model.params["continuum.amp"].value for r in fits]
    i = p.names.index("broad.Hb.flux")
    assert p.mean[i] == pytest.approx(np.mean(ew), rel=0.02) and p.sigma[i] == pytest.approx(np.std(ew, ddof=1), rel=0.1)
    assert p.scale(fits[0].spectrum.flux[fits[0].mask]) == pytest.approx(fits[0].model.params["continuum.amp"].value, rel=0.2)
    with pytest.raises(ValueError, match="too few"):
        fa.learn_strength_prior(fits[:5])


def test_joint_fit_with_a_strength_prior():
    s = _epochs([4000., 4200., 3900.], 15.0)
    m = _model().add_prior(_strengths()).set_prior("broad.fwhm", 4000, 0.1, log=True)
    me = fa.fit_epochs(s, m, n_jobs=1, verbose=False, calibration_sigma=0.05)
    _gradient_is_exact(me._prob)
    plain = fa.fit_epochs(s, _model(), n_jobs=1, verbose=False, calibration_sigma=0.05)
    flux = lambda r: np.array([e.model.params["broad.Hb.flux"].value for e in r.epochs])
    err = lambda r: np.array([e.params.set_index("parameter").loc["broad.Hb.flux", "error"] for e in r.epochs])
    assert (err(me) < err(plain)).all() and np.std(flux(me)) < np.std(flux(plain))
    assert "object.broad.Hb.flux" in set(me.shared["parameter"])
    # on good spectra the fluxes of the epochs are those of the data
    s = _epochs([4000.] * 4, 1.0)
    a, b = (flux(fa.fit_epochs(s, x, n_jobs=1, verbose=False, calibration_sigma=0.01)) for x in (_model(), m))
    assert np.allclose(a, b, rtol=0.03) and b[3] - b[0] > 0.8 * (a[3] - a[0])
    # a looser scatter lets more of a change through
    s = _epochs([4000.] * 4, 60.0)
    tight, loose = (np.ptp(flux(fa.fit_epochs(s, m, n_jobs=1, verbose=False, calibration_sigma=0.01, strength_scatter=q)))
                    for q in (0.05, 2.0))
    assert tight < loose
    with pytest.raises(ValueError, match="strength_scatter"):
        fa.fit_epochs(s, m, verbose=False, strength_scatter=0)
