import numpy as np
import pytest

import fantasy_agn as fa
from fantasy_agn import orbits
from fantasy_agn.rm import C_KMS

TRUTH = np.array([np.log10(15), 0.8, 0.2, 7.6, 0.85, 30.0, 0.0, 0.1, 0.0, np.log10(0.8), 0.0])


def _campaign(seed=0, z=0.1, noise=0.02):
    """Spectra made by the model itself with the parameters TRUTH, and the photometry."""
    rng, day = np.random.default_rng(seed), np.arange(-400, 200)
    x = np.zeros(day.size)
    for k in range(1, day.size):
        x[k] = x[k - 1] * np.exp(-1 / 80) + rng.normal() * np.sqrt(1 - np.exp(-2 / 80))
    c, wave = 1 + 0.15 * x, np.arange(4600.0, 5200.0)
    blank = orbits._Orbits.__new__(orbits._Orbits)
    blank.u = rng.uniform(1e-6, 1 - 1e-6, (20000, 6))
    blank.normal = rng.normal(size=20000)
    delay, v, response = blank.clouds(TRUTH)
    peak = lambda centre, flux: flux / np.sqrt(2 * np.pi) / 2.5 * np.exp(-0.5 * ((wave - centre) / 2.5) ** 2)
    edges, spectra = np.append(wave - 0.5, wave[-1] + 0.5), []
    for t in np.arange(0, 180, 6):
        light = 1 + 0.8 * response * (np.interp(t - delay * (1 + z), day, c) - 1)
        line = np.histogram(orbits.HBETA * (1 + v / C_KMS), edges, weights=light)[0] * 100 / v.size
        f = np.interp(t, day, c) + line + peak(4960.3, 10) + peak(5008.2, 30)
        spectra.append(fa.Spectrum(wave, f + rng.normal(0, noise, wave.size), np.full(wave.size, noise), rest_frame=True, mjd=t))
    tc = np.arange(-60, 180, 2)
    return spectra, (tc, np.interp(tc, day, c) + rng.normal(0, 0.01, tc.size), np.full(tc.size, 0.01)), z, blank.lag(TRUTH)


def test_mass_and_lag_of_simulated_spectra():
    spectra, cont, z, lag = _campaign()
    r = orbits.fit_orbits(spectra, cont, z, n_steps=120, n_walkers=24)
    assert r["mass"][1] == pytest.approx(TRUTH[3], abs=0.45)
    assert r["lag"][1] == pytest.approx(lag, rel=0.3)
    assert np.all((r["samples"] >= orbits.LOW) & (r["samples"] <= orbits.HIGH))


def test_the_likelihood_equals_a_direct_gaussian():
    """The marginal likelihood, up to a constant, from the full covariance of all bins and epochs."""
    spectra, cont, z, _ = _campaign()
    m = orbits._Orbits(spectra, cont, z)
    cov = np.linalg.inv(m.c_inv)
    n, k = m.n_line, len(m.t)
    noise = np.zeros((k * m.y.shape[1],) * 2)
    for a, inv in enumerate(m.inv):
        s = slice(a * len(inv), (a + 1) * len(inv))
        noise[s, s] = np.linalg.inv(inv)
    pick = np.arange(k * m.y.shape[1]).reshape(k, -1)

    def direct(theta):
        from scipy.ndimage import gaussian_filter1d
        mean, psi = m.predict(theta)
        mean, psi = gaussian_filter1d(mean, 0.6), gaussian_filter1d(psi, 0.6, axis=0)
        phi, one = np.zeros((k * m.y.shape[1], m.c_mean.size)), np.zeros((k * m.y.shape[1], n))
        for a in range(k):
            phi[pick[a, :n]], one[pick[a, :n]] = psi @ m.weights[a], np.eye(n)
        c = noise + phi @ cov @ phi.T + one @ np.linalg.inv(m.static_inv) @ one.T
        r = m.y.ravel() - one @ mean - phi @ m.c_mean
        return -0.5 * (r @ np.linalg.solve(c, r) + np.linalg.slogdet(c)[1])

    other = TRUTH + np.array([0.1, 0.1, 0.05, -0.2, -0.05, 5, 0.3, 0.02, 0.3, -0.1, 0.02])
    assert m.loglike(TRUTH) - m.loglike(other) == pytest.approx(direct(TRUTH) - direct(other), rel=1e-4, abs=0.01)
