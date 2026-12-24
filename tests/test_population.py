import numpy as np
import pytest

from fantasy_agn import rm
from fantasy_agn.population import fit_size_luminosity

LAGS = np.exp(np.linspace(np.log(6), np.log(605), 45)) - 5


def _sample(n, rng, norm=1.5, slope=0.5, scatter=0.25, stray=0.0):
    """Lag likelihoods of quasars on a known relation, many of them wide, and their luminosities and redshifts."""
    lum, z, error = rng.normal(44.2, 0.5, n), rng.uniform(0.1, 1, n), rng.uniform(0.08, 0.5, n)
    true = norm + slope * (lum - 44) + rng.normal(0, scatter, n)
    true = np.where(rng.random(n) < stray, rng.uniform(0, 2.6, n), true)
    mid = true + np.log10(1 + z) + rng.normal(size=n) * error
    return [{"lags": LAGS, "prob": np.exp(-0.5 * ((np.log10(LAGS) - m) / e) ** 2)} for m, e in zip(mid, error)], lum, z


def test_the_relation_and_its_scatter_come_back():
    rng, truth = np.random.default_rng(3), {"norm": 1.5, "slope": 0.5, "scatter": 0.25}
    fits = [fit_size_luminosity(*_sample(80, rng), points=21) for _ in range(8)]
    for key, true in truth.items():
        got = np.array([f.median[key] for f in fits])
        assert abs(got.mean() - true) < 3 * got.std(ddof=1) / np.sqrt(len(fits))
    held = np.mean([f.low[k] <= v <= f.high[k] for f in fits for k, v in truth.items()])
    assert 0.5 < held < 0.9


def test_quasars_that_say_nothing_change_nothing():
    lags, lum, z = _sample(60, np.random.default_rng(1))
    flat = [{"lags": LAGS, "prob": np.ones(LAGS.size)}] * 40
    alone = fit_size_luminosity(lags, lum, z, points=21)
    more = fit_size_luminosity(lags + flat, np.append(lum, np.full(40, 45.0)), np.append(z, np.full(40, 0.5)), points=21)
    for key in alone.median:
        assert more.median[key] == pytest.approx(alone.median[key], abs=0.01)


def test_stray_quasars_are_found():
    sample = _sample(200, np.random.default_rng(5), stray=0.3)
    plain, robust = fit_size_luminosity(*sample, points=21), fit_size_luminosity(*sample, points=21, stray=True)
    assert robust.low["stray"] - 0.1 < 0.3 < robust.high["stray"] + 0.1
    assert abs(robust.median["scatter"] - 0.25) < abs(plain.median["scatter"] - 0.25)


def test_too_few_quasars_and_bad_luminosities_are_refused():
    lags, lum, z = _sample(5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="at least 3"):
        fit_size_luminosity(lags[:2], lum[:2], z[:2])
    lum[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_size_luminosity(lags, lum, z, points=21)


def test_the_fast_sum_over_delays_is_exact():
    rng = np.random.default_rng(2)
    t, d = rng.uniform(-900, 900, (20, 30)), rng.gamma(2, 60, 16)
    for delays in (d, d[:, None] - d):
        for tau in (20.0, 700.0):
            slow = np.exp(-np.abs(t[..., None] - delays.ravel()) / tau).mean(axis=-1)
            assert rm._mean_decay(t, delays, tau) == pytest.approx(slow, rel=1e-9)
