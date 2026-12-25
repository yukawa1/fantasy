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
    fits = [fit_size_luminosity(*_sample(80, rng)) for _ in range(8)]
    for key, true in truth.items():
        got = np.array([f.median[key] for f in fits])
        assert abs(got.mean() - true) < 3 * got.std(ddof=1) / np.sqrt(len(fits))
    held = np.mean([f.low[k] <= v <= f.high[k] for f in fits for k, v in truth.items()])
    assert 0.5 < held < 0.9


def test_quasars_that_say_nothing_change_nothing():
    lags, lum, z = _sample(60, np.random.default_rng(1))
    flat = [{"lags": LAGS, "prob": np.ones(LAGS.size)}] * 40
    alone = fit_size_luminosity(lags, lum, z)
    more = fit_size_luminosity(lags + flat, np.append(lum, np.full(40, 45.0)), np.append(z, np.full(40, 0.5)))
    for key in alone.median:
        assert more.median[key] == pytest.approx(alone.median[key], abs=0.01)


def _joint(true, z, strength, rng, stray=False):
    """Likelihood of a lag and a strength that hide behind each other: a longer lag looks like a weaker response."""
    strengths = np.geomspace(0.1, 3, 24)
    lag, power = np.log10(LAGS)[:, None], np.log10(strengths)[None]
    off_lag, off_power = lag - true - np.log10(1 + z), power - strength
    like = np.exp(-0.5 * ((off_lag - off_power) / 0.6 + rng.normal()) ** 2 - 0.5 * ((off_lag + off_power) / 0.1 + rng.normal()) ** 2)
    like = like[:, :, None] / like.sum()
    return {"lags": LAGS, "prob": like.sum(axis=(1, 2)), "strengths": strengths, "spreads": (0.6,), "joint": like,
            "unrelated": 8.0 if stray else -8.0}


def test_strengths_learned_from_the_sample_sharpen_the_relation():
    rng, n = np.random.default_rng(6), 150
    lum, z = rng.normal(44.2, 0.5, n), rng.uniform(0.1, 1, n)
    true = 1.5 + 0.5 * (lum - 44) + rng.normal(0, 0.3, n)
    lags = [_joint(t, q, rng.normal(-0.2, 0.1), rng) for t, q in zip(true, z)]
    learned = fit_size_luminosity(lags, lum, z)
    free = fit_size_luminosity([{k: r[k] for k in ("lags", "prob")} for r in lags], lum, z)
    assert learned.median["strength"] == pytest.approx(-0.2, abs=0.08)
    assert learned.median["scatter"] == pytest.approx(0.3, abs=0.08)
    assert learned.high["scatter"] - learned.low["scatter"] < 0.85 * (free.high["scatter"] - free.low["scatter"])


def test_quasars_that_vary_on_their_own_are_counted():
    rng, n = np.random.default_rng(7), 120
    lum, z, stray = rng.normal(44.2, 0.5, n), np.full(n, 0.5), rng.random(n) < 0.3
    lags = [_joint(1.5 + 0.5 * (l - 44) + rng.normal(0, 0.2), 0.5, -0.2, rng, s) for l, s in zip(lum, stray)]
    fit = fit_size_luminosity(lags, lum, z, stray=True)
    assert abs(fit.median["stray"] - stray.mean()) < 0.12


def test_too_few_quasars_and_bad_luminosities_are_refused():
    lags, lum, z = _sample(5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="at least 3"):
        fit_size_luminosity(lags[:2], lum[:2], z[:2])
    lum[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_size_luminosity(lags, lum, z)


def test_the_fast_sum_over_delays_is_exact():
    rng = np.random.default_rng(2)
    t, d = rng.uniform(-900, 900, (20, 30)), rng.gamma(2, 60, 16)
    for delays in (d, d[:, None] - d):
        for tau in (20.0, 700.0):
            slow = np.exp(-np.abs(t[..., None] - delays.ravel()) / tau).mean(axis=-1)
            assert rm._mean_decay(t, delays, tau) == pytest.approx(slow, rel=1e-9)


def test_evidence_tells_a_line_that_follows_from_one_that_does_not():
    rng = np.random.default_rng(4)
    days = np.arange(700)
    walk = lambda: np.convolve(rng.normal(size=900), np.exp(-np.arange(200) / 60), "valid")[:700] * 0.03
    ours, other, t = walk(), walk(), np.arange(100, 690, 8)
    cont = days[::3], 1 + ours[::3] + rng.normal(0, 0.01, days[::3].size), np.full(days[::3].size, 0.01)
    got = [rm.response_lag((t, 1 + np.interp(t[:, None] - rm._response(30, 0.6), days, c).mean(axis=1) + rng.normal(0, 0.01, t.size), np.full(t.size, 0.01)), cont, drivers=1)
           for c in (ours, other)]
    assert got[0]["unrelated"] < -3 < 0 < got[1]["unrelated"]
    assert got[0]["joint"].sum() == pytest.approx(1)
    assert got[0]["joint"].sum(axis=(1, 2)) == pytest.approx(got[0]["prob"])


@pytest.mark.parametrize("spread, low", [(0.6, 0.75), (1.0, 0.5)])     # the widest spread of delays comes out too short
def test_slow_changes_of_the_line_do_not_hide_its_lag(spread, low):
    rng = np.random.default_rng(5)
    days, t, tc = np.arange(-1500, 1500), np.sort(rng.uniform(0, 1500, 60)), np.sort(rng.uniform(-200, 1500, 150))

    def walk(size, tau):
        keep, out = np.exp(-1 / tau), size * rng.normal(size=days.size)
        for i in range(1, days.size):
            out[i] = keep * out[i - 1] + np.sqrt(1 - keep ** 2) * out[i]
        return out

    delays = np.arange(1, 1000)
    weight = delays ** (1 / spread ** 2 - 1) * np.exp(-delays / (40 * spread ** 2))
    ignored, allowed = [], []
    for _ in range(12):
        light, slow = walk(0.15, 200), walk(0.2, 1000)
        response = np.convolve(light, np.append(0, weight / weight.sum()))[:days.size]
        line = 1 + np.interp(t, days, response + slow) + rng.normal(0, 0.02, t.size)
        curves = ((t, line, np.full(t.size, 0.02)),
                  (tc, 1 + np.interp(tc, days, light) + rng.normal(0, 0.01, tc.size), np.full(tc.size, 0.01)))
        ignored.append(rm.response_lag(*curves, max_lag=300, drivers=1, n_lags=25))
        allowed.append(rm.response_lag(*curves, max_lag=300, drivers=1, n_lags=25, drift=(0, 0.1, 0.2, 0.4)))
    off = [np.median([abs(np.log((r["tau_cen"] + 5) / 45)) for r in fits]) for fits in (ignored, allowed)]
    assert off[1] < off[0]
    assert sum(r["unrelated"] < 0 for r in allowed) > sum(r["unrelated"] < 0 for r in ignored)
    assert low < np.median([r["tau_cen"] for r in allowed]) / 40 < 1.35
