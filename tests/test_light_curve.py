import numpy as np
import pytest

import fantasy_agn as fa
from fantasy_agn import rm


def _epochs(n=12, noise=0.6, calibration=0.08, seed=0, step=1.5, mask=False, breathing=0.0):
    """Epochs whose Hbeta flux and flux calibration change; returns them with the true fluxes and scales."""
    rng, out = np.random.default_rng(seed), []
    flux, scale = 600 * (1 + 0.2 * np.sin(np.arange(n))), rng.normal(1, calibration, n)
    model = fa.Model(fa.PowerLaw(), fa.Lines("narrow", ["Hb", "[OIII]4959", "[OIII]5007"], fwhm=(400., 100., 1200.)),
                     fa.Lines("broad", ["Hb"], role="broad", fwhm=(4000., 1000., 15000.)), wave_range=(4600, 5200))
    for k in range(n):
        wave = np.arange(4600 + 0.1 * k, 5200, step)
        for name, v in {"continuum.amp": 10 + np.cos(k), "narrow.[OIII]5007.flux": 300., "narrow.Hb.flux": 30.,
                        "broad.Hb.flux": flux[k], "broad.fwhm": 4000 * (flux[k] / 600) ** -breathing}.items():
            model.set(name, v)
        f = scale[k] * model.evaluate(wave, {"medium": "vacuum"}) + rng.normal(0, noise, wave.size)
        if mask and k == 0:
            f[(wave > 4850) & (wave < 4870)] = np.nan
        out.append(fa.Spectrum(wave, f, np.full(wave.size, noise), rest_frame=True, mjd=100. + k))
    return out, flux, scale


def _relative(x):
    return np.asarray(x) / np.mean(x)


def test_line_fluxes_and_scales_come_back():
    epochs, flux, scale = _epochs()
    c = rm.hbeta_light_curve(epochs)
    assert list(c.mjd) == [e.mjd for e in epochs]
    assert np.std(_relative(c.flux) - _relative(flux)) < 0.03
    assert np.std(_relative(c.scale) - _relative(scale)) < 0.02
    slope = np.polyfit(_relative(flux), _relative(c.flux), 1)[0]
    assert slope == pytest.approx(1, abs=0.12)
    assert c.flux.mean() == pytest.approx(flux.mean(), rel=0.1)


def test_errors_are_not_too_small_and_at_most_a_third_too_large():
    pulls = []
    for seed in range(25):
        epochs, flux, _ = _epochs(seed=seed)
        c = rm.hbeta_light_curve(epochs, calibration_sigma=0.08)
        r = c.flux / flux
        pulls.extend((r / np.median(r) - 1) * c.flux / c.flux_err)
    assert 0.7 < 1.4826 * np.median(np.abs(pulls)) < 1.1


def test_the_error_does_not_depend_on_the_pixel_size():
    wide, narrow = (rm.hbeta_light_curve(_epochs(noise=0.6 / np.sqrt(s), step=s, calibration=0.01)[0]).flux_err.median()
                    for s in (2.0, 0.5))
    assert wide == pytest.approx(narrow, rel=0.2)


def test_masked_pixels_do_not_count():
    clean, holed = (rm.hbeta_light_curve(_epochs(mask=m)[0]) for m in (False, True))
    assert holed.flux[0] == pytest.approx(clean.flux[0], rel=0.05)
    assert holed.flux_err[0] > clean.flux_err[0]


def test_a_known_calibration_limits_the_scales():
    epochs, _, _ = _epochs(noise=6.0)
    free, held = (rm.hbeta_light_curve(epochs, calibration_sigma=s).scale.std() for s in (None, 0.01))
    assert held < 0.02 < free


def test_unusable_epochs_are_refused():
    epochs, _, _ = _epochs(n=4)
    with pytest.raises(ValueError, match="at least 3"):
        rm.hbeta_light_curve(epochs[:2])
    with pytest.raises(ValueError, match="calibration_sigma"):
        rm.hbeta_light_curve(epochs, calibration_sigma=0)
    s = epochs[0]
    short = s.wave < 5100
    epochs[1] = fa.Spectrum(s.wave[short], s.flux[short], s.err[short], rest_frame=True)
    with pytest.raises(ValueError, match="epoch 1"):
        rm.hbeta_light_curve(epochs)
    epochs[1] = fa.Spectrum(s.wave, s.flux, s.err, z=0.1)
    with pytest.raises(ValueError, match="rest frame"):
        rm.hbeta_light_curve(epochs)


def test_a_line_that_narrows_when_it_brightens():
    epochs, flux, _ = _epochs(breathing=0.25, noise=0.2)
    free, rigid = (rm.hbeta_light_curve(epochs, width_scatter=s) for s in (0.05, 0))
    assert np.polyfit(np.log(flux), free.width, 1)[0] == pytest.approx(-0.25, abs=0.08)
    assert np.polyfit(_relative(flux), _relative(free.flux), 1)[0] == pytest.approx(1, abs=0.08)
    assert (rigid.width == 0).all()


def _light_curves(lag, seed=0, response=1.0, noise=0.01):
    """A damped random walk and a line that responds to it over a gamma distribution of delays with this mean."""
    rng = np.random.default_rng(seed)
    days, x = np.arange(-300, 200), np.zeros(500)
    x[0] = rng.normal()
    for k in range(1, 500):
        x[k] = x[k - 1] * np.exp(-1 / 100) + rng.normal() * np.sqrt(1 - np.exp(-2 / 100))
    c = 1 + 0.15 * x
    delays = np.arange(0, 250)
    psi = delays * np.exp(-2 * delays / lag)
    line = 1 + response * (np.convolve(c - 1, psi / psi.sum())[:500])
    tc, t = np.arange(-60, 190, 2), np.arange(0, 190, 5)
    return ((t, 5 * line[t + 300] + rng.normal(0, 5 * noise, t.size), np.full(t.size, 5 * noise)),
            (tc, c[tc + 300] + rng.normal(0, 0.01, tc.size), np.full(tc.size, 0.01)))


def test_response_lag_is_the_mean_delay():
    got = [rm.response_lag(*_light_curves(25.0, seed)) for seed in range(4)]
    assert np.median([g["tau_cen"] for g in got]) == pytest.approx(25, rel=0.25)
    assert sum(g["tau_95"][0] <= 25 <= g["tau_95"][1] for g in got) >= 3
    assert got[0]["prob"].sum() == pytest.approx(1)


def test_response_lag_does_not_depend_on_flux_units_or_order():
    line, cont = _light_curves(25.0)
    a = rm.response_lag(line, cont, n_lags=15)
    o = np.random.default_rng(1).permutation(line[0].size)
    b = rm.response_lag(tuple(v[o] * k for v, k in zip(line, (1, 1e-15, 1e-15))), cont, n_lags=15)
    assert b["tau_cen"] == pytest.approx(a["tau_cen"], rel=1e-6)


def test_a_line_that_does_not_respond_has_no_lag():
    line, cont = _light_curves(25.0, response=0.0, noise=0.03)
    r = rm.response_lag(line, cont, n_lags=20)
    assert r["tau_err_lo"] + r["tau_err_hi"] > r["tau_cen"]


def test_response_lag_refuses_short_curves():
    line, cont = _light_curves(25.0)
    with pytest.raises(ValueError, match="line light curve"):
        rm.response_lag(tuple(v[:3] for v in line), cont)
