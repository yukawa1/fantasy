import numpy as np
import pytest

import fantasy_agn as fa
from fantasy_agn import rm


def _epochs(n=12, noise=0.6, calibration=0.08, seed=0, step=1.5, mask=False):
    """Epochs whose Hbeta flux and flux calibration change; returns them with the true fluxes and scales."""
    rng, out = np.random.default_rng(seed), []
    flux, scale = 600 * (1 + 0.2 * np.sin(np.arange(n))), rng.normal(1, calibration, n)
    model = fa.Model(fa.PowerLaw(), fa.Lines("narrow", ["[OIII]4959", "[OIII]5007"], fwhm=(400., 100., 1200.)),
                     fa.Lines("broad", ["Hb"], role="broad", fwhm=(4000., 1000., 15000.)), wave_range=(4600, 5200))
    for k in range(n):
        wave = np.arange(4600 + 0.1 * k, 5200, step)
        for name, v in {"continuum.amp": 10 + np.cos(k), "narrow.[OIII]5007.flux": 300., "broad.Hb.flux": flux[k]}.items():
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
