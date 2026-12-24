"""
Lags of simulated quasars, where the truth is known.

The broad line comes from clouds on orbits around the black hole (a thick disc, as in Pancoast et al. 2014). Each cloud has a
velocity and a delay from the same orbit, so changes of the line profile follow from the delays. The epochs, their noise and the
photometry are those of the SDSS-RM quasars of lags.py.

    orbit      all gas orbits and responds alike
    breathing  gas farther out responds more, so the line gets narrower when it brightens
    inflow     half of the gas falls in
    two zones  a flat inner disc and a thick outer cloud that hardly responds
    lopsided   a disc denser on one side, whose clouds shine back at the centre
    wind       gas that leaves the disc along a cone; its outer part fades when the continuum brightens

    python benchmark/repeat.py DIR download
    python benchmark/lag_simulation.py DIR [copies]
"""
import os
import sys
import warnings

from lags import LAGGED, load, nightly, tables      # first: it limits the threads

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import fantasy_agn as fa
from fantasy_agn import rm as rv

KINDS = ("orbit", "breathing", "inflow")
OTHER = ("two zones", "lopsided", "wind")          # gas unlike that of the model in fantasy_agn/orbits.py
LIGHT_DAY, G_MSUN = 2.59020683712e10, 1.32712440018e11        # km, km^3 s^-2
GRID = np.arange(4740.0, 5131.0)
C_KMS = 299792.458


def walk(t, tau, rng):
    """Damped random walk with unit variance on a daily grid."""
    x, f = rng.normal(size=t.size), np.exp(-1 / tau)
    for k in range(1, t.size):
        x[k] = x[k - 1] * f + x[k] * np.sqrt(1 - f * f)
    return x


def clouds(kind, radius, fwhm, rng, n=4000):
    """(delay in days, velocity in km/s, strength of the response, share of the flux) of each cloud and the black-hole mass."""
    r = np.clip(radius * (0.2 + 0.8 * rng.gamma(1 / 0.81, 0.81, n)), 0.1 * radius, 6 * radius)
    tilt, phi, thick = np.radians(rng.uniform(15, 45)), rng.uniform(0, 2 * np.pi, n), np.full(n, np.radians(30))
    share, response = np.ones(n), np.full(n, 0.8)
    if kind == "two zones":                        # a flat inner disc and a thick outer cloud that hardly responds
        inner = rng.random(n) < 0.5
        r = radius * np.where(inner, rng.uniform(0.15, 0.6, n), rng.uniform(1.0, 2.2, n))
        thick, response = np.radians(np.where(inner, 8, 50)), np.where(inner, 1.1, 0.4)
    if kind == "lopsided":                         # one side of the disc is denser
        phi = np.where(rng.random(n) < 0.6, rng.normal(rng.uniform(0, 2 * np.pi), 0.9, n), phi)
    height = np.arcsin(rng.uniform(-1, 1, n) * np.sin(thick))
    orbital, radial, vertical = (r / radius) ** -0.5, np.zeros(n), np.zeros(n)
    if kind == "wind":                             # gas leaves a disc along a cone and keeps its angular momentum
        foot = radius * rng.uniform(0.3, 1.2, n)
        climb = foot * rng.exponential(0.5, n)
        r, height = np.hypot(foot + climb, climb), np.arctan2(climb, foot + climb) * rng.choice([-1, 1], n)
        orbital = (foot / radius) ** -0.5 * foot / (foot + climb)
        radial = (foot / radius) ** -0.5 * 1.2 * climb / (climb + foot)
        response = np.where(climb > 0.6 * foot, -0.3, 0.9)                             # the thin outer wind is overionised
        share = np.where(height < 0, 0.3, 1.0)                                         # the disc hides most of the far side
    toward_us = r * (np.cos(phi) * np.cos(height) * np.sin(tilt) + np.sin(height) * np.cos(tilt))
    if kind == "lopsided":
        share = share * (1 - 0.6 * toward_us / r)                                      # clouds shine back at the centre
    turbulence = 0.15 * orbital * rng.normal(size=n)
    if kind == "inflow":
        falls = rng.random(n) < 0.5
        radial = np.where(falls, -orbital * rng.uniform(0.7, 1.2, n), 0.0)
        orbital = np.where(falls, 0.3 * orbital, orbital)
    v = -radial * toward_us / r - orbital * np.sin(phi) * np.sin(tilt) + turbulence
    low, high = np.percentile(v, [16, 84])
    if kind == "breathing":
        response = np.clip(0.8 * (r / radius) ** 0.8, 0.1, 1.6)
    unit = fwhm / 1.1 / (high - low)                                                   # orbital speed at ``radius``, km/s
    return r - toward_us, v * unit, response, share / share.sum(), np.log10(unit ** 2 * radius * LIGHT_DAY / G_MSUN)


def simulate(folder, rm, kind, seed):
    """(spectra, photometry, redshift, true mean delay in the rest frame, weighted by the response, log10 mass)"""
    lags, phot, _ = tables(folder)
    real, z, cont = load(folder, rm, every=1)[0], lags[rm][3], nightly(phot[rm])
    rng = np.random.default_rng([int(rm), seed])
    log = lambda a, b: 10 ** rng.uniform(np.log10(a), np.log10(b))
    delay, v, response, share, mass = clouds(kind, log(8, 45), log(2200, 6500), rng)
    true = np.sum(share * response * delay) / np.sum(share * response)
    t = np.array([e.mjd for e in real])
    days = np.arange(min(t.min(), cont[0, 0]) - 12.4 * 45 * (1 + z) - 10, max(t.max(), cont[-1, 0]) + 5)
    change = rng.uniform(0.08, 0.2) * walk(days, log(60, 250), rng)
    at = lambda when: np.interp(when, days, change)
    side = [e.good & (e.wave > 5085) & (e.wave < 5130) for e in real]
    level = np.median([np.median(e.flux[s]) for e, s in zip(real, side)])
    hbeta = level * log(45, 90)
    oiii, edges = hbeta * log(0.1, 0.8), np.append(GRID - 0.5, GRID[-1] + 0.5)
    peak = lambda center, sigma, flux: flux / np.sqrt(2 * np.pi) / sigma * np.exp(-0.5 * ((GRID - center) / sigma) ** 2)
    spectra = []
    for e in real:
        light = 1 + response * at(e.mjd - delay * (1 + z))
        line = np.histogram(4862.7 * (1 + v / C_KMS), edges, weights=light * share)[0]
        blur, w = 2.4 * rng.normal(1, 0.05), (GRID - 4900) / 200
        flux = level * (1 + 0.8 * at(e.mjd)) * (1 - 0.3 * w) + hbeta * gaussian_filter1d(line, 3)
        flux += peak(4862.7, blur, 0.1 * oiii) + peak(4960.3, blur, oiii / 3) + peak(5008.2, blur, oiii)
        iron, helium = 1 + 0.5 * at(e.mjd - 2 * true * (1 + z)), 1 + 1.2 * at(e.mjd - 0.3 * true * (1 + z))
        flux += hbeta * (iron * (peak(4925, 28, 0.05) + peak(5020, 28, 0.06)) + helium * peak(4687, 45, 0.15))
        ok, scale = e.good, rng.normal(1, 0.045)
        err = np.interp(GRID, e.wave[ok], e.err[ok] * np.sqrt(np.gradient(e.wave[ok])))
        spectra.append(fa.Spectrum(GRID, scale * (flux + rng.normal(size=GRID.size) * err), scale * err, rest_frame=True,
                                   mjd=e.mjd))
    error = cont[:, 2] / np.median(cont[:, 1])
    return spectra, (cont[:, 0], 1 + at(cont[:, 0]) + rng.normal(size=error.size) * error, error), z, true, mass


def measure(job):
    folder, rm, kind, seed = job
    warnings.simplefilter("ignore")
    spectra, cont, z, true, _ = simulate(folder, rm, kind, seed)
    rows = []
    for name, scatter in (("rigid profile", 0), ("free width", 0.05)):
        c = rv.hbeta_light_curve(spectra, width_scatter=scatter)
        line = c.mjd.to_numpy(), c.flux.to_numpy(), c.flux_err.to_numpy()
        for method in ("response_lag", "gp_lag"):
            try:
                r = rv.response_lag(line, cont) if method == "response_lag" else rv.gp_lag(line, cont, lag_range=(-100, 150))
                got = [r[k] / (1 + z) for k in ("tau_cen", "tau_err_lo", "tau_err_hi")]
            except (ValueError, np.linalg.LinAlgError):
                got = [np.nan] * 3
            rows.append((kind, rm, seed, name, method, true, *got))
    return rows


if __name__ == "__main__":
    folder, copies = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    jobs = [(folder, rm, kind, seed) for seed in range(copies) for kind in KINDS for rm in LAGGED]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        rows = [r for part in ex.map(measure, jobs) for r in part]
    d = pd.DataFrame(rows, columns=["kind", "rm", "seed", "curve", "method", "true", "lag", "minus", "plus"])
    d.to_csv(os.path.join(folder, "lag_simulation.csv"), index=False)
    off = d.lag - d.true
    d["bias"], d["off"] = off / d.true, (off / d.true).abs()
    d["close"] = off.abs() <= np.maximum(3.0, 0.25 * d.true)
    d["within_1_sigma"] = (off <= d.minus) & (-off <= d["plus"])
    d["error"] = (d.minus + d["plus"]) / 2 / d.lag
    print(d.groupby(["method", "curve"]).agg(n=("true", "size"), median_bias=("bias", "median"), median_off=("off", "median"),
                                             close=("close", "mean"), within_1_sigma=("within_1_sigma", "mean"),
                                             median_error=("error", "median")).round(2).to_string())
