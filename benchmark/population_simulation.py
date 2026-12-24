"""
Does a joint fit of many quasars give back a known size-luminosity relation and its scatter?

Every quasar takes its redshift, luminosity, line widths and strengths, variability and brightness from a real SDSS-RM quasar
(z < 1.1, Shen et al. 2019), whether or not a lag was ever published for it, and the noise and nights of 2014 from its own light curves (Grier et al.
2017). Its size comes from the relation. The line comes from the gas of lag_simulation.py, made into spectra, so the test
runs from spectra to the relation. Published lags are not used.

Later seasons follow the cadence of Shen et al. (2024): 12 spectra a year in 2015-2017 and 6 in 2018-2020, of half the exposure.
The nights of their photometry, and of Pan-STARRS in 2010-2013, are assumed: 30 and 20 a season.

    python benchmark/population_simulation.py DIR download
    python benchmark/population_simulation.py DIR simulate NAME quasars
    python benchmark/population_simulation.py DIR report
"""
import os
import sys
import warnings

from lag_simulation import C_KMS, GRID, KINDS, OTHER, clouds, walk      # first: it limits the threads
from repeat import LAGS, fetch

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import fantasy_agn as fa
from fantasy_agn import rm as rv
from lags import nightly
from fantasy_agn.population import fit_size_luminosity

CATALOG = ("https://vizier.idia.ac.za/viz-bin/asu-tsv?-source=J/ApJS/241/34/catalog&-out.max=unlimited"
           "&-out=RMID,zsys,iPSFmag,logL5100,rmsgPS1,EWbHb,FWHMbHb,EWOIII5007")
TRUTH = {"norm": 1.5, "slope": 0.5, "scatter": 0.25}
#        relation, kinds of gas, seasons, factor on the noise, share of quasars whose line ignores the continuum
RUNS = {"1 season": ({}, KINDS, 1, 1, 0), "4 seasons": ({}, KINDS, 4, 1, 0), "7 seasons": ({}, KINDS, 7, 1, 0),
        "1 season, other gas": ({}, OTHER, 1, 1, 0), "7 seasons, other gas": ({}, OTHER, 7, 1, 0),
        "1 season, half noise": ({}, KINDS, 1, 0.5, 0), "7 seasons, half noise": ({}, KINDS, 7, 0.5, 0),
        "7 seasons, slope 0.3, scatter 0.1": ({"slope": 0.3, "scatter": 0.1}, KINDS, 7, 1, 0),
        "7 seasons, scatter 0.4": ({"scatter": 0.4}, KINDS, 7, 1, 0),
        "7 seasons, 20% stray": ({}, KINDS, 7, 1, 0.2),
        "4 seasons, scatter 0.4": ({"scatter": 0.4}, KINDS, 4, 1, 0),
        "4 seasons, slope 0.3, scatter 0.1": ({"slope": 0.3, "scatter": 0.1}, KINDS, 4, 1, 0),
        "4 seasons, other gas": ({}, OTHER, 4, 1, 0), "4 seasons, other gas, scatter 0.4": ({"scatter": 0.4}, OTHER, 4, 1, 0),
        "4 seasons, 20% stray": ({}, KINDS, 4, 1, 0.2)}
KEEP = ["lags", "prob", "strengths", "spreads", "joint", "unrelated"]
STRENGTH_SCATTER = 0.2                             # dex, between quasars


def download(folder):
    os.makedirs(folder, exist_ok=True)
    for name, url in (("grier.tsv", LAGS), ("catalog.tsv", CATALOG)):
        if not os.path.exists(os.path.join(folder, name)):
            raw = fetch(url)
            with open(os.path.join(folder, name), "wb") as fh:
                fh.write(raw)


def sample(folder):
    """[(id, z, log L, rms, EW Hb, FWHM, EW [OIII], nights of photometry, (MJD, relative error) of the Hbeta fluxes)]"""
    phot, hbeta, out = {}, {}, []
    with open(os.path.join(folder, "grier.tsv")) as fh:
        for ln in fh:
            c = [v.strip() for v in ln.split("\t")]
            if len(c) != 10 or c[9] != "0":
                continue
            if c[3] in ("g", "i") and c[4] in ("B", "C") and c[5]:
                phot.setdefault(c[1], []).append((float(c[2]) + 50000, float(c[5]), float(c[6])))
            elif c[3] == "Hbeta" and c[7]:
                hbeta.setdefault(c[1], []).append((float(c[2]) + 50000, float(c[7]), float(c[8])))
    with open(os.path.join(folder, "catalog.tsv")) as fh:
        for ln in fh:
            c = [v.strip() for v in ln.rstrip("\n").split("\t")]
            if len(c) < 8 or c[0] not in hbeta or c[0] not in phot or "" in (c[3], c[4], c[5], c[6], c[7]):
                continue
            z, lum, rms, hb, fwhm, oiii = (float(c[k]) for k in (1, 3, 4, 5, 6, 7))
            h, p = np.array(hbeta[c[0]]), nightly(phot[c[0]])
            level = np.median(h[:, 1])
            if z < 1.1 and level > 0 and np.median(p[:, 1]) > 0:
                out.append((c[0], z, lum, rms, np.clip(hb, 10, 150), np.clip(fwhm, 1500, 9000), np.clip(oiii, 3, 80),
                            np.column_stack([p[:, 0], p[:, 2] / np.median(p[:, 1])]), np.column_stack([h[:, 0], h[:, 2] / level])))
    return out


def campaign(phot, spec, seasons, rng):
    """(photometry, spectra): times and relative errors. The first season is the real one of 2014."""
    phot, spec = [phot], [spec]
    if seasons > 1:
        nights, epochs = phot[0], spec[0]
        start, end = epochs[0, 0], epochs[-1, 0]
        for year in range(-4, seasons):
            if year == 0:
                continue
            n = 20 if year < 0 else 30
            t = np.sort(rng.uniform(start - 15, end, n)) + 365.25 * year
            phot.append(np.column_stack([t, rng.choice(nights[:, 1], n)]))
            if year > 0:
                n = 12 if year < 4 else 6
                t = np.linspace(start, end, n) + rng.uniform(-5, 5, n) + 365.25 * year
                spec.append(np.column_stack([t, np.sqrt(2) * rng.choice(epochs[:, 1], n)]))
    return tuple(v[np.argsort(v[:, 0])] for v in map(np.concatenate, (phot, spec)))


def quasar(job):
    """One simulated quasar: its truth and the likelihood of its lag."""
    name, seed, parent = job
    warnings.simplefilter("ignore")
    relation, kinds, seasons, noise, stray = RUNS[name]
    relation = {**TRUTH, **relation}
    rng = np.random.default_rng([seed, 2026])      # the same quasars in every run with the same gas
    rm, z, lum, rms, ew, fwhm, oiii, phot, spec = parent
    kind = kinds[seed % len(kinds)]
    size = 10 ** (relation["norm"] + relation["slope"] * (lum - 44) + relation["scatter"] * rng.normal())
    delay, v, response, share, _ = clouds(kind, 20.0, fwhm, rng)
    delay = delay * size / (np.sum(share * response * delay) / np.sum(share * response))
    response = response * 10 ** np.clip(rng.normal(0, STRENGTH_SCATTER), -0.5, 0.3)
    phot, spec = campaign(phot, spec, seasons, rng)
    days = np.arange(min(phot[0, 0], spec[0, 0]) - np.percentile(delay, 99.9) * (1 + z) - 10, max(phot[-1, 0], spec[-1, 0]) + 5)
    tau = 10 ** rng.uniform(np.log10(80), np.log10(400))
    amount = 0.92 * np.clip(rms, 0.03, 0.4)        # magnitudes to a fraction
    change = np.exp(amount * walk(days, tau, rng) - amount ** 2 / 2) - 1
    other = np.exp(amount * walk(days, tau, rng) - amount ** 2 / 2) - 1 if rng.random() < stray else change
    at, line_at = (lambda when: np.interp(when, days, change)), (lambda when: np.interp(when, days, other))
    edges, x = np.append(GRID - 0.5, GRID[-1] + 0.5), (GRID - 4900) / 200
    peak = lambda center, sigma, flux: flux / np.sqrt(2 * np.pi) / sigma * np.exp(-0.5 * ((GRID - center) / sigma) ** 2)
    place = 4862.7 * (1 + v / C_KMS)
    # noise per A that gives a fit of the profile the error of the published flux
    per_flux = ew / np.sqrt(2 * np.sqrt(np.pi) * fwhm / 2.355 / C_KMS * 4862.7)
    spectra = []
    for t, error in spec:
        line = np.histogram(place, edges, weights=np.maximum(1 + response * line_at(t - delay * (1 + z)), 0) * share)[0]
        blur = 2.4 * rng.normal(1, 0.05)
        flux = (1 + 0.8 * at(t)) * (1 - 0.3 * x) + ew * gaussian_filter1d(line, 3)
        flux += peak(4862.7, blur, 0.1 * oiii) + peak(4960.3, blur, oiii / 3) + peak(5008.2, blur, oiii)
        iron, helium = 1 + 0.5 * line_at(t - 2 * size * (1 + z)), 1 + 1.2 * line_at(t - 0.3 * size * (1 + z))
        flux += ew * (iron * (peak(4925, 28, 0.05) + peak(5020, 28, 0.06)) + helium * peak(4687, 45, 0.15))
        err, scale = noise * error * per_flux, rng.normal(1, 0.045)
        spectra.append(fa.Spectrum(GRID, scale * (flux + rng.normal(size=GRID.size) * err), np.full(GRID.size, scale * err),
                                   rest_frame=True, mjd=t))
    error = np.clip(noise * phot[:, 1], 0.003, None)
    cont = phot[:, 0], 1 + at(phot[:, 0]) + rng.normal(size=error.size) * error, error
    out = {"run": name, "seed": seed, "rm": rm, "kind": kind, "z": z, "lum": lum, "size": size, "stray": other is not change}
    try:
        c = rv.hbeta_light_curve(spectra)
        ok = (c.flux_err > 0) & (c.flux > 0)
        r = rv.response_lag((c.mjd[ok], c.flux[ok], c.flux_err[ok]), cont, max_lag=600, drivers=1)
    except (ValueError, np.linalg.LinAlgError) as exc:     # no usable light curve: nothing is known about the lag
        return {**out, "failed": str(exc)}
    return {**out, "failed": "", **{k: r[k] for k in KEEP}, "lag": r["tau_cen"] / (1 + z),
            "minus": r["tau_err_lo"] / (1 + z), "plus": r["tau_err_hi"] / (1 + z)}


def simulate(folder, name, n):
    parents = sample(folder)
    pick = np.random.default_rng(1).integers(0, len(parents), n)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        rows = list(ex.map(quasar, [(name, k, parents[p]) for k, p in enumerate(pick)], chunksize=4))
    os.makedirs(os.path.join(folder, "population"), exist_ok=True)
    pd.DataFrame(rows).to_pickle(os.path.join(folder, "population", name + ".pkl"))


def clear(d):
    """Quasars whose lag looks measured, as lags are usually selected: it is twice its lower error and not at the end of the search."""
    return (d.lag > 2 * d.minus) & (d["plus"] < 1.5 * d.lag)


def usual(d):
    """The usual way: one lag with one error per quasar, a normal distribution in log10."""
    lags = np.exp(np.linspace(np.log(6), np.log(3000), 90)) - 5.0
    error = np.log10((d.lag + d["plus"]) / np.maximum(d.lag - d.minus, 0.1 * d.lag)) / 2
    mid = np.log10(d.lag * (1 + d.z))
    return [{"lags": lags, "prob": np.exp(-0.5 * ((np.log10(lags) - m) / e) ** 2)} for m, e in zip(mid, error)]


def recover(job):
    """The relation of one sample with each method."""
    name, n, k, d = job
    truth, rows = {**TRUTH, **RUNS[name][0]}, []
    good, y, x = clear(d), np.log10(d["size"]), d.lum - 44
    slope, norm = np.polyfit(x, y, 1)
    drawn = {"norm": norm, "slope": slope, "scatter": np.std(y - norm - slope * x, ddof=2)}
    whole = d[KEEP].to_dict("records")
    ways = {"joint, all quasars": (whole, d, False), "joint, strengths not learned": (d[["lags", "prob"]].to_dict("records"), d, False),
            "joint, clear lags only": (d[good][KEEP].to_dict("records"), d[good], False),
            "usual, clear lags only": (usual(d[good]), d[good], False), "joint, all, stray share": (whole, d, True)}
    for way, (lags, part, stray) in ways.items():
        if len(part) < 5:
            continue
        r = fit_size_luminosity(lags, part.lum.to_numpy(), part.z.to_numpy(), stray=stray, steps=1000)
        for key, true in truth.items():
            rows.append((name, way, n, k, len(part), key, true, drawn[key], r.median[key], r.low[key], r.high[key]))
    return rows


def report(folder, sizes=(100, 200)):
    jobs, single = [], []
    for name in RUNS:
        file = os.path.join(folder, "population", name + ".pkl")
        if not os.path.exists(file):
            continue
        d = pd.read_pickle(file)
        lost = d.failed != ""
        d = d[~lost].reset_index(drop=True)
        off = np.log10(d.lag / d["size"])
        single.append((name, len(lost), lost.mean(), clear(d).mean(), off.median(), off[clear(d)].median(),
                       ((d.lag - d["size"] <= d.minus) & (d["size"] - d.lag <= d["plus"])).mean()))
        for n in sizes:
            jobs += [(name, n, k, d.iloc[k * n:(k + 1) * n]) for k in range(len(d) // n)]
    print(pd.DataFrame(single, columns=["run", "quasars", "no_light_curve", "clear", "bias_dex", "bias_clear_dex", "within_1_sigma"])
          .round(3).to_string(index=False), "\n")
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        rows = [r for part in ex.map(recover, jobs) for r in part]
    d = pd.DataFrame(rows, columns=["run", "way", "n", "k", "used", "key", "true", "drawn", "got", "low", "high"])
    d.to_pickle(os.path.join(folder, "population", "report.pkl"))
    d["bias"], d["error"] = d.got - d.drawn, (d.high - d.low) / 2
    d["within_1_sigma"] = (d.low <= d.true) & (d.true <= d.high)
    g = d.groupby(["key", "run", "way", "n"], sort=False)
    t = g.agg(samples=("got", "size"), used=("used", "mean"), true=("true", "first"), mean=("got", "mean"), bias=("bias", "mean"),
              spread=("got", "std"), error=("error", "mean"), within_1_sigma=("within_1_sigma", "mean"))
    t["bias_err"] = g["bias"].std() / np.sqrt(t.samples)
    print(t.round(3).to_string())


if __name__ == "__main__":
    folder, step = sys.argv[1:3]
    if step == "download":
        download(folder)
    elif step == "simulate":
        simulate(folder, sys.argv[3], int(sys.argv[4]))
    elif step == "report":
        report(folder)
