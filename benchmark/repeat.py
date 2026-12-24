"""
Real repeat spectra: SDSS-RM quasars with published Hbeta lags, epochs of 2014.

Compares the light curves of the fits with the published ones (Grier et al. 2017, spectra calibrated with
PrepSpec), and the fits of epochs degraded to a signal-to-noise ratio of 4 with those of the same epochs
as observed. The slopes of the first table cannot show whether a prior hides real changes: the errors of the
published fluxes lower them, and so does their zero point, which differs between quasars. ``recovered`` in the last two tables can.

    python benchmark/repeat.py DIR download  # 34 quasars, 1020 spectra, about 220 MB
    python benchmark/repeat.py DIR fit       # needs the priors of  recovery.py bright  and  single
    python benchmark/repeat.py DIR report
"""
import glob
import io
import os
import re
import sys
import urllib.request
import warnings

from recovery import BROAD, CALIBRATION, noisy, read, store   # first: it limits the threads

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

import fantasy_agn as fa

# bright ones with published lags
QUASARS = "101 300 17 720 622 305 177 267 694 371 645 160".split()
# the most variable ones, chosen from the published Hbeta light curves alone: scatter without the errors of at least 0.04 dex
# and as large as the errors, z < 0.8, signal-to-noise ratio above 4
VARIABLE = "772 338 399 191 601 371 160 377 645 779 265 775 776".split()
# all with a published Hbeta lag, z < 0.8, signal-to-noise ratio above 4
LAGGED = ("772 399 779 377 338 191 601 371 160 645 265 775 776 101 300 17 720 622 305 177 267 694 316 272 320 781 790 840 "
          "782 229 301 551 33 589").split()
EVERY = QUASARS + [q for q in VARIABLE if q not in QUASARS]
METHODS = ["as observed: one by one", "as observed: joint + prior", "as observed: joint + prior + strengths",
           "S/N 4: one by one", "S/N 4: one by one + prior", "S/N 4: joint + prior", "S/N 4: joint + prior + strengths"]


SAS = "https://dr20.sdss.org/sas/dr20/spectro/sdss/redux/v5_13_2"
LAGS = "https://vizier.idia.ac.za/viz-bin/asu-tsv?-source=J/ApJ/851/21&-out.max=unlimited&-out.all"
EPOCHS = {7338: [56660, 56664, 56669, 56717, 56745],
          7339: [56683, 56686, 56697, 56713, 56715, 56720, 56722, 56739, 56747, 56749, 56751, 56755, 56768, 56772, 56780,
                 56782, 56783, 56795, 56799, 56804, 56808, 56813],
          7340: [56726, 56825, 56829, 56833, 56837]}


def fetch(url, start=None, size=None):
    head = {} if start is None else {"Range": f"bytes={start}-{start + size - 1}"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=300) as r:
        if start is not None and r.status != 206:
            raise OSError(f"{url}: the server does not send parts of files")
        return r.read()


def plug_map(plate, mjd):
    """(RA, Dec, fibre) of a plate, read from the middle of its spPlate file without fetching all of it."""
    from astropy.io import fits
    url, at, block = f"{SAS}/{plate}/spPlate-{plate}-{mjd}.fits", 0, 2880 * 12
    while True:
        raw = fetch(url, at, block)
        while True:
            end = next((m.start() for m in re.finditer(rb"END {77}", raw) if m.start() % 80 == 0), None)
            if end is not None:
                break
            raw += fetch(url, at + len(raw), block)
        size = (end // 2880 + 1) * 2880
        h = fits.Header.fromstring(raw[:size].decode("latin1"))
        n = abs(h["BITPIX"]) // 8 * int(np.prod([h[f"NAXIS{i + 1}"] for i in range(h["NAXIS"])])) if h["NAXIS"] else 0
        n = (n + h.get("PCOUNT", 0) + 2879) // 2880 * 2880
        if h.get("XTENSION", "").startswith("BINTABLE"):
            first = fits.PrimaryHDU().header.tostring().encode()
            t = fits.open(io.BytesIO(first + raw[:size] + fetch(url, at + size, n)))[1].data
            return np.array(t["RA"], float), np.array(t["DEC"], float), np.array(t["FIBERID"], int)
        at += size + n


def download(folder):
    os.makedirs(os.path.join(folder, "sp"), exist_ok=True)
    lags = os.path.join(folder, "grier.tsv")
    if not os.path.exists(lags):
        raw = fetch(LAGS)
        with open(lags, "wb") as fh:
            fh.write(raw)
    place = {}
    with open(lags) as fh:
        for ln in fh:
            c = [v.strip() for v in ln.split("\t")]
            if len(c) > 8 and c[4].startswith("J14") and c[2] in LAGGED:
                place[c[2]] = float(c[5]), float(c[6])
    jobs = []
    for plate, mjds in EPOCHS.items():
        for mjd in mjds:
            ra, dec, fibre = plug_map(plate, mjd)
            for rm, (a, d) in place.items():
                sep = 3600 * np.hypot((ra - a) * np.cos(np.radians(d)), dec - d)
                if sep.min() < 2:
                    jobs.append((f"{SAS}/spectra/lite/{plate}/spec-{plate}-{mjd}-{fibre[sep.argmin()]:04d}.fits",
                                 os.path.join(folder, "sp", f"{rm}-{mjd}.fits")))

    def get(job):
        if os.path.exists(job[1]):
            return None
        try:
            raw = fetch(job[0])
        except OSError as exc:                     # two epochs of 2014 are not in the archive
            return f"{job[0]}: {exc}"
        with open(job[1], "wb") as fh:
            fh.write(raw)

    with ThreadPoolExecutor(4) as ex:
        missing = [e for e in ex.map(get, jobs) if e]
    print(f"{len(jobs) - len(missing)} of {len(jobs)} spectra", *missing, sep="\n  ")


def values(r):
    m = r.measure("Hb", BROAD)
    return [m["flux"], m["fwhm"], m["sigma"], r.continuum(5100.0)[0]]


def load(folder, rm, every=2):
    """Every second epoch (or ``every``) in the rest frame: (as observed, degraded to a signal-to-noise ratio of 4)."""
    spectra = [fa.read(f) for f in sorted(glob.glob(os.path.join(folder, "sp", f"{rm}-*.fits")))[::every]]
    z = float(np.median([s.z for s in spectra]))       # one redshift, or the epochs would shift
    epochs, low = [], []
    for k, s in enumerate(spectra):
        s.z = z
        e = s.to_rest_frame()
        w = (e.wave > 5050) & (e.wave < 5150) & e.good
        if w.sum() < 10:
            continue                           # a failed exposure
        epochs.append(e)
        low.append(noisy(e, float(np.median(e.flux[w] / e.err[w])), 100 * int(rm) + k))
    return epochs, low


def fit(job):
    folder, rm = job
    file = os.path.join(folder, "fits", f"{rm}.pkl")
    old = read(file) if os.path.exists(file) else {}
    if not set(METHODS) - set(old):
        return None
    warnings.simplefilter("ignore")
    try:
        epochs, low = load(folder, rm)
        model = fa.presets.hbeta()
        prior = model.copy().add_prior(fa.load_prior(os.path.expanduser("~/.fantasy_agn/benchmark/prior_0.json")))
        opt = {"verbose": False, "errors": None}
        joint = {"n_jobs": 1, "calibration_sigma": CALIBRATION, **opt}
        strengths = prior.copy().add_prior(fa.load_prior(os.path.expanduser("~/.fantasy_agn/benchmark/strength_0.json")))
        todo = dict(zip(METHODS, [
            lambda: [fa.fit(e, model, **opt) for e in epochs], lambda: fa.fit_epochs(epochs, prior, **joint).epochs,
            lambda: fa.fit_epochs(epochs, strengths, **joint).epochs, lambda: [fa.fit(e, model, **opt) for e in low],
            lambda: [fa.fit(e, prior, **opt) for e in low], lambda: fa.fit_epochs(low, prior, **joint).epochs,
            lambda: fa.fit_epochs(low, strengths, **joint).epochs]))
        store(file, {"mjd": [e.mjd for e in epochs],
                     **{m: old[m] if m in old else [values(r) for r in fits()] for m, fits in todo.items()}})
    except Exception as exc:
        return f"{rm}: {type(exc).__name__}: {exc}"


def published(folder):
    """{RMID: (MJD, Hbeta flux, its error)}"""
    out = {}
    with open(os.path.join(folder, "grier.tsv")) as fh:
        for ln in fh:
            c = [v.strip() for v in ln.split("\t")]
            if len(c) == 10 and c[3] == "Hbeta" and c[9] == "0" and c[7]:
                out.setdefault(c[1], []).append((float(c[2]) + 50000, float(c[7]), float(c[8])))
    return {k: np.array(v) for k, v in out.items()}


def slope(pairs):
    """Slope of y on x (logs, mean of each quasar removed), its 95% range over quasars, and the rms of y - x."""
    xy = np.array([x @ y for x, y in pairs])
    xx = np.array([x @ x for x, _ in pairs])
    b = np.random.default_rng(0).integers(0, len(pairs), (4000, len(pairs)))
    lo, hi = np.percentile(xy[b].sum(1) / xx[b].sum(1), [2.5, 97.5])
    d = np.concatenate([y - x for x, y in pairs])
    r = np.median([np.corrcoef(x, y)[0, 1] for x, y in pairs])
    return xy.sum() / xx.sum(), lo, hi, r, np.sqrt(np.mean(d ** 2)), 1.48 * np.median(np.abs(d))


def summed(epochs):
    """Hbeta flux of each epoch without a model: the sum over 4780-4940 A above a straight line."""
    out = []
    for e in epochs:
        w, good = e.wave, e.good & np.isfinite(e.flux)
        left, right = good & (w > 4740) & (w < 4775), good & (w > 5085) & (w < 5130)
        line = good & (w > 4780) & (w < 4940)
        level = np.interp(w, [w[left].mean(), w[right].mean()], [np.median(e.flux[left]), np.median(e.flux[right])])
        out.append(np.trapezoid((e.flux - level)[line], w[line]))
    return np.array(out)


def light_curves(folder, sample):
    """
    The Hbeta light curves of the fits against the published ones, for one sample.

    ``recovered`` is the change of flux that goes with the published light curve, relative to that in a sum over the
    line in the same spectra as observed, without a model: below 1, real changes are damped. The sum misses the far wings, which
    raises the value for the broadest lines. The published fluxes cannot give this directly:
    their zero point differs from quasar to quasar, so their relative changes are not those of the line. Here they
    only say when the line was bright, and neither their zero point, nor their scale, nor their errors enter.
    ``median_r`` is the median correlation with them.
    """
    pub = published(folder)
    files = {q: os.path.join(folder, "fits", f"{q}.pkl") for q in sample}
    fits = {q: read(f) for q, f in files.items() if os.path.exists(f)}
    boot = np.random.default_rng(0).integers(0, len(fits), (4000, len(fits)))
    cov, r = {}, {}
    for rm, f in fits.items():
        t = np.array(f["mjd"])
        d = np.abs(pub[rm][:, 0][None] - t[:, None])
        x, near = pub[rm][d.argmin(1), 1], d.min(1) < 2
        unit = np.nanmedian(np.array(f[METHODS[0]], float)[:, 0])
        sums = dict(zip(("as observed: no model", "S/N 4: no model"), map(summed, load(folder, rm))))
        for m in sorted([*sums, *METHODS], key=lambda m: m.startswith("S/N")):
            y = sums[m] if m in sums else np.array(f[m], float)[:, 0]
            ok = near & np.isfinite(y)
            cov.setdefault(m, []).append(np.cov(x[ok] / np.mean(x), y[ok] / unit)[0, 1])
            r.setdefault(m, []).append(np.corrcoef(x[ok], y[ok])[0, 1])
    rows = []
    for m in cov:
        a, b = np.array(cov[m]), np.array(cov["as observed: no model"])
        low, high = np.percentile(a[boot].sum(1) / b[boot].sum(1), [2.5, 97.5])
        rows.append((m, len(fits), a.sum() / b.sum(), low, high, np.median(r[m]), np.min(r[m])))
    return pd.DataFrame(rows, columns=["method", "n", "recovered", "low", "high", "median_r", "lowest_r"])


def report(folder):
    pub, rows = published(folder), []
    fits = {q: read(os.path.join(folder, "fits", f"{q}.pkl")) for q in QUASARS}
    for name, column in (("flux against published", 0), ("flux", 0), ("FWHM", 1), ("dispersion", 2), ("L5100", 3)):
        for m in METHODS:
            if name != "flux against published" and m == METHODS[0]:
                continue
            pairs = []
            for rm, f in fits.items():
                y = np.array(f[m], float)[:, column]
                x = np.array(f[METHODS[0]], float)[:, column]
                if name == "flux against published":
                    d = np.abs(pub[rm][:, 0][None] - np.array(f["mjd"])[:, None])
                    x = np.where(d.min(1) < 2, pub[rm][d.argmin(1), 1], np.nan)
                ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
                x, y = np.log10(x[ok]), np.log10(y[ok])
                pairs.append((x - x.mean(), y - y.mean()))
            rows.append((name, m, len(pairs), *slope(pairs)))
    print(pd.DataFrame(rows, columns=["quantity", "method", "n", "slope", "low", "high", "median_r", "rms_dex",
                                      "mad_dex"]).round(3).to_string(index=False))
    for name, sample in (("first sample", QUASARS), ("most variable", VARIABLE)):
        print(f"\n## Hbeta light curves, {name}\n")
        print(light_curves(folder, sample).round(3).to_string(index=False))


if __name__ == "__main__":
    folder, step = sys.argv[1:3]
    if step == "report":
        report(folder)
    elif step == "download":
        download(folder)
    else:
        os.makedirs(os.path.join(folder, "fits"), exist_ok=True)
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            print([e for e in ex.map(fit, [(folder, q) for q in EVERY]) if e] or "all done")
