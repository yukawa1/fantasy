"""
Real repeat spectra: SDSS-RM quasars with published Hbeta lags, epochs of 2014.

Compares the light curves of the fits with the published ones (Grier et al. 2017, spectra calibrated with
PrepSpec), and the fits of epochs degraded to a signal-to-noise ratio of 4 with those of the same epochs
as observed. A prior that hides real changes lowers the slope. Noise in the reference lowers it too: the errors of
the published fluxes alone bring it to about 0.8, so compare the methods with each other.

    python benchmark/repeat.py DIR download  # 12 quasars, 384 spectra, about 80 MB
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

QUASARS = "101 300 17 720 622 305 177 267 694 371 645 160".split()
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
            if len(c) > 8 and c[4].startswith("J14") and c[2] in QUASARS:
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


def fit(job):
    folder, rm = job
    file = os.path.join(folder, "fits", f"{rm}.pkl")
    old = read(file) if os.path.exists(file) else {}
    if not set(METHODS) - set(old):
        return None
    warnings.simplefilter("ignore")
    try:
        spectra = [fa.read(f) for f in sorted(glob.glob(os.path.join(folder, "sp", f"{rm}-*.fits")))[::2]]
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
    """{RMID: (MJD, Hbeta flux)}"""
    out = {}
    with open(os.path.join(folder, "grier.tsv")) as fh:
        for ln in fh:
            c = [v.strip() for v in ln.split("\t")]
            if len(c) == 10 and c[3] == "Hbeta" and c[9] == "0" and c[7]:
                out.setdefault(c[1], []).append((float(c[2]) + 50000, float(c[7])))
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


def report(folder):
    pub, rows = published(folder), []
    fits = {os.path.basename(f)[:-4]: read(f) for f in sorted(glob.glob(os.path.join(folder, "fits", "*.pkl")))}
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


if __name__ == "__main__":
    folder, step = sys.argv[1:3]
    if step == "report":
        report(folder)
    elif step == "download":
        download(folder)
    else:
        os.makedirs(os.path.join(folder, "fits"), exist_ok=True)
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            print([e for e in ex.map(fit, [(folder, q) for q in QUASARS]) if e] or "all done")
