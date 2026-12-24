"""
Recovery benchmark: how well a noisy spectrum gives back what the bright one says.

Bright SDSS quasars are fitted, noise is added until the continuum at 5100 A has a signal-to-noise
ratio of 4 per pixel, and the noisy copies are fitted again. The bright fit is the reference, so this
measures stability against noise and the size of the error bars, not physical truth.

    python benchmark/recovery.py download            # 96 spectra, about 20 MB
    python benchmark/recovery.py bright              # fits of the bright spectra
    python benchmark/recovery.py single              # noisy copies: without and with a learned prior
    python benchmark/recovery.py epochs [--n 24]     # 4 noisy copies as epochs: separate and joint fits
    python benchmark/recovery.py report

The prior of each quasar is learned from the other folds only (5-fold), never from the quasar itself.
Finished fits are kept in the output folder (--out), so a step can be stopped and started again.
"""
import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                 # one process per quasar
os.environ.setdefault("FANTASY_HELPER", "0")

import pickle
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

import fantasy_agn as fa

HERE = os.path.dirname(os.path.abspath(__file__))
SAS = "https://data.sdss.org/sas/dr17/sdss/spectro/redux"
SNR, N_EPOCHS, FOLDS = 4.0, 4, 5
CALIBRATION = 0.06                                 # each epoch gets a flux-calibration error of 6%, as in SDSS
EPOCH_METHODS = ["one by one", "one by one + prior", "joint", "joint + calibration", "joint + calibration + prior"]
BROAD = ["broad", "broad2"]


def sample():
    with open(os.path.join(HERE, "spectra.txt")) as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]


def path(out, *parts):
    return os.path.join(out, *parts)


def fetch(job):
    out, name = job
    target = path(out, "spectra", f"spec-{name}.fits")
    if os.path.exists(target):
        return None
    error = None
    for run in ("26", "103"):
        try:
            with urllib.request.urlopen(f"{SAS}/{run}/spectra/lite/{name[:4]}/spec-{name}.fits", timeout=120) as r:
                data = r.read()
            if data.startswith(b"SIMPLE"):
                with open(target + ".part", "wb") as fh:
                    fh.write(data)
                os.replace(target + ".part", target)
                return None
        except OSError as exc:
            error = exc
    return f"{name}: {error}"


def bright(out, name):
    s = fa.read(path(out, "spectra", f"spec-{name}.fits")).to_rest_frame()
    w = (s.wave > 5050) & (s.wave < 5150) & s.good
    return s, float(np.median(s.flux[w] / s.err[w]))


def noisy(s, snr, seed):
    """The noise grows in proportion to the original errors, which keeps its dependence on wavelength."""
    k = max(snr / SNR, 1.0)
    extra = np.where(np.isfinite(s.err), s.err * np.sqrt(k ** 2 - 1), 0.0)
    return s.copy(flux=s.flux + np.random.default_rng(seed).normal(size=s.flux.size) * extra, err=s.err * k)


def results(r):
    """{quantity: (value, error)}"""
    h, fe = r.measure("Hb", BROAD), r.feii()
    return {"FWHM": (h["fwhm"], h["fwhm_err"]), "sigma": (h["sigma"], h["sigma_err"]), "flux": (h["flux"], h["flux_err"]),
            "R_FeII": (fe["r_feii"], fe["r_feii_err"]), "L5100": r.continuum(5100.0)}


def store(file, obj):
    with open(file + ".part", "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(file + ".part", file)


def read(file):
    with open(file, "rb") as fh:
        return pickle.load(fh)


def run(job):
    step, out, i, name = job
    file = path(out, step, f"{name}.pkl")
    if os.path.exists(file):
        return None
    warnings.simplefilter("ignore")
    try:
        s, snr = bright(out, name)
        model = fa.presets.hbeta()
        opt = {"verbose": False}
        if step == "bright":
            r = fa.fit(s, model, **opt)
            store(file, {"values": results(r), "result": r})
            return None
        with_prior = model.copy().add_prior(fa.load_prior(path(out, f"prior_{i % FOLDS}.json")))
        if step == "single":
            lo = noisy(s, snr, i)
            store(file, {"flat": results(fa.fit(lo, model, **opt)), "prior": results(fa.fit(lo, with_prior, **opt))})
        else:
            copies = [noisy(s, snr, 1000 * (k + 1) + i) for k in range(N_EPOCHS)]
            factors = np.exp(np.random.default_rng(i).normal(0, CALIBRATION, N_EPOCHS))
            copies = [c.copy(flux=c.flux * f, err=c.err * f) for c, f in zip(copies, factors)]
            for k, c in enumerate(copies):
                c.mjd = 50000.0 + k
            joint = {"n_jobs": 1, **opt}
            known = {"calibration_sigma": CALIBRATION, **joint}
            fits = [[fa.fit(c, model, **opt) for c in copies], [fa.fit(c, with_prior, **opt) for c in copies],
                    fa.fit_epochs(copies, model, **joint).epochs, fa.fit_epochs(copies, model, **known).epochs,
                    fa.fit_epochs(copies, with_prior, **known).epochs]
            store(file, {m: [results(r) for r in f] for m, f in zip(EPOCH_METHODS, fits)})
    except Exception as exc:                       # reported, and counted as missing
        return f"{name}: {type(exc).__name__}: {exc}"


def learn(out, names):
    for f in range(FOLDS):
        files = [path(out, "bright", f"{n}.pkl") for i, n in enumerate(names) if i % FOLDS != f]
        fits = [read(p)["result"] for p in files if os.path.exists(p)]
        fa.learn_prior(fits, info=f"{len(fits)} bright SDSS quasars, benchmark fold {f}").save(path(out, f"prior_{f}.json"))


def compare(out, names, step, methods):
    """One row per method and quantity; the rms ratio to the first method with a bootstrap over quasars."""
    have = [n for n in names if os.path.exists(path(out, step, f"{n}.pkl")) and os.path.exists(path(out, "bright", f"{n}.pkl"))]
    truth = [read(path(out, "bright", f"{n}.pkl"))["values"] for n in have]
    fits = [read(path(out, step, f"{n}.pkl")) for n in have]
    boot = np.random.default_rng(0).integers(0, len(have), (4000, len(have)))
    rows = []
    for q in ("FWHM", "sigma", "flux", "R_FeII", "L5100"):
        first = None
        for m in methods:
            sq, z, med = [], [], []
            for t, f in zip(truth, fits):
                got = f[m] if isinstance(f[m], list) else [f[m]]
                v = np.array([g[q] for g in got], float)
                d = np.clip(np.log10(np.maximum(v[:, 0], 1e-3) / max(t[q][0], 1e-3)), -1, 1)
                d = np.nan_to_num(d, nan=1.0)      # a line that was not found counts as the largest error
                sq.append(np.mean(d ** 2))
                med.append(np.median(d))
                with np.errstate(divide="ignore", invalid="ignore"):
                    # an undefined error does not cover anything
                    z.append(np.mean(np.nan_to_num(np.abs(v[:, 0] - t[q][0]) / v[:, 1], nan=np.inf) < 1))
            sq = np.array(sq)
            first = sq if first is None else first
            ratio = np.sqrt(np.nanmean(sq[boot], axis=1) / np.nanmean(first[boot], axis=1))
            lo, hi = np.percentile(ratio, [2.5, 97.5])
            rows.append((q, m, len(have), np.sqrt(np.nanmean(sq)), np.nanmedian(med),
                         np.sqrt(np.nanmean(sq) / np.nanmean(first)), lo, hi, np.mean(z)))
    return pd.DataFrame(rows, columns=["quantity", "method", "n", "rms_dex", "bias_dex", "rms_ratio", "ratio_low",
                                       "ratio_high", "within_1_sigma"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["download", "bright", "single", "epochs", "report"])
    ap.add_argument("--out", default="~/.fantasy_agn/benchmark")
    ap.add_argument("--n", type=int, default=None, help="only the first N quasars")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    out, names = os.path.expanduser(a.out), sample()
    os.makedirs(path(out, "spectra" if a.step in ("download", "report") else a.step), exist_ok=True)
    if a.step == "report":
        for step, methods in (("single", ["flat", "prior"]), ("epochs", EPOCH_METHODS)):
            if os.path.isdir(path(out, step)) and os.listdir(path(out, step)):
                print(f"\n## {step}\n")
                print(compare(out, names, step, methods).round(3).to_string(index=False))
        return
    todo = list(enumerate(names))[:a.n]
    if a.step == "download":
        with ThreadPoolExecutor(8) as ex:
            errors = [e for e in ex.map(fetch, [(out, n) for _, n in todo]) if e]
    else:
        if a.step in ("single", "epochs"):
            learn(out, names)
        with ProcessPoolExecutor(a.jobs) as ex:
            errors = [e for e in ex.map(run, [(a.step, out, i, n) for i, n in todo]) if e]
    print(f"{a.step}: {len(todo) - len(errors)} of {len(todo)} done")
    for e in errors:
        print("  " + e)


if __name__ == "__main__":
    main()
