"""
Hbeta lags of SDSS-RM quasars: do better light curves from the fits give better lags?

The Hbeta light curves of a joint fit with priors, of separate fits, of a sum over the line without a model and of that sum with
the flux scales of the joint fit, and of line profiles fixed in time (``rm.hbeta_light_curve``) are each paired with the same photometry (g and i, Bok and CFHT) and measured with the same method, as are the published
Hbeta light curves. The lags are compared with the published ones (Grier et al. 2017, rest frame, erratum of 2018), which use the
same spectra of 2014, so this tests the light curves, not the lags themselves.

    python benchmark/repeat.py DIR download          # all quasars with a published Hbeta lag, z < 0.8 and S/N > 4
    python benchmark/lags.py DIR fit                 # needs the priors of  recovery.py bright  and  single
    python benchmark/lags.py DIR lag
    python benchmark/lags.py DIR report
"""
import os
import sys
import warnings

from repeat import BROAD, CALIBRATION, LAGGED, load, read, store     # first: it limits the threads

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import fantasy_agn as fa
from fantasy_agn import rm as rv

CURVES = ["published", "as observed: no model", "as observed: one by one", "as observed: joint",
          "as observed: sum, joint calibration", "as observed: fixed profiles", "S/N 4: no model", "S/N 4: joint",
          "S/N 4: fixed profiles"]
TUNED = LAGGED[::2]                                # the method of the fixed profiles was chosen on these
RANGE = (-100.0, 100.0)                            # days, observed frame, as in the published analysis


def summed(epochs):
    """(flux, error) of Hbeta without a model: the sum over 4780-4940 A above a straight line."""
    out = []
    for e in epochs:
        w, good = e.wave, e.good & np.isfinite(e.flux) & np.isfinite(e.err)
        sides = [good & (w > a) & (w < b) for a, b in ((4740, 4775), (5085, 5130))]
        line = good & (w > 4780) & (w < 4940)
        x = [w[s].mean() for s in sides]
        level = np.interp(w[line], x, [np.median(e.flux[s]) for s in sides])
        step = np.gradient(w)[line]
        side = [1.25 * np.sqrt(np.sum(e.err[s] ** 2)) / s.sum() for s in sides]      # of a median
        share = (w[line] - x[0]) / (x[1] - x[0])
        base = np.hypot(np.sum(step * (1 - share)) * side[0], np.sum(step * share) * side[1])
        out.append((np.sum(step * (e.flux[line] - level)), np.hypot(np.sqrt(np.sum((step * e.err[line]) ** 2)), base)))
    return np.array(out)


def line(fits):
    got = [r.measure("Hb", BROAD) for r in fits]
    return np.array([(g["flux"], g["flux_err"]) for g in got], float)


def fixed(epochs):
    return rv.hbeta_light_curve(epochs)[["flux", "flux_err"]].to_numpy()


def fit(job):
    folder, rm = job
    file = os.path.join(folder, "lagfits", f"{rm}.pkl")
    if os.path.exists(file):
        return None
    warnings.simplefilter("ignore")
    try:
        epochs, low = load(folder, rm, every=1)
        model, home = fa.presets.hbeta(), os.path.expanduser("~/.fantasy_agn/benchmark")
        prior = model.copy()
        for name in ("prior_0.json", "strength_0.json"):
            prior.add_prior(fa.load_prior(os.path.join(home, name)))
        joint = {"n_jobs": 1, "calibration_sigma": CALIBRATION, "verbose": False}
        together, direct = fa.fit_epochs(epochs, prior, **joint).epochs, summed(epochs)
        store(file, {"mjd": np.array([e.mjd for e in epochs]),
                     "as observed: no model": direct, "S/N 4: no model": summed(low),
                     "as observed: fixed profiles": fixed(epochs), "S/N 4: fixed profiles": fixed(low),
                     "as observed: joint": line(together),
                     "as observed: sum, joint calibration": direct / np.array([[r.scale] for r in together]),
                     "S/N 4: joint": line(fa.fit_epochs(low, prior, **joint).epochs),
                     "as observed: one by one": line([fa.fit(e, model, verbose=False) for e in epochs])})
    except Exception as exc:
        return f"{rm}: {type(exc).__name__}: {exc}"


def tables(folder):
    """({RMID: published lag, -, + error, z}, {RMID: photometry}, {RMID: published Hbeta light curve})"""
    lags, phot, hbeta = {}, {}, {}
    with open(os.path.join(folder, "grier.tsv")) as fh:
        for ln in fh:
            c = [v.strip() for v in ln.split("\t")]
            if len(c) > 15 and c[1] == "Hb":
                lags[c[2]] = float(c[4]), float(c[5]), float(c[6]), float(c[3])
            elif len(c) == 10 and c[9] == "0" and c[3] in ("g", "i") and c[4] in ("B", "C") and c[5]:
                phot.setdefault(c[1], []).append((float(c[2]) + 50000, float(c[5]), float(c[6])))
            elif len(c) == 10 and c[9] == "0" and c[3] == "Hbeta" and c[7]:
                hbeta.setdefault(c[1], []).append((float(c[2]) + 50000, float(c[7]), float(c[8])))
    return lags, phot, {k: np.array(v) for k, v in hbeta.items()}


def nightly(points):
    """Weighted mean of each night; its error covers the scatter within the night."""
    p, out = np.array(points), []
    for night in np.unique(np.floor(p[:, 0])):
        t, f, e = p[np.floor(p[:, 0]) == night].T
        w = 1 / e ** 2
        mean = np.sum(w * f) / w.sum()
        chi2 = np.sum(w * (f - mean) ** 2) / max(len(f) - 1, 1)
        out.append((np.sum(w * t) / w.sum(), mean, np.sqrt(max(chi2, 1.0) / w.sum())))
    return np.array(out)


def honest(t, f, e, gap=5.0):
    """Errors raised until pairs of epochs closer than ``gap`` days agree: the line cannot change that fast."""
    e = np.where(np.isfinite(e) & (e > 0), e, np.nanmedian(e[e > 0]))
    i, j = np.triu_indices(len(t), 1)
    near = np.abs(t[j] - t[i]) <= gap
    d = (f[j] - f[i])[near] / np.hypot(e[i], e[j])[near]
    return e * max(1.4826 * np.median(np.abs(d)), 1.0)


def lag(job):
    folder, rm = job
    lags, phot, hbeta = tables(folder)
    warnings.simplefilter("ignore")
    file = os.path.join(folder, "lagfits", f"{rm}.pkl")
    curves = {"published": hbeta[rm]}
    if os.path.exists(file):
        r = read(file)
        curves.update({m: np.column_stack([r["mjd"], r[m]]) for m in CURVES[1:]})
    cont, z, rows = nightly(phot[rm]), lags[rm][3], []
    for m, c in curves.items():
        t, f, e = c[np.isfinite(c[:, 1])].T
        e = honest(t, f, e)
        for method in ("DRW", "ICCF"):
            try:
                s = (rv.gp_lag((t, f, e), tuple(cont.T), lag_range=RANGE) if method == "DRW"
                     else rv.ccf_lag(*cont.T, t, f, e, lag_range=RANGE, n_mc=500))
                tau, low, high = (s[k] / (1 + z) for k in ("tau_cen", "tau_err_lo", "tau_err_hi"))
            except (ValueError, np.linalg.LinAlgError):
                tau = low = high = np.nan
            rows.append((rm, m, method, tau, low, high, *lags[rm][:3]))
    return rows


def report(folder, sample=None):
    """
    One row per light curve and method, for the quasars that have every light curve. ``close`` is the fraction of lags within
    3 days or 25% of the published one, whichever is larger, with its 95% range over quasars, and ``gain`` its difference
    from the same method on the sum without a model at the same noise.
    """
    d = pd.read_csv(os.path.join(folder, "lags.csv"), dtype={"rm": str})
    have = [q for q, g in d.groupby("rm") if g.curve.nunique() == len(CURVES) and (sample is None or q in sample)]
    d = d[d.rm.isin(have)].copy()
    off = d.lag - d.published
    d["off"] = off.abs().fillna(np.inf)
    d["close"] = d.off <= np.maximum(3.0, 0.25 * d.published)
    d["agree"] = d.off <= np.where(off > 0, np.hypot(d.minus, d.published_plus), np.hypot(d.plus, d.published_minus))
    d["error"] = (d.minus + d.plus) / 2
    boot, rows = np.random.default_rng(0).integers(0, len(have), (4000, len(have))), []
    for method in ("DRW", "ICCF"):
        for m in CURVES:
            q = d[(d.method == method) & (d.curve == m)].set_index("rm").loc[have]
            base = d[(d.method == method) & (d.curve == m.split(":")[0] + ": no model")].set_index("rm")
            c = q.close.to_numpy(float)
            row = [method, m, len(have), c.mean(), *np.percentile(c[boot].mean(1), [2.5, 97.5])]
            if len(base):
                g = c - base.loc[have].close.to_numpy(float)
                row += [g.mean(), *np.percentile(g[boot].mean(1), [2.5, 97.5])]
            else:
                row += [np.nan] * 3
            rows.append((*row, q.agree.mean(), q.off.median(), q.error.median()))
    return pd.DataFrame(rows, columns=["method", "curve", "n", "close", "low", "high", "gain", "gain_low", "gain_high",
                                       "within_1_sigma", "median_off_days", "median_error_days"])


if __name__ == "__main__":
    folder, step = sys.argv[1:3]
    os.makedirs(os.path.join(folder, "lagfits"), exist_ok=True)
    jobs = [(folder, q) for q in (sys.argv[3:] or LAGGED)]
    if step in ("fit", "lag"):
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            done = list(ex.map({"fit": fit, "lag": lag}[step], jobs))
        if step == "fit":
            print([e for e in done if e] or "all done")
        else:
            names = ["rm", "curve", "method", "lag", "minus", "plus", "published", "published_minus", "published_plus"]
            pd.DataFrame([r for d in done for r in d], columns=names).to_csv(os.path.join(folder, "lags.csv"), index=False)
    else:
        for name, sample in (("all", None), ("not used for tuning", [q for q in LAGGED if q not in TUNED])):
            print(name, report(folder, sample).round(2).to_string(index=False), sep="\n")
