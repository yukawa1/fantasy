"""
The prototype fit with orbiting gas on simulated quasars: black-hole masses and lags, for gas like and unlike the model.

    python benchmark/repeat.py DIR download
    python benchmark/orbit_simulation.py DIR            # about 25 minutes on 4 cores
"""
import os
import sys
import warnings

from lag_simulation import KINDS, LAGGED, OTHER, rv, simulate      # first: it limits the threads

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fantasy_agn import orbits


def measure(job):
    folder, rm, kind = job
    warnings.simplefilter("ignore")
    spectra, cont, z, true, mass = simulate(folder, rm, kind, 0)
    r, c = orbits.fit_orbits(spectra, cont, z), rv.hbeta_light_curve(spectra)
    lc = rv.response_lag((c.mjd, c.flux, c.flux_err), cont)
    return (kind, rm, true, mass, *r["lag"], *r["mass"], *((lc["tau_cen"] + d) / (1 + z) for d in (-lc["tau_err_lo"], 0, lc["tau_err_hi"])))


if __name__ == "__main__":
    folder = sys.argv[1]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        rows = list(ex.map(measure, [(folder, rm, kind) for kind in KINDS + OTHER for rm in LAGGED]))
    d = pd.DataFrame(rows, columns=["kind", "rm", "true", "true_mass", "lag_low", "lag", "lag_high", "mass_low", "mass", "mass_high",
                                    "curve_low", "curve", "curve_high"])
    d.to_csv(os.path.join(folder, "orbit_simulation.csv"), index=False)
    allowed = np.maximum(3.0, 0.25 * d.true)
    d["orbits_close"], d["curve_close"] = (d.lag - d.true).abs() <= allowed, (d.curve - d.true).abs() <= allowed
    d["orbits_1_sigma"] = (d.true >= d.lag_low) & (d.true <= d.lag_high)
    d["curve_1_sigma"] = (d.true >= d.curve_low) & (d.true <= d.curve_high)
    d["mass_1_sigma"], d["mass_off"] = (d.true_mass >= d.mass_low) & (d.true_mass <= d.mass_high), d.mass - d.true_mass
    d["gas"] = np.where(d.kind.isin(KINDS), "like the model", "unlike")
    for by in ("gas", "kind"):
        g = d.groupby(by, sort=False)
        out = g[["orbits_close", "curve_close", "orbits_1_sigma", "curve_1_sigma", "mass_1_sigma"]].mean()
        out["mass_bias"], out["mass_rms"] = g.mass_off.median(), g.mass_off.std()
        print(out.round(2).to_string())
