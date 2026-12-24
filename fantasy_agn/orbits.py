"""
Prototype: one model of orbiting gas for all spectra of a quasar.

Clouds move around one black hole, so the velocity and the delay of each cloud follow from the same orbit. The continuum is a
damped random walk tied to the photometry. The clouds then predict the profile of broad Hbeta in every epoch, and the fit gives
the black-hole mass, the size of the region and the lag together. Models of this kind for single objects with excellent data are CARAMEL
(Pancoast et al. 2011, 2014) and BRAINS (Li et al. 2013, 2018); this one is simpler and made for many epochs of noisy spectra:

* the continuum, the continuum under the line, the flux scale of each epoch and an error of the model's mean profile are
  integrated out exactly, so that only the parameters of the gas are sampled;
* the mean profile may differ from the model by ``mismatch``, because real gas is not this simple.

Not ready for science. In benchmark/orbit_simulation.py, with gas like that of the model, its lags are as good as those of
``rm.response_lag`` and its masses about 0.2 dex too low, half of it from the prior on the inclination. With gas unlike the
model (two zones, a lopsided disc, a wind) its lags are worse than those of ``rm.response_lag``. Compare the two.

    from fantasy_agn import orbits
    fit = orbits.fit_orbits(spectra, (t, f, e), z=0.4)
    fit["mass"], fit["lag"]                        # 16, 50 and 84%: log10 of solar masses, days in the rest frame
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import gammaincinv, ndtri
from scipy.stats import qmc

from .rm import C_KMS, G_MSUN, LIGHT_DAY, _driver_fits, hbeta_light_curve

HBETA = 4862.68
STEP = 4.0                       # days, observed frame: grid of the continuum
# (name, lowest, highest); all priors are flat between the limits, sizes, masses and the response in the logarithm
PARAMETERS = (("log_radius", 0.3, 2.2), ("spread", 0.3, 1.5), ("inner_edge", 0.0, 0.5), ("mass", 6.0, 10.0),
              ("cos_inclination", 0.5, 1.0), ("opening", 5.0, 60.0), ("flow", -1.0, 1.0), ("turbulence", 0.02, 0.3),
              ("response_slope", -0.5, 1.5), ("log_response", -1.0, 0.5), ("log_flux", -0.2, 0.2))
LOW, HIGH = (np.array([p[k] for p in PARAMETERS]) for k in (1, 2))


class _Orbits:
    def __init__(self, spectra, continuum, z, mismatch=0.07, n_clouds=2048):
        curve = hbeta_light_curve(spectra)
        t = curve.mjd.to_numpy(float)
        self.z, self.t = z, t
        edges = np.concatenate([np.linspace(4740, 4780, 3), np.arange(4790, 4931, 10.0)])
        sides = np.array([5085.0, 5107.0, 5130.0])
        low, high = np.r_[edges[:-1], sides[:-1]], np.r_[edges[1:], sides[1:]]
        self.n_line = len(edges) - 1
        self.edges = (edges / HBETA - 1) * C_KMS
        y, noise = [], []
        for s, scale in zip(spectra, curve.scale):
            g = s.good
            w, f, v = s.wave[g], s.flux[g] / scale, (s.err[g] / scale) ** 2
            inside = [(w >= a) & (w < b) for a, b in zip(low, high)]
            if min(i.sum() for i in inside) < 2:
                y.append(None)
                continue
            y.append([np.mean(f[i]) for i in inside])
            noise.append([np.sum(v[i]) / i.sum() ** 2 for i in inside])
        self.keep = np.array([v is not None for v in y])
        y, noise = np.array([v for v in y if v is not None]), np.array(noise)
        self.t, scale_err = t[self.keep], (curve.scale_err / curve.scale).to_numpy()[self.keep]
        x = ((low + high) / 2 - 4900) / 200
        self.width = (high - low)[:self.n_line]
        side = np.r_[np.arange(3), np.arange(self.n_line, len(x))]
        base = np.array([np.polyval(np.polyfit(x[side], v[side], 1), x) for v in y])
        line = np.median(y - base, axis=0)[:self.n_line]
        self.flux = np.sum(line * self.width)
        self.peak = line.max()
        y, noise = y / self.peak, noise / self.peak ** 2
        # what changes from epoch to epoch and is not the line: the straight continuum and the flux scale
        self.inv, self.white = [], 0.0
        for v, n, e in zip(y, noise, scale_err):
            a = np.column_stack([np.ones(x.size) * 30, x * 30, v * e])
            cov = np.diag(n + 1e-6) + a @ a.T
            self.inv.append(np.linalg.inv(cov))
            self.white -= 0.5 * np.linalg.slogdet(cov)[1]
        self.inv = np.array(self.inv)
        self.y = y - base / self.peak
        n = self.n_line
        self.inv_line = self.inv[:, :n, :n]
        self.pull = np.einsum("kab,kb->ka", self.inv, self.y)[:, :n]
        self.chi2 = np.einsum("ka,kab,kb", self.y, self.inv, self.y)
        self.sum_inv, self.sum_pull = self.inv_line.sum(axis=0), self.pull.sum(axis=0)
        # static error of the mean profile, smooth over about 1000 km/s, and narrow Hbeta
        centre = (edges[1:] + edges[:-1]) / 2
        smooth = mismatch ** 2 * np.exp(-0.5 * ((centre[:, None] - centre) / 16) ** 2) * (1.0 * (centre > 4775))
        smooth = smooth * (1.0 * (centre > 4775))[:, None] + np.diag(np.full(n, 1e-4))
        core = np.exp(-0.5 * ((centre - HBETA) / 5.0) ** 2)
        smooth += 0.25 * np.outer(core, core)
        self.static_inv, self.static_det = np.linalg.inv(smooth), np.linalg.slogdet(smooth)[1]
        self._continuum(continuum)
        u = qmc.Sobol(6, seed=1).random(n_clouds)
        self.u = np.clip(u, 1e-6, 1 - 1e-6)
        self.normal = ndtri(self.u[:, 3])

    def _continuum(self, continuum):
        tc, c, ce = (np.asarray(v, float) for v in continuum)
        o = np.argsort(tc)
        tc, c, ce = tc[o], c[o] / np.median(c), ce[o] / np.median(c)
        near = np.diff(tc) <= 3
        if near.sum() > 5:
            ce = ce * max(1.0, 1.4826 * np.median(np.abs(np.diff(c) / np.hypot(ce[1:], ce[:-1]))[near]))
        _, tau, sigma = _driver_fits(tc, c, ce, 1)[0]
        grid = np.arange(min(self.t.min(), tc[0]) - 320, self.t.max() + STEP, STEP)
        k = lambda a, b: sigma ** 2 * np.exp(-np.abs(a[:, None] - b) / tau)
        inv = np.linalg.inv(k(tc, tc) + np.diag(ce ** 2))
        one = inv.sum(axis=1)
        cross = k(grid, tc)
        mean = cross @ inv @ (c - (one @ c) / one.sum())
        cov = k(grid, grid) - cross @ inv @ cross.T + 1e-8 * np.eye(grid.size)
        self.c_mean, self.c_inv, self.c_det = mean, np.linalg.inv(cov), np.linalg.slogdet(cov)[1]
        # line(t) = sum over delays of psi(delay) c(t - delay): linear interpolation on the grid
        self.delays = np.arange(0, 300 + STEP, STEP)
        self.weights = np.zeros((self.t.size, self.delays.size, grid.size))
        for a, time in enumerate(self.t):
            p = np.clip((time - self.delays - grid[0]) / STEP, 0, grid.size - 1.001)
            i = p.astype(int)
            self.weights[a, np.arange(self.delays.size), i] = 1 - p + i
            self.weights[a, np.arange(self.delays.size), i + 1] = p - i

    def clouds(self, theta):
        """(delay in the rest frame, velocity, response) of each cloud"""
        log_r, spread, inner, mass, cos_i, opening, flow, turb, slope, _, _ = theta
        u, radius, shape = self.u, 10 ** log_r, spread ** -2.0
        q = np.linspace(0.0005, 0.9995, 200)
        r = radius * (inner + (1 - inner) * np.interp(u[:, 0], q, gammaincinv(shape, q)) / shape)
        r = np.maximum(r, 0.02 * radius)
        phi, sin_i = 2 * np.pi * u[:, 1], np.sqrt(1 - cos_i ** 2)
        sin_h = (2 * u[:, 2] - 1) * np.sin(np.radians(opening))
        toward = np.cos(phi) * np.sqrt(1 - sin_h ** 2) * sin_i + sin_h * cos_i
        speed = np.sqrt(10 ** mass * G_MSUN / (r * LIGHT_DAY)) / 1e3
        moves = u[:, 4] < abs(flow)                # the part that flows in (flow < 0) or out (flow > 0)
        v = np.where(moves, -np.sign(flow) * speed * (0.8 + 0.4 * u[:, 5]) * toward, -speed * np.sin(phi) * sin_i)
        return r * (1 - toward), v + turb * speed * self.normal, np.clip((r / radius) ** slope, 0, 5)

    def predict(self, theta):
        """Mean profile and response per velocity bin and delay, in units of the peak"""
        delay, v, response = self.clouds(theta)
        n, m = self.n_line, self.delays.size
        b = np.searchsorted(self.edges, v) - 1
        ok = (b >= 0) & (b < n)
        p = np.minimum(delay * (1 + self.z) / STEP, m - 1.001)
        i = p.astype(int)
        amp = 10 ** theta[10] * self.flux / self.peak / v.size
        mean = np.bincount(b[ok], minlength=n) * amp / self.width
        psi = np.zeros((n, m))
        for shift, part in ((0, 1 - p + i), (1, p - i)):
            psi += np.bincount((b[ok] * m + i[ok] + shift), (part * response)[ok], minlength=n * m).reshape(n, m)
        return mean, psi * (amp * 10 ** theta[9]) / self.width[:, None]

    def loglike(self, theta):
        mean, psi = self.predict(theta)
        mean, psi = gaussian_filter1d(mean, 0.6), gaussian_filter1d(psi, 0.6, axis=0)
        n, g = self.n_line, self.c_mean.size
        phi = np.empty((self.t.size, n, g))                       # line in bin b, epoch k = phi c
        for a, w in enumerate(self.weights):
            phi[a] = psi @ w
        half = self.inv_line @ phi                                # (epoch, bin, grid)
        r_pull = self.pull - self.inv_line @ mean                 # N^-1 (y - mean)
        flat, hflat = phi.reshape(-1, g), half.reshape(-1, g)
        a = np.empty((g + n, g + n))
        a[:g, :g] = flat.T @ hflat + self.c_inv
        a[:g, g:] = half.sum(axis=0).T
        a[g:, :g] = a[:g, g:].T
        a[g:, g:] = self.sum_inv + self.static_inv
        rhs = np.r_[flat.T @ r_pull.ravel() + self.c_inv @ self.c_mean, r_pull.sum(axis=0)]
        l = np.linalg.cholesky(a)
        s = np.linalg.solve(l, rhs)
        rest = self.chi2 - 2 * mean @ self.sum_pull + mean @ self.sum_inv @ mean + self.c_mean @ self.c_inv @ self.c_mean
        return 0.5 * (s @ s - rest) - np.log(np.diag(l)).sum() - 0.5 * (self.c_det + self.static_det) + self.white

    def lag(self, theta):
        delay, _, response = self.clouds(theta)
        return np.sum(delay * response) / response.sum()


def _sample(logp, n_walkers, n_steps, rng):
    """Affine-invariant and differential-evolution moves inside the box of the priors, started from the best of a wide draw."""
    n = LOW.size
    x = LOW + (HIGH - LOW) * qmc.LatinHypercube(n, seed=rng).random(n_walkers * 8)
    lp = np.array([logp(v) for v in x])
    # start: draws of a tempered posterior, so that walkers cover every mode that matters
    w = np.exp((lp - lp.max()) / max(1.0, np.ptp(np.sort(lp)[-n_walkers:]) / 5))
    pick = rng.choice(len(x), n_walkers, replace=False, p=(w + 1e-12) / (w + 1e-12).sum())
    x, lp = x[pick], lp[pick]
    chain, chain_lp, accepted = [], [], 0
    for step in range(n_steps):
        for half in (np.arange(0, n_walkers, 2), np.arange(1, n_walkers, 2)):
            other = np.setdiff1d(np.arange(n_walkers), half)
            for k in half:
                if rng.random() < 0.5:
                    s = (rng.random() + 1) ** 2 / 2
                    j = rng.choice(other)
                    new, log_q = x[j] + s * (x[k] - x[j]), (n - 1) * np.log(s)
                else:
                    a, b = rng.choice(other, 2, replace=False)
                    gain = 1.0 if rng.random() < 0.1 else rng.uniform(0.2, 1.0) * 2.38 / np.sqrt(2 * n)
                    new, log_q = x[k] + gain * (x[a] - x[b]) + 1e-3 * (HIGH - LOW) * rng.normal(size=n), 0.0
                if np.any(new < LOW) or np.any(new > HIGH):
                    continue
                got = logp(new)
                if np.log(rng.random()) < got - lp[k] + log_q:
                    x[k], lp[k], accepted = new, got, accepted + 1
        chain.append(x.copy())
        chain_lp.append(lp.copy())
    return np.array(chain), np.array(chain_lp), accepted / (n_steps * n_walkers)


def fit_orbits(spectra, continuum, z, n_walkers=32, n_steps=600, mismatch=0.07, seed=0):
    """
    Fit rest-frame spectra around Hbeta and a continuum light curve (time, flux, error) with orbiting gas.

    :returns: dict with ``mass`` (log10 solar masses) and ``lag`` (days, rest frame; mean delay weighted by the response) as 16,
        50 and 84%, ``samples`` (columns as ``parameters``), ``rhat`` of mass and radius, and ``acceptance``.
    """
    model = _Orbits(list(spectra), continuum, z, mismatch=mismatch)
    chain, lp, rate = _sample(model.loglike, n_walkers, n_steps, np.random.default_rng(seed))
    keep = chain[n_steps // 2:]
    flat = keep.reshape(-1, LOW.size)
    flat = flat[np.random.default_rng(seed).choice(len(flat), min(1500, len(flat)), replace=False)]
    lags = np.array([model.lag(v) for v in flat])
    q = lambda v: np.percentile(v, [16, 50, 84])
    parts = np.array_split(keep, 4)                # drift between quarters of the chain, over the spread
    drift = [np.std([p[:, :, k].mean() for p in parts]) / keep[:, :, k].std() for k in (0, 3)]
    return {"mass": q(flat[:, 3]), "lag": q(lags), "samples": flat, "lags": lags, "parameters": [p[0] for p in PARAMETERS],
            "drift": max(drift), "acceptance": rate, "loglike": lp[n_steps // 2:].mean(), "model": model}
