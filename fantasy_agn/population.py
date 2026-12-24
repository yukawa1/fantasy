"""
The size-luminosity relation of broad-line regions from many quasars at once.

    lags = [fa.rm.response_lag(line, continuum, max_lag=600) for line, continuum in curves]
    fit = fa.population.fit_size_luminosity(lags, log_l, z)
    fit                                            # normalisation, slope and scatter with 68% intervals

Each quasar enters with the whole likelihood of its light curves, not with one lag and an error. A quasar whose lag is not clear
enters too: it says little, but leaving it out would favour the quasars whose lag came out clear by chance.

How strongly the lines respond, and over how wide a range of delays, is learned from the sample together with the relation. One
quasar alone cannot tell a slow response, which is smoothed, from a fast weak one, and long lags would come out too short.
"""
import numpy as np
from scipy.special import ndtr

from .sampling import _split_rhat

__all__ = ("SizeLuminosity", "fit_size_luminosity")

BOX = {"norm": (-1.0, 4.0), "slope": (-2.0, 3.0), "scatter": (0.005, 1.0), "strength": (-1.0, 0.5), "strength_scatter": (0.02, 1.0),
       "narrow": (0.0, 1.0), "middle": (0.0, 1.0), "stray": (0.0, 0.95)}


class SizeLuminosity:
    """
    Posterior of ``log10(lag / day) = norm + slope * (log L - pivot)``, rest frame, with a normal scatter in dex around it.

    ``samples`` holds draws of each parameter; ``median``, ``low`` and ``high`` (68%) summarise them. Beside ``norm``, ``slope`` and
    ``scatter`` there are ``strength`` and ``strength_scatter`` (mean and scatter of log10 of the relative change of the line for
    that of the continuum) and, if fitted, ``stray``. ``rhat`` is the largest split R-hat; above about 1.05 run more ``steps``.
    """

    def __init__(self, samples, pivot, n, rhat):
        self.samples, self.pivot, self.n, self.rhat = samples, pivot, n, rhat
        self.low, self.median, self.high = ({k: float(np.quantile(v, q)) for k, v in samples.items()} for q in (0.16, 0.5, 0.84))

    def __repr__(self):
        rows = [f"  {k:17s}{m:7.3f}  -{m - self.low[k]:.3f} +{self.high[k] - m:.3f}" for k, m in self.median.items()]
        return "\n".join([f"log10(lag/day) = norm + slope (log L - {self.pivot:g}), {self.n} quasars", *rows])


def _ensemble(log_prob, low, high, start, steps, rng):
    """Stretch and differential-evolution moves; each half of the walkers moves at once. Returns (step, walker, parameter)."""
    x, (m, n) = start.copy(), start.shape
    lp, chain, halves = log_prob(x), [], (np.arange(0, m, 2), np.arange(1, m, 2))
    for _ in range(steps):
        for half, other in (halves, halves[::-1]):
            k = half.size
            if rng.random() < 0.5:
                s = (rng.random(k) + 1) ** 2 / 2
                j = rng.choice(other, k)
                new, log_q = x[j] + s[:, None] * (x[half] - x[j]), (n - 1) * np.log(s)
            else:
                a = rng.choice(other, k)
                b = other[(np.searchsorted(other, a) + rng.integers(1, other.size, k)) % other.size]
                gain = np.where(rng.random(k) < 0.1, 1.0, 2.38 / np.sqrt(2 * n) * rng.uniform(0.2, 1, k))[:, None]
                new, log_q = x[half] + gain * (x[a] - x[b]), np.zeros(k)
            inside = np.all((new > low) & (new < high), axis=1)
            got = np.full(k, -np.inf)
            if inside.any():
                got[inside] = log_prob(new[inside])
            take = np.log(rng.random(k)) < got - lp[half] + log_q
            x[half[take]], lp[half[take]] = new[take], got[take]
        chain.append(x.copy())
    return np.array(chain)


def fit_size_luminosity(lags, log_l, z, log_l_err=0.0, pivot=44.0, stray=False, steps=1500, walkers=32, seed=0):
    """
    Fit the relation to all quasars together.

    The priors are flat in the normalisation, the slope, the scatters, the mean log strength and the shares of the spreads. The
    likelihood of a lag beyond the grid of :func:`fantasy_agn.rm.response_lag` is taken to be that at its end, so choose
    ``max_lag`` well above the lags expected.

    :param lags: results of :func:`fantasy_agn.rm.response_lag`, observed frame, all with the same grids. Dicts with only ``lags``
        and ``prob`` work too, for lags from other methods; then nothing is learned about the response.
    :param log_l: log10 of the luminosity of each quasar.
    :param z: redshifts, which bring the lags to the rest frame.
    :param log_l_err: errors of ``log_l`` in dex.
    :param stray: also fit the share of quasars whose line varies on its own, not after the continuum.
    :param steps: steps of the sampler; the first third is dropped.
    :returns: :class:`SizeLuminosity`.
    """
    n = len(lags)
    if n < 3:
        raise ValueError("the relation needs at least 3 quasars")
    x = np.broadcast_to(np.asarray(log_l, float), n) - pivot
    shift, x_var = np.log10(1 + np.broadcast_to(np.asarray(z, float), n)), np.broadcast_to(log_l_err, n) ** 2.0
    if not (np.isfinite(x).all() and np.isfinite(shift).all()):
        raise ValueError("the luminosities and redshifts must be finite")
    # cells of the lag grid of each quasar in log10 of the rest-frame lag; response_lag puts equal prior weight on each
    edges = []
    for r in lags:
        u = np.log10(r["lags"])
        edges.append(np.concatenate([[-np.inf], (u[1:] + u[:-1]) / 2, [np.inf]]))
    edges, n_lags = np.array(edges) - shift[:, None], len(edges[0]) - 1
    full = all("joint" in r for r in lags)
    names = ["norm", "slope", "scatter"]
    if full:
        names += ["strength", "strength_scatter"]
        log_strength, spreads = np.log10(lags[0]["strengths"]), lags[0]["spreads"]
        if len(spreads) == 3:
            names += ["narrow", "middle"]
        cuts = np.concatenate([[-np.inf], (log_strength[1:] + log_strength[:-1]) / 2, [np.inf]])
        # evidence of each cell relative to the mean of all cells
        like = np.concatenate([r["joint"].reshape(n_lags, -1) * r["joint"].size for r in lags])
    else:
        like = np.concatenate([r["prob"] * n_lags for r in lags])[:, None]
    alone = np.exp(np.clip([r.get("unrelated", 0.0) for r in lags], -300, 300))
    names += ["stray"] if stray else []
    low, high = np.array([BOX[k] for k in names]).T

    def log_prob(theta):
        p = dict(zip(names, theta.T[:, :, None]))
        inner = np.ones((1, len(theta)))
        if full:
            cells = np.diff(ndtr((cuts - p["strength"]) / p["strength_scatter"]), axis=1)
            if "narrow" in p:                      # two flat numbers to three shares, flat over all shares that add up to 1
                first = 1 - np.sqrt(p["narrow"])
                second = (1 - first) * p["middle"]
                share = np.hstack([first, second, 1 - first - second])
            else:
                share = np.full((len(theta), len(spreads)), 1 / len(spreads))
            inner = (cells[:, :, None] * share[:, None, :]).reshape(len(theta), -1).T
        by_lag = (like @ inner).reshape(n, n_lags, -1)
        sd = np.sqrt(p["scatter"] ** 2 + p["slope"] ** 2 * x_var)[:, :, None]
        weight = np.diff(ndtr((edges - (p["norm"] + p["slope"] * x)[:, :, None]) / sd), axis=-1)
        match = np.einsum("nkw,wnk->wn", by_lag, weight)
        if stray:
            match = (1 - p["stray"]) * match + p["stray"] * alone
        return np.log(match + 1e-300).sum(axis=1)

    rng = np.random.default_rng(seed)
    start = rng.uniform(low, high, (walkers * 30, low.size))
    typical = {"norm": (1, 2), "slope": (0, 1), "scatter": (0.1, 0.6), "stray": (0, 0.4)}
    for k, name in enumerate(names):
        if name in typical:
            start[:, k] = rng.uniform(*typical[name], len(start))
    lp = np.concatenate([log_prob(part) for part in np.array_split(start, 30)])
    chain = _ensemble(log_prob, low, high, start[np.argsort(lp)[-walkers:]], steps, rng)[steps // 3:]
    rhat = float(np.max(_split_rhat(chain.transpose(1, 0, 2))))
    samples = {k: chain[:, :, j].ravel() for j, k in enumerate(names) if k not in ("narrow", "middle")}
    return SizeLuminosity(samples, pivot, n, rhat)
