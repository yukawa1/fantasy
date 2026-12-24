"""
The size-luminosity relation of broad-line regions from many quasars at once.

    lags = [fa.rm.response_lag(line, continuum, max_lag=600) for line, continuum in curves]
    fit = fa.population.fit_size_luminosity(lags, log_l, z)
    fit                                            # normalisation, slope and scatter with 68% intervals

Each quasar enters with the whole likelihood of its lag, not with one number and an error. A quasar whose lag is not clear enters
too: it says little, but leaving it out would favour the quasars whose lag came out clear by chance.
"""
import numpy as np
from scipy.special import ndtr

__all__ = ("SizeLuminosity", "fit_size_luminosity")


class SizeLuminosity:
    """
    Posterior of ``log10(lag / day) = norm + slope * (log L - pivot)``, rest frame, with a normal scatter in dex around it.

    ``median``, ``low`` and ``high`` (68%) are dicts of ``norm``, ``slope``, ``scatter`` and, if fitted, ``stray``. ``grid`` holds
    the values and ``prob`` the probability on them.
    """

    def __init__(self, grid, prob, pivot, n):
        self.grid, self.prob, self.pivot, self.n = grid, prob, pivot, n
        self.median, self.low, self.high = {}, {}, {}
        for k, name in enumerate(grid):
            for level, out in ((0.16, self.low), (0.5, self.median), (0.84, self.high)):
                out[name] = self.quantile(name, level)

    def quantile(self, name, level):
        k = list(self.grid).index(name)
        p = self.prob.sum(axis=tuple(j for j in range(self.prob.ndim) if j != k))
        return float(np.interp(level, np.cumsum(p) - 0.5 * p, self.grid[name]))

    def __repr__(self):
        rows = [f"  {k:8s}{m:7.3f}  -{m - self.low[k]:.3f} +{self.high[k] - m:.3f}" for k, m in self.median.items()]
        return "\n".join([f"log10(lag/day) = norm + slope (log L - {self.pivot:g}), {self.n} quasars", *rows])


def fit_size_luminosity(lags, log_l, z, log_l_err=0.0, pivot=44.0, stray=False, points=41):
    """
    Fit the relation to all quasars together.

    The priors are flat in the normalisation, the slope and the scatter. The likelihood of a lag beyond the grid of
    :func:`fantasy_agn.rm.response_lag` is taken to be that at its end, so choose ``max_lag`` well above the lags expected.

    :param lags: results of :func:`fantasy_agn.rm.response_lag`, observed frame.
    :param log_l: log10 of the luminosity of each quasar.
    :param z: redshifts, which bring the lags to the rest frame.
    :param log_l_err: errors of ``log_l`` in dex.
    :param stray: also fit the share of quasars whose light curves say nothing about the relation, for example because the line
        does not follow the continuum.
    :param points: values of each parameter on the grid.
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
    like, edges = [], []
    for r in lags:
        u = np.log10(r["lags"])
        like.append(r["prob"] / r["prob"].max())
        edges.append(np.concatenate([[-np.inf], (u[1:] + u[:-1]) / 2, [np.inf]]))
    like, edges = np.array(like), np.array(edges) - shift[:, None]

    def log_prob(a, b, s):
        """log posterior on the grid; one scatter at a time keeps the arrays small"""
        out = np.empty((a.size, b.size, s.size, share.size))
        for j, slope in enumerate(b):
            for k, scatter in enumerate(s):
                sd = np.sqrt(scatter ** 2 + slope ** 2 * x_var)[:, None]
                cdf = ndtr((edges[None] - (a[:, None] + slope * x)[:, :, None]) / sd)
                match = np.sum(like * np.diff(cdf, axis=-1), axis=-1)
                out[:, j, k] = np.log((1 - share) * match[..., None] + share * like.mean(axis=1)[:, None] + 1e-300).sum(axis=1)
        return out

    share = np.linspace(0, 0.6, 4) if stray else np.zeros(1)
    span = {"norm": (0.0, 3.0), "slope": (-1.0, 2.0), "scatter": (0.01, 1.0)}
    for size in (13, 17, points):                  # zoom in on the posterior
        axes = [np.linspace(*span[k], size) for k in span]
        if stray and size == points:
            share = np.linspace(0, 0.8, 17)
        lp = log_prob(*axes)
        prob = np.exp(lp - lp.max())
        for k, (name, ax) in enumerate(zip(span, axes)):
            p = prob.sum(axis=tuple(j for j in range(4) if j != k))
            seen = np.flatnonzero(p > 1e-4 * p.max())
            step = ax[1] - ax[0]
            low, high = ax[seen[0]] - step, ax[seen[-1]] + step
            if size != points:
                span[name] = (max(low, 0.01), min(high, 1.0)) if name == "scatter" else (low, high)
    grid = dict(zip(span, axes))
    if stray:
        grid["stray"] = share
    prob = prob if stray else prob[..., 0]
    return SizeLuminosity(grid, prob / prob.sum(), pivot, n)
