"""
Posterior samples with the amplitudes integrated out.

A spectrum model has many amplitudes (lines, continuum, FeII groups) and few widths, shifts, slopes and
ratios. For given widths and shifts the amplitudes have a Gaussian posterior cut at their limits (a line
cannot be negative), so only the nonlinear parameters need a random walk. This is a pseudo-marginal
Metropolis sampler (Andrieu & Roberts 2009):

- the integral of the cut Gaussian is estimated without bias by drawing the amplitudes one after the other
  within their limits (the GHK estimator), which leaves the posterior exact whatever the number of draws;
- the random numbers behind the estimate move slowly along the chain (Deligiannidis et al. 2018), so its
  noise mostly cancels in the acceptance ratio;
- the amplitudes of each kept sample are one of these draws, picked by its weight.

The posterior is the one that Hamiltonian Monte Carlo (:mod:`fantasy_agn.sampling`) samples: flat within
the limits, times the priors.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import log_ndtr, logsumexp, ndtri_exp

from ._threads import SINGLE_THREADED, environment
from .sampling import _ess, _split_rhat

TARGET_ACCEPT = 0.25
CORRELATION = 0.98                 # of the random numbers between two steps
SMALL_STEPS = 0.2                  # fraction of proposals 5x shorter: they work where the posterior is narrow


def _log_diff(a, b):
    """log(exp(a) - exp(b)) for a >= b."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return a + np.log(-np.expm1(np.minimum(b - a, 0)))


def cut_gaussian(mean, L, lb, ub, w):
    """
    Draws of a ~ N(mean, (L L^T)^-1) within [lb, ub], and the logarithm of their weights.

    :param L: lower Cholesky factor of the inverse covariance.
    :param w: standard normal numbers, shape (draws, amplitudes).
    :return: (draws, log weights); the mean weight is an unbiased estimate of the probability of the box.
    """
    m, k = w.shape
    d, logw = np.zeros((m, k)), np.zeros(m)
    for i in range(k - 1, -1, -1):
        centre = -(d[:, i + 1:] @ L[i + 1:, i])              # in units of the conditional width 1 / L[i, i]
        lo, hi = L[i, i] * (lb[i] - mean[i]) - centre, L[i, i] * (ub[i] - mean[i]) - centre
        flip = lo > 0                                        # work in the lower tail, where logs stay accurate
        a, b = np.where(flip, -hi, lo), np.where(flip, -lo, hi)
        la, lp = log_ndtr(a), _log_diff(log_ndtr(b), log_ndtr(a))
        z = ndtri_exp(np.minimum(np.logaddexp(la, log_ndtr(w[:, i]) + lp), 0.0))
        z = np.clip(z, a, b)
        d[:, i] = (centre + np.where(flip, -z, z)) / L[i, i]
        logw += lp
    return np.clip(mean + d, lb, ub), logw


class _Marginal:
    """Estimate of the log posterior of the nonlinear parameters, and draws of the amplitudes."""

    def __init__(self, prob, theta, scale):
        self.prob, self.scale, self.theta = prob, scale, theta.copy()
        lin = np.nonzero(prob.linear)[0]
        # amplitudes at zero are drawn first (last in the order of cut_gaussian): they cut the Gaussian most
        self.order = np.argsort(theta[lin] <= prob.lb[lin], kind="stable")
        self.N = np.nonzero(~prob.linear)[0]
        self.lin = lin[self.order]

    def __call__(self, u, w):
        """:return: (log posterior up to a constant, draws, log weights)"""
        prob, t = self.prob, self.theta.copy()
        t[self.N] = u
        f, JL = prob.evaluate_basis(t)
        s = prob.err * np.sqrt(self.scale)
        rhs = (prob.y - (f - JL @ t[prob.linear])) / s
        A = JL[:, self.order] / s[:, None]
        if prob.prior.n_strength:
            Ap, bp = prob.prior.amplitude_rows(prob.linear)
            A, rhs = np.vstack([A, Ap[:, self.order]]), np.r_[rhs, bp]
        norm = np.sqrt((A ** 2).sum(axis=0))
        if not np.all(norm > 0) or not np.all(np.isfinite(f)):
            return -np.inf, None, None
        A = A / norm
        G = A.T @ A
        G[np.diag_indices_from(G)] += 1e-10
        L = np.linalg.cholesky(G)
        v = solve_triangular(L, A.T @ rhs, lower=True)
        mean = solve_triangular(L, v, lower=True, trans="T")
        draws, logw = cut_gaussian(mean, L, prob.lb[self.lin] * norm, prob.ub[self.lin] * norm, w)
        lp = (-0.5 * (rhs @ rhs - v @ v) - np.log(np.diag(L)).sum() - np.log(norm).sum()
              + logsumexp(logw) - np.log(len(logw)))
        if prob.prior:
            lp += prob.prior.log_density(t, strengths=False)
        return (lp if np.isfinite(lp) else -np.inf), draws / norm, logw


class _Proposals:
    """
    Symmetric proposals, learned in the warm-up and frozen after it: random walks in all parameters, in those of
    one component (cheap: only that component is computed again), and along the difference of two earlier points
    (ter Braak & Vrugt 2008), which can cross between solutions.
    """
    ALL, PAST = "all", "past"

    def __init__(self, names, cov):
        self.n = len(names)
        self.floor = 1e-4 * np.diag(np.diag(cov))
        comps = [n.split(".")[0] for n in names]
        self.blocks = {c: np.array([i for i, q in enumerate(comps) if q == c]) for c in dict.fromkeys(comps)}
        if len(self.blocks) == 1:
            self.blocks = {}
        self.kinds = [self.ALL, self.PAST] + list(self.blocks)
        self.p = np.array([0.15, 0.15] + [0.7 / len(self.blocks)] * len(self.blocks)) if self.blocks else np.array([0.5, 0.5])
        self.step = {k: 2.38 / np.sqrt(len(self.blocks.get(k, range(self.n)))) for k in self.kinds}
        self.step[self.PAST] /= np.sqrt(2)
        self.tries = dict.fromkeys(self.kinds, 0)
        self.past = None
        self.learn(cov)

    def learn(self, cov, past=None):
        P = np.linalg.inv(cov)
        self.chol = {self.ALL: np.linalg.cholesky(cov)}
        for k, b in self.blocks.items():                     # the scatter of the block for the others held fixed
            self.chol[k] = np.linalg.cholesky(np.linalg.inv(P[np.ix_(b, b)]))
        if past is not None:
            self.past = past

    def draw(self, u, rng):
        kind = self.kinds[rng.choice(len(self.kinds), p=self.p)]
        if kind == self.PAST and self.past is None:
            kind = self.ALL
        size = self.step[kind] * (0.2 if rng.random() < SMALL_STEPS else 1.0)
        new = u.copy()
        if kind == self.PAST:
            a, b = rng.choice(len(self.past), 2, replace=False)
            new += (1.0 if rng.random() < 0.1 else size) * (self.past[a] - self.past[b])
            new += 0.01 * self.chol[self.ALL] @ rng.normal(size=self.n)
        else:
            b = self.blocks.get(kind, slice(None))
            C = self.chol[kind]
            new[b] += size * C @ rng.normal(size=len(C))
        return kind, new

    def adapt(self, kind, rate):
        self.tries[kind] += 1
        self.step[kind] = min(self.step[kind] * np.exp((rate - TARGET_ACCEPT) / self.tries[kind] ** 0.6), 5.0)


def _chain(task):
    target, cov, n_warmup, n_samples, thin, n_draws, seed = task
    rng = np.random.default_rng(seed)
    prob, N = target.prob, target.N
    lb, ub, n = prob.lb[N], prob.ub[N], N.size
    C = np.linalg.cholesky(cov)
    shape = (n_draws, target.lin.size)
    start = target.theta[N]
    prob._cache, prob._bcache = {}, {}
    for spread in (1.0, 0.5, 0.2, 0.0):                      # dispersed starts, so that R-hat means something
        u = np.clip(start + spread * C @ rng.normal(size=n), lb, ub)
        w = rng.normal(size=shape)
        lp, draws, logw = target(u, w)
        if np.isfinite(lp):
            break
    else:
        raise RuntimeError("the sampler found no valid starting point")
    proposals = _Proposals([prob.free[i].name for i in N], cov)
    computed = dict(prob._bcache)                            # the components of the current point
    accepted, total, history, out = 0.0, 0, [], []
    for j in range(n_warmup + n_samples * thin):
        kind, new = proposals.draw(u, rng)
        w_new = CORRELATION * w + np.sqrt(1 - CORRELATION ** 2) * rng.normal(size=shape)
        rate = 0.0
        # beyond a limit the posterior is zero. (Reflecting the proposal there instead is not symmetric when the
        # parameters are correlated: it shifted the samples.)
        if np.all((new >= lb) & (new <= ub)):
            lp_new, d_new, g_new = target(new, w_new)
            rate = np.exp(min(lp_new - lp, 0.0))
            if rng.random() < rate:
                u, w, lp, draws, logw = new, w_new, lp_new, d_new, g_new
                computed = dict(prob._bcache)
            else:
                prob._bcache = dict(computed)
        if j < n_warmup:
            proposals.adapt(kind, rate)
            history.append(u)
            if j + 1 >= 20 * n and (j + 1) % 200 == 0:
                recent = np.array(history[len(history) // 2:])
                proposals.learn(np.cov(recent.T).reshape(n, n) + proposals.floor, recent)
        else:
            accepted, total = accepted + rate, total + 1
            if (j - n_warmup + 1) % thin == 0:
                t = target.theta.copy()
                t[N] = u
                p = np.exp(logw - logsumexp(logw))
                t[target.lin] = draws[rng.choice(n_draws, p=p / p.sum())]
                out.append(t)
    return np.array(out), accepted / total, proposals.step[proposals.ALL]


def sample(prob, theta, cov, scale=1.0, n_chains=4, n_warmup=4000, n_samples=600, thin=20, n_draws=32, seed=None,
           n_jobs=1):
    """
    :param theta, cov: starting point (the best fit) and covariance of the free parameters, for the first proposals.
    :param thin: steps between two kept samples.
    :param n_draws: draws of the amplitudes behind each estimate of the integral.
    :return: (samples of shape (n_chains * n_samples, n), diagnostics dict)
    """
    target = _Marginal(prob, theta, scale)
    if not target.N.size or not target.lin.size:
        raise ValueError("the marginal sampler needs amplitudes and at least one other free parameter: use 'hmc'")
    C = cov[np.ix_(target.N, target.N)]
    C = C + 1e-10 * np.diag(np.diag(C))
    prob._cache = {}
    tasks = [(target, C, n_warmup, n_samples, thin, n_draws, s) for s in np.random.SeedSequence(seed).spawn(n_chains)]
    results = None
    if min(n_jobs, n_chains) > 1:
        try:
            with environment(SINGLE_THREADED), ProcessPoolExecutor(min(n_jobs, n_chains)) as ex:
                results = list(ex.map(_chain, tasks))
        except (BrokenProcessPool, OSError) as exc:
            warnings.warn(f"parallel chains failed ({type(exc).__name__}); running serially. "
                          "In scripts, put your code under  if __name__ == '__main__':  to use n_jobs > 1.")
    if results is None:
        results = [_chain(t) for t in tasks]
    chains = np.array([r[0] for r in results])
    nonlinear = chains[:, :, target.N]
    info = {"sampler": "marginal", "n_chains": n_chains, "n_warmup": n_warmup, "n_samples": n_samples, "thin": thin,
            "acceptance": float(np.mean([r[1] for r in results])), "step_size": float(np.mean([r[2] for r in results])),
            "r_hat": float(np.nanmax(_split_rhat(chains))), "ess": float(np.nanmin(_ess(chains))),
            "r_hat_nonlinear": float(np.nanmax(_split_rhat(nonlinear)))}
    info["converged"] = bool(info["r_hat"] < 1.05 and info["ess"] > 100)
    return chains.reshape(-1, theta.size), info
