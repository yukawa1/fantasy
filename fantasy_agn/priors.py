"""
Gaussian priors on widths, shifts, slopes and ratios.

Without priors a fit knows only the limits of each parameter. A :class:`Prior` adds what is known
beforehand, for one parameter or for several together with their correlations::

    model = fa.presets.hbeta()
    model.set_prior("broad.fwhm", 4000, 0.2, log=True)      # 4000 km/s, 0.2 dex
    model.set_prior("narrow.shift", 0, 100)                 # 0 +- 100 km/s
    r = fa.fit(spec, model)
    r.prior_table()                                         # what the data added to each prior

or learned from fits of other objects with the same model::

    prior = fa.learn_prior(results)                         # FitResults of well-measured spectra
    prior.save("hbeta_prior.json")
    model.add_prior(fa.load_prior("hbeta_prior.json"))

The fit then minimises chi2 plus the prior term, and the covariance, Monte Carlo and MCMC errors
include it. Limits still apply.

Line and continuum amplitudes are solved exactly at every step, so they cannot have such a prior. Their
strengths relative to the continuum can have one of their own, see :class:`StrengthPrior`::

    model.add_prior(fa.learn_strength_prior(results))
"""
import json

import numpy as np

__all__ = ("Prior", "StrengthPrior", "learn_prior", "learn_strength_prior", "load_prior")

PRIOR_FORMAT = 1


class Prior:
    """
    A Gaussian prior on one or more parameters.

    :param names: full parameter names.
    :param mean: means; log10 of the value where ``log`` is True.
    :param cov: covariance matrix, or standard deviations (1-d); in dex where ``log`` is True.
    :param log: True for parameters whose logarithm is Gaussian (one flag, or one per name).
    :param info: free text saying where the prior comes from.
    """

    def __init__(self, names, mean, cov, log=False, info=""):
        self.names = [names] if isinstance(names, str) else [str(n) for n in names]
        n = len(self.names)
        self.mean = np.atleast_1d(np.asarray(mean, float))
        cov = np.atleast_1d(np.asarray(cov, float))
        self.cov = np.diag(cov ** 2) if cov.ndim == 1 else cov
        self.log = np.broadcast_to(np.asarray(log, bool), (n,)).copy()
        self.info = str(info)
        if len(set(self.names)) != n:
            raise ValueError("a parameter appears twice in the prior")
        if self.mean.shape != (n,) or self.cov.shape != (n, n):
            raise ValueError(f"{n} parameter(s) need {n} mean(s) and {n} standard deviation(s) or a {n}x{n} covariance")
        if not (np.isfinite(self.mean).all() and np.isfinite(self.cov).all()):
            raise ValueError("the prior has values that are not finite")
        if not np.allclose(self.cov, self.cov.T, rtol=1e-6, atol=0):
            raise ValueError("the covariance of the prior is not symmetric")
        sd = np.sqrt(np.clip(np.diag(self.cov), 0, None))
        if not (sd > 0).all() or np.linalg.eigvalsh(self.cov / np.outer(sd, sd)).min() <= 1e-10:
            raise ValueError("the covariance of the prior is not positive definite")

    @property
    def sigma(self):
        return np.sqrt(np.diag(self.cov))

    def restricted(self, names):
        """The prior of the parameters in ``names`` only (the others integrated out), or None."""
        k = [i for i, n in enumerate(self.names) if n in names]
        if not k:
            return None
        return Prior([self.names[i] for i in k], self.mean[k], self.cov[np.ix_(k, k)], self.log[k], self.info)

    def to_dict(self):
        return {"fantasy_prior": PRIOR_FORMAT, "names": self.names, "mean": self.mean.tolist(),
                "cov": self.cov.tolist(), "log": self.log.tolist(), "info": self.info}

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict) or "names" not in d or "cov" not in d:
            raise ValueError("not a FANTASY prior")
        if int(d.get("fantasy_prior", 1)) > PRIOR_FORMAT:
            raise ValueError("this prior was saved by a newer FANTASY version")
        if d.get("kind") == "strength":
            return StrengthPrior(d["names"], d["mean"], d["cov"], d["reference"], d["level"], d.get("info", ""))
        return cls(d["names"], d["mean"], d["cov"], d.get("log", False), d.get("info", ""))

    def save(self, path):
        """Write the prior to a JSON file; read it back with :func:`load_prior`."""
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)
        return path

    def __repr__(self):
        rows = [f"  {n}: {10 ** m:.4g}, {s:.2g} dex" if lg else f"  {n}: {m:.4g} +- {s:.3g}"
                for n, m, s, lg in zip(self.names, self.mean, self.sigma, self.log)]
        return "\n".join([f"Prior({len(rows)} parameters)" + (f": {self.info}" if self.info else "")] + rows)


class StrengthPrior:
    """
    A Gaussian prior on amplitudes relative to one of them, normally the continuum.

    Without one, every amplitude may take any value from zero upwards with the same probability. On a noisy
    spectrum each undetected line then takes a little flux, and together they take it from the continuum.

    For the amplitudes ``a`` and the reference ``c`` the prior is a ~ N(mean * c, cov * s^2), cut at the limits
    of the amplitudes. The scale ``s`` is ``level`` times the median flux of the fitted pixels, an estimate of
    ``c`` that stays fixed during the fit: the amplitudes keep a Gaussian posterior and are still solved exactly.

    :param names: amplitude parameters.
    :param mean, cov: of a / c (the equivalent width in Angstrom, for lines of a continuum at its pivot).
    :param reference: the amplitude they are relative to; it has no prior itself.
    :param level: typical ratio of the reference to the median flux of the fitted pixels.
    """

    def __init__(self, names, mean, cov, reference="continuum.amp", level=1.0, info=""):
        base = Prior(names, mean, cov, False, info)              # checks the shapes and the covariance
        self.names, self.mean, self.cov, self.log, self.info = base.names, base.mean, base.cov, base.log, base.info
        self.reference, self.level = str(reference), float(level)
        if self.reference in self.names:
            raise ValueError("the reference amplitude cannot have a prior relative to itself")
        if not self.level > 0:
            raise ValueError("level must be positive")

    @property
    def sigma(self):
        return np.sqrt(np.diag(self.cov))

    def scale(self, flux):
        """The scale of the widths of the prior for a spectrum with these fitted fluxes."""
        return self.level * max(float(np.median(flux)), 1e-3 * float(np.median(np.abs(flux))), 1e-300)

    def restricted(self, names):
        k = [i for i, n in enumerate(self.names) if n in names]
        if not k:
            return None
        return StrengthPrior([self.names[i] for i in k], self.mean[k], self.cov[np.ix_(k, k)], self.reference,
                             self.level, self.info)

    def to_dict(self):
        return {"fantasy_prior": PRIOR_FORMAT, "kind": "strength", "names": self.names, "mean": self.mean.tolist(),
                "cov": self.cov.tolist(), "reference": self.reference, "level": self.level, "info": self.info}

    save = Prior.save

    def __repr__(self):
        rows = [f"  {n}: {m:.4g} +- {s:.3g}" for n, m, s in zip(self.names, self.mean, self.sigma)]
        return "\n".join([f"StrengthPrior({len(rows)} amplitudes, relative to {self.reference})"
                          + (f": {self.info}" if self.info else "")] + rows)


def load_prior(path):
    """Read a prior written by its ``save``."""
    with open(path) as fh:
        return Prior.from_dict(json.load(fh))


def learn_prior(results, names=None, shrink=0.2, info=None):
    """
    The distribution of the free widths, shifts, slopes and ratios over fits of many objects.

    :param results: FitResults of the same model. Use well-measured spectra: the scatter from their
        errors is not removed, so noisy fits make the prior too wide.
    :param names: parameters to include (default: all that are free and not amplitudes).
    :param shrink: 0-1, how far the correlations are reduced; protects against chance correlations
        in small samples.
    :return: a Prior: medians, and the covariance of the sample. Widths (``fwhm``, ``sigma``) are
        described by their logarithm.
    """
    results = list(results)
    if not 0 <= shrink <= 1:
        raise ValueError("shrink must be between 0 and 1")
    if not results:
        raise ValueError("no fits to learn from")
    if names is None:
        names = [p.name for p in results[0].model.params if p.free and not p.linear]
    names = list(names)
    if len(results) < max(10, 2 * len(names)):
        raise ValueError(f"{len(results)} fits are too few for a prior on {len(names)} parameters: "
                         f"use at least {max(10, 2 * len(names))}")
    log = np.array([n.endswith(("fwhm", "sigma")) for n in names])
    X = np.array([[r.model.params[n].value for n in names] for r in results], float)
    # a width or shift of a component without flux is whatever the fit started from, not a measurement
    dead = np.array([[n in r.not_measured for n in names] for r in results])
    X = np.where(dead, np.nan, X)
    with np.errstate(divide="ignore", invalid="ignore"):
        X = np.where(log, np.log10(X), X)
    X[~np.isfinite(X)] = np.nan
    used = np.isfinite(X).sum(axis=0)
    if (used < 10).any():
        few = [n for n, u in zip(names, used) if u < 10]
        raise ValueError(f"fewer than 10 fits measure {', '.join(few)}: leave them out with names=")
    mean = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, mean)
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    var = np.diag(cov).copy()
    if not (var > 0).all():
        same = [n for n, v in zip(names, var) if not v > 0]
        raise ValueError(f"{', '.join(same)} has the same value in every fit: leave it out with names=")
    cov = (1 - shrink) * cov
    cov[np.diag_indices_from(cov)] = var * (1 + 1e-6)
    return Prior(names, mean, cov, log, f"learned from {len(results)} fits" if info is None else info)


def learn_strength_prior(results, names=None, reference="continuum.amp", shrink=0.2, clip=2.5, info=None):
    """
    The distribution of the line and FeII strengths relative to the continuum over fits of many objects.

    :param results: FitResults of the same model, of well-measured spectra.
    :param names: amplitudes to include (default: all that are free in some fit and not always zero).
    :param shrink: as in :func:`learn_prior`.
    :param clip: values beyond the ``clip`` and 100 - ``clip`` percentiles are set to these, so that a few
        extreme objects or failed fits do not set the width.
    """
    results = list(results)
    if not results:
        raise ValueError("no fits to learn from")
    if names is None:
        names = [p.name for p in results[0].model.params if p.linear and p.tie is None and p.name != reference
                 and any(r.model.params[p.name].free for r in results)]
    names = list(names)
    ref = np.array([r.model.params[reference].value for r in results], float)
    level = np.array([r.spectrum.flux[r.mask] for r in results], dtype=object)
    level = np.array([v / np.median(f) for v, f in zip(ref, level)])
    use = (ref > 0) & np.isfinite(level) & (level > 0)
    if use.sum() < 10:
        raise ValueError(f"{int(use.sum())} fits with a positive {reference} are too few: use at least 10")
    X = np.array([[r.model.params[n].value for n in names] for r in results], float)[use] / ref[use, None]
    X = np.clip(X, *np.percentile(X, [clip, 100 - clip], axis=0))
    keep = X.std(axis=0) > 0
    if not keep.any():
        raise ValueError("no amplitude varies between the fits")
    names, X = [n for n, k in zip(names, keep) if k], X[:, keep]
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    var = np.diag(cov).copy()
    # a line that is almost never there keeps some freedom
    var = np.maximum(var, (0.05 * np.median(np.sqrt(var))) ** 2)
    cov = (1 - shrink) * cov
    cov[np.diag_indices_from(cov)] = var * (1 + 1e-6)
    return StrengthPrior(names, X.mean(axis=0), cov, reference, float(np.median(level[use])),
                         f"learned from {int(use.sum())} fits" if info is None else info)


class _PriorTerm:
    """The priors of a model as extra rows of a least-squares problem in its free parameters."""

    def __init__(self, model, T, c, flux):
        params = model.params
        self.blocks = []
        B, b = [np.zeros((0, T.shape[1]))], [np.zeros(0)]          # strengths: rows B theta + b
        for prior in getattr(model, "priors", ()):
            prior = prior.restricted(set(params.names))
            if prior is None:
                continue
            if isinstance(prior, StrengthPrior):
                prior = prior.restricted({n for n in prior.names if np.any(T[params.index(n)])})
                if prior is not None:                # the amplitudes that the fit left free
                    idx, ref = [params.index(n) for n in prior.names], params.index(prior.reference)
                    W = np.linalg.inv(np.linalg.cholesky(prior.cov)) / prior.scale(flux)
                    B.append(W @ (T[idx] - np.outer(prior.mean, T[ref])))
                    b.append(W @ (c[idx] - prior.mean * c[ref]))
                continue
            idx = np.array([params.index(n) for n in prior.names])
            if not np.any(T[idx]):
                continue                             # every one of them is fixed
            W = np.linalg.inv(np.linalg.cholesky(prior.cov))
            self.blocks.append((idx, prior.mean, prior.log, W))
        self.T, self.c, self._names = T, c, params.names
        self.B, self.b = np.vstack(B), np.concatenate(b)
        self.n_strength = len(self.b)
        self.n = sum(len(q[0]) for q in self.blocks) + self.n_strength

    def __bool__(self):
        return self.n > 0

    def rows(self, theta, shift=None):
        """(residuals, Jacobian): chi2 of the prior is the sum of the squared residuals."""
        full = self.T @ theta + self.c
        r, J = [], []
        for idx, mean, log, W in self.blocks:
            v = np.where(log, np.maximum(full[idx], 1e-6), full[idx])
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.where(log, np.log10(v), v)
                du = np.where(log, 1 / (v * np.log(10)), 1.0)
            r.append(W @ (u - mean))
            J.append(W @ (du[:, None] * self.T[idx]))
        r = np.concatenate(r + [self.B @ theta + self.b])
        J.append(self.B)
        return (r if shift is None else r + shift), np.vstack(J)

    def amplitude_rows(self, linear, shift=None):
        """(A, rhs): the strength priors as rows |A a - rhs|^2 of the linear problem of the amplitudes."""
        s = 0.0 if shift is None else shift[self.n - self.n_strength:]
        return self.B[:, linear], -(self.b + s)

    def log_density(self, theta, gradient=False, strengths=True):
        """
        Log of the prior density per unit of the free parameters, for the samplers. A prior on log10(v) is a
        density in log10(v): per unit of v it is divided by v, or the samples would lean to large values.
        """
        r, J = self.rows(theta)
        if not strengths:
            r, J = r[:self.n - self.n_strength], J[:self.n - self.n_strength]
        full = self.T @ theta + self.c
        lp, grad, seen = -0.5 * float(r @ r), -J.T @ r, set()
        for idx, _, log, _ in self.blocks:
            for i in idx[log]:
                root = tuple(np.nonzero(self.T[i])[0])       # parameters tied to one another count once
                if root and root not in seen:
                    seen.add(root)
                    v = max(full[i], 1e-6)
                    lp, grad = lp - np.log(v), grad - self.T[i] / v
        return (lp, grad) if gradient else lp

    def start(self, theta, free, lb, ub):
        """``theta`` with the parameters that have a prior moved to its centre."""
        out = theta.copy()
        col = {p.name: k for k, p in enumerate(free)}
        for (idx, mean, log, _) in self.blocks:
            for i, m, lg in zip(idx, mean, log):
                k = col.get(self._names[i])
                if k is not None:
                    out[k] = np.clip(10 ** m if lg else m, lb[k], ub[k])
        return out


def _refuse(model, what):
    if getattr(model, "priors", None):
        raise ValueError(f"{what} does not support priors yet: remove them with model.clear_priors()")


class _JointPrior:
    """
    The priors of a model in a joint fit of the epochs of one object.

    A learned prior describes how objects differ, so it applies once to the object, not once to each
    epoch. A parameter shared by the epochs is that of the object. One that is free in every epoch gets an
    object value of its own (``object.<name>``, fitted too): the prior acts on it, and the epochs scatter
    around it with ``scatter`` times the width of the prior.

    A prior on line strengths works the same way: the object's strengths are relative to the continuum of the
    reference epoch, and the fluxes of the epochs scatter around them. They need not follow the continuum of
    their own epoch, because lines answer with a delay.

    ``calibration`` = (names of the flux scales, sigma) adds what is known about the flux calibration: each
    spectrum has its own error of ``sigma`` (a fraction). The scales are relative to the reference epoch, whose
    error they share: ``reference.calibration``, log10 of the inverse of its factor.
    """

    def __init__(self, model, names, scatter, calibration=None, flux=None, strength_scatter=0.6):
        """
        :param names: {parameter: its joint name in each epoch}; adds nothing yet (see ``parameters``).
        :param flux: the fitted fluxes of the reference epoch, the first one.
        """
        self.scatter, self.blocks, self.strengths = float(scatter), [], []
        self.strength_scatter = float(strength_scatter)
        free_root = {n: root for n, (root, _, _) in model.params._resolve().items()}
        for prior in model.priors:
            prior = prior.restricted(set(model.params.names))
            if isinstance(prior, StrengthPrior):
                prior = prior.restricted({n for n in prior.names if free_root[n]})
                if prior is not None:
                    self.strengths.append((prior, prior.scale(flux), [names[n] for n in prior.names],
                                           names[prior.reference][0]))
                continue
            if prior is None or not any(free_root[n] for n in prior.names):
                continue
            own = [names[n][0] != n and free_root[n] is not None for n in prior.names]
            self.blocks.append((prior, own, [names[n] for n in prior.names]))
        self.calibration = calibration

    def __bool__(self):
        return bool(self.blocks or self.strengths or self.calibration)

    def parameters(self):
        """[(name, starting value, description)] of the object values (log10 where the prior is)."""
        out = [(f"object.{n}", m, f"{'log10 of ' if lg else ''}the object's {n}, around which the epochs scatter")
               for prior, own, _ in self.blocks for n, m, lg, o in zip(prior.names, prior.mean, prior.log, own) if o]
        for prior, _, joint, _ in self.strengths:
            out += [(f"object.{n}", 0.0, f"the object's {n}, around which the epochs scatter")
                    for n, j in zip(prior.names, joint) if j[0] != n]
        if self.calibration:
            out.append(("reference.calibration", 0.0, "log10 of the flux-calibration error shared by all scales"))
        return out

    def bind(self, joint_names, T, n_epochs):
        """The map from the joint free parameters, once they are known."""
        pos = {n: i for i, n in enumerate(joint_names)}
        self._index, self.T = pos, T
        self.items = []                              # (epoch, joint indices, log flags, W, mean, object indices)
        for prior, own, joint in self.blocks:
            idx = [pos[f"object.{n}"] if o else pos[j[0]] for n, o, j in zip(prior.names, own, joint)]
            log = np.array([lg and not o for lg, o in zip(prior.log, own)])       # object values are logs already
            self.items.append((0, np.array(idx), log, np.linalg.inv(np.linalg.cholesky(prior.cov)), prior.mean, None))
            mine = [i for i, o in enumerate(own) if o]
            if mine:
                W = np.diag(1 / (self.scatter * prior.sigma[mine]))
                obj = np.array([idx[i] for i in mine])
                for k in range(n_epochs):
                    self.items.append((k, np.array([pos[joint[i][k]] for i in mine]), prior.log[mine], W, None, obj))
        self.linear = []                             # (epoch, matrix): rows that are linear in the parameters
        for prior, scale, joint, reference in self.strengths:
            own = np.array([j[0] != n for n, j in zip(prior.names, joint)])
            obj = np.array([pos[f"object.{n}"] if o else pos[j[0]] for n, o, j in zip(prior.names, own, joint)])
            m = len(obj)
            M = np.zeros((m, len(joint_names)))
            M[np.arange(m), obj] = 1.0
            M[:, pos[reference]] -= prior.mean
            self.linear.append((0, np.linalg.inv(np.linalg.cholesky(prior.cov)) @ M / scale))
            mine = np.nonzero(own)[0]
            for k in range(n_epochs if mine.size else 0):
                M = np.zeros((mine.size, len(joint_names)))
                M[np.arange(mine.size), [pos[joint[i][k]] for i in mine]] = 1.0
                M[np.arange(mine.size), obj[mine]] = -1.0
                self.linear.append((k, M / (self.strength_scatter * scale * prior.sigma[mine, None])))
        self.linear = [(k, M, np.asarray((T.T @ M.T).T)) for k, M in self.linear]
        if self.calibration:
            scales, sigma = self.calibration
            W, common = np.array([[np.log(10) / sigma]]), np.array([pos["reference.calibration"]])
            self.items.append((0, common, np.array([False]), W, np.zeros(1), None))
            for k in range(1, n_epochs):             # epoch 0 is the reference: its scale is 1
                self.items.append((k, np.array([pos[scales[k]]]), np.array([True]), W, None, common))

    def start(self, full):
        """Object values: the median of the epochs."""
        for prior, own, joint in self.blocks:
            for n, o, lg, j in zip(prior.names, own, prior.log, joint):
                if o:
                    v = full[[self._index[q] for q in j]]
                    full[self._index[f"object.{n}"]] = np.median(np.log10(np.maximum(v, 1e-6)) if lg else v)
        for prior, _, joint, _ in self.strengths:
            for n, j in zip(prior.names, joint):
                if j[0] != n:
                    full[self._index[f"object.{n}"]] = np.median(full[[self._index[q] for q in j]])

    def rows(self, full, weight=1.0):
        """Per epoch: (residuals, free indices, Jacobian), multiplied by ``weight``."""
        out = []
        for k, idx, log, W, mean, obj in self.items:
            v = np.where(log, np.maximum(full[idx], 1e-6), full[idx])
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.where(log, np.log10(v), v)
                du = np.where(log, 1 / (v * np.log(10)), 1.0)
            J = self.T[idx].multiply(du[:, None]).tocsr()
            if obj is None:
                r = u - mean
            else:
                r, J = u - full[obj], (J - self.T[obj]).tocsr()
            cols = np.unique(J.indices)
            out.append((k, weight * (W @ r), cols, weight * (W @ J[:, cols].toarray())))
        for k, M, J in self.linear:
            cols = np.nonzero(np.any(J != 0, axis=0))[0]
            out.append((k, weight * (M @ full), cols, weight * J[:, cols]))
        return out
