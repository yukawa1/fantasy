******
Priors
******

A fit normally knows only the limits of each parameter. On a noisy spectrum that is not enough: widths and
shifts drift to their limits. A prior adds what is known beforehand.

One parameter at a time::

    model = fa.presets.hbeta()
    model.set_prior("broad.fwhm", 4000, 0.2, log=True)    # 4000 km/s, 0.2 dex
    model.set_prior("narrow.shift", 0, 100)               # 0 +- 100 km/s

Or learned from fits of other, well-measured objects with the same model::

    prior = fa.learn_prior(results)                       # a list of FitResults
    prior.save("hbeta_prior.json")
    model.add_prior(fa.load_prior("hbeta_prior.json"))

The fit minimises χ² plus the prior term. ``result.chi2`` is that of the data alone. All three kinds of errors
(covariance, Monte Carlo, MCMC) include the prior, and it is saved with the model. Amplitudes cannot have one; see
`Line strengths`_ below.

``result.prior_table()`` shows what the data added. ``from_data`` is the fraction of the prior variance that the
data removed: near 0 the value is that of the prior, not a measurement of this object.

A learned prior describes the sample it came from. An unusual object (double-peaked or very narrow lines) is
pulled towards that sample, so compare with a fit without the prior before you report it as ordinary.

Line strengths
==============

Amplitudes cannot have a prior of the kind above, but their strengths relative to the continuum can::

    strengths = fa.learn_strength_prior(results)          # the same bright fits
    model.add_prior(strengths)

Without it every line and FeII group may take any flux from zero upwards. On a noisy spectrum each one that is not
detected still takes a little, and twenty of them together take it from the continuum: at a signal-to-noise ratio of 4
the posterior of L5100 came out 26% too low.

Sampling
========

``errors="mcmc"`` samples the full posterior. For models with many lines and FeII groups there is a sampler that
integrates the amplitudes out::

    r = fa.fit(spec, model, errors="mcmc", mcmc={"sampler": "marginal"})
    r.mcmc_info["converged"]

It takes a few minutes per spectrum. If it has not converged, raise ``thin`` (default 20) and ``n_warmup`` (4000).

Sample a noisy spectrum only with a prior on the line strengths (see above).

Several epochs
==============

In ``fa.fit_epochs`` a prior acts once on the object, not once per epoch. A width or shift that is free in every
epoch gets an object value (``object.broad.fwhm`` in ``result.shared``, as log10 where the prior is), and the epochs
scatter around it with ``epoch_scatter`` times the width of the prior::

    me = fa.fit_epochs(spectra, model, epoch_scatter=0.3)

``epoch_scatter`` is an assumption, not a fitted number. A small value suppresses real changes of the line width
between epochs, so check that the variability you report does not depend on it.

A prior on line strengths works in the same way: it acts on the strengths of the object relative to the continuum of the
reference epoch, and the fluxes of the epochs scatter around them. They are not tied to the continuum of their own epoch.

``strength_scatter`` (default 0.6) sets how far they may scatter. This matters for reverberation, because the prior damps real
changes in noisy spectra. In simulated epochs of 24 noisy quasars with changes of up to 0.1 dex, about 90% of a change of the
Hbeta flux came back with the default and about 70% with 0.3; with 1 a line was lost in one epoch. The value was chosen on
these simulations, so test it on simulations of your own data where the size of the variations is the result.

A prior learned from a mixed sample pulls in the extremes: in the benchmark, fits with a prior on the strengths made the
broadest fifth of the quasars about 15% narrower in noisy spectra. Learn the prior from similar objects if you can.

Flux calibration
================

By default the flux scale of each epoch comes from the narrow lines alone. When they are weak, a scale can be wrong
by a factor of two, and every flux of that epoch with it. Give the accuracy of the flux calibration when it is known::

    me = fa.fit_epochs(spectra, model, calibration_sigma=0.06)    # each spectrum is calibrated to 6%

The narrow lines then only correct what they measure better than that.

``fa.robustness``, ``fa.profile_likelihood`` and ``fa.link_test`` refuse a model with priors.
