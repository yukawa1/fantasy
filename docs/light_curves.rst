Light curves for reverberation
==============================

For the lag of Hbeta the flux matters, not the profile. ``fa.rm.hbeta_light_curve`` measures it without modelling each spectrum::

    curve = fa.rm.hbeta_light_curve(spectra)       # rest-frame spectra of one object, at least 3
    curve[["mjd", "flux", "flux_err", "scale"]]

    lag = fa.rm.gp_lag((curve.mjd, curve.flux, curve.flux_err), (t, f, e), lag_range=(-100, 100))

The mean spectrum gives the profiles of Hbeta and [OIII]. Each epoch is fitted with these two profiles and a straight
continuum; [OIII] gives its flux scale (``scale``). Because the spectra are calibrated to about 5% already, [OIII] corrects
only what it measures better than that; change this with ``calibration_sigma``.

On 34 SDSS-RM quasars with 30 epochs each, the scatter around the published light curves (Grier et al. 2017) is about 3%,
against 9% for a sum over the line and 6% for ``fa.fit_epochs``. The published curves use the same spectra, so this is
agreement, not an independent accuracy.

Use ``fa.fit_epochs`` instead when

* you need widths, profiles or blended lines: here Hbeta keeps its shape, and only its strength changes;
* [OIII] is weak, or partly outside the slit so that its flux changes with the seeing.

Fe II and He II under Hbeta that vary differently from the line end up in its flux.
