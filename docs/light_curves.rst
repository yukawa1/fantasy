Light curves and lags of Hbeta
==============================

Two functions go from repeat spectra to a lag without modelling each spectrum::

    curve = fa.rm.hbeta_light_curve(spectra)       # rest-frame spectra of one object, at least 3
    curve[["mjd", "flux", "flux_err", "width", "scale"]]

    lag = fa.rm.response_lag((curve.mjd, curve.flux, curve.flux_err), (t, f, e))
    lag["tau_cen"], lag["tau_err_lo"], lag["tau_err_hi"]           # days, observed frame

The light curve
---------------

The mean spectrum gives the profiles of [OIII] and broad Hbeta. The narrow lines come from gas so extended that they do not
change within a campaign, so [OIII] gives the flux scale of each epoch. Broad Hbeta may change its flux and its width,
because its gas responds at different delays. In 34 SDSS-RM quasars the line gets narrower when the g and i photometry
brightens (width proportional to flux to the power -0.09, 95% range -0.14 to -0.04).

``width_scatter=0`` keeps the profile rigid. On 306 simulated quasars the lags were equally good either way.

Use ``fa.fit_epochs`` for widths, blended lines and profiles, or when [OIII] is weak or partly outside the slit.

The lag
-------

The broad-line region is not at one distance, so the line responds over a range of delays. ``response_lag`` averages the
continuum over a broad distribution of delays and gives the mean delay. ``gp_lag`` assumes a single delay: on simulated
quasars with the cadence and noise of SDSS-RM its 68% intervals held the true mean delay in about 15% of the cases, those of
``response_lag`` in 77%. Part of this is a matter of definition: a single delay lies nearer the peak of the response, about a third
below the mean.

Honest errors are large: with 30 epochs in one season the typical error was 60% of the lag. The result also depends on the
prior where the data say little, so look at ``lag["prob"]``, and do not trust a lag that is not small against the campaign.
