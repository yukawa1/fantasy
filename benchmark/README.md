# Recovery benchmark

`recovery.py` fits 96 bright SDSS quasars, adds noise until the signal-to-noise ratio is 4 per pixel, and checks how
well the noisy fits give back the bright values. Run `download`, `bright`, `single`, `epochs` and `report` in turn.

`rms_ratio` compares each method with the first one (below 1 is better), with a 95% range from a bootstrap over quasars.
`within_1_sigma` should be 0.68. The epochs are noisy copies of one spectrum with a flux-calibration error of 6% each, so they test precision, not variability.

`variability` simulates epochs whose broad lines change width by up to 0.15 dex and flux by up to 0.1 dex, and reports how much of the change comes back
(`slope`, 1 is all). `sampling` counts how often the intervals of the posterior hold the bright value.

`repeat.py` does the comparison on real epochs of 12 SDSS-RM quasars, against the published Hβ light curves
(Grier et al. 2017). A second sample holds the 13 quasars
whose published Hβ flux varies most, for how much of a real change comes back.

`lags.py` measures the Hβ lags of 34 of these quasars from the fits, from a sum over the line and from the published light
curves, with the same photometry and the same methods, and compares them with the published lags. On these data the joint fit
does not give better lags than the sum. Profiles from the mean spectrum (`rm.hbeta_light_curve`) agree best with
the published light curves. The published values are no truth: they come from the same spectra.

`lag_simulation.py` has a truth. The line comes from clouds on orbits, each with its own velocity and delay, observed with the
epochs, noise and photometry of the real quasars. It compares a rigid line profile with one whose width may change.

`orbit_simulation.py` tests the prototype `fantasy_agn/orbits.py`, which fits all spectra at once with orbiting gas, on gas like and
unlike that of the model.

`population_simulation.py` simulates samples of quasars on a known size-luminosity relation, from spectra on, and checks that
`fantasy_agn.population.fit_size_luminosity` gives back the relation and its scatter. It compares the fit of all quasars with fits of
only those with a clear lag. Run `download`, then `simulate NAME quasars` for each entry of `RUNS`, then `report`.
The fit learns how strongly the lines respond from the whole sample. Without that, a true scatter of 0.4 dex came back as 0.37; with it,
as 0.40. Quasars whose line does not follow the continuum need `stray=True`: 20% of them raise a scatter of 0.25 to 0.38 without it.
Sizes come out about 0.06 dex (15%) too large with four seasons.
