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
does not give better lags than the sum. Fixed line profiles (`rm.hbeta_light_curve`) give the least noisy light curves of the
three and more lags close to the published ones, but fewer than the published light curves do. The method was chosen on every
second quasar, so `report` also lists the others alone.
