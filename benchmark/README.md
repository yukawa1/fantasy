# Recovery benchmark

`recovery.py` fits 96 bright SDSS quasars, adds noise until the signal-to-noise ratio is 4 per pixel, and checks how
well the noisy fits give back the bright values. Run `download`, `bright`, `single`, `epochs` and `report` in turn.

`rms_ratio` compares each method with the first one (below 1 is better), with a 95% range from a bootstrap over quasars.
`within_1_sigma` should be 0.68. The epochs are noisy copies of one spectrum with a flux-calibration error of 6% each, so they test precision, not variability.
