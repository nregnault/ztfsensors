# Brighter-fatter kernels

Boundary-shift tables of the ZTF CCDs: `.npy` record arrays with columns
`i, j, aN, aS, aE, aW` (and fit diagnostics), as written by `tools/fit_cov.py`
of https://gitlab.in2p3.fr/astier/bfptc (electrostatic fit of flat-field
covariances, Astier & Regnault 2023, arXiv:2301.03274). `i` is the serial
direction, `j` the parallel direction; shifts in pixel / e-.

One subdirectory per kernel release. Several releases are bundled during the
development, to compare them; once one is chosen, only it will be kept.
`DEFAULT_RELEASE` (ztfsensors.brighterfatter) is used when no kernel directory
is given; a release is selected by passing its name as `kernel_dir`.

In a release directory, kernels are looked up by
`find_bf_kernel_file(band, ccdid, qid)`, in this order:
`bf_<band>_ccdXX_qY.npy`, `bf_<band>_ccdXX.npy`, `bf_<band>.npy`
(`<band>` in zg, zr, zi). `release.json` describes the release.

Releases (`bf_z{g,r,i}.npy` = `avalues_{g,r,i}.npy` of the release, 2026-12-15,
fit of the lab PTC of 2023-07-14/15, mean over the quadrants of all the CCDs
but 6, 9 and 13, thickness fitted, the same correction for all the CCDs):

- `ztf_bf_nonlin_nolow_ser4lo_all_tfree` (default): PTC fit `nolow_ser4lo`.
- `ztf_bf_nonlin_mu10k_nfix_all_tfree`: PTC fit restricted to mu > 10 kADU,
  read-noise terms fixed from the unrestricted fit (a00 about 4 % smaller).
