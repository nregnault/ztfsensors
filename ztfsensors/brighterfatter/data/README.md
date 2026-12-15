# Brighter-fatter kernels

Boundary-shift tables of the ZTF CCDs: `.npy` record arrays with columns
`i, j, aN, aS, aE, aW` (and fit diagnostics), as written by `tools/fit_cov.py`
of https://gitlab.in2p3.fr/astier/bfptc (electrostatic fit of flat-field
covariances, Astier & Regnault 2023, arXiv:2301.03274). `i` is the serial
direction, `j` the parallel direction; shifts in pixel / e-.

Looked up by `find_bf_kernel_file(band, ccdid, qid)`, in this order:
`bf_<band>_ccdXX_qY.npy`, `bf_<band>_ccdXX.npy`, `bf_<band>.npy`
(`<band>` in zg, zr, zi).

Bundled: `bf_zg.npy`, `bf_zr.npy`, `bf_zi.npy` = `avalues_{g,r,i}.npy` of the
release `ztf_bf_nonlin_nolow_ser4lo_all_tfree` (2026-12-15, see
`release.json`): fit of the lab PTC of 2023-07-14/15, mean over the quadrants
of all the CCDs but 6, 9 and 13, thickness fitted; the same correction for all
the CCDs.
