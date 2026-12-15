# Brighter-fatter kernels

Boundary-shift tables of the ZTF CCDs, one `.npy` record array per CCD
(`bf_ccdXX.npy`) or per quadrant (`bf_ccdXX_qY.npy`), with columns
`i, j, aN, aS, aE, aW` as written by `tools/fit_cov.py` of
https://gitlab.in2p3.fr/astier/bfptc (electrostatic fit of flat-field
covariances). `i` is the serial direction, `j` the parallel direction.

Not produced yet.
