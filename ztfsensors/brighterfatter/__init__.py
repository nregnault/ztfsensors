"""Brighter-fatter (BF) correction of CCD images.

Usage (ztfimg.RawQuadrant.get_data(corr_bf=True) does this)::

    from ztfsensors import brighterfatter as bf

    kernels = bf.get_bf_kernels("zg", ccdid, qid)  # bundled kernels
    corrected = bf.bf_correct_image(image_adu_read_order, kernels, gain=gain)

Port of ``py/bf_corr.py`` of https://gitlab.in2p3.fr/astier/bfptc (P. Astier),
which implements the correction of Astier & Regnault (2023),
https://arxiv.org/abs/2301.03274.

The input is the result of an electrostatic fit to flat-field covariances
(``tools/fit_cov.py`` of bfptc): a table of the boundary shifts of a pixel
caused by one electron sitting in pixel (i, j), with columns
``i, j, aN, aS, aE, aW`` (``i`` along the serial direction, ``j`` along the
parallel direction, i, j >= 0).

The correction:

- needs an image in **electrons**, of the charge actually collected in the
  pixels, i.e. after overscan subtraction, non-linearity and any correction of
  the read-out chain (e.g. the pocket effect), and before flat-fielding (the
  flat does not change the charges that displace the pixel boundaries);
- needs the image oriented with the parallel direction along axis 0 and the
  serial direction along axis 1, in the read-out orientation of the amplifier
  the boundary shifts were measured with (for ZTF: the "read" ordering of
  ztfimg, first pixel read at (0, 0));
- is insensitive, to first order, to a constant offset of the image (e.g. a
  residual bias), since the kernels sum to zero.

Differences with the reference code: numpy/scipy FFTs instead of pyfftw (the
image transform is computed once for both kernels), no print, float64
throughout. The results agree to numerical precision (see tests/brighterfatter).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy import fft

__all__ = [
    "available_releases",
    "resolve_kernel_dir",
    "get_bf_kernels",
    "find_bf_kernel_file",
    "BFKernels",
    "bf_delta_image",
    "bf_correct_image",
]


class BFKernels:
    """Boundary-shift kernels of the brighter-fatter correction.

    Attributes
    ----------
    kN, kE : 2d-array
        Kernels (indexed [parallel, serial]) giving, convolved with an image
        in electrons, the shift (in pixel units) of the boundary between a
        pixel and its next neighbour along axis 0 (kN) and axis 1 (kE).
    """

    def __init__(self, kN, kE):
        self.kN = np.asarray(kN, dtype="float64")
        self.kE = np.asarray(kE, dtype="float64")
        if self.kN.shape != self.kE.shape or self.kN.ndim != 2:
            raise ValueError("kN and kE must be 2d arrays of the same shape")

    @classmethod
    def from_table(cls, i, j, aN, aS, aE, aW):
        """Build the kernels from the boundary-shift table of bfptc.

        Same construction as ``BFCorr.__init__`` of bfptc: symmetrise the
        single quadrant (i, j >= 0) into 4, enforce the sum rule on the edges,
        normalise by 1/4 (Guyonnet et al. 2015) and transpose to
        [parallel, serial] indexing.
        """
        i = np.asarray(i, dtype=int)
        j = np.asarray(j, dtype=int)
        if (i < 0).any() or (j < 0).any():
            raise ValueError("the table must contain i, j >= 0 only")
        r = int(max(i.max(), j.max()))
        kN = np.zeros((2 * r + 1, 2 * r + 1))
        kE = np.zeros_like(kN)
        # i: serial, j: parallel (transposed at the end)
        kN[r + i, r + j] = aN
        kN[r - i, r + j] = aN
        kN[r + i, r - j] = aS
        kN[r - i, r - j] = aS
        kE[r + i, r + j] = aE
        kE[r + i, r - j] = aE
        kE[r - i, r + j] = aW
        kE[r - i, r - j] = aW
        # tweak the edges so that the sum rule applies.
        kN[:, 0] = -kN[:, -1]
        kE[0, :] = -kE[-1, :]
        # Guyonnet et al. (2015) normalisation, as in bfptc.
        kN *= 0.25
        kE *= 0.25
        return cls(kN.T, kE.T)

    @classmethod
    def from_file(cls, filename):
        """Read a bfptc boundary-shift table (``.npy`` record array, as
        written by ``fit_cov.py``, or any table with columns
        i, j, aN, aS, aE, aW readable by numpy)."""
        filename = os.fspath(filename)
        if filename.endswith(".npy"):
            t = np.load(filename, allow_pickle=False)
        else:
            t = np.genfromtxt(filename, names=True)
        return cls.from_table(t["i"], t["j"], t["aN"], t["aS"], t["aE"], t["aW"])

    @property
    def range(self):
        """Half size of the kernels (pixels)."""
        return self.kN.shape[0] // 2

    @property
    def sums(self):
        """Sums of kN and kE (≈ 0 by the sum rule)."""
        return self.kN.sum(), self.kE.sum()


def _convolve_same(im, kernels, workers=None):
    """Linear (zero-padded) convolution of im with each kernel, trimmed to the
    shape of im with the "same" policy of scipy.signal.fftconvolve. The image
    is transformed once."""
    kshape = kernels[0].shape
    shape = [fft.next_fast_len(n + k - 1, real=True) for n, k in zip(im.shape, kshape)]
    tim = fft.rfftn(im, s=shape, workers=workers)
    oy, ox = kshape[0] // 2, kshape[1] // 2
    out = []
    for kern in kernels:
        conv = fft.irfftn(tim * fft.rfftn(kern, s=shape, workers=workers), s=shape,
                          workers=workers)
        out.append(conv[oy : oy + im.shape[0], ox : ox + im.shape[1]])
    return out


def bf_delta_image(im, kernels: BFKernels, workers=None):
    """Charge moved by the brighter-fatter effect.

    Parameters
    ----------
    im : 2d-array
        Image in electrons, [parallel, serial] (see module doc).
    kernels : BFKernels
    workers : int, optional
        Number of threads of scipy.fft.

    Returns
    -------
    2d-array (float64)
        delta, in electrons, to be *subtracted* from im to undo the effect.
        delta.sum() ≈ 0 (charge conservation).
    """
    im = np.asarray(im, dtype="float64")
    shift_n, shift_e = _convolve_same(im, [kernels.kN, kernels.kE], workers=workers)
    delta = np.zeros_like(im)

    # boundaries between rows y and y+1 (axis 0, parallel direction)
    boundary_charge = np.zeros_like(im)
    boundary_charge[:-1, :] = im[1:, :] + im[:-1, :]
    dq = boundary_charge * shift_n
    delta += dq
    delta[1:, :] -= dq[:-1, :]

    # boundaries between columns x and x+1 (axis 1, serial direction)
    boundary_charge = np.zeros_like(im)
    boundary_charge[:, :-1] = im[:, 1:] + im[:, :-1]
    dq = boundary_charge * shift_e
    delta += dq
    delta[:, 1:] -= dq[:, :-1]
    return delta


def bf_correct_image(im, kernels: BFKernels, gain=1.0, workers=None):
    """Correct an image for the brighter-fatter effect.

    Parameters
    ----------
    im : 2d-array
        Image, [parallel, serial], in ADU (or electrons with gain=1).
        NaN pixels are treated as 0 for the convolution and stay NaN.
    kernels : BFKernels
    gain : float
        Gain in e-/ADU, used to convert im to electrons and back.

    Returns
    -------
    2d-array
        Corrected image, same unit and dtype as im.
    """
    dtype = im.dtype if np.issubdtype(im.dtype, np.floating) else np.float64
    im_e = np.asarray(im, dtype="float64") * gain
    nan = np.isnan(im_e)
    if nan.any():
        im_e = np.where(nan, 0.0, im_e)
    delta = bf_delta_image(im_e, kernels, workers=workers)
    out = (im_e - delta) / gain
    if nan.any():
        out[nan] = np.nan
    return out.astype(dtype, copy=False)


# ------------------------------------------------------------------ #
#  ZTF kernels                                                        #
# ------------------------------------------------------------------ #
DATA_DIR = Path(__file__).parent / "data"
"""Directory of the kernel releases bundled with ztfsensors, one subdirectory per
release (development: several releases are compared before choosing one)."""

DEFAULT_RELEASE = "ztf_bf_nonlin_nolow_ser4lo_all_tfree"
"""Release used when no kernel directory is given."""

KERNEL_DIR = DATA_DIR / DEFAULT_RELEASE
"""Directory of the default kernels (default of get_bf_kernels)."""


def available_releases():
    """Names of the kernel releases bundled with ztfsensors."""
    return sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir() and p.name[0] != "_")


def resolve_kernel_dir(kernel_dir=None):
    """Directory of the kernels: KERNEL_DIR if None, the bundled release of that
    name if kernel_dir is a release name (see available_releases), else the
    directory kernel_dir itself."""
    if kernel_dir is None:
        return KERNEL_DIR
    name = str(kernel_dir)
    if "/" not in name and (DATA_DIR / name).is_dir():
        return DATA_DIR / name
    return Path(kernel_dir)

# looked up in this order in the kernel directory: per quadrant, per CCD, per band
BF_KERNEL_FILENAMES = (
    "bf_{band}_ccd{ccdid:02d}_q{qid}.npy",
    "bf_{band}_ccd{ccdid:02d}.npy",
    "bf_{band}.npy",
)

_BANDS = {"g": "zg", "r": "zr", "i": "zi"}


def _ztf_band(band):
    """'zg', 'g', 'ZTF_g'... -> 'zg'."""
    b = str(band).strip().lower()
    for prefix in ("ztf_", "z"):
        if b.startswith(prefix) and b[len(prefix) :] in _BANDS:
            return _BANDS[b[len(prefix) :]]
    if b in _BANDS:
        return _BANDS[b]
    raise ValueError(f"unknown ZTF band {band!r} (expected zg, zr or zi)")


def find_bf_kernel_file(band, ccdid=None, qid=None, kernel_dir=None):
    """Path of the BF boundary-shift table of a ZTF band (and quadrant).

    The shifts depend on the band (photons convert at a band-dependent depth in
    the silicon). kernel_dir is a directory or the name of a bundled release
    (see resolve_kernel_dir), by default the default release (KERNEL_DIR). A
    file per quadrant (bf_zg_ccdXX_qY.npy) wins over a file per
    CCD (bf_zg_ccdXX.npy), which wins over the file of the band (bf_zg.npy).
    """
    kernel_dir = resolve_kernel_dir(kernel_dir)
    band = _ztf_band(band)
    for pattern in BF_KERNEL_FILENAMES:
        if ("{ccdid" in pattern and ccdid is None) or ("{qid" in pattern and qid is None):
            continue
        name = pattern.format(
            band=band,
            ccdid=0 if ccdid is None else int(ccdid),
            qid=0 if qid is None else int(qid),
        )
        path = kernel_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"no BF kernel for band={band} ccdid={ccdid} qid={qid} in {kernel_dir} "
        f"(looked for {BF_KERNEL_FILENAMES})"
    )


_KERNEL_CACHE = {}


def get_bf_kernels(band, ccdid=None, qid=None, kernel_dir=None):
    """BFKernels of a ZTF band (and quadrant), cached per file."""
    path = find_bf_kernel_file(band, ccdid, qid, kernel_dir=kernel_dir).resolve()
    if path not in _KERNEL_CACHE:
        _KERNEL_CACHE[path] = BFKernels.from_file(path)
    return _KERNEL_CACHE[path]
