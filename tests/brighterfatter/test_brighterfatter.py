import numpy as np
import pytest

import ztfsensors.brighterfatter as bf
from scipy.signal import fftconvolve

from ztfsensors.brighterfatter import (
    BFKernels,
    bf_correct_image,
    bf_delta_image,
    find_bf_kernel_file,
    get_bf_kernels,
)

R = 4


def make_table(seed=0, r=R):
    """A bfptc-like boundary-shift table, decreasing with distance, with
    asymmetric N/S and E/W values so that orientation errors show up."""
    rng = np.random.default_rng(seed)
    i, j = np.meshgrid(np.arange(r + 1), np.arange(r + 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    d2 = (i + 0.5) ** 2 + j**2 + 0.3
    base = -1e-7 / d2
    t = np.recarray(
        i.size,
        dtype=[(k, "f8") if k[0] == "a" else (k, "i4") for k in ("i", "j", "aN", "aW", "aS", "aE")],
    )
    t.i, t.j = i, j
    t.aN = base * (1 + 0.2 * rng.random(i.size))
    t.aS = base * (1 + 0.2 * rng.random(i.size))
    t.aE = base * (1 + 0.2 * rng.random(i.size))
    t.aW = base * (1 + 0.2 * rng.random(i.size))
    return t


def reference_kernels(n):
    """Kernel construction of bfptc py/bf_corr.py BFCorr.__init__ (verbatim
    logic, print removed)."""
    r = np.max(n.i)
    kN = np.zeros((2 * r + 1, 2 * r + 1))
    kE = np.zeros_like(kN)
    kN[r + n.i, r + n.j] = n.aN
    kN[r - n.i, r + n.j] = n.aN
    kN[r + n.i, r - n.j] = n.aS
    kN[r - n.i, r - n.j] = n.aS
    kE[r + n.i, r + n.j] = n.aE
    kE[r + n.i, r - n.j] = n.aE
    kE[r - n.i, r + n.j] = n.aW
    kE[r - n.i, r - n.j] = n.aW
    kN[:, 0] = -kN[:, -1]
    kE[0, :] = -kE[-1, :]
    kN *= 0.25
    kE *= 0.25
    return kN.T, kE.T


def reference_delta(im, kN, kE):
    """BFCorr.DeltaImageFFT of bfptc, with scipy's fftconvolve(mode='same')
    in place of the pyfftw convolution (same 'same' policy)."""
    im = im.astype("float64")
    convs = [fftconvolve(im, kN, mode="same"), fftconvolve(im, kE, mode="same")]
    delta = np.zeros_like(im)
    boundary_charge = np.zeros_like(im)
    boundary_charge[:-1, :] = im[1:, :] + im[:-1, :]
    dq = boundary_charge * convs[0]
    delta += dq
    delta[1:, :] -= dq[:-1, :]
    boundary_charge = np.zeros_like(im)
    boundary_charge[:, :-1] = im[:, 1:] + im[:, :-1]
    dq = boundary_charge * convs[1]
    delta += dq
    delta[:, 1:] -= dq[:, :-1]
    return delta


def star_image(shape=(64, 80), flux=2e6, sigma=1.5, sky=500.0, pos=(30.3, 41.7)):
    y, x = np.indices(shape)
    g = np.exp(-((y - pos[0]) ** 2 + (x - pos[1]) ** 2) / (2 * sigma**2))
    return sky + flux * g / g.sum()


@pytest.fixture
def kernels():
    return BFKernels.from_table(**{k: getattr(make_table(), k) for k in ("i", "j", "aN", "aS", "aE", "aW")})


def test_kernels_match_reference(kernels):
    kN, kE = reference_kernels(make_table())
    np.testing.assert_array_equal(kernels.kN, kN)
    np.testing.assert_array_equal(kernels.kE, kE)
    assert kernels.range == R


def test_kernel_file_roundtrip(tmp_path, kernels):
    path = tmp_path / "bf_ccd09.npy"
    np.save(path, make_table())
    k = BFKernels.from_file(path)
    np.testing.assert_array_equal(k.kN, kernels.kN)
    np.testing.assert_array_equal(k.kE, kernels.kE)


def test_delta_matches_reference(kernels):
    rng = np.random.default_rng(1)
    im = star_image() + rng.normal(0, 30, (64, 80))
    ref = reference_delta(im, kernels.kN, kernels.kE)
    delta = bf_delta_image(im, kernels)
    np.testing.assert_allclose(delta, ref, rtol=0, atol=1e-9 * np.abs(ref).max())


def test_charge_conservation(kernels):
    delta = bf_delta_image(star_image(), kernels)
    assert abs(delta.sum()) < 1e-9 * np.abs(delta).sum()


def test_quadratic_in_flux(kernels):
    im = star_image()
    np.testing.assert_allclose(
        bf_delta_image(3 * im, kernels), 9 * bf_delta_image(im, kernels), rtol=1e-9, atol=1e-12
    )


def test_uniform_image_interior_unchanged(kernels):
    """Sum rule: a flat image is not changed away from the edges."""
    im = np.full((40, 50), 1e4)
    delta = bf_delta_image(im, kernels)
    inner = delta[2 * R : -2 * R, 2 * R : -2 * R]
    assert np.abs(inner).max() < 1e-9 * 1e4


def test_correct_image_gain_and_nan(kernels):
    gain = 6.2
    im_adu = star_image() / gain
    im_adu = im_adu.astype("float32")
    corr = bf_correct_image(im_adu, kernels, gain=gain)
    assert corr.dtype == np.float32
    expected = (im_adu * gain - bf_delta_image(im_adu.astype("f8") * gain, kernels)) / gain
    np.testing.assert_allclose(corr, expected, rtol=1e-6)
    # NaN pixels stay NaN, others finite
    im_adu[5, 5] = np.nan
    corr = bf_correct_image(im_adu, kernels, gain=gain)
    assert np.isnan(corr[5, 5]) and np.isfinite(np.delete(corr.ravel(), 5 * 80 + 5)).all()


def test_find_kernel_file(tmp_path, monkeypatch):
    np.save(tmp_path / "bf_zg.npy", make_table())
    np.save(tmp_path / "bf_zg_ccd09.npy", make_table(seed=2))
    np.save(tmp_path / "bf_zg_ccd09_q2.npy", make_table(seed=3))
    find = find_bf_kernel_file
    assert find("zg", kernel_dir=tmp_path).name == "bf_zg.npy"
    assert find("g", 1, 1, kernel_dir=tmp_path).name == "bf_zg.npy"
    assert find("ZTF_g", 9, 1, kernel_dir=tmp_path).name == "bf_zg_ccd09.npy"
    assert find("zg", 9, 2, kernel_dir=str(tmp_path)).name == "bf_zg_ccd09_q2.npy"
    assert find("zg", 9, kernel_dir=tmp_path).name == "bf_zg_ccd09.npy"
    assert isinstance(get_bf_kernels("zg", 9, 3, kernel_dir=tmp_path), BFKernels)
    with pytest.raises(FileNotFoundError):
        find("zr", 9, 1, kernel_dir=tmp_path)
    with pytest.raises(ValueError):
        find("zu", kernel_dir=tmp_path)
    # default: the bundled kernels
    monkeypatch.setattr(bf, "KERNEL_DIR", tmp_path)
    assert find("zg", 9, 1).name == "bf_zg_ccd09.npy"


def test_releases(tmp_path):
    releases = bf.available_releases()
    assert bf.DEFAULT_RELEASE in releases and len(releases) >= 2
    assert bf.KERNEL_DIR == bf.DATA_DIR / bf.DEFAULT_RELEASE
    assert bf.resolve_kernel_dir() == bf.KERNEL_DIR
    for name in releases:
        assert bf.resolve_kernel_dir(name) == bf.DATA_DIR / name
        assert find_bf_kernel_file("zr", 9, 1, kernel_dir=name).parent.name == name
    # a directory is used as is
    assert bf.resolve_kernel_dir(tmp_path) == tmp_path
    assert bf.resolve_kernel_dir(str(tmp_path)) == tmp_path
    # releases differ
    a, b = (get_bf_kernels("zg", kernel_dir=n) for n in releases[:2])
    assert not np.allclose(a.kN, b.kN, rtol=1e-3, atol=0)


@pytest.mark.parametrize("band", ["zg", "zr", "zi"])
@pytest.mark.parametrize("release", bf.available_releases())
def test_bundled_kernels(band, release):
    """The bundled kernels (the same for all the CCDs) load, follow the sum
    rule, and their central term matches the release a00."""
    import json

    path = find_bf_kernel_file(band, 9, 1, kernel_dir=release)
    assert path.parent == bf.DATA_DIR / release and path.name == f"bf_{band}.npy"
    k = get_bf_kernels(band, 9, 1, kernel_dir=release)
    assert k.range == 12
    # the sum rule holds to the release precision (|sum / a00| ~ 2e-3)
    t = np.load(path)
    meta = json.loads((path.parent / "release.json").read_text())
    assert meta["name"] == release
    a00 = meta["bands"][band[1]]["a00_model"]
    assert t["ath"][(t["i"] == 0) & (t["j"] == 0)][0] == pytest.approx(a00)
    for s in k.sums:
        assert abs(s) < 1e-2 * abs(a00)
