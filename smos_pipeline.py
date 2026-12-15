"""
SMOS RFI-mitigation evaluation toolkit.

What this module provides
-------------------------
1. Data loading      : load_dataset(), load_geometry(), tensor_to_visibility()
2. Image inversion   : visibility_to_bt()   (69x69 visibility matrix -> brightness temperature map)
3. Metrics           : rmse_affov(), ssim_affov()   (computed only in the alias-free field of view)
4. Visualization     : plot_bt_comparison()

Conventions
-----------
* A visibility matrix is a 69x69 complex, Hermitian numpy array (one row/column per MIRAS receiver).
* visibility_to_bt() returns the brightness-temperature (BT) map *relative to the NIR temperature*
  (in Kelvin). The absolute BT shown in the figures is  BT + NIR.
* All metrics are computed on the relative BT (without NIR), inside the AF-FOV only.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "Data")
DATASET_PATH = os.path.join(DATA_DIR, "SMOS_Evaluation_Datasets.pt")
GEOMETRY_PATH = os.path.join(DATA_DIR, "smos_geometry.npz")

N_ANT = 69  # number of MIRAS receivers per polarization


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_dataset(path=DATASET_PATH):
    """Load the evaluation dataset: a list of dicts with keys
    ID, NIR, RFI_Num, RFI_Intensity, RFI_Mode, D_tensor, D_original_tensor.
    D_tensor          : (2, 69, 69) float tensor, RFI-contaminated visibilities (real, imag)
    D_original_tensor : (2, 69, 69) float tensor, RFI-free (reference) visibilities (real, imag)
    """
    return torch.load(path, map_location="cpu", weights_only=False)


def load_geometry(path=GEOMETRY_PATH):
    """Load the instrument / imaging geometry.

    Keys
    ----
    F                : (n_pix, 2790) complex64, DFT matrix from non-redundant visibilities to pixels
    xi, eta          : (n_pix,) director-cosine coordinates of each pixel
    affov_mask       : (n_pix,) bool, True for pixels in the alias-free field of view (AF-FOV)
    uv_inverse_index : (4692,) int, maps each redundant baseline to its non-redundant (u, v) point
    uv_counts        : (2790,) float, redundancy (number of baselines) of each non-redundant point
    """
    g = np.load(path)
    return {k: g[k] for k in g.files}


def tensor_to_visibility(t):
    """(2, 69, 69) real/imag tensor -> (69, 69) complex128 visibility matrix."""
    t = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    return t[0].astype(np.float64) + 1j * t[1].astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Visibility -> brightness temperature (no window / no apodization)
# ---------------------------------------------------------------------------
def visibility_to_bt(V, geom):
    """Invert a 69x69 visibility matrix into a brightness-temperature map.

    Steps
    -----
    1. Take the upper triangle of V (one visibility per baseline, 2346 values).
    2. Add the conjugate baselines (V(-u,-v) = conj V(u,v)) -> 4692 values.
    3. Average redundant baselines that share the same (u, v) point -> 2790 values.
    4. Apply the DFT matrix F: BT = Re(F @ v).

    Parameters
    ----------
    V    : (69, 69) complex array
    geom : dict from load_geometry()

    Returns
    -------
    bt : (n_pix,) float64, BT relative to NIR (Kelvin). Absolute BT = bt + NIR.
    """
    V = np.asarray(V)
    if V.shape != (N_ANT, N_ANT):
        raise ValueError(f"visibility matrix must be {N_ANT}x{N_ANT}, got {V.shape}")
    r, c = np.triu_indices(N_ANT, k=1)
    v = V[r, c]
    re = np.concatenate([v.real, v.real])
    im = np.concatenate([-v.imag, v.imag])  # first half: conjugate baselines
    inv, counts = geom["uv_inverse_index"], geom["uv_counts"]
    n = counts.size
    vis = (np.bincount(inv, weights=re, minlength=n) + 1j * np.bincount(inv, weights=im, minlength=n)) / counts
    return (geom["F"] @ vis.astype(np.complex64)).real.astype(np.float64)


# ---------------------------------------------------------------------------
# 3. Metrics inside the alias-free field of view
# ---------------------------------------------------------------------------
def rmse_affov(bt_ref, bt_test, affov_mask):
    """Root-mean-square error (Kelvin) between two BT maps inside the AF-FOV."""
    d = bt_ref[affov_mask] - bt_test[affov_mask]
    return float(np.sqrt(np.mean(d ** 2)))


def ssim_affov(bt_ref, bt_test, affov_mask, data_range=None):
    """Structural similarity between two BT maps inside the AF-FOV.

    The pixels lie on a hexagonal grid, so a sliding window is not used: the SSIM formula is
    evaluated once over all AF-FOV pixels (global, single-window SSIM).
    data_range defaults to (max - min) of the reference inside the AF-FOV.
    """
    x = bt_ref[affov_mask]
    y = bt_test[affov_mask]
    L = (x.max() - x.min()) if data_range is None else data_range
    if L == 0:
        return 1.0 if np.allclose(x, y) else 0.0
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mx, my = x.mean(), y.mean()
    vx, vy = np.mean((x - mx) ** 2), np.mean((y - my) ** 2)
    cxy = np.mean((x - mx) * (y - my))
    return float(((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2)))


# ---------------------------------------------------------------------------
# 4. Visualization
# ---------------------------------------------------------------------------
def _hexagons(xi, eta):
    """Hexagon vertices for every pixel (same cell size as the original SMOS figures)."""
    fov_min_space = 2 / np.sqrt(3) / (3 * 21) / 0.875
    r = fov_min_space / np.sqrt(3)
    ang = np.arange(0, 2 * np.pi, np.pi / 3)
    hx, hy = r * np.cos(ang) / 2, r * np.sin(ang) / 2
    return np.stack([np.stack([x + hx, y + hy], axis=-1) for x, y in zip(xi, eta)])


def _alias_circles(ax, eta_max):
    """Dashed unit circles centred on the 6 aliases: their envelope bounds the AF-FOV."""
    t = np.deg2rad(np.arange(0, 361))
    for th in np.deg2rad(np.arange(30, 361, 60)):
        cx, cy = 2 * eta_max * np.cos(th), 2 * eta_max * np.sin(th)
        ax.plot(cx + np.cos(t), cy + np.sin(t), "--k", lw=0.8)


def plot_bt_comparison(maps, geom, nir, save_path, title=None, clim=None):
    """Plot several BT maps side by side.

    maps : dict {panel title: bt (n_pix,)} -- relative BT; NIR is added for display.
    Pixels outside the AF-FOV are drawn faded; dashed circles mark the alias boundaries.
    The color scale is shared by all panels: `clim` if given, otherwise the range of the first map
    inside the AF-FOV. Strong RFI beyond the scale saturates instead of hiding the scene.
    """
    xi, eta, mask = geom["xi"], geom["eta"], geom["affov_mask"]
    verts = _hexagons(xi, eta)
    if clim is None:
        first = next(iter(maps.values())) + nir
        clim = (first[mask].min(), first[mask].max())

    fig, axes = plt.subplots(1, len(maps), figsize=(5.2 * len(maps), 4.6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (name, bt) in zip(axes, maps.items()):
        val = bt + nir
        for sel, alpha in ((~mask, 0.35), (mask, 1.0)):
            pc = PolyCollection(verts[sel], array=val[sel], cmap=cm.jet, edgecolors="none", alpha=alpha)
            pc.set_clim(*clim)
            ax.add_collection(pc)
            if alpha == 1.0:
                mappable = pc
        _alias_circles(ax, eta.max())
        ax.set_xlim(-0.3819172, 0.3819172)
        ax.set_ylim(-0.3325, 0.3325)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$\xi$")
        ax.set_ylabel(r"$\eta$")
        ax.set_title(name, fontsize=11)
    fig.colorbar(mappable, ax=axes, shrink=0.85, label="Brightness temperature (K)")
    if title:
        fig.suptitle(title)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path
