"""
Circularity of a real colony image, computed the same way as in TCAMpy.

Pipeline:
    PNG -> grayscale -> segmentation (colony mask) -> clean-up (largest
    object, fill holes) -> optional resampling to the CA grid (1 cell = 10 um)
    -> binary matrix -> circularity C = 4*pi*A / P^2

The circularity function mirrors TModel.get_statistics():
    - holes are filled (binary_fill_holes)
    - contour = longest skimage.measure.find_contours(binary, level=0.5)
    - P = contour length * cell size, A = filled cell count * cell size^2
    - C > 1 is treated as invalid (NaN)

Usage:
    Spyder:   edit SETTINGS at the bottom and press F5
              (or: from image_circularity import analyze; res = analyze(...))
    Console:  python image_circularity.py colony.png --um-per-px 2.04 \\
                  --method manual --threshold 0.9 --close-radius 0 --debug
    python image_circularity.py colony.png --um-per-px 2.04 --crop 0 0 433 407

Use --crop to cut off scale bars, labels and other annotations that touch or
lie close to the colony (otherwise they can merge with it in the mask).

Without --um-per-px only the native-pixel circularity is reported (the
physical pixel size is needed to map the image onto the 10 um CA grid).

The same function can be applied to a simulation:
    from image_circularity import circularity
    C, A, P = circularity(M.cancer, cell_um=10)
"""

import argparse
import numpy as np
from scipy import ndimage as ndi
from skimage import io, color, filters, measure, morphology, transform, util


# -------------------------------------------------------------------------
def circularity(matrix, cell_um=10.0):
    """
    Circularity of the nonzero region of a 2D matrix (same as in TCAMpy).

    Parameters:
        matrix (np.array): 2D array, nonzero = tumor cell / colony pixel
        cell_um (float): physical size of one matrix element (um)

    Returns:
        tuple: (circularity, area in um2, perimeter in um)
    """
    filled = ndi.binary_fill_holes(np.asarray(matrix) > 0)
    if not filled.any():
        return np.nan, 0.0, 0.0

    # Zero padding guarantees a closed contour if the object touches the edge
    padded = np.pad(filled, 1).astype(float)
    contours = measure.find_contours(padded, level=0.5)
    contour = max(contours, key=len)

    closed = np.vstack([contour, contour[0]])
    seg = np.sqrt((np.diff(closed, axis=0) ** 2).sum(axis=1))
    P = seg.sum() * cell_um
    A = np.count_nonzero(filled) * cell_um ** 2

    C = 4 * np.pi * A / P ** 2 if P > 0 else np.nan
    if C > 1:           # same "remove false values" rule as in TCAMpy
        C = np.nan
    return C, A, P


# -------------------------------------------------------------------------
def load_gray(path):
    """Loads an image as float grayscale in [0, 1] (alpha composited on white)."""
    img = io.imread(path)
    if img.ndim == 3:
        img = util.img_as_float(img)
        if img.shape[2] == 4:
            alpha = img[..., 3:4]
            img = img[..., :3] * alpha + (1 - alpha)
        return color.rgb2gray(img[..., :3])
    return util.img_as_float(img)


# -------------------------------------------------------------------------
def largest_component(mask):
    """Keeps only the largest connected object (8-connectivity)."""
    labels, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, labels, index=np.arange(1, n + 1))
    return labels == (np.argmax(sizes) + 1)


# -------------------------------------------------------------------------
def segment(gray, method="bg", threshold=None, invert=False, close_radius=5):
    """
    Colony mask from a grayscale image.

    method:
        "bg"     - background = median of the image border; colony = pixels that
                   differ from it by more than a threshold (works for dark or
                   light colonies on a flat background). Default.
        "otsu"   - Otsu threshold; colony = darker side (use invert for lighter).
        "manual" - fixed threshold in [0, 1]; colony = darker side (or lighter
                   with invert).
    close_radius: closing radius (px) to bridge thin gaps, e.g. in annotated
                  outlines or at ragged borders.
    """
    if method == "bg":
        b = 5
        border = np.concatenate([gray[:b].ravel(), gray[-b:].ravel(),
                                 gray[:, :b].ravel(), gray[:, -b:].ravel()])
        bg, noise = np.median(border), border.std()
        t = threshold if threshold is not None else max(0.04, 5 * noise)
        mask = np.abs(gray - bg) > t
    else:
        t = filters.threshold_otsu(gray) if method == "otsu" else threshold
        if t is None:
            raise ValueError("--threshold is required for method 'manual'")
        mask = gray > t if invert else gray < t

    # Closing (padded so the image edge does not erode the object)
    r = close_radius
    pad = np.pad(mask, r + 1)
    pad = ndi.binary_closing(pad, structure=morphology.disk(r))
    mask = pad[r + 1:-(r + 1), r + 1:-(r + 1)]

    mask = largest_component(mask)
    return ndi.binary_fill_holes(mask), t


# -------------------------------------------------------------------------
def to_ca_grid(mask, um_per_px, cell_um=10.0):
    """
    Resamples the mask so that one matrix element = one CA cell (cell_um).
    Area-averaged downsampling, then majority (> 0.5) vote.
    """
    scale = um_per_px / cell_um       # < 1 when pixels are smaller than a cell
    small = transform.rescale(mask.astype(float), scale, order=1,
                              anti_aliasing=True, mode="constant")
    small = small > 0.5
    return ndi.binary_fill_holes(largest_component(small))


# -------------------------------------------------------------------------
def save_debug(path, gray, mask, out):
    """Overlay of the colony contour on the image (check the segmentation!)."""
    from matplotlib.figure import Figure   # no pyplot -> does not change Spyder's backend

    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ax.imshow(gray, cmap="gray")
    for c in measure.find_contours(np.pad(mask, 1).astype(float), 0.5):
        ax.plot(c[:, 1] - 1, c[:, 0] - 1, "r-", linewidth=1)
    ax.set_axis_off()
    fig.savefig(out, dpi=150, bbox_inches="tight")


# -------------------------------------------------------------------------
def analyze(path, um_per_px=None, cell_um=10.0, method="bg", threshold=None,
            invert=False, close_radius=5, debug=False, save_npy=False,
            crop=None):
    gray = load_gray(path)
    if crop:                      # (left, top, right, bottom) in pixels
        l, t_, r_, b_ = crop
        gray = gray[t_:b_, l:r_]
    mask, t = segment(gray, method, threshold, invert, close_radius)
    stem = path.rsplit(".", 1)[0]

    if debug:
        save_debug(path, gray, mask, stem + "_mask_overlay.png")

    results = {"threshold": t}

    # Native pixel resolution (needs a pixel size only for the units)
    C, A, P = circularity(mask, cell_um=um_per_px if um_per_px else 1.0)
    results.update({"C_native": C, "area_native_um2": A,
                    "perimeter_native_um": P, "native_shape": mask.shape,
                    "mask": mask})

    if um_per_px:
        grid = to_ca_grid(mask, um_per_px, cell_um)
        Cg, Ag, Pg = circularity(grid, cell_um=cell_um)
        results.update({"C_ca_grid": Cg, "area_um2": Ag, "perimeter_um": Pg,
                        "grid_shape": grid.shape, "grid": grid})
        if save_npy:
            np.save(stem + "_ca_matrix.npy", grid.astype(np.uint8))
        if debug:
            from matplotlib.image import imsave
            imsave(stem + "_ca_matrix.png", grid, cmap="gray")
    return results


# -------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    # ---- SETTINGS used when run from Spyder (F5) / without arguments -------
    SETTINGS = dict(
        image="hela_border.png",
        um_per_px=500 / 245,   # scale bar: 500 um = 245 px  ->  2.04 um/px
        cell_um=10.0,          # CA cell size in TCAMpy
        method="manual",       # fixed threshold: robust against the scale bar
        threshold=0.9,         # colony = pixels darker than this (white bg = 1)
        invert=False,
        close_radius=0,        # 0 = keep the finest border detail
        debug=True,            # save contour overlay + CA-grid image
        save_npy=True,
    )

    if len(sys.argv) == 1:
        cfg = SETTINGS
    else:
        ap = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
        ap.add_argument("image")
        ap.add_argument("--um-per-px", type=float, default=None,
                        help="physical size of one image pixel (um), from the scale bar")
        ap.add_argument("--cell-um", type=float, default=10.0,
                        help="size of one CA cell (um), TCAMpy uses 10")
        ap.add_argument("--method", choices=["bg", "otsu", "manual"], default="bg")
        ap.add_argument("--threshold", type=float, default=None)
        ap.add_argument("--invert", action="store_true",
                        help="otsu/manual: colony is the LIGHTER side")
        ap.add_argument("--close-radius", type=int, default=5)
        ap.add_argument("--debug", action="store_true")
        ap.add_argument("--save-npy", action="store_true")
        a = ap.parse_args()
        cfg = dict(image=a.image, um_per_px=a.um_per_px, cell_um=a.cell_um,
                   method=a.method, threshold=a.threshold, invert=a.invert,
                   close_radius=a.close_radius, debug=a.debug,
                   save_npy=a.save_npy)

    image = cfg.pop("image")
    res = analyze(image, **cfg)
    for k, v in res.items():
        if isinstance(v, np.ndarray):
            continue
        print(f"{k:20s}: {v:.4f}" if isinstance(v, float) else f"{k:20s}: {v}")