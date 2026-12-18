"""Step 1 of 4: raw image -> model-ready patches, and back to image coordinates.

Two jobs, no model involved in either. First, find the Petri dish with classical computer
vision: blur, Otsu threshold, morphological close, fill, largest connected component. Then
cut the dish into patches the segmentation network can take, and keep enough bookkeeping
to put a patch-sized prediction back where it came from.

The dish matters twice over. It is what the model is run on, which keeps the bench and the
label out of the input. It is also the scale: the dish is a 150 mm plate, so its width in
pixels is what turns a root length in pixels into millimetres, and what turns a root tip
in pixels into a position the robot can drive to.
"""

import cv2
import numpy as np
import patchify as _patchify
from scipy.ndimage import binary_fill_holes


def load_gray(path):
    """Read any image (P, RGBA, 8/16-bit) as a 2D uint8 grayscale array."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        img = (img / 256).astype(np.uint8)
    return img


def crop_bar(gray, bar_margin=100):
    """Drop the right-hand strip so the intensity bar can't be mistaken for dish.
    Returns the cropped array; x/y coordinates stay valid (only the right side is cut)."""
    return gray[:, :gray.shape[1] - bar_margin]


def threshold_dish(gray, sigma=10):
    """Blur to suppress droplets/roots/noise, then Otsu-threshold into a binary dish mask.
    Run on the bar-cropped image so the bright intensity bar can't skew the histogram."""
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    t, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask, t


def clean_mask(mask, k=51):
    """Close small gaps, then fill interior holes (plant, seeds, droplets)
    so the dish becomes one solid region."""
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    filled = binary_fill_holes(closed > 0)
    return (filled * 255).astype(np.uint8)


def largest_component_bbox(mask):
    """Return (x, y, w, h) of the largest connected component in a binary mask."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])   # skip background (label 0)
    x, y, w, h, _ = stats[i]
    return int(x), int(y), int(w), int(h)


def square_from_bbox(bbox, img_shape):
    """Turn a bbox into a square (x0, y0, side) centered on it, clipped to the image.
    Coordinates are valid on the original image because only the right side was cut."""
    x, y, w, h = bbox
    H, W = img_shape[:2]
    side = min((w + h) // 2, H, W)
    cx, cy = x + w // 2, y + h // 2
    x0 = int(np.clip(cx - side // 2, 0, W - side))
    y0 = int(np.clip(cy - side // 2, 0, H - side))
    return x0, y0, side


def detect_dish(gray, bar_margin=150, sigma=10, k=51):
    """Full detection pipeline. Returns (x0, y0, side) in original image coordinates."""
    cropped = crop_bar(gray, bar_margin)                 # 1. drop intensity bar strip
    mask, _ = threshold_dish(cropped, sigma)             # 2. blur + Otsu
    clean = clean_mask(mask, k)                          # 3. close gaps, fill holes
    bbox = largest_component_bbox(clean)                 # 4. largest blob -> bbox
    return square_from_bbox(bbox, cropped.shape)         # 5. square around the dish


def crop_petri_dish(path):
    """End to end: file path -> square Petri dish crop. Returns (crop, (x0, y0, side))."""
    gray = load_gray(path)
    x0, y0, side = detect_dish(gray)
    return gray[y0:y0 + side, x0:x0 + side], (x0, y0, side)


def find_petri_dish(gray):
    """Square dish crop as (u0, v0, W, H) in original image coordinates."""
    x0, y0, side = detect_dish(gray)
    return x0, y0, side, side


def crop(a, box):
    u0, v0, W, H = box
    return a[v0:v0 + H, u0:u0 + W]


def pad(a, size=256):
    """Zero-pad bottom/right so height and width are multiples of size."""
    h, w = a.shape
    return np.pad(a, ((0, (-h) % size), (0, (-w) % size)))


def patchify(a, size=256, stride=256):
    """Cut a padded 2D array into patches. Returns (patches, (rows, cols)).

    Thin wrapper around the patchify package: it returns a (rows, cols, size, size)
    grid, which is flattened to (N, size, size) so the model can batch over it. The
    order is row-major, the same order the training patches are cut in by
    `scripts/prepare_data.py`, which calls straight into this function so the two cannot
    disagree.
    """
    grid_patches = _patchify.patchify(a, (size, size), step=stride)
    rows, cols = grid_patches.shape[:2]
    return grid_patches.reshape(-1, size, size), (rows, cols)


def unpatchify(patches, grid, size=256):
    """Inverse of patchify; only valid for stride == size.

    The patchify package needs the (rows, cols, size, size) grid back and the exact
    output shape, so it raises instead of silently misaligning when the padded size
    is not a whole number of patches. `pad()` is what guarantees that it is.
    """
    rows, cols = grid
    grid_patches = np.ascontiguousarray(patches).reshape(rows, cols, size, size)
    return _patchify.unpatchify(grid_patches, (rows * size, cols * size))


def restore(mask_padded, box, full_shape):
    """Remove the padding and put the dish mask back at its place in a full-size mask."""
    u0, v0, W, H = box
    out = np.zeros(full_shape, np.uint8)
    out[v0:v0 + H, u0:u0 + W] = mask_padded[:H, :W]
    return out
