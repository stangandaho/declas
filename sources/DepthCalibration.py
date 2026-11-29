"""Camera-to-animal distance from a monocular depth map.

Implements the reference-point calibration of Shahabaz et al. (2026),
"From relative to metric: Calibrating AI-based monocular depth learning models
for distance sampling in wildlife monitoring applications", Ecological
Informatics 96, 103846. https://doi.org/10.1016/j.ecoinf.2026.103846

- Eq. 8: focal length in pixels from the horizontal field of view.
- Eq. 7: Euclidean distance <-> depth Z for an image point (u, v).
- Eq. 1-3: per-image least-squares scale and shift in disparity space (1/Z),
  from reference points of known distance, then Z = 1 / (s*D + t).
- The animal's depth is the median over its pixels. The paper uses a SAM mask;
  here the box is split into animal and background with Otsu's threshold.
"""

import math

import numpy as np

PAPER_DOI = "https://doi.org/10.1016/j.ecoinf.2026.103846"
MIN_DISPARITY = 1e-6


def focal_px(image_width, fov_deg):
    """Eq. 8: focal length in pixels from the horizontal field of view."""
    if not fov_deg:
        return None
    return (image_width * 0.5) / math.tan(math.radians(fov_deg) * 0.5)


def ray_factor(x, y, width, height, focal):
    """sqrt((u^2 + v^2) / f^2 + 1) for pixel (x, y), with (u, v) from the image centre.

    Euclidean distance = Z * ray_factor (Eq. 7). Without a focal length, distance = Z.
    """
    if not focal:
        return 1.0
    u = x - width / 2.0
    v = y - height / 2.0
    return math.sqrt((u * u + v * v) / (focal * focal) + 1.0)


def to_disparity(depth_map, output_kind):
    """Model output -> disparity normalised by its maximum (Section 3.1.3)."""
    d = np.asarray(depth_map, dtype=np.float64)
    if output_kind == "metric":
        d = 1.0 / np.clip(d, MIN_DISPARITY, None)
    d = np.clip(d, 0.0, None)
    peak = d.max()
    return d / peak if peak > 0 else d


def patch_median(values, x, y, radius):
    """Median of a disk of pixels around (x, y): the paper's patch-median sampling."""
    h, w = values.shape
    x0, x1 = max(0, int(x - radius)), min(w, int(x + radius) + 1)
    y0, y1 = max(0, int(y - radius)), min(h, int(y + radius) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
    patch = values[y0:y1, x0:x1][disk]
    return float(np.median(patch)) if patch.size else None


def fit_scale_shift(predicted, target):
    """Eq. 1: least-squares s, t minimising sum (s*D_i + t - D*_i)^2."""
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    design = np.stack([predicted, np.ones_like(predicted)], axis=1)
    (s, t), *_ = np.linalg.lstsq(design, target, rcond=None)
    return float(s), float(t)


def otsu_threshold(values):
    """Otsu's threshold of a 1-D array (maximises between-class variance)."""
    hist, edges = np.histogram(values, bins=64)
    centres = (edges[:-1] + edges[1:]) / 2
    weight1 = np.cumsum(hist)
    weight2 = weight1[-1] - weight1
    mean1 = np.cumsum(hist * centres) / np.maximum(weight1, 1)
    total = (hist * centres).sum()
    mean2 = (total - np.cumsum(hist * centres)) / np.maximum(weight2, 1)
    between = weight1 * weight2 * (mean1 - mean2) ** 2
    return float(centres[int(np.argmax(between[:-1]))])


def animal_depth(depth, bbox):
    """Median depth over the animal's pixels in its box, and their centre (x, y).

    The animal is nearer than the background behind it, so pixels below Otsu's
    depth threshold are taken as the animal. If that split is not clear (the
    animal covers almost all, or almost none, of the box), the box median is used.
    """
    h, w = depth.shape
    x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
    x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None, None, None
    box = depth[y1:y2, x1:x2]
    values = box[np.isfinite(box)]
    if values.size == 0:
        return None, None, None
    mask = np.isfinite(box)
    if values.size >= 50 and values.max() > values.min():
        near = box <= otsu_threshold(values)
        share = near.sum() / values.size
        if 0.15 <= share <= 0.95:
            mask = near & np.isfinite(box)
    yy, xx = np.nonzero(mask)
    z = float(np.median(box[mask]))
    return z, x1 + float(xx.mean()), y1 + float(yy.mean())


def calibrate(disparity, points, focal, exclude_boxes=()):
    """Scale and shift from reference points visible in this image (Eq. 1).

    points: [(x_frac, y_frac, distance_m)], positions as fractions of width/height.
    Points inside an animal's box are skipped (the animal hides them).
    Returns (s, t, points_used), or None if fewer than 2 points can be used.
    """
    h, w = disparity.shape
    radius = max(3.0, 0.01 * w)
    measured, target = [], []
    for xf, yf, dist in points:
        x, y = xf * w, yf * h
        if dist <= 0 or any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in exclude_boxes):
            continue
        sample = patch_median(disparity, x, y, radius)
        if sample is None:
            continue
        z_true = dist / ray_factor(x, y, w, h, focal)   # Eq. 7: depth of the point
        measured.append(sample)
        target.append(1.0 / z_true)
    if len(measured) < 2:
        return None
    s, t = fit_scale_shift(measured, target)
    if s <= 0:   # nearer must stay nearer; a negative scale means the fit is unusable
        return None
    return s, t, len(measured)


def estimate_distances(depth_map, output_kind, bboxes, fov_deg=None, points=None):
    """Distance in metres for each box, and how it was obtained.

    output_kind: "metric" (model gives metres) or "disparity" (relative model);
    both are calibrated the same way. Returns a list of (distance_m or None, method):
    "calibrated", "no_reference_points" (none set for the station) or
    "calibration_failed" (fewer than 2 usable points visible, or an unusable fit).
    """
    if not points:
        return [(None, "no_reference_points") for _ in bboxes]
    depth_map = np.asarray(depth_map, dtype=np.float64)
    h, w = depth_map.shape
    focal = focal_px(w, fov_deg)
    disparity = to_disparity(depth_map, output_kind)
    fit = calibrate(disparity, points, focal, exclude_boxes=bboxes)
    if not fit:
        return [(None, "calibration_failed") for _ in bboxes]

    s, t, _ = fit
    depth = 1.0 / np.clip(s * disparity + t, MIN_DISPARITY, None)   # Eq. 2-3
    results = []
    for bbox in bboxes:
        z, cx, cy = animal_depth(depth, bbox)
        if z is None:
            results.append((None, "calibrated"))
            continue
        results.append((round(z * ray_factor(cx, cy, w, h, focal), 2), "calibrated"))
    return results
