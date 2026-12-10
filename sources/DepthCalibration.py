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
  The same split decides which reference points the animal hides.
- Angle and position: the animal's centre and the focal length give its horizontal
  angle from the camera axis; with its depth, its position seen from above.
"""

import math

import numpy as np

PAPER_DOI = "https://doi.org/10.1016/j.ecoinf.2026.103846"
MIN_DISPARITY = 1e-6
POINT_RADIUS = 0.005        # each reference point is read in a disc of 0.5% of the image width
MIN_POINT_SPREAD = 0.02     # reference points whose model values differ by less than 2% cannot be fitted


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


def patch_median(values, x, y, radius, hidden=None):
    """Median of a disk of pixels around (x, y): the paper's patch-median sampling.

    Pixels where `hidden` is True (an animal) are left out. Returns None when less than
    half of the disk is left, as the reading would then be mostly the animal.
    """
    h, w = values.shape
    x0, x1 = max(0, int(x - radius)), min(w, int(x + radius) + 1)
    y0, y1 = max(0, int(y - radius)), min(h, int(y + radius) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
    keep = disk if hidden is None else disk & ~hidden[y0:y1, x0:x1]
    if not keep.any() or keep.sum() < 0.5 * disk.sum():
        return None
    return float(np.median(values[y0:y1, x0:x1][keep]))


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
    # The upper edge of the split bin: the whole bin belongs to the lower class
    return float(edges[int(np.argmax(between[:-1])) + 1])


def animal_mask(values, bbox, near_is_low=True):
    """The animal's pixels in its box, as (x1, y1, mask), or None for an empty box.

    The animal is nearer than the background behind it, so the near side of Otsu's
    threshold is taken as the animal. If that split is not clear (the animal covers
    almost all, or almost none, of the box), the whole box is used.
    near_is_low: True for depth (near is small), False for disparity (near is large).
    """
    h, w = values.shape
    x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
    x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    box = values[y1:y2, x1:x2]
    mask = np.isfinite(box)
    finite = box[mask]
    if finite.size == 0:
        return None
    if finite.size >= 50 and finite.max() > finite.min():
        threshold = otsu_threshold(finite)
        near = (box <= threshold if near_is_low else box > threshold) & mask
        if 0.15 <= near.sum() / finite.size <= 0.95:
            mask = near
    return x1, y1, mask


def animal_depth(depth, bbox, disparity=None):
    """Median depth over the animal's pixels in its box (see animal_mask), and their centre (x, y).

    With `disparity`, the animal is found there: in depth, sky or far background in the
    box stretches the values and the split then takes the background for the animal.
    """
    found = animal_mask(depth, bbox) if disparity is None else animal_mask(disparity, bbox, False)
    if found is None:
        return None, None, None
    x1, y1, mask = found
    box = depth[y1:y1 + mask.shape[0], x1:x1 + mask.shape[1]]
    yy, xx = np.nonzero(mask)
    return float(np.median(box[mask])), x1 + float(xx.mean()), y1 + float(yy.mean())


def hidden_by_animals(disparity, bboxes):
    """Image mask of the pixels covered by the animals themselves, not their whole boxes."""
    hidden = np.zeros(disparity.shape, dtype=bool)
    for bbox in bboxes:
        found = animal_mask(disparity, bbox, near_is_low=False)
        if found:
            x1, y1, mask = found
            hidden[y1:y1 + mask.shape[0], x1:x1 + mask.shape[1]] |= mask
    return hidden


def calibrate(disparity, points, focal, hidden=None, frame_bottom=1.0):
    """Scale and shift from reference points visible in this image (Eq. 1).

    points: [(x_frac, y_frac, distance_m)], positions as fractions of width/height.
    hidden: mask of the animals' pixels. A point on an animal is skipped (the animal
    hides it); a point next to one is read from the visible pixels around it.
    frame_bottom: top of a printed info strip, as a fraction of the height. The strip
    is treated like an animal: it is not part of the scene.
    Returns (s, t, distances of the points used), or None if fewer than 2 can be used.
    """
    h, w = disparity.shape
    radius = max(3.0, POINT_RADIUS * w)
    if frame_bottom < 1.0:
        hidden = np.zeros(disparity.shape, dtype=bool) if hidden is None else hidden.copy()
        hidden[int(frame_bottom * h):] = True
    measured, target, used = [], [], []
    for xf, yf, dist in points:
        x, y = xf * w, yf * h
        if dist <= 0 or (hidden is not None and hidden[min(int(y), h - 1), min(int(x), w - 1)]):
            continue
        sample = patch_median(disparity, x, y, radius, hidden)
        if sample is None:
            continue
        z_true = dist / ray_factor(x, y, w, h, focal)   # Eq. 7: depth of the point
        measured.append(sample)
        target.append(1.0 / z_true)
        used.append(dist)
    if len(measured) < 2:
        return None
    if (max(measured) - min(measured)) < MIN_POINT_SPREAD * abs(float(np.median(measured))):
        return None     # the points look equally far to the model: the fit would be arbitrary
    s, t = fit_scale_shift(measured, target)
    if s <= 0:   # nearer must stay nearer; a negative scale means the fit is unusable
        return None
    return s, t, used


def nearest_ground(depth_map, output_kind, fov_deg, points, frame_bottom=1.0):
    """d_min: distance from the camera to the nearest visible ground, from a reference image.

    The rows just above the bottom of the scene are calibrated with the station's points,
    and the median over their central half is returned (None if the calibration fails).
    frame_bottom: where the scene ends, as a fraction of the height (the top of a printed
    info strip, or 1.0 without one).
    """
    depth_map = np.asarray(depth_map, dtype=np.float64)
    h, w = depth_map.shape
    focal = focal_px(w, fov_deg)
    disparity = to_disparity(depth_map, output_kind)
    fit = calibrate(disparity, points, focal, frame_bottom=frame_bottom)
    if not fit:
        return None
    s, t, _ = fit
    bottom = int(frame_bottom * h)
    top = max(0, bottom - max(2, int(0.02 * h)))
    if bottom <= top:
        return None
    rows = disparity[top:bottom, w // 4:3 * w // 4]
    z = float(np.median(1.0 / np.clip(s * rows + t, MIN_DISPARITY, None)))
    return round(z * ray_factor(w / 2.0, (top + bottom) / 2.0, w, h, focal), 2)


def box_angle(bbox, width, fov_deg):
    """Horizontal angle (degrees, positive to the right) from the camera axis to the box's
    centre. It needs only the field of view, not the distance. None without a field of view."""
    focal = focal_px(width, fov_deg)
    if not focal:
        return None
    u = (bbox[0] + bbox[2]) / 2.0 - width / 2.0
    return round(math.degrees(math.atan2(u, focal)), 1) + 0.0     # + 0.0: no -0.0 in the report


def estimate_distances(depth_map, output_kind, bboxes, fov_deg=None, points=None, frame_bottom=1.0):
    """Distance, angle and position for each box, as dicts with the keys below.

    output_kind: "metric" (model gives metres) or "disparity" (relative model);
    both are calibrated the same way.
    distance_m: from the camera lens to the animal's body.
    distance_method:
      "calibrated"          within the range of the reference points used
      "extrapolated"        nearer than the nearest, or farther than the farthest, of them
      "below_d_min"         the box reaches the bottom of the scene (frame_bottom): the feet
                            are out of frame, so the animal is nearer than the nearest
                            visible ground. distance_m is still given, as an extrapolation.
      "no_reference_points" none set for the station
      "calibration_failed"  fewer than 2 usable points visible, or an unusable fit
    angle_deg: horizontal angle from the camera axis to the animal, positive to the right.
    x_m, y_m: the animal's position seen from above, x sideways (positive to the right)
    and y forward along the camera axis. Angle and position need the field of view;
    the angle is given even when the distance is not (from the box's centre then).
    """
    empty = {"distance_m": None, "angle_deg": None, "x_m": None, "y_m": None}
    depth_map = np.asarray(depth_map, dtype=np.float64)
    h, w = depth_map.shape
    if not points:
        return [dict(empty, distance_method="no_reference_points", angle_deg=box_angle(b, w, fov_deg))
                for b in bboxes]
    focal = focal_px(w, fov_deg)
    disparity = to_disparity(depth_map, output_kind)
    fit = calibrate(disparity, points, focal, hidden_by_animals(disparity, bboxes), frame_bottom)
    if not fit:
        return [dict(empty, distance_method="calibration_failed", angle_deg=box_angle(b, w, fov_deg))
                for b in bboxes]

    s, t, used = fit
    depth = 1.0 / np.clip(s * disparity + t, MIN_DISPARITY, None)   # Eq. 2-3
    scene_bottom = (frame_bottom - 0.01) * h
    results = []
    for bbox in bboxes:
        result = dict(empty, distance_method="calibrated")
        z, cx, cy = animal_depth(depth, bbox, disparity)
        if z is not None:
            distance = round(z * ray_factor(cx, cy, w, h, focal), 2)
            result["distance_m"] = distance
            if bbox[3] >= scene_bottom:
                result["distance_method"] = "below_d_min"
            elif not min(used) <= distance <= max(used):
                result["distance_method"] = "extrapolated"
            if focal:
                u = cx - w / 2.0
                # + 0.0 turns a rounded -0.0 into 0.0 in the report
                result["angle_deg"] = round(math.degrees(math.atan2(u, focal)), 1) + 0.0
                result["x_m"] = round(z * u / focal, 2) + 0.0
                result["y_m"] = round(z, 2)
        results.append(result)
    return results
