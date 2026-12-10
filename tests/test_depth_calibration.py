"""Tests for sources/DepthCalibration.py.  Run: python -m unittest discover tests"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sources"))
import DepthCalibration as dc  # noqa: E402

W, H, FOV = 400, 300, 50.0


def true_scene():
    """Ground receding from 5 m (bottom) to 30 m (top), and an animal at 8 m."""
    rows = np.linspace(30.0, 5.0, H)[:, None]
    z = np.repeat(rows, W, axis=1)
    animal = (220, 150, 300, 230)              # x1, y1, x2, y2
    z[150:230, 220:300] = 8.0
    return z, animal


def model_output(z_true):
    """A metric model that is wrong by an affine error in disparity (the paper's assumption)."""
    return 1.0 / (0.55 * (1.0 / z_true) + 0.03)


def reference_points(z_true, positions):
    focal = dc.focal_px(W, FOV)
    points = []
    for x, y in positions:
        dist = z_true[y, x] * dc.ray_factor(x, y, W, H, focal)   # what a tape would measure
        points.append((x / W, y / H, dist))
    return points


class GeometryTests(unittest.TestCase):
    def test_focal_matches_paper(self):
        # Section 2: 8000 px wide images at 48, 49, 50 deg -> 8984, 8777, 8578 px.
        # (The paper's video figures are rounded and do not follow Eq. 8 exactly.)
        for fov, expected in ((48, 8984), (49, 8777), (50, 8578)):
            self.assertAlmostEqual(dc.focal_px(8000, fov), expected, delta=1)

    def test_ray_factor(self):
        focal = dc.focal_px(W, FOV)
        self.assertEqual(dc.ray_factor(W / 2, H / 2, W, H, focal), 1.0)
        corner = dc.ray_factor(0, 0, W, H, focal)
        u, v = W / 2, H / 2
        self.assertAlmostEqual(corner, ((u * u + v * v) / focal ** 2 + 1) ** 0.5)
        self.assertEqual(dc.ray_factor(0, 0, W, H, None), 1.0)

    def test_fit_recovers_scale_and_shift(self):
        d = np.array([0.2, 0.4, 0.6, 0.9])
        s, t = dc.fit_scale_shift(d, 2.0 * d + 0.1)
        self.assertAlmostEqual(s, 2.0)
        self.assertAlmostEqual(t, 0.1)


class DistanceTests(unittest.TestCase):
    def setUp(self):
        self.z_true, self.animal = true_scene()
        self.output = model_output(self.z_true)
        self.points = reference_points(self.z_true, [(40, 40), (60, 140), (100, 260), (350, 90), (330, 290)])
        cx, cy = 260, 190
        self.expected = 8.0 * dc.ray_factor(cx, cy, W, H, dc.focal_px(W, FOV))

    def run_one(self, output, box=None, kind="metric", fov=FOV, points="default", **kw):
        points = self.points if points == "default" else points
        [result] = dc.estimate_distances(output, kind, [box or self.animal], fov, points, **kw)
        return result

    def test_calibrated_distance_is_close_to_truth(self):
        result = self.run_one(self.output)
        self.assertEqual(result["distance_method"], "calibrated")
        self.assertAlmostEqual(result["distance_m"], self.expected, delta=0.02 * self.expected)

    def test_raw_model_output_would_be_far_off(self):
        # Why calibration is required: the raw metric output at the animal is > 20 % wrong
        z_raw, _, _ = dc.animal_depth(self.output, self.animal)
        self.assertGreater(abs(z_raw - 8.0) / 8.0, 0.2)

    def test_no_points_gives_no_distance(self):
        result = self.run_one(self.output, points=None)
        self.assertEqual((result["distance_m"], result["distance_method"]), (None, "no_reference_points"))

    def test_relative_model(self):
        disparity = 0.55 / self.z_true + 0.03      # relative models output disparity
        result = self.run_one(disparity, kind="disparity")
        self.assertEqual(result["distance_method"], "calibrated")
        self.assertAlmostEqual(result["distance_m"], self.expected, delta=0.02 * self.expected)
        result = self.run_one(disparity, kind="disparity", points=None)
        self.assertEqual((result["distance_m"], result["distance_method"]), (None, "no_reference_points"))

    def test_points_hidden_by_the_animal_are_skipped(self):
        hidden = self.points + [(260 / W, 190 / H, 99.0)]      # a bogus point under the animal
        result = self.run_one(self.output, points=hidden)
        self.assertAlmostEqual(result["distance_m"], self.expected, delta=0.02 * self.expected)

    def test_points_in_the_box_but_beside_the_animal_are_used(self):
        # RCNX0153: a close animal's box covers most points, but the ground around it is visible
        box = (200, 130, 320, 250)                              # larger than the animal
        inside = reference_points(self.z_true, [(205, 135), (315, 140), (205, 215), (315, 220)])
        result = self.run_one(self.output, box=box, points=inside)
        self.assertNotEqual(result["distance_method"], "calibration_failed")
        self.assertAlmostEqual(result["distance_m"], self.expected, delta=0.02 * self.expected)

    def test_nearer_than_every_point_is_extrapolated(self):
        far = reference_points(self.z_true, [(40, 40), (60, 100), (350, 90)])   # all > 8 m
        result = self.run_one(self.output, points=far)
        self.assertEqual(result["distance_method"], "extrapolated")
        self.assertAlmostEqual(result["distance_m"], self.expected, delta=0.02 * self.expected)

    def test_box_reaching_the_bottom_is_below_d_min(self):
        box = (220, 200, 300, H)
        self.assertEqual(self.run_one(self.output, box=box)["distance_method"], "below_d_min")
        # With a printed strip from 90 % of the height, the scene ends there
        box = (220, 150, 300, int(0.9 * H))
        self.assertEqual(self.run_one(self.output, box=box)["distance_method"], "calibrated")
        result = self.run_one(self.output, box=box, frame_bottom=0.9)
        self.assertEqual(result["distance_method"], "below_d_min")

    def test_points_on_the_info_strip_are_ignored(self):
        # The printed strip is not scene: a point clicked on it reads the strip, not the ground
        output = self.output.copy()
        output[H - 10:] = 0.5
        on_strip = self.points + [(100 / W, (H - 3) / H, 2.5)]
        result = self.run_one(output, points=on_strip, frame_bottom=(H - 10) / H)
        self.assertAlmostEqual(result["distance_m"], self.expected, delta=0.02 * self.expected)

    def test_too_few_visible_points(self):
        result = self.run_one(self.output, points=self.points[:1])
        self.assertEqual((result["distance_m"], result["distance_method"]), (None, "calibration_failed"))

    def test_angle_is_given_without_a_distance(self):
        # The angle needs only the field of view: given when calibration fails or no points are set
        box = self.animal
        expected = dc.box_angle(box, W, FOV)
        self.assertIsNotNone(expected)
        for points in (self.points[:1], None):
            result = self.run_one(self.output, points=points)
            self.assertIsNone(result["distance_m"])
            self.assertEqual(result["angle_deg"], expected)
        self.assertIsNone(dc.box_angle(box, W, None))           # no field of view, no angle
        self.assertEqual(dc.box_angle((W / 2 - 10, 0, W / 2 + 10, 5), W, FOV), 0.0)   # centred

    def test_points_the_model_sees_equally_far_are_not_fitted(self):
        # 101EK113: points at 12, 15 and 13 m all read 0.158 by the model. A fit would give
        # an arbitrary scale and an animal at 0.27 m; better no distance.
        flat = np.full((H, W), 0.158)
        points = [(0.6, 0.45, 12.0), (0.2, 0.40, 15.0), (0.27, 0.48, 13.0)]
        self.assertIsNone(dc.calibrate(flat, points, dc.focal_px(W, FOV)))

    def test_angle_and_position(self):
        result = self.run_one(self.output)
        focal = dc.focal_px(W, FOV)
        u = 260 - W / 2                                         # animal centre, right of the axis
        self.assertAlmostEqual(result["angle_deg"], math.degrees(math.atan(u / focal)), delta=0.2)
        self.assertAlmostEqual(result["y_m"], 8.0, delta=0.16)
        self.assertAlmostEqual(result["x_m"], 8.0 * u / focal, delta=0.05)
        self.assertGreater(result["angle_deg"], 0)
        # Without a field of view there is no angle, and no position
        result = self.run_one(self.output, fov=None)
        self.assertIsNotNone(result["distance_m"])
        self.assertEqual((result["angle_deg"], result["x_m"], result["y_m"]), (None, None, None))

    def test_nearest_ground(self):
        # Reference image without animals: the bottom rows are the ground at about 5 m
        focal = dc.focal_px(W, FOV)
        rows = self.z_true[H - 6:H, W // 4:3 * W // 4]
        expected = float(np.median(rows)) * dc.ray_factor(W / 2, H - 3, W, H, focal)
        d_min = dc.nearest_ground(self.output, "metric", FOV, self.points)
        self.assertAlmostEqual(d_min, expected, delta=0.03 * expected)
        self.assertIsNone(dc.nearest_ground(self.output, "metric", FOV, self.points[:1]))


class AnimalPixelTests(unittest.TestCase):
    def test_sky_in_the_box_does_not_pull_the_animal_away(self):
        # RCNX0264: in depth the sky's huge values decide the split, and the background
        # behind the animal is taken with it; in disparity the animal stands apart
        depth = np.full((100, 100), 30.0)           # background, 40 % of the box
        depth[:25] = 1000.0                          # sky, 25 %
        depth[30:, :50] = 8.0                        # animal, 35 %
        self.assertGreater(dc.animal_depth(depth, (0, 0, 100, 100))[0], 20)
        z, _, _ = dc.animal_depth(depth, (0, 0, 100, 100), 1.0 / depth)
        self.assertAlmostEqual(z, 8.0)

    def test_box_with_background_uses_animal_pixels(self):
        depth = np.full((100, 100), 15.0)
        depth[30:70, 20:60] = 8.0                  # animal fills 40 % of the box
        z, cx, cy = dc.animal_depth(depth, (0, 0, 100, 100))
        self.assertAlmostEqual(z, 8.0)
        self.assertAlmostEqual(cx, 39.5)
        self.assertAlmostEqual(cy, 49.5)

    def test_box_filled_by_animal_uses_box_median(self):
        depth = np.full((50, 50), 8.0)
        depth[0, 0] = 30.0
        z, _, _ = dc.animal_depth(depth, (0, 0, 50, 50))
        self.assertAlmostEqual(z, 8.0)


if __name__ == "__main__":
    unittest.main()
