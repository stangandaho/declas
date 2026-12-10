"""Tests for sources/Speed.py.  Run: python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sources"))
import Speed  # noqa: E402


def row(image, time, x, y, species="duiker", folder="CAM01"):
    return {"media_path": f"D:/{folder}/{image}.JPG", "species": species,
            "date": "2020:12:01", "time": time, "x_m": x, "y_m": y}


class SpeedTests(unittest.TestCase):
    def test_one_animal_walking(self):
        # 3 m, then 4 m, in 2 s each: 7 m in 4 s
        rows = [row("a", "20:00:00", 0.0, 5.0), row("b", "20:00:02", 3.0, 5.0), row("c", "20:00:04", 3.0, 9.0)]
        Speed.add_speeds(rows)
        self.assertEqual({r["individual"] for r in rows}, {1})
        self.assertEqual(len({r["sequence_id"] for r in rows}), 1)
        self.assertEqual((rows[0]["path_m"], rows[0]["duration_s"], rows[0]["speed_m_s"]), (7.0, 4.0, 1.75))

    def test_images_in_the_same_second_count_in_the_path(self):
        # A burst: two images stamped 20:00:00. All 3 m count, over the 2 s of the track.
        rows = [row("a", "20:00:00", 0.0, 5.0), row("b", "20:00:00", 1.0, 5.0), row("c", "20:00:02", 3.0, 5.0)]
        Speed.add_speeds(rows)
        self.assertEqual((rows[0]["path_m"], rows[0]["duration_s"], rows[0]["speed_m_s"]), (3.0, 2.0, 1.5))

    def test_track_within_one_second_has_no_speed(self):
        rows = [row("a", "20:00:00", 0.0, 5.0), row("b", "20:00:00", 1.0, 5.0)]
        Speed.add_speeds(rows)
        self.assertIsNone(rows[0]["speed_m_s"])

    def test_a_long_gap_starts_a_new_sequence(self):
        rows = [row("a", "20:00:00", 0.0, 5.0), row("b", "20:00:02", 1.0, 5.0),
                row("c", "20:10:00", 5.0, 5.0)]
        Speed.add_speeds(rows)
        self.assertNotEqual(rows[0]["sequence_id"], rows[2]["sequence_id"])
        self.assertIsNone(rows[2]["speed_m_s"])         # alone in its sequence: no step

    def test_two_animals_are_followed_separately(self):
        # Left one walks forward 2 m, right one stands still, over 2 s
        rows = [row("a", "20:00:00", -3.0, 5.0), row("a", "20:00:00", 3.0, 6.0),
                row("b", "20:00:02", 3.0, 6.0), row("b", "20:00:02", -3.0, 7.0)]
        Speed.add_speeds(rows)
        left = [r for r in rows if r["x_m"] < 0]
        right = [r for r in rows if r["x_m"] > 0]
        self.assertEqual(len({r["individual"] for r in left}), 1)
        self.assertNotEqual(left[0]["individual"], right[0]["individual"])
        self.assertEqual(left[0]["speed_m_s"], 1.0)
        self.assertEqual(right[0]["speed_m_s"], 0.0)

    def test_no_position_no_speed(self):
        rows = [row("a", "20:00:00", None, None), row("b", "20:00:02", None, None)]
        Speed.add_speeds(rows)
        self.assertTrue(all(r["speed_m_s"] is None for r in rows))
        self.assertTrue(all(r["sequence_id"] for r in rows))

    def test_other_species_and_stations_are_other_sequences(self):
        rows = [row("a", "20:00:00", 0.0, 5.0), row("b", "20:00:02", 1.0, 5.0, species="genet"),
                row("c", "20:00:02", 1.0, 5.0, folder="CAM02")]
        Speed.add_speeds(rows)
        self.assertEqual(len({r["sequence_id"] for r in rows}), 3)

    def test_video_frames_get_their_fraction_of_a_second(self):
        # A 10 fps video: frames 0, 5 and 10 are 0.5 s apart, though all but the last
        # are stored as 20:00:00. The station is the video's folder, not "frames".
        import shutil
        import tempfile
        import cv2
        import numpy as np
        folder = Path(tempfile.mkdtemp()) / "CAM05"
        (folder / "frames").mkdir(parents=True)
        try:
            writer = cv2.VideoWriter(str(folder / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
            for _ in range(12):
                writer.write(np.zeros((32, 32, 3), np.uint8))
            writer.release()
            rows = [dict(row("x", t, 0.0, 5.0 + i), media_path=str(folder / "frames" / f"clip_f{n:06d}.jpg"))
                    for i, (n, t) in enumerate(((0, "20:00:00"), (5, "20:00:00"), (10, "20:00:01")))]
            Speed.add_speeds(rows)
            self.assertTrue(rows[0]["sequence_id"].startswith("CAM05_"))
            self.assertEqual((rows[0]["path_m"], rows[0]["duration_s"], rows[0]["speed_m_s"]), (2.0, 1.0, 2.0))
        finally:
            shutil.rmtree(folder.parent)

    def test_impossible_jump_is_another_animal(self):
        # 40 m in 1 s: not the same animal
        rows = [row("a", "20:00:00", 0.0, 5.0), row("b", "20:00:01", 40.0, 5.0)]
        Speed.add_speeds(rows)
        self.assertNotEqual(rows[0]["individual"], rows[1]["individual"])


if __name__ == "__main__":
    unittest.main()
