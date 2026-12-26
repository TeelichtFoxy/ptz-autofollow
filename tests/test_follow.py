import unittest

import app
from pydantic import ValidationError


class FollowLogicTests(unittest.TestCase):
    def setUp(self):
        app.target_tracks = []
        app.next_target_id = 1

    def test_follow_stays_still_inside_zone_and_moves_back_toward_it(self):
        zone = {"left": 0.3, "top": 0.15, "right": 0.7, "bottom": 0.85}
        centered = {"x": 256, "y": 120, "w": 128, "h": 240}
        left_of_zone = {"x": 20, "y": 120, "w": 80, "h": 200}

        self.assertEqual(app.follow_velocity(centered, 640, 480, zone, 0.15), (0, 0, 0))
        self.assertEqual(app.follow_velocity(left_of_zone, 640, 480, zone, 0.15), (-0.15, 0, 0))

    def test_follow_zooms_out_when_target_cannot_fit(self):
        zone = {"left": 0.3, "top": 0.15, "right": 0.7, "bottom": 0.85}
        oversized = {"x": 80, "y": 10, "w": 500, "h": 460}

        self.assertEqual(app.follow_velocity(oversized, 640, 480, zone, 0.2)[2], -0.15)

    def test_target_id_survives_small_detection_movement(self):
        first = app.assign_target_ids([(100, 100, 80, 160)])
        next_frame = app.assign_target_ids([(104, 102, 80, 160)])

        self.assertEqual(first[0]["id"], next_frame[0]["id"])

    def test_zone_rejects_too_narrow_bounds(self):
        with self.assertRaises(ValidationError):
            app.Zone(left=0.6, right=0.65)


if __name__ == "__main__":
    unittest.main()
