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

    def test_legacy_follow_uses_the_detected_target_center(self):
        zone = {"left": 0.3, "top": 0.15, "right": 0.7, "bottom": 0.85}
        centered = {"x": 300, "y": 100, "w": 200, "h": 200}
        center_outside_zone = {"x": 450, "y": 100, "w": 100, "h": 200}

        self.assertEqual(
            app.follow_velocity(centered, 640, 480, zone, 0.15),
            (0, 0, 0),
        )
        self.assertEqual(
            app.follow_velocity(center_outside_zone, 640, 480, zone, 0.15),
            (0.15, 0, 0),
        )

    def test_follow_zooms_out_when_target_cannot_fit(self):
        zone = {"left": 0.3, "top": 0.15, "right": 0.7, "bottom": 0.85}
        oversized = {"x": 80, "y": 10, "w": 500, "h": 460}

        self.assertEqual(app.follow_velocity(oversized, 640, 480, zone, 0.2)[2], -0.15)

    def test_camera_follow_centers_person_inside_pixel_tolerance(self):
        centered = {"x": 260, "y": 160, "w": 80, "h": 160}
        outside_left = {"x": 160, "y": 160, "w": 80, "h": 160}
        outside_right = {"x": 400, "y": 160, "w": 80, "h": 160}

        self.assertEqual(
            app.camera_follow_velocity(centered, 640, 480, 0.82, 0.15, 150)[:2],
            (0, 0),
        )
        self.assertEqual(
            app.camera_follow_velocity(outside_left, 640, 480, 0.82, 0.15, 150)[:2],
            (-0.15, 0),
        )
        self.assertEqual(
            app.camera_follow_velocity(outside_right, 640, 480, 0.82, 0.15, 150)[:2],
            (0.15, 0),
        )

    def test_camera_follow_uses_vertical_tolerance_and_configured_size(self):
        above_center = {"x": 280, "y": 70, "w": 80, "h": 160}

        self.assertEqual(
            app.camera_follow_velocity(above_center, 640, 480, 0.82, 0.15, 150)[:2],
            (0, 0.15),
        )
        self.assertEqual(
            app.camera_follow_velocity(above_center, 640, 480, 0.82, 0.15, 200)[:2],
            (0, 0),
        )

    def test_camera_follow_zooms_person_to_red_frame_size(self):
        approximately_framed = {"x": 230, "y": 65, "w": 180, "h": 350}
        too_large = {"x": 200, "y": 0, "w": 240, "h": 500}
        too_small = {"x": 272, "y": 150, "w": 96, "h": 180}

        self.assertEqual(
            app.camera_follow_velocity(
                approximately_framed,
                640,
                480,
                0.8,
                0.2,
            )[2],
            0,
        )
        self.assertEqual(
            app.camera_follow_velocity(too_large, 640, 480, 0.8, 0.2)[2],
            -0.15,
        )
        self.assertEqual(
            app.camera_follow_velocity(too_small, 640, 480, 0.8, 0.2)[2],
            0.15,
        )

    def test_target_id_survives_small_detection_movement(self):
        first = app.assign_target_ids([(100, 100, 80, 160)])
        next_frame = app.assign_target_ids([(104, 102, 80, 160)])

        self.assertEqual(first[0]["id"], next_frame[0]["id"])

    def test_zone_rejects_too_narrow_bounds(self):
        with self.assertRaises(ValidationError):
            app.Zone(left=0.6, right=0.65)


if __name__ == "__main__":
    unittest.main()
