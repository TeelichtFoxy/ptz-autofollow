import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from native_ui import NativeWindow, TrackingCompositionPreview


class TrackingCompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.preview = TrackingCompositionPreview()
        self.preview.resize(640, 360)
        self.preview.show()
        self.application.processEvents()

    def tearDown(self):
        self.preview.close()

    def _drag(self, start, end):
        QTest.mousePress(self.preview, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(self.preview, end)
        QTest.mouseRelease(self.preview, Qt.MouseButton.LeftButton, pos=end)

    def test_red_target_frame_stays_portrait_two_to_one(self):
        target = self.preview._target_rect()
        self.assertAlmostEqual(target.height() / target.width(), 2.0)
        self.assertAlmostEqual(target.center().x(), self.preview.frame_rect.center().x())
        self.assertAlmostEqual(target.center().y(), self.preview.frame_rect.center().y())

    def test_dragging_each_red_edge_resizes_centered_frame_with_fixed_ratio(self):
        frame = self.preview.frame_rect
        for edge in ("left", "right", "top", "bottom"):
            self.preview.set_composition(0.82, 150)
            self.application.processEvents()
            target = self.preview._target_rect()
            center = frame.center()
            desired_height = frame.height() * 0.7
            if edge == "left":
                start = QPoint(round(target.left()), round(center.y()))
                end = QPoint(round(center.x() - desired_height / 4), round(center.y()))
            elif edge == "right":
                start = QPoint(round(target.right()), round(center.y()))
                end = QPoint(round(center.x() + desired_height / 4), round(center.y()))
            elif edge == "top":
                start = QPoint(round(center.x()), round(target.top()))
                end = QPoint(round(center.x()), round(center.y() - desired_height / 2))
            else:
                start = QPoint(round(center.x()), round(target.bottom()))
                end = QPoint(round(center.x()), round(center.y() + desired_height / 2))

            self._drag(start, end)
            self.assertAlmostEqual(self.preview.target_frame_height, 0.7, delta=0.01)
            self.assertAlmostEqual(
                self.preview._target_rect().height() / self.preview._target_rect().width(),
                2.0,
            )

    def test_dragging_edges_clamps_target_frame_size(self):
        frame = self.preview.frame_rect
        center = frame.center()
        target = self.preview._target_rect()
        left_start = QPoint(round(target.left()), round(center.y()))
        left_end = QPoint(round(center.x()), round(center.y()))
        self._drag(left_start, left_end)
        self.assertEqual(
            self.preview.target_frame_height,
            TrackingCompositionPreview.MIN_TARGET_HEIGHT,
        )

        target = self.preview._target_rect()
        right_start = QPoint(round(target.right()), round(center.y()))
        right_end = QPoint(round(frame.right() + 100), round(center.y()))
        self._drag(right_start, right_end)
        self.assertEqual(
            self.preview.target_frame_height,
            TrackingCompositionPreview.MAX_TARGET_HEIGHT,
        )

    def test_center_tolerance_is_a_source_pixel_square(self):
        for tolerance_px in (10, 200):
            self.preview.set_composition(0.82, tolerance_px)
            tolerance = self.preview._tolerance_rect()
            expected_side = tolerance_px * self.preview.frame_rect.width() / 1920

            self.assertEqual(self.preview.center_tolerance_px, tolerance_px)
            self.assertAlmostEqual(tolerance.width(), expected_side)
            self.assertAlmostEqual(tolerance.height(), expected_side)
            self.assertAlmostEqual(
                tolerance.center().x(),
                self.preview.frame_rect.center().x(),
            )
            self.assertAlmostEqual(
                tolerance.center().y(),
                self.preview.frame_rect.center().y(),
            )

    def test_clicking_anchor_center_does_not_change_composition(self):
        initial_height = self.preview.target_frame_height
        center = self.preview.frame_rect.center().toPoint()

        QTest.mouseClick(self.preview, Qt.MouseButton.LeftButton, pos=center)

        self.assertEqual(self.preview.target_frame_height, initial_height)

    def test_zoom_controls_load_and_save_per_camera(self):
        window = NativeWindow("http://127.0.0.1:8765", None)
        try:
            window._load_follow_form({"follow_speed": 0.08, "zoom_speed": None})
            self.assertEqual(window.zoom_speed.value(), 0.08)
            window._load_follow_form({
                "zoom_tolerance_percent": 25,
                "zoom_delay_seconds": 1.5,
                "zoom_speed": 0.04,
                "zoom_pulse_ms": 300,
                "zoom_pause_ms": 700,
            })
            window.selected_camera_id = "camera"
            with patch.object(window.api, "request") as request:
                window.save_follow_settings()
            payload = request.call_args.args[2]
            self.assertEqual(
                (payload["zoom_tolerance_percent"], payload["zoom_delay_seconds"], payload["zoom_speed"]),
                (25, 1.5, 0.04),
            )
            self.assertEqual((payload["zoom_pulse_ms"], payload["zoom_pause_ms"]), (300, 700))
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
