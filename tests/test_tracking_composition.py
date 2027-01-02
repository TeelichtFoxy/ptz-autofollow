import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtNetwork import QHostAddress
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QStyleFactory

from native_ui import CameraTile, NativeWindow, TrackingCompositionPreview, network_stream_url


class NativeInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = NativeWindow("http://127.0.0.1:8765", None)
        self.window.show()
        self.application.processEvents()

    def tearDown(self):
        self.window.close()

    def _show_cameras(self):
        self.window.camera_profiles = [
            {
                "id": camera_id, "name": name, "connected": True,
                "onvif_configured": True, "width": 640, "height": 360, "fps": 30,
                "follow_enabled": False, "targets": [],
            }
            for camera_id, name in (("first", "Kamera 1"), ("second", "Kamera 2"))
        ]
        self.window.selected_camera_id = "first"
        self.window.stack.setCurrentWidget(self.window.dashboard)
        self.window._refresh_camera_selector()
        self.window._refresh_camera_tiles()
        for tile in self.window.camera_tiles.values():
            tile.set_frame(np.zeros((360, 640, 3), dtype=np.uint8), 1)
        self.application.processEvents()

    def test_enter_unlocks_vault_once_and_button_fits_text(self):
        self.window._vault_status_received({"has_vault": True}, "")
        self.application.processEvents()
        self.window.vault_unlock_password.setText("test-password")
        with patch.object(self.window.api, "request") as request:
            QTest.keyClick(self.window.vault_unlock_password, Qt.Key.Key_Return)
            QTest.keyClick(self.window.vault_unlock_password, Qt.Key.Key_Return)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(
            request.call_args.args[:3],
            ("POST", "/api/vault/unlock", {"master_password": "test-password"}),
        )
        self.assertGreaterEqual(
            self.window.unlock_button.height(),
            self.window.unlock_button.fontMetrics().height() + 8,
        )
        request.call_args.args[3]({}, "Falsches Passwort")
        self.assertTrue(self.window.unlock_button.isEnabled())
        self.assertEqual(self.window.vault_error.text(), "Falsches Passwort")

    def test_decoder_average_samples_each_displayed_frame_once_and_resets(self):
        tile = CameraTile("camera")
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        tile.set_frame(frame, 10.0)
        self.assertAlmostEqual(tile._latency_values(10.02)[1], 20)
        self.assertAlmostEqual(tile._latency_values(10.20)[1], 20)
        tile.set_frame(frame, 10.2)
        self.assertAlmostEqual(tile._latency_values(10.24)[1], 30)
        tile.set_frame(frame, 16.0)
        self.assertAlmostEqual(tile._latency_values(16.06)[1], 60)
        tile.set_frame(None, 0)
        self.assertEqual(tile._latency_values(16.1), (None, None))
        tile.set_frame(frame, 17.0)
        self.assertAlmostEqual(tile._latency_values(17.01)[1], 10)

    def test_video_device_is_kept_per_camera_and_failed_stream_can_be_retried(self):
        self._show_cameras()
        gpu = "cuda:GPU-12345678-1234-1234-1234-123456789abc"
        self.window.video_device.addItem("NVIDIA GPU 1", gpu)
        self.window.camera_profiles[0]["video_device"] = gpu
        self.window.camera_profiles[0]["video_stopped"] = True
        self.window._load_selected_camera()
        self.window._update_selected_status()
        self.assertEqual(self.window.video_device.currentData(), gpu)
        self.assertTrue(self.window.video_retry_button.isEnabled())
        with patch.object(self.window.api, "request") as request:
            self.window.retry_camera_video()
        self.assertEqual(
            request.call_args.args[:3], ("POST", "/api/cameras/first/video/retry", {})
        )
        self.window.selected_camera_id = "second"
        self.window._load_selected_camera()
        self.assertEqual(self.window.video_device.currentData(), "cpu")

    def test_target_click_uses_boxes_from_the_displayed_frame(self):
        self._show_cameras()
        tile = self.window.camera_tiles["first"]
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        tile.set_frame(frame, 2, [{"id": 9, "x": 240, "y": 120, "w": 160, "h": 120}], 9)
        with patch.object(self.window.api, "request") as request:
            QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=tile.image_rect.center())
        self.assertEqual(request.call_args.args[2], {"target_id": 9})

    def test_calibration_shows_results_and_requires_confirmation_to_apply(self):
        self._show_cameras()
        self.window.camera_profiles[0]["calibration"] = {
            "phase": "ready", "message": "Messung abgeschlossen",
            "results": {
                "pan_latency_ms": 180, "zoom_latency_ms": 220,
                "person_speed_percent_per_second": 3.2, "follow_speed": 0.18,
                "pan_pulse_ms": 220, "pan_pause_ms": 300, "zoom_speed": 0.15,
                "zoom_pulse_ms": 200, "zoom_pause_ms": 400,
                "warnings": ["Latenz schwankt"],
            },
        }
        self.window._update_selected_status()
        self.assertIn("180 ms", self.window.calibration_status.text())
        self.assertIn("Latenz schwankt", self.window.calibration_status.text())
        self.assertTrue(self.window.calibration_apply.isEnabled())
        self.assertFalse(self.window.calibration_observe.isEnabled())
        self.assertFalse(self.window.follow_button.isEnabled())
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No),
            patch.object(self.window.api, "request") as request,
        ):
            self.window.apply_calibration()
            request.assert_not_called()
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes),
            patch.object(self.window.api, "request") as request,
        ):
            self.window.apply_calibration()
            self.assertEqual(
                request.call_args.args[:3],
                ("POST", "/api/cameras/first/calibration/apply", {}),
            )

    def test_director_button_toggles_without_saving_unsaved_form_values(self):
        self._show_cameras()
        self.window._director_status_received({"enabled": False}, "")
        self.window.vmix_host.setText("ungespeichert")
        with patch.object(self.window.api, "request") as request:
            QTest.mouseClick(self.window.director_toggle_button, Qt.MouseButton.LeftButton)
            self.assertEqual(
                request.call_args.args[:3],
                ("POST", "/api/director/enabled", {"enabled": True}),
            )
            self.assertFalse(self.window.director_toggle_button.isEnabled())
            request.call_args.args[3]({"enabled": True}, "")
            self.assertEqual(self.window.director_toggle_button.text(), "Auto-Director stoppen")
            self.assertEqual(self.window.vmix_host.text(), "ungespeichert")

    def test_network_api_button_shows_and_clears_generated_key(self):
        self._show_cameras()
        with patch.object(self.window.api, "request") as request:
            self.window.toggle_network_api()
            self.assertEqual(
                request.call_args.args[:3],
                ("POST", "/api/network/start", {"port": 8766}),
            )
            request.call_args.args[3]({"running": True, "port": 8766, "key": "test-key"}, "")
            self.assertEqual(self.window.network_api_key.text(), "test-key")
            self.window.rotate_network_api_key()
            self.assertEqual(request.call_args.args[:3], ("POST", "/api/network/rotate-key", {}))
            request.call_args.args[3]({"key": "new-key"}, "")
            self.assertEqual(self.window.network_api_key.text(), "new-key")
            self.window.toggle_network_api()
            self.assertEqual(request.call_args.args[:3], ("POST", "/api/network/stop", {}))
            request.call_args.args[3]({"running": False}, "")
            self.assertEqual(self.window.network_api_key.text(), "")

    def test_network_api_status_fits_long_list_of_addresses(self):
        previous_style = self.application.style().objectName()
        if "macOS" in QStyleFactory.keys():
            self.application.setStyle("macOS")
        window = NativeWindow("http://127.0.0.1:8765", None)
        try:
            window.resize(1200, 700)
            window.stack.setCurrentWidget(window.dashboard)
            status = window.network_api_status
            page = status.parentWidget()
            window.tabs.setCurrentWidget(page)
            window.show()
            addresses = [QHostAddress(f"192.168.10.{number}") for number in range(100, 125)]
            with patch("native_ui.QNetworkInterface.allAddresses", return_value=addresses):
                window._network_status_received({"running": True, "port": 8766}, "")
            self.application.processEvents()
            self.assertGreaterEqual(status.width(), page.width() * 0.7)
            self.assertGreaterEqual(status.height(), status.heightForWidth(status.width()))
            self.assertIn("http://192.168.10.124:8766", status.text())
        finally:
            window.close()
            self.application.setStyle(previous_style)

    def test_camera_header_preview_and_target_clicks_select_correct_camera(self):
        self._show_cameras()
        tile = self.window.camera_tiles["second"]
        with patch.object(self.window, "load_presets"):
            QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=QPoint(15, 20))
            self.assertEqual(self.window.selected_camera_id, "second")
            self.assertTrue(tile.selected)
            self.assertFalse(self.window.camera_tiles["first"].selected)

            self.window.camera_name.setText("Ungespeicherter Name")
            QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=tile.image_rect.center())
            self.assertEqual(self.window.camera_name.text(), "Ungespeicherter Name")

            first = self.window.camera_tiles["first"]
            QTest.mouseClick(first, Qt.MouseButton.LeftButton, pos=first.image_rect.center())
            self.assertEqual(self.window.selected_camera_id, "first")

            camera = self.window.camera_profiles[1]
            camera["targets"] = [{"id": 7, "x": 240, "y": 120, "w": 160, "h": 120}]
            tile.set_camera(camera)
            with patch.object(self.window.api, "request") as request:
                QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=tile.image_rect.center())
            self.assertEqual(
                request.call_args.args[:3],
                ("POST", "/api/cameras/second/target", {"target_id": 7}),
            )
            self.assertEqual(self.window.selected_camera_id, "second")

    def test_tile_follow_button_controls_its_camera_and_allows_stop_when_disconnected(self):
        self._show_cameras()
        tile = self.window.camera_tiles["second"]
        with patch.object(self.window.api, "request") as request:
            QTest.mouseClick(tile.follow_button, Qt.MouseButton.LeftButton)
            self.assertEqual(
                request.call_args.args[:3],
                ("POST", "/api/cameras/second/follow", {"enabled": True}),
            )
            self.assertEqual(self.window.selected_camera_id, "first")
            self.assertFalse(tile.follow_button.isEnabled())
            QTest.mouseClick(tile.follow_button, Qt.MouseButton.LeftButton)
            self.assertEqual(request.call_count, 1)
            request.call_args.args[3]({"enabled": True}, "")
            self.assertEqual(tile.follow_button.text(), "Auto-Follow stoppen")

            self.window.camera_profiles[1]["connected"] = False
            self.window._refresh_camera_tiles()
            self.assertTrue(tile.follow_button.isEnabled())
            with patch.object(self.window, "load_presets"):
                self.window.select_camera("second")
            self.assertTrue(self.window.follow_button.isEnabled())
            QTest.mouseClick(tile.follow_button, Qt.MouseButton.LeftButton)
            self.assertEqual(
                request.call_args.args[:3],
                ("POST", "/api/cameras/second/follow", {"enabled": False}),
            )
            request.call_args.args[3]({}, "PTZ-Stop fehlgeschlagen")
            self.assertTrue(tile.follow_button.isEnabled())
            self.assertIn("PTZ-Stop fehlgeschlagen", self.window.statusBar().currentMessage())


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
            self.assertEqual(window.zoom_speed.value(), 8)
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

    def test_follow_speed_percent_loads_and_saves_normalized_values(self):
        window = NativeWindow("http://127.0.0.1:8765", None)
        try:
            window.selected_camera_id = "camera"
            for percent in (1, 15, 35, 100):
                with self.subTest(percent=percent):
                    window._load_follow_form({"follow_speed": percent / 100})
                    self.assertEqual(window.follow_speed.value(), percent)
                    with patch.object(window.api, "request") as request:
                        window.save_follow_settings()
                    self.assertEqual(request.call_args.args[2]["speed"], percent / 100)
        finally:
            window.close()

    def test_zoom_speed_percent_loads_and_saves_normalized_values(self):
        window = NativeWindow("http://127.0.0.1:8765", None)
        try:
            window.selected_camera_id = "camera"
            for percent in (0, 1, 15, 35, 36, 100):
                with self.subTest(percent=percent):
                    window._load_follow_form({"zoom_speed": percent / 100})
                    self.assertEqual(window.zoom_speed.value(), percent)
                    with patch.object(window.api, "request") as request:
                        window.save_follow_settings()
                    self.assertEqual(request.call_args.args[2]["zoom_speed"], percent / 100)
        finally:
            window.close()

    def test_network_stream_address_validation(self):
        self.assertEqual(network_stream_url("udp", "239.1.2.3", 1234), "udp://239.1.2.3:1234")
        self.assertEqual(network_stream_url("tcp", "::1", 8080), "tcp://[::1]:8080")
        for address, port in (("", 1234), ("host/path", 1234), ("host", 0)):
            with self.subTest(address=address, port=port), self.assertRaises(ValueError):
                network_stream_url("udp", address, port)

    def test_network_source_preserves_saved_url_and_requires_address_on_protocol_change(self):
        window = NativeWindow("http://127.0.0.1:8765", None)
        try:
            window.camera_profiles = [{
                "id": "camera",
                "name": "Kamera",
                "rtsp_saved": True,
                "stream_protocol": "udp",
            }]
            window.selected_camera_id = "camera"
            window._load_selected_camera()
            with patch.object(window.api, "request") as request:
                window.save_camera()
            self.assertEqual(request.call_args.args[2]["rtsp_url"], "")

            window._credentials_received(
                {"rtsp_url": "udp://239.1.2.3:1234?fifo_size=10000"}, ""
            )
            with patch.object(window.api, "request") as request:
                window.save_camera()
            self.assertEqual(
                request.call_args.args[2]["rtsp_url"],
                "udp://239.1.2.3:1234?fifo_size=10000",
            )

            window.stream_address.clear()
            window.stream_port.setValue(0)
            window.stream_type.setCurrentIndex(window.stream_type.findData("tcp"))
            with patch.object(window.api, "request") as request:
                window.save_camera()
            request.assert_not_called()
        finally:
            window.close()

    def test_srt_mode_and_rtp_sdp_are_saved_in_the_encrypted_source_field(self):
        window = NativeWindow("http://127.0.0.1:8765", None)
        try:
            window._load_selected_camera()
            window.camera_name.setText("Kamera")
            window.stream_type.setCurrentIndex(window.stream_type.findData("srt"))
            window.stream_mode.setCurrentIndex(window.stream_mode.findData("listener"))
            window.stream_address.setText("127.0.0.1")
            window.stream_port.setValue(9000)
            window.stream_id.setText("camera/one")
            with patch.object(window.api, "request") as request:
                window.save_camera()
            self.assertEqual(
                request.call_args.args[2]["rtsp_url"],
                "srt://127.0.0.1:9000?mode=listener&streamid=camera%2Fone",
            )
            window.stream_type.setCurrentIndex(window.stream_type.findData("sdp"))
            window.stream_sdp.setPlainText("v=0\ns=Test\n")
            with patch.object(window.api, "request") as request:
                window.save_camera()
            self.assertEqual(
                request.call_args.args[2]["rtsp_url"], "sdp://dj0wCnM9VGVzdA=="
            )
        finally:
            window.close()

    def test_srt_mode_change_requires_a_new_address_and_preserves_revealed_options(self):
        window = NativeWindow("http://127.0.0.1:8765", None)
        try:
            window.camera_profiles = [{
                "id": "camera",
                "name": "Kamera",
                "rtsp_saved": True,
                "stream_protocol": "srt",
                "stream_mode": "caller",
            }]
            window.selected_camera_id = "camera"
            window._load_selected_camera()
            window.stream_mode.setCurrentIndex(window.stream_mode.findData("listener"))
            with patch.object(window.api, "request") as request:
                window.save_camera()
            request.assert_not_called()
            window.stream_mode.setCurrentIndex(window.stream_mode.findData("caller"))
            source = "srt://camera:9000?mode=caller&streamid=test&latency=500000"
            window._credentials_received({"rtsp_url": source}, "")
            with patch.object(window.api, "request") as request:
                window.save_camera()
            self.assertEqual(request.call_args.args[2]["rtsp_url"], source)
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
