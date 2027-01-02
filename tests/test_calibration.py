import asyncio
import tempfile
import unittest
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException

import app
from calibration import (
    CalibrationError, CameraCalibration, image_features, pulse_measurement,
    recommend_settings, scene_motion,
)


class SceneMotionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.frame = rng.integers(0, 256, (240, 320), dtype=np.uint8)
        self.reference, self.points = image_features(self.frame)

    def test_detects_translation_and_zoom(self):
        matrix = cv2.getRotationMatrix2D((160, 120), 0, 1.04)
        matrix[:, 2] += [8, -5]
        moved = cv2.warpAffine(self.frame, matrix, (320, 240))
        x, y, scale = scene_motion(self.reference, self.points, moved)
        self.assertAlmostEqual(x, 8, delta=0.5)
        self.assertAlmostEqual(y, -5, delta=0.5)
        self.assertAlmostEqual(scale, 1.04, delta=0.005)

    def test_rejects_scenes_without_usable_features(self):
        with self.assertRaises(CalibrationError):
            image_features(np.zeros((240, 320), dtype=np.uint8))

    def test_rejects_lost_features(self):
        with self.assertRaises(CalibrationError):
            scene_motion(self.reference, self.points, np.zeros_like(self.frame))

    def test_simulated_camera_zoom_survives_subpixel_position_drift(self):
        frame = SimulatedCamera().frame
        for x, y in ((-2.0, -0.5), (-1.75, 0.5), (1.25, -0.75)):
            with self.subTest(x=x, y=y):
                initial = cv2.getRotationMatrix2D((160, 120), 0, 1)
                initial[:, 2] += [x, y]
                reference, points = image_features(cv2.warpAffine(frame, initial, (320, 240)))
                zoomed = cv2.getRotationMatrix2D((160, 120), 0, 0.976)
                zoomed[:, 2] += [x, y]
                _, _, scale = scene_motion(
                    reference, points, cv2.warpAffine(frame, zoomed, (320, 240))
                )
                self.assertAlmostEqual(scale, 0.976, delta=0.003)

    def test_pulse_measures_video_delay_and_rejects_no_motion(self):
        samples = []
        for index in range(22):
            shift = 0 if index < 4 else 6
            matrix = np.float32([[1, 0, shift], [0, 1, 0]])
            frame = cv2.warpAffine(self.frame, matrix, (320, 240))
            samples.append((index * 0.05, frame))
        result = pulse_measurement(samples, 0.05, "pan")
        self.assertAlmostEqual(result["latency"], 0.15)
        self.assertAlmostEqual(result["displacement"], 6 / 320, delta=0.002)
        with self.assertRaises(CalibrationError):
            pulse_measurement([(i * 0.05, self.frame) for i in range(22)], 0.05, "pan")

    def test_recommendations_warn_for_variable_latency_and_stationary_person(self):
        pans = [
            {"latency": 0.1, "displacement": 0.02, "frame_interval": 0.05, "duration": 0.2},
            {"latency": 0.5, "displacement": 0.02, "frame_interval": 0.05, "duration": 0.2},
        ]
        zoom = {"latency": 0.2, "displacement": 0.02, "frame_interval": 0.05, "duration": 0.2}
        result = recommend_settings(pans, pans, zoom, [(0.0, 0.0)] * 8, 0.21)
        self.assertEqual(result["follow_speed"], 0.21)
        self.assertEqual(result["pan_pause_ms"], 550)
        self.assertEqual(result["zoom_pause_ms"], 250)
        self.assertEqual(len(result["warnings"]), 2)


class SimulatedCamera:
    def __init__(self):
        self.state_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.history_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.state = SimpleNamespace(
            connected=True, detection_error="", width=320, height=240,
            detection_frame_received_at=0, targets=[],
        )
        rng = np.random.default_rng(42)
        texture = np.full((240, 320), 100, dtype=np.uint8)
        for _ in range(150):
            x, y = int(rng.integers(8, 312)), int(rng.integers(8, 232))
            size, value = int(rng.integers(3, 9)), int(rng.integers(25, 236))
            cv2.rectangle(texture, (x - size, y - size), (x + size, y + size), value, -1)
            cv2.circle(texture, (x, y), int(rng.integers(1, 3)), 255 - value, -1)
        self.frame = cv2.GaussianBlur(texture, (3, 3), 0.7)
        self.history = [(time.monotonic() - 1, 0.0, 0.0, 0.0)]
        self.commands = []
        self.preset_returns = []

    def save_calibration_preset(self, cancel_event):
        if cancel_event.is_set():
            raise CalibrationError("Abgebrochen")
        return "test-preset"

    def _perform_ptz_locked(self, pan=0, tilt=0, zoom=0, stop=False):
        with self.history_lock:
            self.history.append((time.monotonic(), pan, tilt, zoom))
            self.commands.append((pan, tilt, zoom, stop))

    def _goto_preset_locked(self, token):
        self.preset_returns.append(token)

    def get_native_preview(self):
        now = time.monotonic()
        until = now - 0.08
        pan_position = tilt_position = zoom_position = 0.0
        with self.history_lock:
            history = self.history[:]
        for index, (at, pan, tilt, zoom) in enumerate(history):
            if at >= until:
                break
            end = min(until, history[index + 1][0]) if index + 1 < len(history) else until
            duration = max(0, end - at)
            pan_position += pan * duration * 360
            tilt_position += tilt * duration * 280
            zoom_position += zoom * duration * 0.8
        matrix = cv2.getRotationMatrix2D((160, 120), 0, 1 + zoom_position)
        matrix[0, 2] += pan_position
        matrix[1, 2] += tilt_position
        image = cv2.warpAffine(self.frame, matrix, (320, 240))
        return image, now, None, None

    def get_profile(self):
        return SimpleNamespace(follow_speed=0.15, detection_interval_ms=500)


class CalibrationWorkflowTests(unittest.TestCase):
    def test_full_simulated_camera_and_person_workflow(self):
        runtime = SimulatedCamera()
        calibration = CameraCalibration(runtime)
        calibration.OBSERVATION_SECONDS = 1.2
        calibration.start()
        self.assertTrue(calibration.wait(timeout=30))
        self.assertEqual(calibration.snapshot()["phase"], "awaiting_person", calibration.snapshot())
        self.assertEqual(runtime.preset_returns, ["test-preset"])
        self.assertEqual(sum(stop for _, _, _, stop in runtime.commands), 6)

        finished = threading.Event()

        def detect_person():
            started = time.monotonic()
            while not finished.wait(0.05):
                now = time.monotonic()
                with runtime.state_lock:
                    runtime.state.detection_frame_received_at = now
                    runtime.state.targets = [{
                        "id": 7, "x": 80 + (now - started) * 20,
                        "y": 60, "w": 60, "h": 150,
                    }]

        producer = threading.Thread(target=detect_person)
        producer.start()
        try:
            calibration.observe(7)
            self.assertTrue(calibration.wait(timeout=5))
        finally:
            finished.set()
            producer.join(timeout=2)
        status = calibration.snapshot()
        self.assertEqual(status["phase"], "ready", status)
        self.assertEqual(status["results"]["preset_token"], "test-preset")
        self.assertGreaterEqual(status["results"]["pan_latency_ms"], 50)
        self.assertLess(status["results"]["pan_latency_ms"], 500)
        self.assertGreaterEqual(status["results"]["zoom_latency_ms"], 50)
        self.assertLess(status["results"]["zoom_latency_ms"], 500)
        self.assertAlmostEqual(
            status["results"]["person_speed_percent_per_second"], 6.25, delta=0.5
        )
        self.assertGreater(status["results"]["follow_speed"], 0.02)
        self.assertLess(status["results"]["follow_speed"], 0.3)
        self.assertEqual(calibration.begin_apply()["preset_token"], "test-preset")
        calibration.finish_apply(True)
        self.assertEqual(calibration.snapshot()["phase"], "applied")

    def test_cancellation_stops_inflight_motion(self):
        runtime = SimulatedCamera()
        calibration = CameraCalibration(runtime)
        calibration.PULSE_SECONDS = 1
        with patch("calibration.pulse_measurement") as measurement:
            calibration.start()
            deadline = time.monotonic() + 3
            while not any(pan or tilt or zoom for pan, tilt, zoom, _ in runtime.commands) and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(any(pan for pan, _, _, _ in runtime.commands))
            calibration.cancel()
            self.assertTrue(calibration.wait(timeout=3))
        self.assertEqual(calibration.snapshot()["phase"], "cancelled")
        self.assertTrue(runtime.commands[-1][3])
        self.assertFalse(measurement.called)

    def test_manual_stop_cancels_and_other_controls_are_rejected(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Camera"))
        runtime.calibration._set("measuring", "running")

        async def exercise():
            with self.assertRaises(HTTPException) as follow_error:
                await app.toggle_camera_follow("camera", app.FollowToggle(enabled=True))
            self.assertEqual(follow_error.exception.status_code, 409)
            with self.assertRaises(HTTPException) as move_error:
                await app.move_camera_ptz("camera", app.PTZCommand(pan=0.5))
            self.assertEqual(move_error.exception.status_code, 409)
            await app.move_camera_ptz("camera", app.PTZCommand(stop=True))

        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "get_camera_runtime", return_value=runtime),
            patch.object(runtime, "perform_ptz") as perform,
        ):
            asyncio.run(exercise())
        self.assertTrue(runtime.calibration.cancel_event.is_set())
        perform.assert_called_once_with(0.0, 0.0, 0.0, True)

    def test_slow_calibration_stop_does_not_block_another_camera(self):
        slow = app.CameraRuntime(app.CameraProfile(id="slow", name="Slow"))
        other = app.CameraRuntime(app.CameraProfile(id="other", name="Other"))
        slow.calibration._set("measuring", "running")
        entered = threading.Event()
        release = threading.Event()

        def stop(**_kwargs):
            entered.set()
            release.wait(5)

        async def exercise():
            pending = asyncio.create_task(app.cancel_camera_calibration("slow"))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                status = await asyncio.wait_for(app.get_camera_status("other"), timeout=1)
                self.assertEqual(status["id"], "other")
            finally:
                release.set()
                await pending

        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "get_camera_runtime", side_effect=lambda key: {"slow": slow, "other": other}[key]),
            patch.object(slow, "perform_ptz", side_effect=stop),
        ):
            asyncio.run(exercise())

    def test_changed_profile_discards_unapplied_calibration(self):
        profile = app.CameraProfile(id="camera", name="Camera")
        runtime = app.CameraRuntime(profile)
        runtime.calibration._set("ready", "ready", {"follow_speed": 0.4})
        runtime.update_profile(profile.model_copy(update={"name": "Changed"}))
        self.assertEqual(runtime.calibration.snapshot()["phase"], "cancelled")
        self.assertIsNone(runtime.calibration.snapshot()["results"])

    def test_follow_pulse_uses_calibrated_timing(self):
        pulse = app.PanTiltPulse()
        self.assertEqual(pulse.apply(0.2, 0, 1, 10, 9.9, 0.5), (0.2, 0))
        self.assertAlmostEqual(pulse.deadline, 10.5)
        self.assertTrue(pulse.expire(10.5))
        pulse.stopped(10.5, 0.7)
        self.assertEqual(pulse.apply(0.2, 0, 1, 11, 11.1, 0.5), (0, 0))
        self.assertEqual(pulse.apply(0.2, 0, 1, 11.3, 11.3, 0.5), (0.2, 0))

    def test_apply_persists_recommendations_and_preset(self):
        profile = app.CameraProfile(id="camera", name="Camera", onvif_host="camera")
        runtime = app.CameraRuntime(profile)
        values = {
            "follow_speed": 0.25, "pan_pulse_ms": 240, "pan_pause_ms": 700,
            "zoom_speed": 0.15, "zoom_pulse_ms": 180, "zoom_pause_ms": 900,
            "preset_token": "saved-preset", "warnings": [],
        }
        runtime.calibration._set("ready", "ready", values)
        settings = app.VaultSettings(cameras=[profile]).model_dump()
        salt = b"camera-api-test!"
        key = app.derive_vault_key("test-password", salt)
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(app, "VAULT_PATH", Path(directory) / "vault.json"),
                patch.object(app, "vault_data", settings),
                patch.object(app, "vault_unlocked", True),
                patch.object(app, "vault_key", key),
                patch.object(app, "vault_salt", salt),
                patch.object(app, "get_camera_runtime", return_value=runtime),
                patch.object(
                    app, "sync_camera_runtimes",
                    side_effect=lambda: runtime.update_profile(app.camera_profiles()[0]),
                ),
            ):
                app.persist_vault_settings(settings)
                asyncio.run(app.apply_camera_calibration("camera"))
                stored, _, _ = app.decrypt_vault("test-password")
                saved = app.VaultSettings.model_validate(stored).cameras[0]
                self.assertEqual(saved.preset_token, "saved-preset")
                self.assertEqual((saved.pan_pulse_ms, saved.pan_pause_ms), (240, 700))
                self.assertEqual((saved.zoom_pulse_ms, saved.zoom_pause_ms), (180, 900))
                self.assertEqual(saved.follow_speed, 0.25)
                self.assertEqual(runtime.calibration.snapshot()["phase"], "applied")

    def test_ptz_stop_failure_is_reported(self):
        runtime = SimulatedCamera()
        calibration = CameraCalibration(runtime)

        def move(pan=0, tilt=0, zoom=0, stop=False):
            if stop:
                raise RuntimeError("Verbindung unterbrochen")

        with patch.object(runtime, "_perform_ptz_locked", side_effect=move):
            with self.assertRaisesRegex(CalibrationError, "PTZ-Stopp fehlgeschlagen"):
                calibration._pulse("pan", 1)

    def test_stream_loss_interrupts_and_stops_a_motion(self):
        runtime = SimulatedCamera()
        calibration = CameraCalibration(runtime)
        calibration.PULSE_SECONDS = 2
        read_frame = runtime.get_native_preview

        def disconnected():
            return (None, 0, None, None) if runtime.commands else read_frame()

        with (
            patch.object(runtime, "get_native_preview", side_effect=disconnected),
            patch("calibration.LOGGER.exception"),
        ):
            started = time.monotonic()
            with self.assertRaisesRegex(CalibrationError, "Videomessung fehlgeschlagen"):
                calibration._pulse("pan", 1)
            self.assertLess(time.monotonic() - started, 1.5)
        self.assertTrue(runtime.commands[-1][3])

    def test_failed_person_observation_can_be_retried_without_moving_camera(self):
        runtime = SimulatedCamera()
        calibration = CameraCalibration(runtime)
        calibration.OBSERVATION_SECONDS = 0.2
        calibration._set("awaiting_person", "ready")
        with patch("calibration.LOGGER.exception"):
            calibration.observe(7)
            self.assertTrue(calibration.wait(timeout=2))
        self.assertEqual(calibration.snapshot()["phase"], "awaiting_person")
        self.assertIn("Zu wenige", calibration.snapshot()["message"])
        self.assertEqual(runtime.commands, [])

    def test_observation_accepts_two_second_detection_intervals_with_jitter(self):
        runtime = SimulatedCamera()
        calibration = CameraCalibration(runtime)
        axis = {"latency": 0.1, "displacement": 0.02, "frame_interval": 0.05, "duration": 0.2}
        calibration.pan_results = [axis, axis]
        calibration.tilt_results = [axis, axis]
        calibration.zoom_result = axis
        calibration.preset_token = "preset"
        calibration.phase = "observing"

        class Clock:
            now = 100.0
            next_detection = 100.0

            def monotonic(self):
                return self.now

            def wait(self, seconds):
                self.now += seconds
                if self.now >= self.next_detection:
                    runtime.state.detection_frame_received_at = self.now
                    runtime.state.targets = [{
                        "id": 7, "x": (self.now - 100) * 2,
                        "y": 60, "w": 60, "h": 150,
                    }]
                    self.next_detection += 2.01
                return False

            def is_set(self):
                return False

        clock = Clock()
        calibration.cancel_event = clock
        with (
            patch("calibration.time", clock),
            patch.object(runtime, "get_profile", return_value=SimpleNamespace(
                follow_speed=0.15, detection_interval_ms=2000
            )),
        ):
            calibration._observe(7)
        self.assertEqual(calibration.snapshot()["phase"], "ready", calibration.snapshot())

    def test_failed_apply_keeps_proposal_available(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Camera"))
        runtime.calibration._set("ready", "ready", {"follow_speed": 0.4})
        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "get_camera_runtime", return_value=runtime),
            patch.object(app, "mutate_camera_profiles", side_effect=OSError("disk full")),
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                asyncio.run(app.apply_camera_calibration("camera"))
        self.assertEqual(runtime.calibration.snapshot()["phase"], "ready")
        self.assertEqual(runtime.calibration.snapshot()["results"]["follow_speed"], 0.4)


if __name__ == "__main__":
    unittest.main()
