import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from fastapi import HTTPException
import numpy as np
from pydantic import ValidationError

import app


class CameraProfileTests(unittest.TestCase):
    def test_video_device_persists_and_old_updates_do_not_reset_it(self):
        gpu = "cuda:GPU-12345678-1234-1234-1234-123456789abc"
        profiles = []

        def mutate(change):
            profiles[:] = change(profiles)

        async def exercise():
            created = await app.create_camera(app.CameraProfileInput(
                name="Kamera", rtsp_url="rtsp://camera/live", video_device=gpu
            ))
            await app.update_camera(created["id"], app.CameraProfileInput(name="Kamera"))
            self.assertEqual(profiles[0].video_device, gpu)
            with self.assertRaises(HTTPException) as error:
                await app.update_camera(created["id"], app.CameraProfileInput(
                    name="Kamera", rtsp_url="rtmp://camera/live"
                ))
            self.assertEqual(error.exception.status_code, 422)
            self.assertEqual(profiles[0].video_device, gpu)

        with patch.object(app, "vault_unlocked", True), patch.object(app, "mutate_camera_profiles", mutate):
            asyncio.run(exercise())

    def test_video_device_enumeration_uses_stable_gpu_uuids(self):
        gpu = "GPU-12345678-1234-1234-1234-123456789abc"
        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app.sys, "platform", "win32"),
            patch.object(app, "nvidia_devices", return_value=[
                {"index": "1", "name": "RTX 3060", "uuid": gpu},
                {"index": "0", "name": "Invalid", "uuid": ""},
            ]),
        ):
            result = asyncio.run(app.get_video_devices())
        self.assertEqual([device["id"] for device in result["devices"]], ["cpu", f"cuda:{gpu}"])
        self.assertIn("GPU 1", result["devices"][1]["name"])

    def test_gpu_stream_failure_stops_until_explicit_retry(self):
        gpu = "GPU-12345678-1234-1234-1234-123456789abc"
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", rtsp_url="rtsp://camera/live", video_device=f"cuda:{gpu}"
        ))
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read_with_timestamp.return_value = (False, None, 0)
        capture.error = "NVIDIA-Videodekodierung fehlgeschlagen"
        runtime.capture = capture
        thread = threading.Thread(target=runtime.capture_loop)
        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "get_camera_runtime", return_value=runtime),
            patch.object(runtime, "open_capture", return_value=None) as open_capture,
        ):
            thread.start()
            try:
                self.assertTrue(runtime.video_stopped.wait(timeout=2))
                time.sleep(0.3)
                open_capture.assert_not_called()
                self.assertFalse(runtime.snapshot()["connected"])
                self.assertIn("NVIDIA", runtime.snapshot()["error"])
                asyncio.run(app.retry_camera_video("camera"))
                deadline = time.monotonic() + 2
                while not open_capture.called and time.monotonic() < deadline:
                    time.sleep(0.01)
                open_capture.assert_called_once_with("rtsp://camera/live", f"cuda:{gpu}")
            finally:
                runtime.stop_event.set()
                thread.join(timeout=3)
            self.assertFalse(thread.is_alive())

    def test_changing_video_device_stops_old_capture_and_invalidates_detection(self):
        profile = app.CameraProfile(id="camera", name="Kamera", rtsp_url="rtsp://camera/live")
        runtime = app.CameraRuntime(profile)
        runtime.capture = Mock()
        capture = runtime.capture
        runtime.video_stopped.set()
        runtime.state.connected = True
        runtime.state.follow_enabled = True
        runtime.state.targets = [{"id": 1}]
        updated = profile.model_copy(update={
            "video_device": "cuda:GPU-12345678-1234-1234-1234-123456789abc"
        })
        runtime.update_profile(updated)
        capture.release.assert_called_once()
        self.assertFalse(runtime.video_stopped.is_set())
        self.assertFalse(runtime.state.connected)
        self.assertEqual(runtime.state.targets, [])
        self.assertGreater(runtime.detection_generation, 0)

    def test_slow_profile_update_does_not_hold_camera_registry_lock(self):
        profile = app.CameraProfile(id="camera", name="Kamera")
        runtime = Mock()
        updating = threading.Event()
        unblock = threading.Event()

        def update(_profile):
            updating.set()
            unblock.wait(timeout=3)

        runtime.update_profile.side_effect = update
        settings = app.VaultSettings(cameras=[profile]).model_dump()
        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "vault_data", settings),
            patch.object(app, "camera_runtimes", {"camera": runtime}),
            patch.object(app.director_runtime, "configure"),
        ):
            thread = threading.Thread(target=app.sync_camera_runtimes)
            thread.start()
            try:
                self.assertTrue(updating.wait(timeout=2))
                acquired = app.camera_runtimes_lock.acquire(timeout=0.2)
                if acquired:
                    app.camera_runtimes_lock.release()
                self.assertTrue(acquired, "slow profile update blocked the camera registry")
            finally:
                unblock.set()
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())

    def test_onvif_control_uses_bounded_network_timeouts(self):
        profile = app.CameraProfile(id="camera", name="Kamera", onvif_host="camera")
        with patch.object(app, "vault_unlocked", True), patch("onvif.ONVIFCamera") as camera:
            app.create_ptz_connection(profile)
        transport = camera.call_args.kwargs["transport"]
        self.assertEqual(transport.load_timeout, 2)
        self.assertEqual(transport.operation_timeout, 2)

    def test_concurrent_profile_syncs_do_not_restore_an_older_profile(self):
        old = app.CameraProfile(id="camera", name="Alt")
        new = old.model_copy(update={"name": "Neu"})
        runtime = Mock()
        updating = threading.Event()
        unblock = threading.Event()

        def update(profile):
            if profile.name == "Alt":
                updating.set()
                unblock.wait(timeout=3)

        runtime.update_profile.side_effect = update
        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "vault_data", app.VaultSettings(cameras=[old]).model_dump()),
            patch.object(app, "camera_runtimes", {"camera": runtime}),
            patch.object(app.director_runtime, "configure"),
        ):
            first = threading.Thread(target=app.sync_camera_runtimes)
            second = None
            first.start()
            try:
                self.assertTrue(updating.wait(timeout=2))
                app.vault_data = app.VaultSettings(cameras=[new]).model_dump()
                second = threading.Thread(target=app.sync_camera_runtimes)
                second.start()
            finally:
                unblock.set()
                first.join(timeout=3)
                if second is not None:
                    second.join(timeout=3)
            self.assertFalse(first.is_alive())
            self.assertIsNotNone(second)
            self.assertFalse(second.is_alive())
            self.assertEqual(
                [call.args[0].name for call in runtime.update_profile.call_args_list],
                ["Alt", "Neu"],
            )

    def test_unchanged_camera_does_not_block_updating_another_camera(self):
        slow_profile = app.CameraProfile(id="slow", name="Slow")
        fast_profile = app.CameraProfile(id="fast", name="Fast")
        slow = app.CameraRuntime(slow_profile)
        fast = app.CameraRuntime(fast_profile)
        updated = fast_profile.model_copy(update={"name": "Neu"})
        settings = app.VaultSettings(cameras=[slow_profile, updated]).model_dump()
        finished = threading.Event()

        def sync():
            app.sync_camera_runtimes()
            finished.set()

        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "vault_data", settings),
            patch.object(app, "camera_runtimes", {"slow": slow, "fast": fast}),
            patch.object(app.director_runtime, "configure"),
        ):
            with slow.control_lock:
                thread = threading.Thread(target=sync)
                thread.start()
                completed_while_busy = finished.wait(timeout=1.5)
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
            self.assertTrue(completed_while_busy)
            self.assertEqual(fast.get_profile().name, "Neu")

    def test_slow_vmix_request_does_not_block_local_camera_status(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Kamera"))
        entered = threading.Event()
        release = threading.Event()

        def fetch(_settings):
            entered.set()
            release.wait(timeout=5)
            return Mock(inputs=[], active_input_key=None, active_input_title="")

        async def run():
            request = asyncio.create_task(app.list_vmix_inputs())
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                status = await asyncio.wait_for(app.get_camera_status("camera"), timeout=1.5)
                self.assertEqual(status["id"], "camera")
                self.assertFalse(request.done())
            finally:
                release.set()
                await request

        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "get_camera_runtime", return_value=runtime),
            patch.object(app, "fetch_vmix_status", side_effect=fetch),
        ):
            asyncio.run(run())

    def test_preview_remains_live_while_detection_is_busy(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", rtsp_url="rtsp://camera/stream"
        ))
        detecting = threading.Event()
        finish_detection = threading.Event()

        class FakeCapture:
            def isOpened(self):
                return True

            def read_with_timestamp(self):
                time.sleep(0.01)
                return True, np.zeros((24, 32, 3), dtype=np.uint8), time.monotonic()

        def blocked_detection(*_args):
            detecting.set()
            finish_detection.wait(timeout=3)
            return []

        runtime.capture = FakeCapture()
        threads = [
            threading.Thread(target=runtime.capture_loop, daemon=True),
            threading.Thread(target=runtime.detection_loop, daemon=True),
        ]
        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "NATIVE_DESKTOP", True),
            patch.object(app.director_runtime, "is_enabled", return_value=False),
            patch("app.detect_targets", side_effect=blocked_detection),
        ):
            try:
                for thread in threads:
                    thread.start()
                self.assertTrue(detecting.wait(timeout=2))
                deadline = time.monotonic() + 2
                first = 0
                while time.monotonic() < deadline:
                    _, current, _, _ = runtime.get_native_preview()
                    if first and current > first:
                        break
                    if current and not first:
                        first = current
                    time.sleep(0.01)
                else:
                    self.fail("preview stopped while detection was blocked")
            finally:
                runtime.stop_event.set()
                runtime.invalidate_detection()
                finish_detection.set()
                for thread in threads:
                    thread.join(timeout=3)
                    self.assertFalse(thread.is_alive())

    def test_web_preview_draws_only_when_a_preview_is_due(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", rtsp_url="rtsp://camera/stream"
        ))
        runtime.state.targets = [{"id": 1, "x": 1, "y": 1, "w": 10, "h": 10}]

        class FakeCapture:
            count = 0

            def isOpened(self):
                return True

            def read_with_timestamp(self):
                self.count += 1
                if self.count == 4:
                    runtime.stop_event.set()
                return True, np.zeros((24, 32, 3), dtype=np.uint8), 10.0 + self.count

        runtime.capture = FakeCapture()
        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "NATIVE_DESKTOP", False),
            patch.object(app.director_runtime, "is_enabled", return_value=False),
            patch("app.time.monotonic", return_value=10.0),
            patch("app.cv2.rectangle", wraps=app.cv2.rectangle) as rectangle,
        ):
            runtime.capture_loop()
        self.assertEqual(runtime.capture.count, 4)
        self.assertEqual(rectangle.call_count, 1)
        self.assertIsNotNone(runtime.frame)

    def test_director_capture_keeps_latest_frame_without_resizing(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", rtsp_url="rtsp://camera/stream"
        ))
        frames = [np.full((24, 32, 3), value, dtype=np.uint8) for value in (1, 2, 3)]

        class FakeCapture:
            count = 0

            def isOpened(self):
                return True

            def read_with_timestamp(self):
                frame = frames[self.count]
                self.count += 1
                if self.count == len(frames):
                    runtime.stop_event.set()
                return True, frame, float(self.count)

        runtime.capture = FakeCapture()
        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "NATIVE_DESKTOP", True),
            patch.object(app.director_runtime, "is_enabled", return_value=True),
            patch("app.cv2.resize", wraps=app.cv2.resize) as resize,
        ):
            runtime.capture_loop()
        frame, received_at = runtime.get_director_frame()
        self.assertIs(frame, frames[-1])
        self.assertEqual(received_at, 3.0)
        resize.assert_not_called()

    def test_old_detection_is_discarded_after_camera_change(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Kamera"))
        detecting = threading.Event()
        finish_detection = threading.Event()

        def blocked_detection(*_args):
            detecting.set()
            finish_detection.wait(timeout=3)
            return [(10, 10, 20, 20)]

        thread = threading.Thread(target=runtime.detection_loop, daemon=True)
        with patch("app.detect_targets", side_effect=blocked_detection):
            try:
                thread.start()
                with runtime.detection_condition:
                    runtime.pending_detection = (
                        np.zeros((24, 32, 3), dtype=np.uint8),
                        time.monotonic(),
                        runtime.get_profile(),
                        runtime.detection_generation,
                    )
                    runtime.detection_condition.notify()
                self.assertTrue(detecting.wait(timeout=2))
                runtime.update_profile(runtime.get_profile().model_copy(update={"tracking_mode": "face"}))
                finish_detection.set()
                time.sleep(0.05)
                self.assertEqual(runtime.state.targets, [])
                self.assertEqual(runtime.state.detection_runs, 0)
            finally:
                runtime.stop_event.set()
                runtime.invalidate_detection()
                finish_detection.set()
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())

    def test_onvif_roundtrip_performs_fresh_requests_and_clears_failed_measurements(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera"
        ))
        ptz = Mock()
        ptz.GetStatus.side_effect = [None, RuntimeError("offline")]
        camera = Mock()
        camera.create_media_service.return_value.GetProfiles.return_value = [Mock(token="profile")]
        camera.create_ptz_service.return_value = ptz
        samples = []

        class FakeStopEvent:
            stopped = False

            def is_set(self):
                return self.stopped

            def wait(self, _seconds):
                samples.append((runtime.state.ptz_connected, runtime.state.ptz_roundtrip_ms))
                if len(samples) == 2:
                    self.stopped = True

        runtime.stop_event = FakeStopEvent()
        runtime.motion_lock = MagicMock()
        with patch.object(app, "vault_unlocked", True), patch.object(
            app, "create_ptz_connection", return_value=camera
        ) as connect, patch("app.time.monotonic", side_effect=[10.0, 10.037, 20.0]):
            runtime.ptz_keepalive_loop()
        self.assertEqual(connect.call_count, 1)
        self.assertEqual(connect.call_args.kwargs["transport"].operation_timeout, 2)
        self.assertEqual(ptz.GetStatus.call_count, 2)
        self.assertTrue(samples[0][0])
        self.assertAlmostEqual(samples[0][1], 37)
        self.assertEqual(samples[1], (False, None))
        self.assertEqual(runtime.state.ptz_error, "offline")
        runtime.motion_lock.__enter__.assert_not_called()

    def test_latest_frame_capture_releases_on_reader_thread_after_read_returns(self):
        class BlockingCapture:
            def __init__(self):
                self.reading = threading.Event()
                self.unblock = threading.Event()
                self.released = threading.Event()
                self.released_during_read = False

            def read(self):
                self.reading.set()
                self.unblock.wait(timeout=2)
                self.reading.clear()
                return False, None

            def release(self):
                self.released_during_read = self.reading.is_set()
                self.released.set()

        capture = BlockingCapture()
        latest = app.LatestFrameCapture(capture)
        self.assertTrue(capture.reading.wait(timeout=1))
        releasing = threading.Thread(target=latest.release)
        releasing.start()
        self.assertFalse(capture.released.wait(timeout=0.05))
        capture.unblock.set()
        releasing.join(timeout=2)
        self.assertTrue(capture.released.wait(timeout=1))
        self.assertFalse(capture.released_during_read)

    def test_latest_frame_capture_skips_frames_that_arrive_while_processing(self):
        class FakeCapture:
            def __init__(self):
                self.frame = 0
                self.stopped = False

            def read(self):
                time.sleep(0.001)
                if self.stopped:
                    return False, None
                self.frame += 1
                return True, self.frame

            def isOpened(self):
                return not self.stopped

            def release(self):
                self.stopped = True

        capture = FakeCapture()
        latest = app.LatestFrameCapture(capture)
        try:
            time.sleep(0.02)
            ok, first_frame = latest.read()
            self.assertTrue(ok)
            self.assertGreater(first_frame, 1)

            time.sleep(0.01)
            ok, next_frame = latest.read()
            self.assertTrue(ok)
            self.assertGreater(next_frame, first_frame)
        finally:
            latest.release()

    def test_legacy_camera_settings_migrate_to_an_encrypted_profile_shape(self):
        settings = app.VaultSettings(
            rtsp_url="rtsp://operator:secret@camera/stream",
            onvif_host="camera.local",
            onvif_password="private",
            tracking_mode="upper_body",
        )

        self.assertEqual(len(settings.cameras), 1)
        self.assertEqual(settings.cameras[0].name, "Kamera 1")
        self.assertEqual(settings.cameras[0].rtsp_url, settings.rtsp_url)
        self.assertEqual(settings.cameras[0].onvif_password, settings.onvif_password)
        self.assertEqual(settings.cameras[0].tracking_mode, "upper_body")

    def test_video_protocol_is_derived_from_existing_stream_url(self):
        for url, expected in (
            ("rtsp://operator:secret@camera/stream", "rtsp"),
            ("rtmp://camera/live", "rtmp"),
            ("srt://camera:1234?mode=listener", "srt"),
            ("sdp://dj0w", "sdp"),
            ("udp://239.1.2.3:1234", "udp"),
            ("tcp://camera:1234", "tcp"),
        ):
            with self.subTest(protocol=expected):
                self.assertEqual(app.stream_protocol(url), expected)
        self.assertEqual(app.srt_mode("srt://camera:1234?mode=listener"), "listener")
        self.assertEqual(app.srt_mode("srt://camera:1234"), "caller")

    def test_camera_limit_is_enforced_by_vault_validation(self):
        profiles = [
            app.CameraProfile(id=f"camera-{index}", name=f"Kamera {index}")
            for index in range(app.MAX_CAMERAS + 1)
        ]

        with self.assertRaises(ValidationError):
            app.VaultSettings(cameras=profiles)

    def test_vmix_input_mappings_are_unique_across_camera_roles(self):
        first = app.CameraProfile(
            id="first",
            name="Kanzel",
            vmix_fullscreen_input="full-camera",
        )
        second = app.CameraProfile(
            id="second",
            name="Totale",
            vmix_presentation_input="full-camera",
        )
        with self.assertRaises(HTTPException):
            app.ensure_unique_vmix_inputs([first, second])

    def test_detection_interval_allows_20ms_and_rejects_smaller_values(self):
        config = app.CameraProfileInput(name="Kanzel", detection_interval_ms=20)
        self.assertEqual(config.detection_interval_ms, 20)
        with self.assertRaises(ValidationError):
            app.CameraProfileInput(name="Kanzel", detection_interval_ms=19)

    def test_follow_speed_range_is_consistent_across_profile_and_api_models(self):
        models = (
            (app.FollowSettings, "speed", {"zone": {}}),
            (app.CameraFollowSettings, "speed", {}),
            (app.CameraProfile, "follow_speed", {"id": "camera", "name": "Kamera"}),
            (app.CameraProfileInput, "follow_speed", {"name": "Kamera"}),
            (app.VaultSettings, "follow_speed", {}),
            (app.LegacyBrowserSettings, "follow_speed", {}),
        )
        for model, field, defaults in models:
            for speed in (0.01, 0.15, 0.35, 1.0):
                with self.subTest(model=model.__name__, speed=speed):
                    self.assertEqual(getattr(model(**defaults, **{field: speed}), field), speed)
            for speed in (0, 1.01):
                with self.subTest(model=model.__name__, speed=speed), self.assertRaises(ValidationError):
                    model(**defaults, **{field: speed})

    def test_target_frame_and_center_tolerance_are_validated(self):
        profile = app.CameraProfile(
            id="camera",
            name="Kanzel",
            target_frame_height=0.75,
            center_tolerance_px=180,
        )
        self.assertEqual(profile.target_frame_height, 0.75)
        self.assertEqual(profile.center_tolerance_px, 180)
        self.assertEqual(
            app.CameraProfileInput(name="Kanzel", center_tolerance_px=10).center_tolerance_px,
            10,
        )
        with self.assertRaises(ValidationError):
            app.CameraProfileInput(name="Kanzel", target_frame_height=0.1)
        with self.assertRaises(ValidationError):
            app.CameraProfileInput(name="Kanzel", center_tolerance_px=9)

    def test_zoom_settings_validate_and_old_profiles_keep_speed_fallback(self):
        profile = app.CameraProfile(id="camera", name="Kamera", follow_speed=0.08)
        self.assertEqual(
            (profile.zoom_tolerance_percent, profile.zoom_delay_seconds, profile.zoom_speed),
            (10, 0, None),
        )
        self.assertEqual(
            app.camera_follow_velocity(
                {"x": 0, "y": 0, "w": 100, "h": 480},
                640, 480, 0.8, profile.follow_speed,
                zoom_speed=profile.zoom_speed,
            )[2],
            -0.08,
        )
        for field, value in (
            ("zoom_tolerance_percent", 51),
            ("zoom_delay_seconds", -0.1),
            ("zoom_speed", 1.01),
            ("zoom_pulse_ms", 49),
            ("zoom_pause_ms", 5001),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                app.CameraFollowSettings(**{field: value})

    def test_zoom_speed_accepts_zero_to_one_across_camera_models(self):
        models = (
            (app.CameraFollowSettings, {}),
            (app.CameraProfile, {"id": "camera", "name": "Kamera"}),
            (app.CameraProfileInput, {"name": "Kamera"}),
        )
        for model, defaults in models:
            for speed in (0, 0.01, 0.15, 0.35, 0.36, 1):
                with self.subTest(model=model.__name__, speed=speed):
                    self.assertEqual(model(**defaults, zoom_speed=speed).zoom_speed, speed)
            for speed in (-0.01, 1.01):
                with self.subTest(model=model.__name__, speed=speed), self.assertRaises(ValidationError):
                    model(**defaults, zoom_speed=speed)

    def test_camera_runtime_state_is_independent_and_does_not_expose_secrets(self):
        first = app.CameraRuntime(
            app.CameraProfile(
                id="first",
                name="Kanzel",
                rtsp_url="rtsp://operator:secret@camera/stream",
                onvif_password="private",
            )
        )
        second = app.CameraRuntime(
            app.CameraProfile(id="second", name="Totale")
        )

        first_targets = first.assign_target_ids([(10, 10, 20, 20)])
        second_targets = second.assign_target_ids([(50, 50, 30, 30)])
        first.selected_target_id = first_targets[0]["id"]
        first.update_state(follow_enabled=True)

        self.assertEqual(first_targets[0]["id"], second_targets[0]["id"])
        self.assertEqual(first.selected_target_id, 1)
        self.assertIsNone(second.selected_target_id)
        self.assertTrue(first.state.follow_enabled)
        self.assertFalse(second.state.follow_enabled)
        status = first.snapshot()
        self.assertNotIn("rtsp_url", status)
        self.assertNotIn("onvif_password", status)

    def test_target_smoothing_reduces_size_jumps_and_follows_sustained_movement(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Kamera"))
        first = runtime.assign_target_ids([(100, 100, 100, 200)], 1.0)[0]
        cropped = runtime.assign_target_ids([(100, 100, 100, 100)], 1.1)[0]
        self.assertEqual(cropped["id"], first["id"])
        self.assertGreater(cropped["h"], 180)
        self.assertLess(cropped["h"], 200)
        self.assertEqual(cropped["raw_box"]["h"], 100)

        for index in range(1, 11):
            moved = runtime.assign_target_ids([(100 + 20 * index, 100, 100, 200)], 1.1 + index * 0.2)[0]
        self.assertEqual(moved["id"], first["id"])
        self.assertGreater(moved["x"], 240)
        self.assertLess(moved["x"], 300)

    def test_target_smoothing_is_reset_on_loss_and_profile_change(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Kamera"))
        first = runtime.assign_target_ids([(100, 100, 100, 200)], 1.0)[0]
        runtime.assign_target_ids([(110, 100, 100, 200)], 1.1)
        runtime.assign_target_ids([], 1.2)
        new = runtime.assign_target_ids([(120, 100, 100, 200)], 1.3)[0]
        self.assertNotEqual(first["id"], new["id"])
        self.assertEqual(new["x"], 120)

        runtime.update_profile(runtime.get_profile().model_copy(update={"tracking_mode": "face"}))
        after_change = runtime.assign_target_ids([(130, 100, 100, 200)], 1.4)[0]
        self.assertEqual(after_change["x"], 130)

    def test_smoothing_uses_elapsed_time_not_number_of_detections(self):
        slow = app.CameraRuntime(app.CameraProfile(id="slow", name="Langsam"))
        fast = app.CameraRuntime(app.CameraProfile(id="fast", name="Schnell"))
        for runtime in (slow, fast):
            runtime.assign_target_ids([(100, 100, 100, 200)], 1.0)
        slow_result = slow.assign_target_ids([(120, 100, 100, 100)], 1.5)[0]
        for index in range(1, 26):
            fast_result = fast.assign_target_ids(
                [(120, 100, 100, 100)], 1.0 + index * 0.02
            )[0]
        self.assertEqual(
            (fast_result["x"], fast_result["h"]),
            (slow_result["x"], slow_result["h"]),
        )

    def test_follow_settings_keep_tracking_active_but_connection_changes_stop_it(self):
        runtime = app.CameraRuntime(
            app.CameraProfile(id="camera", name="Kanzel", rtsp_url="rtsp://camera/stream")
        )
        runtime.state.follow_enabled = True
        runtime.state.follow_state = "Folgt Ziel"

        runtime.update_profile(runtime.get_profile().model_copy(update={"follow_speed": 0.4}))

        self.assertTrue(runtime.state.follow_enabled)
        self.assertEqual(runtime.state.follow_state, "Folgt Ziel")

        runtime.update_profile(
            runtime.get_profile().model_copy(update={"target_frame_height": 0.7})
        )

        self.assertTrue(runtime.state.follow_enabled)

        runtime.update_profile(runtime.get_profile().model_copy(update={"tracking_mode": "face"}))

        self.assertFalse(runtime.state.follow_enabled)
        self.assertEqual(runtime.state.follow_state, "Einstellungen geändert")

    def test_camera_api_keeps_credentials_private_and_preserves_blank_passwords(self):
        names = (
            "rtsp_url",
            "onvif_host",
            "onvif_port",
            "onvif_username",
            "onvif_password",
            "tracking_mode",
            "detection_interval_ms",
            "person_model_id",
            "follow_zone",
            "follow_speed",
            "lost_target_action",
            "lost_target_delay_seconds",
            "fallback_preset_token",
            "selected_target_id",
            "vault_key",
            "vault_salt",
            "vault_data",
            "vault_unlocked",
            "VAULT_PATH",
        )
        previous = {name: getattr(app, name) for name in names}
        previous_state = vars(app.state).copy()
        with tempfile.TemporaryDirectory() as directory:
            app.VAULT_PATH = Path(directory) / "vault.json"
            salt = b"camera-api-test!"
            key = app.derive_vault_key("test-password", salt)
            app.vault_key = key
            app.vault_salt = salt
            app.vault_unlocked = True
            app.persist_vault_settings(app.VaultSettings().model_dump())
            try:
                async def exercise_routes():
                    with patch("app.sync_camera_runtimes"):
                        await app.update_director_settings(
                            app.DirectorSettings(
                                vmix_host="vmix.local",
                                switch_dwell_ms=50,
                            )
                        )
                        saved_director = app.VaultSettings.model_validate(
                            app.vault_data
                        ).director
                        self.assertEqual(saved_director.vmix_host, "vmix.local")
                        self.assertEqual(saved_director.switch_dwell_ms, 50)

                        created = await app.create_camera(
                            app.CameraProfileInput(
                                name="Kanzel",
                                rtsp_url="rtsp://operator:secret@camera/stream",
                                onvif_host="camera.local",
                                onvif_username="operator",
                                onvif_password="private-onvif",
                                vmix_fullscreen_input="input-full",
                                vmix_presentation_input="input-presentation",
                            )
                        )
                        camera_id = created["id"]
                        stored = app.VAULT_PATH.read_text(encoding="utf-8")
                        self.assertNotIn("secret@camera", stored)
                        self.assertNotIn("private-onvif", stored)
                        listed = await app.list_cameras()
                        self.assertEqual(len(listed["cameras"]), 1)
                        self.assertNotIn(
                            "rtsp_url",
                            listed["cameras"][0],
                        )
                        self.assertNotIn(
                            "onvif_password",
                            listed["cameras"][0],
                        )
                        self.assertEqual(
                            listed["cameras"][0]["vmix_fullscreen_input"],
                            "input-full",
                        )
                        self.assertEqual(
                            listed["cameras"][0]["target_frame_height"],
                            0.82,
                        )
                        self.assertEqual(
                            listed["cameras"][0]["center_tolerance_px"],
                            150,
                        )
                        await app.configure_camera_follow(
                            camera_id,
                            app.CameraFollowSettings(
                                speed=1.0,
                                target_frame_height=0.75,
                                center_tolerance_px=180,
                                zoom_tolerance_percent=25,
                                zoom_delay_seconds=1.5,
                                zoom_speed=0.04,
                                zoom_pulse_ms=300,
                                zoom_pause_ms=700,
                            ),
                        )
                        self.assertEqual(
                            (
                                app.get_camera_profile(camera_id).target_frame_height,
                                app.get_camera_profile(camera_id).center_tolerance_px,
                            ),
                            (0.75, 180),
                        )
                        saved, _, _ = app.decrypt_vault("test-password")
                        self.assertEqual(
                            app.VaultSettings.model_validate(saved).cameras[0].follow_speed,
                            1.0,
                        )
                        revealed = await app.reveal_camera_credentials(
                            camera_id,
                            app.VaultPasswordCheck(master_password="test-password"),
                        )
                        self.assertEqual(
                            json.loads(revealed.body),
                            {
                                "rtsp_url": "rtsp://operator:secret@camera/stream",
                                "onvif_password": "private-onvif",
                            },
                        )
                        await app.update_camera(
                            camera_id,
                            app.CameraProfileInput(
                                name="Kanzel links",
                                onvif_host="camera.local",
                                follow_speed=1.0,
                                vmix_fullscreen_input="input-full",
                                vmix_presentation_input="input-presentation",
                            ),
                        )
                        profile = app.get_camera_profile(camera_id)
                        self.assertEqual(
                            profile.rtsp_url,
                            "rtsp://operator:secret@camera/stream",
                        )
                        self.assertEqual(profile.onvif_password, "private-onvif")
                        self.assertEqual(profile.target_frame_height, 0.75)
                        self.assertEqual(profile.center_tolerance_px, 180)
                        self.assertEqual(profile.follow_speed, 1.0)
                        self.assertEqual(
                            (profile.zoom_tolerance_percent, profile.zoom_delay_seconds, profile.zoom_speed),
                            (25, 1.5, 0.04),
                        )
                        self.assertEqual((profile.zoom_pulse_ms, profile.zoom_pause_ms), (300, 700))
                        listed = (await app.list_cameras())["cameras"][0]
                        self.assertEqual(
                            (listed["zoom_tolerance_percent"], listed["zoom_delay_seconds"], listed["zoom_speed"]),
                            (25, 1.5, 0.04),
                        )
                        self.assertEqual((listed["zoom_pulse_ms"], listed["zoom_pause_ms"]), (300, 700))
                        for zoom_speed in (0.0, 1.0):
                            await app.configure_camera_follow(
                                camera_id,
                                app.CameraFollowSettings(speed=1.0, zoom_speed=zoom_speed),
                            )
                            saved, _, _ = app.decrypt_vault("test-password")
                            self.assertEqual(
                                app.VaultSettings.model_validate(saved).cameras[0].zoom_speed,
                                zoom_speed,
                            )
                            await app.update_camera(
                                camera_id,
                                app.CameraProfileInput(
                                    name="Kanzel links",
                                    onvif_host="camera.local",
                                    vmix_fullscreen_input="input-full",
                                    vmix_presentation_input="input-presentation",
                                ),
                            )
                            self.assertEqual(app.get_camera_profile(camera_id).zoom_speed, zoom_speed)
                        await app.update_camera(
                            camera_id,
                            app.CameraProfileInput(
                                name="Kanzel links",
                                rtsp_url="udp://239.1.2.3:1234",
                                onvif_host="camera.local",
                                vmix_fullscreen_input="input-full",
                                vmix_presentation_input="input-presentation",
                            ),
                        )
                        listed = (await app.list_cameras())["cameras"][0]
                        self.assertEqual(listed["stream_protocol"], "udp")
                        self.assertNotIn("rtsp_url", listed)
                        await app.update_camera(
                            camera_id,
                            app.CameraProfileInput(name="Kanzel links"),
                        )
                        self.assertEqual(
                            app.get_camera_profile(camera_id).rtsp_url,
                            "udp://239.1.2.3:1234",
                        )
                        await app.delete_camera_credential(
                            camera_id,
                            app.CredentialRemoval(kind="rtsp"),
                        )
                        self.assertEqual(app.get_camera_profile(camera_id).rtsp_url, "")
                        await app.delete_camera(camera_id)
                        self.assertEqual(app.camera_profiles(), [])
                        with self.assertRaises(HTTPException):
                            app.get_camera_profile(camera_id)

                asyncio.run(exercise_routes())
            finally:
                for name, value in previous.items():
                    setattr(app, name, value)
                app.update_state(**previous_state)


if __name__ == "__main__":
    unittest.main()
