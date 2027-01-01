import threading
import time
import unittest
import urllib.parse
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

import app
from director import (
    CutDecision,
    DirectorDecisionEngine,
    DirectorSettings,
    face_frontalness,
    parse_vmix_status,
)


class DirectorTests(unittest.TestCase):
    def setUp(self):
        self.fullscreen_settings = DirectorSettings()
        self.first = app.CameraProfile(
            id="first",
            name="Kanzel",
            vmix_fullscreen_input="full-first",
            vmix_presentation_input="present-first",
        )
        self.second = app.CameraProfile(
            id="second",
            name="Totale",
            vmix_fullscreen_input="full-second",
            vmix_presentation_input="present-second",
        )

    def test_slow_camera_head_pose_does_not_block_another_camera(self):
        slow = app.CameraRuntime(self.first)
        fast = app.CameraRuntime(self.second)
        started = threading.Event()
        unblock = threading.Event()
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        for runtime in (slow, fast):
            runtime.director_frame = frame
            runtime.director_frame_at = time.monotonic()
            runtime.state.connected = True
            runtime.state.width = 32
            runtime.state.height = 24
            runtime.state.targets = [{"id": 1, "x": 1, "y": 1, "w": 20, "h": 20}]

        def fake_pose(_frame, _bounds, detector):
            if detector is slow.pose_detector:
                started.set()
                unblock.wait(timeout=3)
            return 0.9

        threads = [
            threading.Thread(target=runtime.head_pose_loop, daemon=True)
            for runtime in (slow, fast)
        ]
        with (
            patch.object(app.director_runtime, "is_enabled", return_value=True),
            patch("app.detect_head_pose_score", side_effect=fake_pose),
        ):
            try:
                for thread in threads:
                    thread.start()
                self.assertTrue(started.wait(timeout=2))
                deadline = time.monotonic() + 1
                while time.monotonic() < deadline and fast.state.head_pose_score != 0.9:
                    time.sleep(0.01)
                self.assertEqual(fast.state.head_pose_score, 0.9)
                self.assertEqual(slow.state.head_pose_score, 0.0)
            finally:
                slow.stop_event.set()
                fast.stop_event.set()
                unblock.set()
                for thread in threads:
                    thread.join(timeout=3)
                    self.assertFalse(thread.is_alive())

    def test_head_pose_resizes_the_latest_frame_for_inference(self):
        runtime = app.CameraRuntime(self.first)
        runtime.director_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        runtime.director_frame_at = time.monotonic()
        runtime.state.connected = True
        runtime.state.width = 1920
        runtime.state.height = 1080
        runtime.state.targets = [{"id": 1, "x": 100, "y": 100, "w": 200, "h": 400}]
        processed = threading.Event()
        shapes = []

        def fake_pose(frame, _bounds, _detector):
            shapes.append(frame.shape)
            processed.set()
            return 0.9

        thread = threading.Thread(target=runtime.head_pose_loop, daemon=True)
        with (
            patch.object(app.director_runtime, "is_enabled", return_value=True),
            patch("app.detect_head_pose_score", side_effect=fake_pose),
        ):
            try:
                thread.start()
                self.assertTrue(processed.wait(timeout=2))
            finally:
                runtime.stop_event.set()
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
        self.assertEqual(shapes, [(360, 640, 3)])

    def test_head_pose_discards_frame_invalidated_during_resize(self):
        runtime = app.CameraRuntime(self.first)
        runtime.director_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        runtime.director_frame_at = time.monotonic()
        runtime.state.connected = True
        runtime.state.width = 1920
        runtime.state.height = 1080
        runtime.state.targets = [{"id": 1, "x": 100, "y": 100, "w": 200, "h": 400}]
        resizing = threading.Event()
        resume = threading.Event()
        resized = threading.Event()
        original_resize = app.cv2.resize

        def blocked_resize(*args, **kwargs):
            resizing.set()
            resume.wait(timeout=3)
            result = original_resize(*args, **kwargs)
            resized.set()
            return result

        thread = threading.Thread(target=runtime.head_pose_loop, daemon=True)
        with (
            patch.object(app.director_runtime, "is_enabled", return_value=True),
            patch("app.cv2.resize", side_effect=blocked_resize),
            patch("app.detect_head_pose_score") as fake_pose,
        ):
            try:
                thread.start()
                self.assertTrue(resizing.wait(timeout=2))
                runtime.invalidate_detection()
                self.assertEqual(runtime.get_director_frame(), (None, 0.0))
                resume.set()
                self.assertTrue(resized.wait(timeout=2))
                time.sleep(0.05)
                fake_pose.assert_not_called()
                self.assertEqual(runtime.state.head_pose_score, 0.0)
            finally:
                runtime.stop_event.set()
                resume.set()
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())

    def test_head_pose_reports_resize_errors(self):
        runtime = app.CameraRuntime(self.first)
        runtime.director_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        runtime.director_frame_at = time.monotonic()
        runtime.state.connected = True
        runtime.state.width = 1920
        runtime.state.height = 1080
        runtime.state.targets = [{"id": 1, "x": 100, "y": 100, "w": 200, "h": 400}]
        thread = threading.Thread(target=runtime.head_pose_loop, daemon=True)
        with (
            patch.object(app.director_runtime, "is_enabled", return_value=True),
            patch("app.cv2.resize", side_effect=RuntimeError("resize failed")),
            self.assertLogs("uvicorn.error", level="ERROR"),
        ):
            try:
                thread.start()
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline and not runtime.state.head_pose_error:
                    time.sleep(0.01)
                self.assertEqual(runtime.state.head_pose_error, "resize failed")
                self.assertTrue(thread.is_alive())
            finally:
                runtime.stop_event.set()
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())

    def test_camera_director_status_does_not_wait_for_director_network_lock(self):
        director = app.DirectorRuntime()
        director.settings.enabled = True
        director.enabled_event.set()
        with patch.object(app, "vault_unlocked", True):
            result = []
            thread = threading.Thread(target=lambda: result.append(director.is_enabled()))
            with director.settings_lock:
                thread.start()
                thread.join(timeout=0.5)
                self.assertFalse(thread.is_alive())
            self.assertEqual(result, [True])

    def test_slow_cut_does_not_block_status_or_unchanged_configuration(self):
        director = app.DirectorRuntime()
        settings = DirectorSettings(enabled=True)
        entered = threading.Event()
        release = threading.Event()
        inspected = threading.Event()
        disabled = threading.Event()
        director.decision.choose = unittest.mock.Mock(
            return_value=CutDecision("camera", "input", "fullscreen", 0.9)
        )
        vmix_state = unittest.mock.Mock(
            active_input_key="input", active_input_title="Input", inputs=[]
        )

        def cut(*_args):
            entered.set()
            release.wait(timeout=5)

        def inspect():
            director.snapshot()
            director.configure(settings)
            inspected.set()

        def disable():
            director.configure(DirectorSettings(enabled=False))
            disabled.set()

        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "camera_profiles", return_value=[]),
            patch.object(app, "camera_runtimes", {}),
            patch("app.fetch_vmix_status", return_value=vmix_state),
            patch("app.cut_vmix_input", side_effect=cut),
        ):
            inspect_thread = threading.Thread(target=inspect)
            disable_thread = threading.Thread(target=disable)
            try:
                director.configure(settings)
                self.assertTrue(entered.wait(timeout=2))
                inspect_thread.start()
                self.assertTrue(inspected.wait(timeout=1.5))
                disable_thread.start()
                self.assertFalse(disabled.wait(timeout=0.1))
                release.set()
                self.assertTrue(disabled.wait(timeout=2))
            finally:
                release.set()
                inspect_thread.join(timeout=3)
                if disable_thread.ident is not None:
                    disable_thread.join(timeout=3)
                director.stop()
            self.assertFalse(inspect_thread.is_alive())
            self.assertFalse(disable_thread.is_alive())
            self.assertFalse(director.is_enabled())

    def test_director_does_not_cut_using_old_settings_after_a_slow_status_fetch(self):
        director = app.DirectorRuntime()
        old = DirectorSettings(enabled=True, vmix_host="old.local")
        new = DirectorSettings(enabled=True, vmix_host="new.local")
        old_fetch = threading.Event()
        release_old = threading.Event()
        new_fetch = threading.Event()
        release_new = threading.Event()
        director.decision.choose = unittest.mock.Mock(
            return_value=CutDecision("camera", "input", "fullscreen", 0.9)
        )
        vmix_state = unittest.mock.Mock(
            active_input_key="input", active_input_title="Input", inputs=[]
        )

        def fetch(settings):
            if settings.vmix_host == "old.local":
                old_fetch.set()
                release_old.wait(timeout=5)
            else:
                new_fetch.set()
                release_new.wait(timeout=5)
            return vmix_state

        with (
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "camera_profiles", return_value=[]),
            patch.object(app, "camera_runtimes", {}),
            patch("app.fetch_vmix_status", side_effect=fetch),
            patch("app.cut_vmix_input") as cut,
        ):
            try:
                director.configure(old)
                self.assertTrue(old_fetch.wait(timeout=2))
                director.configure(new)
                release_old.set()
                self.assertTrue(new_fetch.wait(timeout=2))
                cut.assert_not_called()
            finally:
                director.stop_event.set()
                release_old.set()
                release_new.set()
                director.stop()

    def test_director_enabled_status_tracks_configuration(self):
        director = app.DirectorRuntime()
        with patch("app.threading.Thread"), patch.object(app, "vault_unlocked", True):
            director.configure(DirectorSettings(enabled=True))
            self.assertTrue(director.is_enabled())
            director.configure(DirectorSettings(enabled=False))
            self.assertFalse(director.is_enabled())

    def test_switch_dwell_is_configurable_down_to_50ms(self):
        settings = DirectorSettings(switch_dwell_ms=50)
        self.assertEqual(settings.switch_dwell_ms, 50)
        with self.assertRaises(ValidationError):
            DirectorSettings(switch_dwell_ms=49)

    def test_vmix_host_rejects_urls_and_paths(self):
        with self.assertRaises(ValidationError):
            DirectorSettings(vmix_host="http://127.0.0.1")
        with self.assertRaises(ValidationError):
            DirectorSettings(vmix_host="vmix.local/api")

    def test_vmix_status_maps_active_program_to_stable_input_key(self):
        status = parse_vmix_status(
            b"""<vmix><inputs>
            <input key="abc" number="1" title="Kanzel" />
            <input key="def" number="2" title="Presentation" />
            </inputs><active>2</active></vmix>"""
        )

        self.assertEqual(status.active_input_key, "def")
        self.assertEqual(status.active_input_title, "Presentation")
        self.assertEqual([item.key for item in status.inputs], ["abc", "def"])

    def test_director_preserves_pgm_mode_and_waits_for_configured_dwell(self):
        engine = DirectorDecisionEngine()
        profiles = [self.first, self.second]
        scores = {"first": 0.3, "second": 0.8}

        self.assertIsNone(
            engine.choose(
                "full-first",
                profiles,
                scores,
                now=10.0,
                dwell_ms=50,
                available_input_keys={"full-first", "full-second", "present-second"},
            )
        )
        self.assertIsNone(
            engine.choose(
                "full-first",
                profiles,
                scores,
                now=10.049,
                dwell_ms=50,
                available_input_keys={"full-first", "full-second", "present-second"},
            )
        )
        decision = engine.choose(
            "full-first",
            profiles,
            scores,
            now=10.05,
            dwell_ms=50,
            available_input_keys={"full-first", "full-second", "present-second"},
        )
        self.assertEqual(decision.input_key, "full-second")
        self.assertEqual(decision.mode, "fullscreen")

        presentation_engine = DirectorDecisionEngine()
        presentation_engine.choose(
            "present-first",
            profiles,
            scores,
            now=20.0,
            dwell_ms=50,
            available_input_keys={"present-first", "present-second"},
        )
        presentation_decision = presentation_engine.choose(
            "present-first",
            profiles,
            scores,
            now=20.05,
            dwell_ms=50,
            available_input_keys={"present-first", "present-second"},
        )
        self.assertEqual(presentation_decision.input_key, "present-second")
        self.assertEqual(presentation_decision.mode, "presentation")

    def test_director_never_switches_from_unmapped_pgm_or_to_missing_input(self):
        profiles = [self.first, self.second]
        engine = DirectorDecisionEngine()
        scores = {"first": 0.2, "second": 0.9}

        self.assertIsNone(
            engine.choose(
                "song-input",
                profiles,
                scores,
                now=1,
                dwell_ms=50,
                available_input_keys={"full-first", "full-second"},
            )
        )
        engine = DirectorDecisionEngine()
        self.assertIsNone(
            engine.choose(
                "full-first",
                profiles,
                scores,
                now=1,
                dwell_ms=50,
                available_input_keys={"full-first"},
            )
        )

    def test_face_score_prefers_frontal_symmetric_landmarks(self):
        frontal = [0.0] * 15
        frontal[4:10] = [40, 40, 60, 40, 50, 50]
        frontal[14] = 0.9
        turned = frontal.copy()
        turned[8] = 57

        self.assertGreater(face_frontalness(frontal), face_frontalness(turned))
        self.assertEqual(face_frontalness([0.0] * 10), 0.0)

    def test_vmix_cut_uses_direct_cut_function(self):
        with patch("director.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = b"OK"
            from director import cut_vmix_input

            cut_vmix_input(self.fullscreen_settings, "input-guid")

        url = urlopen.call_args.args[0].full_url
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        self.assertEqual(query["Function"], ["CutDirect"])
        self.assertEqual(query["Input"], ["input-guid"])


if __name__ == "__main__":
    unittest.main()
