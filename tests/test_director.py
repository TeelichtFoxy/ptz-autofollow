import threading
import time
import unittest
import urllib.parse
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

import app
from director import (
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
