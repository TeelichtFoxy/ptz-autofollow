import unittest
import urllib.parse
from unittest.mock import patch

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
