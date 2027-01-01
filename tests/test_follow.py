import unittest
from itertools import groupby
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
        left, tilt, _ = app.camera_follow_velocity(outside_left, 640, 480, 0.82, 0.15, 150)
        right, _, _ = app.camera_follow_velocity(outside_right, 640, 480, 0.82, 0.15, 150)
        self.assertTrue(-0.15 <= left < 0 < right <= 0.15)
        self.assertEqual(tilt, 0)

    def test_follow_sends_calculated_speed_to_onvif(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Kamera"))
        ptz = Mock()
        ptz.create_type.return_value = SimpleNamespace()
        target = {"x": 0, "y": 0, "w": 80, "h": 80}
        for speed in (0.01, 0.35, 1.0):
            with self.subTest(speed=speed):
                pan, tilt, zoom = app.camera_follow_velocity(
                    target, 640, 480, 0.82, speed, zoom_speed=0.04
                )
                with patch.object(runtime, "ptz_context", return_value=(None, ptz, "profile")):
                    runtime.perform_ptz(pan=pan, tilt=tilt, zoom=zoom)
                request = ptz.ContinuousMove.call_args.args[0]
                self.assertEqual(request.Velocity["PanTilt"], {"x": pan, "y": tilt})
                self.assertTrue(-speed <= pan < 0 < tilt <= speed)
                self.assertEqual(request.Velocity["Zoom"]["x"], -0.04)

    def test_zoom_speed_is_sent_as_normalized_onvif_velocity(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Kamera"))
        ptz = Mock()
        ptz.create_type.return_value = SimpleNamespace()
        target = {"x": 0, "y": 0, "w": 80, "h": 480}
        with patch.object(runtime, "ptz_context", return_value=(None, ptz, "profile")):
            for speed in (0, 0.01, 0.35, 0.36, 1.0):
                with self.subTest(speed=speed):
                    pan, tilt, zoom = app.camera_follow_velocity(
                        target, 640, 480, 0.8, 0.15, zoom_speed=speed
                    )
                    runtime.perform_ptz(pan=pan, tilt=tilt, zoom=zoom)
                    self.assertEqual(ptz.ContinuousMove.call_args.args[0].Velocity["Zoom"]["x"], -speed)

    def test_setting_zoom_speed_to_zero_stops_an_active_zoom(self):
        profile = app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
            zoom_speed=0.3, zoom_pulse_ms=800,
        )
        runtime = app.CameraRuntime(profile)
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 280, "y": 0, "w": 80, "h": 480}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        clock = [10.0]
        commands = []

        class FakeStopEvent:
            changed = False

            def is_set(self):
                return clock[0] >= 10.5

            def wait(self, seconds):
                clock[0] += seconds
                if not self.changed and clock[0] >= 10.1:
                    self.changed = True
                    runtime.update_profile(profile.model_copy(update={"zoom_speed": 0.0}))
                    runtime.update_state(detection_last_at=2, detection_frame_received_at=clock[0])

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", side_effect=lambda **command: commands.append(command) or True
        ):
            runtime.auto_follow_loop()
        self.assertEqual(commands[0]["zoom"], -0.3)
        self.assertEqual(commands[1], {"stop": True})
        self.assertEqual(len(commands), 2)

    def test_stale_detection_stops_motion_and_resumes_only_with_fresh_frame(self):
        profile = app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
            zoom_speed=0.3, zoom_pulse_ms=2000,
            lost_target_action="preset", lost_target_delay_seconds=1, preset_token="home",
        )
        runtime = app.CameraRuntime(profile)
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 0, "y": 0, "w": 80, "h": 480}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        clock = [10.0]
        commands = []

        class FakeStopEvent:
            step = 0

            def is_set(self):
                return self.step >= 3

            def wait(self, _seconds):
                self.step += 1
                if self.step == 1:
                    clock[0] = 12.0
                elif self.step == 2:
                    clock[0] = 12.1
                    runtime.update_state(
                        detection_last_at=2, detection_frame_received_at=clock[0]
                    )

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", side_effect=lambda **kw: commands.append(kw) or True
        ), patch.object(runtime, "auto_goto_preset") as preset:
            runtime.auto_follow_loop()

        self.assertLess(commands[0]["pan"], 0)
        self.assertEqual(commands[0]["zoom"], -0.3)
        self.assertEqual(commands[1], {"stop": True})
        self.assertLess(commands[2]["pan"], 0)
        preset.assert_not_called()

    def test_old_detection_never_moves_or_starts_preset(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
            lost_target_action="preset", lost_target_delay_seconds=1, preset_token="home",
        ))
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 0, "y": 0, "w": 80, "h": 480}],
            detection_last_at=1, detection_frame_received_at=1,
        )
        runtime.stop_event = Mock()
        runtime.stop_event.is_set.side_effect = [False, True]
        with patch("app.time.monotonic", return_value=10), patch.object(
            runtime, "perform_auto_ptz", return_value=True
        ) as move, patch.object(runtime, "auto_goto_preset") as preset:
            runtime.auto_follow_loop()
        move.assert_not_called()
        preset.assert_not_called()
        self.assertIn("Erkennung", runtime.state.follow_state)

    def test_slow_ptz_connection_cannot_send_a_now_stale_command(self):
        profile = app.CameraProfile(id="camera", name="Kamera", onvif_host="camera")
        runtime = app.CameraRuntime(profile)
        runtime.update_state(
            follow_enabled=True, connected=True,
            detection_last_at=1, detection_frame_received_at=10,
        )
        ptz = Mock()
        clock = [10.0]

        def context():
            clock[0] = 12.0
            return None, ptz, "profile"

        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "ptz_context", side_effect=context
        ):
            with self.assertRaises(app.StaleDetectionError):
                runtime.perform_auto_ptz(pan=0.1, fresh_frame_at=10)
        ptz.ContinuousMove.assert_not_called()

    def test_slow_ptz_connection_cannot_start_stale_preset_return(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
        ))
        runtime.update_state(
            follow_enabled=True, connected=True,
            detection_last_at=1, detection_frame_received_at=10,
        )
        ptz = Mock()
        clock = [10.0]

        def context():
            clock[0] = 12.0
            return None, ptz, "profile"

        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "ptz_context", side_effect=context
        ):
            with self.assertRaises(app.StaleDetectionError):
                runtime.auto_goto_preset("home", fresh_frame_at=10)
        ptz.GotoPreset.assert_not_called()

    def test_failed_stale_stop_is_retried_before_follow_resumes(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
        ))
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 0, "y": 0, "w": 80, "h": 480}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        clock = [10.0]
        commands = []

        class FakeStopEvent:
            step = 0

            def is_set(self):
                return self.step >= 3

            def wait(self, _seconds):
                self.step += 1
                if self.step == 1:
                    clock[0] = 12.0
                elif self.step == 2:
                    clock[0] = 12.1
                    runtime.update_state(
                        detection_last_at=2, detection_frame_received_at=clock[0]
                    )

        def send(**command):
            commands.append(command)
            if command.get("stop") and sum(bool(c.get("stop")) for c in commands) == 1:
                raise TimeoutError("offline")
            return True

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", side_effect=send
        ), self.assertLogs(app.LOGGER, level="ERROR"):
            runtime.auto_follow_loop()

        self.assertEqual([bool(command.get("stop")) for command in commands], [False, True, True, False])

    def test_detection_error_does_not_trigger_lost_target_preset(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
            detection_interval_ms=5000, lost_target_action="preset",
            lost_target_delay_seconds=1, preset_token="home",
        ))
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[], detection_last_at=1, detection_frame_received_at=10,
            detection_error="Inferenz fehlgeschlagen",
        )
        clock = [10.0]

        class FakeStopEvent:
            def is_set(self):
                return clock[0] >= 13

            def wait(self, _seconds):
                clock[0] += 1

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", return_value=True
        ), patch.object(runtime, "auto_goto_preset") as preset:
            runtime.auto_follow_loop()
        preset.assert_not_called()
        self.assertIn("Erkennung", runtime.state.follow_state)

    def test_motion_failure_attempts_stop_and_reports_stop_failure(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
        ))
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 0, "y": 0, "w": 80, "h": 480}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        runtime.stop_event = Mock()
        runtime.stop_event.is_set.side_effect = [False, True]
        with patch("app.time.monotonic", return_value=10), patch.object(
            runtime, "perform_auto_ptz",
            side_effect=[TimeoutError("Bewegung offline"), TimeoutError("Stopp offline")],
        ) as move, self.assertLogs(app.LOGGER, level="ERROR"):
            runtime.auto_follow_loop()
        self.assertEqual(move.call_count, 2)
        self.assertEqual(move.call_args_list[1].kwargs, {"stop": True})
        self.assertFalse(runtime.state.follow_enabled)
        self.assertIn("Stopp offline", runtime.state.follow_error)

    def test_freshness_limit_adapts_to_detection_interval(self):
        profile = app.CameraProfile(id="camera", name="Kamera", detection_interval_ms=2000)
        self.assertTrue(app.detection_is_fresh(profile, 1, 10, "", 13.9))
        self.assertFalse(app.detection_is_fresh(profile, 1, 10, "", 14.1))

    def test_tracking_slows_near_tolerance_and_respects_maximum(self):
        speeds = []
        for center_x in (396, 450, 640):
            target = {"x": center_x - 20, "y": 200, "w": 40, "h": 80}
            speeds.append(app.camera_follow_velocity(target, 640, 480, 0.82, 0.8, 150)[0])
        self.assertTrue(0 < speeds[0] < speeds[1] < speeds[2])
        self.assertEqual(speeds[2], 0.8)
        self.assertEqual(
            app.camera_follow_velocity(
                {"x": 355, "y": 200, "w": 40, "h": 80}, 640, 480, 0.82, 0.8, 150
            )[0],
            0,
        )

    def test_zoom_uses_current_detection_even_when_displayed_box_is_smoothed(self):
        target = {
            "x": 270, "y": 100, "w": 100, "h": 250,
            "raw_box": {"x": 270, "y": 0, "w": 100, "h": 250},
        }
        self.assertLess(app.camera_follow_velocity(target, 640, 480, 0.8, 0.2)[2], 0)
        target["y"] = 0
        target["raw_box"] = {"x": 0, "y": 100, "w": 100, "h": 250}
        self.assertEqual(app.camera_follow_velocity(target, 640, 480, 0.8, 0.2)[2], 0)

    def test_pan_tilt_pulse_requires_fresh_frame_after_stop_and_pause(self):
        pulse = app.PanTiltPulse()
        self.assertEqual(pulse.apply(0.5, 0, 1.0, 10.0, 9.9), (0.5, 0))
        self.assertFalse(pulse.expire(10.29))
        self.assertTrue(pulse.expire(10.31))
        self.assertEqual(pulse.apply(-0.5, 0, 1.0, 10.31, 10.3), (0, 0))
        pulse.stopped(10.32)
        self.assertEqual(pulse.apply(-0.5, 0, 1.0, 10.5, 10.4), (0, 0))
        self.assertEqual(pulse.apply(-0.5, 0, 1.0, 10.5, 10.5), (-0.5, 0))
        self.assertEqual(pulse.apply(0.5, 0, 1.0, 10.51, 10.51), (0, 0))
        self.assertTrue(pulse.stop_pending)

    def test_follow_stops_at_deadline_and_waits_for_a_fresh_post_pause_frame(self):
        profile = app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera", follow_speed=0.5
        )
        runtime = app.CameraRuntime(profile)
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 0, "y": 200, "w": 80, "h": 80}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        clock = [10.0]
        detections = iter([(10.1, 2, 10.1), (10.5, 3, 10.2), (10.8, 4, 10.8)])
        next_detection = [next(detections, None)]
        commands = []

        class FakeStopEvent:
            def is_set(self):
                return clock[0] >= 11.5

            def wait(self, seconds):
                clock[0] += seconds
                if next_detection[0] and clock[0] >= next_detection[0][0]:
                    _, sequence, frame_at = next_detection[0]
                    runtime.update_state(
                        detection_last_at=sequence, detection_frame_received_at=frame_at
                    )
                    next_detection[0] = next(detections, None)

        def send(**kwargs):
            commands.append((clock[0], kwargs))
            return True

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", side_effect=send
        ):
            runtime.auto_follow_loop()

        movements = [(at, command) for at, command in commands if command.get("pan")]
        stops = [at for at, command in commands if command.get("stop")]
        self.assertEqual(len(movements), 2)
        self.assertEqual(len(stops), 2)
        self.assertLess(stops[0], 10.5)
        self.assertGreaterEqual(movements[1][0], 10.8)
        self.assertGreater(stops[1], movements[1][0])

    def test_pan_tilt_pulse_stops_without_interrupting_longer_zoom(self):
        profile = app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
            follow_speed=0.5, zoom_speed=0.07, zoom_pulse_ms=800,
        )
        runtime = app.CameraRuntime(profile)
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 0, "y": 0, "w": 80, "h": 480}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        clock = [10.0]
        commands = []

        class FakeStopEvent:
            def is_set(self):
                return clock[0] >= 11

            def wait(self, seconds):
                clock[0] += seconds

        def send(**kwargs):
            commands.append(kwargs)
            return True

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", side_effect=send
        ):
            runtime.auto_follow_loop()

        self.assertLess(commands[0]["pan"], 0)
        self.assertEqual(commands[0]["zoom"], -0.07)
        self.assertTrue(any(
            command.get("pan") == 0 and command.get("tilt") == 0
            and command.get("zoom") == -0.07 for command in commands
        ))
        self.assertEqual(commands[-1], {"stop": True})

    def test_nearby_target_uses_shorter_pulse_even_at_minimum_speed(self):
        for distance in (0.01, 1.0):
            pulse = app.PanTiltPulse()
            pulse.apply(0.01, 0, distance, 10, 9.9)
            if distance < 1:
                short = pulse.deadline
            else:
                self.assertGreater(pulse.deadline, short)

    def test_camera_follow_uses_vertical_tolerance_and_configured_size(self):
        above_center = {"x": 280, "y": 70, "w": 80, "h": 160}

        pan, tilt, _ = app.camera_follow_velocity(above_center, 640, 480, 0.82, 0.15, 150)
        self.assertEqual(pan, 0)
        self.assertTrue(0 < tilt <= 0.15)
        self.assertEqual(
            app.camera_follow_velocity(above_center, 640, 480, 0.82, 0.15, 200)[:2],
            (0, 0),
        )

    def test_camera_follow_only_zooms_out_when_person_exceeds_frame(self):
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
            0,
        )

    def test_zoom_only_out_for_vertical_frame_crossings(self):
        examples = (
            ({"x": 0, "y": 48, "w": 400, "h": 384}, (-1, 0)),
            ({"x": 120, "y": 48, "w": 400, "h": 384}, (0, 0)),
            ({"x": 280, "y": 120, "w": 80, "h": 160}, (0, 0)),
            ({"x": 280, "y": 47, "w": 80, "h": 160}, (0, -0.15)),
            ({"x": 280, "y": 250, "w": 80, "h": 183}, (0, -0.15)),
        )
        for target, (pan, zoom) in examples:
            with self.subTest(target=target):
                velocity = app.camera_follow_velocity(
                    target, 640, 480, 0.8, 0.15,
                    zoom_tolerance_percent=0,
                )
                self.assertEqual((velocity[0] > 0) - (velocity[0] < 0), pan)
                self.assertEqual(velocity[2], zoom)

    def test_zoom_tolerance_applies_to_vertical_crossing(self):
        for y, expected in ((31, 0), (30, 0), (29, -0.04)):
            with self.subTest(y=y):
                velocity = app.camera_follow_velocity(
                    {"x": 280, "y": y, "w": 80, "h": 160},
                    640, 500, 0.8, 0.2,
                    zoom_tolerance_percent=5, zoom_speed=0.04,
                )
                self.assertEqual(velocity[2], expected)

    def test_zoom_boundary_uses_actual_stream_height(self):
        for y, expected in ((36, 0), (35, -0.15)):
            with self.subTest(y=y):
                velocity = app.camera_follow_velocity(
                    {"x": 280, "y": y, "w": 80, "h": 160},
                    640, 360, 0.8, 0.15, zoom_tolerance_percent=0,
                )
                self.assertEqual(velocity[2], expected)

    def test_zoom_out_when_detection_reaches_image_edge_beyond_red_frame(self):
        for y in (0, 200):
            with self.subTest(y=y):
                velocity = app.camera_follow_velocity(
                    {"x": 280, "y": y, "w": 80, "h": 160},
                    640, 360, 0.96, 0.15, zoom_tolerance_percent=10,
                )
                self.assertEqual(velocity[2], -0.15)

    def test_follow_reselects_closest_to_image_center_after_target_loss(self):
        runtime = app.CameraRuntime(
            app.CameraProfile(id="camera", name="Kamera", onvif_host="camera")
        )
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=360,
            targets=[{"id": 1, "x": 0, "y": 50, "w": 80, "h": 160}],
            detection_last_at=1, detection_frame_received_at=app.time.monotonic(),
        )
        selection_history = []
        samples = [
            [],
            [
                {"id": 2, "x": 400, "y": 80, "w": 80, "h": 160},
                {"id": 3, "x": 260, "y": 80, "w": 80, "h": 160},
            ],
        ]

        class FakeStopEvent:
            index = 0

            def is_set(self):
                return self.index > len(samples)

            def wait(self, _seconds):
                selection_history.append(runtime.selected_target_id)
                if self.index < len(samples):
                    runtime.update_state(
                        targets=samples[self.index], detection_last_at=self.index + 2,
                        detection_frame_received_at=app.time.monotonic(),
                    )
                self.index += 1

        runtime.stop_event = FakeStopEvent()
        with patch.object(runtime, "perform_auto_ptz", return_value=True) as move:
            runtime.auto_follow_loop()

        self.assertEqual(selection_history[:2], [1, 1])
        self.assertEqual(runtime.selected_target_id, 3)
        self.assertIn({"stop": True}, [call.kwargs for call in move.call_args_list])

    def test_reselection_requires_active_follow_and_a_missing_selection(self):
        runtime = app.CameraRuntime(app.CameraProfile(id="camera", name="Kamera"))
        runtime.selected_target_id = 1
        old = {"id": 1, "x": 0, "y": 0, "w": 40, "h": 80}
        nearby = {"id": 2, "x": 300, "y": 140, "w": 40, "h": 80}
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=360,
            targets=[old, nearby], detection_last_at=5,
        )
        self.assertIsNone(runtime.reselect_missing_target(1, 5))
        runtime.update_state(targets=[nearby], follow_enabled=False)
        self.assertIsNone(runtime.reselect_missing_target(1, 5))
        self.assertEqual(runtime.selected_target_id, 1)
        runtime.update_state(follow_enabled=True)
        self.assertIsNone(runtime.reselect_missing_target(1, 4))
        self.assertEqual(runtime.reselect_missing_target(1, 5)["id"], 2)

    def test_reselection_stops_preset_return_before_following(self):
        runtime = app.CameraRuntime(
            app.CameraProfile(
                id="camera", name="Kamera", onvif_host="camera",
                lost_target_action="preset", lost_target_delay_seconds=1,
                preset_token="home",
            )
        )
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=360,
            targets=[{"id": 1, "x": 0, "y": 50, "w": 80, "h": 160}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        clock = [10.0]
        events = []
        samples = [
            [],
            [],
            [{"id": 2, "x": 280, "y": 100, "w": 80, "h": 160}],
        ]

        class FakeStopEvent:
            index = 0

            def is_set(self):
                return self.index > len(samples)

            def wait(self, _seconds):
                clock[0] += 1.1
                if self.index < len(samples):
                    runtime.update_state(
                        targets=samples[self.index], detection_last_at=self.index + 2,
                        detection_frame_received_at=clock[0],
                    )
                self.index += 1

        def move(**kwargs):
            events.append("stop" if kwargs.get("stop") else "move")
            return True

        def preset(_token, **_kwargs):
            events.append("preset")
            return True

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", side_effect=move
        ), patch.object(runtime, "auto_goto_preset", side_effect=preset):
            runtime.auto_follow_loop()

        preset_index = events.index("preset")
        self.assertEqual(events[preset_index + 1], "stop")
        self.assertEqual(runtime.selected_target_id, 2)

    def test_zoom_tolerance_and_speed_are_independent_of_pan_speed(self):
        within_tolerance = {"x": 238, "y": 50, "w": 164, "h": 160}
        outside_tolerance = {"x": 270, "y": 38, "w": 100, "h": 160}
        self.assertEqual(
            app.camera_follow_velocity(
                within_tolerance, 640, 480, 0.6, 0.2,
                zoom_tolerance_percent=20, zoom_speed=0.04,
            )[2],
            0,
        )
        self.assertEqual(
            app.camera_follow_velocity(
                outside_tolerance, 640, 480, 0.6, 0.2,
                zoom_tolerance_percent=20, zoom_speed=0.04,
            )[2],
            -0.04,
        )

    def test_zoom_delay_restarts_when_direction_changes_or_target_stabilizes(self):
        gate = app.ZoomDelay()
        self.assertEqual(gate.apply(0.1, 1, 0), 0)
        self.assertEqual(gate.apply(0.1, 1, 0.9), 0)
        self.assertEqual(gate.apply(0.1, 1, 1), 0.1)
        self.assertEqual(gate.apply(-0.1, 1, 1.1), 0)
        self.assertEqual(gate.apply(0, 1, 1.5), 0)
        self.assertEqual(gate.apply(-0.1, 1, 2), 0)
        self.assertEqual(gate.apply(-0.1, 1, 3), -0.1)
        gate.reset()
        self.assertEqual(gate.apply(-0.1, 0, 4), -0.1)

    def test_follow_loop_delays_zoom_and_stops_it_while_panning(self):
        profile = app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
            target_frame_height=0.8, zoom_delay_seconds=0.3, zoom_speed=0.07,
            zoom_pulse_ms=2000, zoom_pause_ms=0,
        )
        runtime = app.CameraRuntime(profile)
        runtime.selected_target_id = 1
        runtime.update_state(follow_enabled=True, connected=True, width=640, height=480)
        outside = {"id": 1, "x": 0, "y": 0, "w": 100, "h": 480}
        fitting = {"id": 1, "x": 0, "y": 48, "w": 192, "h": 384}
        samples = [outside, outside, outside, fitting, outside, outside, outside,
                   None, outside, outside, outside]
        clock = [10.0]
        runtime.update_state(
            targets=[samples[0]], detection_last_at=1, detection_frame_received_at=clock[0]
        )

        class FakeStopEvent:
            index = 0

            def is_set(self):
                return self.index >= len(samples)

            def wait(self, _seconds):
                self.index += 1
                clock[0] += 0.2
                if self.index < len(samples):
                    runtime.update_state(
                        targets=(
                            [samples[self.index]] if samples[self.index] else []
                        ),
                        detection_last_at=self.index + 1,
                        detection_frame_received_at=clock[0],
                    )

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", return_value=True
        ) as move:
            runtime.auto_follow_loop()

        commands = [call.kwargs for call in move.call_args_list]
        self.assertIn({"stop": True}, commands)
        transitions = [
            zoom for zoom, _ in groupby(command.get("zoom", 0) for command in commands)
        ]
        self.assertEqual(transitions, [0, -0.07, 0, -0.07, 0, -0.07])
        self.assertTrue(any(command.get("pan", 0) < 0 for command in commands))

    def test_zoom_pulse_waits_for_new_detection_after_pause(self):
        pulse = app.ZoomPulse()
        self.assertEqual(pulse.apply(0.1, 10.0, 0.2, 0.5), 0.1)
        self.assertFalse(pulse.expire(10.19, 0.5))
        self.assertTrue(pulse.expire(10.21, 0.5))
        self.assertEqual(pulse.apply(0.1, 10.5, 0.2, 0.5), 0)
        self.assertEqual(pulse.apply(-0.1, 10.72, 0.2, 0.5), -0.1)
        self.assertEqual(pulse.apply(0.1, 10.75, 0.2, 0.5), 0)
        self.assertEqual(pulse.apply(0.1, 11.1, 0.2, 0.5), 0)
        self.assertEqual(pulse.apply(0.1, 11.26, 0.2, 0.5), 0.1)

    def test_zoom_pulse_stops_without_a_new_detection(self):
        profile = app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
            zoom_speed=0.07, zoom_pulse_ms=200, zoom_pause_ms=500,
        )
        runtime = app.CameraRuntime(profile)
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 0, "y": 0, "w": 100, "h": 480}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        clock = [10.0]

        class FakeStopEvent:
            def is_set(self):
                return clock[0] >= 10.9

            def wait(self, seconds):
                clock[0] += seconds

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", return_value=True
        ) as move:
            runtime.auto_follow_loop()

        commands = [call.kwargs for call in move.call_args_list]
        self.assertLess(commands[0]["pan"], 0)
        self.assertEqual(commands[0]["zoom"], -0.07)
        self.assertLess(commands[1]["pan"], 0)
        self.assertEqual(commands[1]["zoom"], 0)
        self.assertEqual(commands[2], {"stop": True})

    def test_follow_loop_waits_for_detection_after_pulse_pause(self):
        profile = app.CameraProfile(
            id="camera", name="Kamera", onvif_host="camera",
            zoom_speed=0.07, zoom_pulse_ms=200, zoom_pause_ms=500,
        )
        runtime = app.CameraRuntime(profile)
        runtime.selected_target_id = 1
        runtime.update_state(
            follow_enabled=True, connected=True, width=640, height=480,
            targets=[{"id": 1, "x": 0, "y": 0, "w": 100, "h": 480}],
            detection_last_at=1, detection_frame_received_at=10,
        )
        clock = [10.0]
        detections = iter([(10.3, 2), (10.85, 3)])
        next_detection = [next(detections, None)]
        commands = []

        class FakeStopEvent:
            def is_set(self):
                return clock[0] >= 11.15

            def wait(self, seconds):
                clock[0] += seconds
                if next_detection[0] and clock[0] >= next_detection[0][0]:
                    runtime.update_state(
                        detection_last_at=next_detection[0][1],
                        detection_frame_received_at=clock[0],
                    )
                    next_detection[0] = next(detections, None)

        def send(**kwargs):
            commands.append((clock[0], kwargs))
            return True

        runtime.stop_event = FakeStopEvent()
        with patch("app.time.monotonic", side_effect=lambda: clock[0]), patch.object(
            runtime, "perform_auto_ptz", side_effect=send
        ):
            runtime.auto_follow_loop()

        zoom_starts = [time for time, command in commands if command.get("zoom")]
        self.assertEqual(len(zoom_starts), 2)
        self.assertAlmostEqual(zoom_starts[0], 10.0)
        self.assertGreaterEqual(zoom_starts[1], 10.85)

    def test_target_id_survives_small_detection_movement(self):
        first = app.assign_target_ids([(100, 100, 80, 160)])
        next_frame = app.assign_target_ids([(104, 102, 80, 160)])

        self.assertEqual(first[0]["id"], next_frame[0]["id"])

    def test_zone_rejects_too_narrow_bounds(self):
        with self.assertRaises(ValidationError):
            app.Zone(left=0.6, right=0.65)


if __name__ == "__main__":
    unittest.main()
