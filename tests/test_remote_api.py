import asyncio
import json
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import app
from remote_api import RemoteApiServer


class RemoteApiTests(unittest.TestCase):
    def setUp(self):
        self.unlocked = patch.object(app, "vault_unlocked", True)
        self.unlocked.start()
        self.vault = patch.object(app, "vault_data", app.VaultSettings().model_dump())
        self.vault.start()
        self.server = RemoteApiServer(app)
        self.started = self.server.start(0)
        self.base_url = f"http://127.0.0.1:{self.started['port']}"

    def tearDown(self):
        self.server.stop()
        self.vault.stop()
        self.unlocked.stop()

    def request(self, path, key=None, method="GET", data=None, headers=None):
        headers = dict(headers or {})
        if key is not None:
            headers["X-API-Key"] = key
        if data is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(data).encode()
        request = urllib.request.Request(
            self.base_url + path, method=method, headers=headers, data=data
        )
        try:
            with urllib.request.urlopen(request, timeout=3) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.load(error)

    def test_api_requires_key_and_never_exposes_internal_vault_routes(self):
        key = self.started["key"]
        self.assertEqual(self.request("/v1/cameras")[0], 401)
        self.assertEqual(self.request("/v1/cameras", "wrong")[0], 401)
        status, body = self.request("/v1/cameras", key)
        self.assertEqual(status, 200)
        self.assertEqual(body["cameras"], [])
        self.assertEqual(self.request("/api/vault/reveal", key, "POST", {})[0], 404)
        with patch.object(app, "vault_unlocked", False):
            self.assertEqual(self.request("/v1/cameras", key)[0], 423)

    def test_non_private_client_cannot_access_api_even_with_key(self):
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "GET", "scheme": "http", "path": "/v1/cameras",
            "raw_path": b"/v1/cameras", "query_string": b"",
            "headers": [(b"x-api-key", self.started["key"].encode())],
            "client": ("8.8.8.8", 12345), "server": ("127.0.0.1", self.started["port"]),
        }
        messages = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            messages.append(message)

        asyncio.run(self.server.app(scope, receive, send))
        self.assertEqual(messages[0]["status"], 403)

    def test_settings_validate_and_do_not_accept_credentials(self):
        profile = app.CameraProfile(id="cam", name="Kamera", onvif_password="private")
        profiles = [profile]

        def mutate(transform):
            profiles[:] = transform(profiles)

        with patch.object(app, "mutate_camera_profiles", side_effect=mutate):
            status, _ = self.request(
                "/v1/cameras/cam/settings", self.started["key"],
                "PATCH", {"follow_speed": 0.6, "detection_interval_ms": 100},
            )
            self.assertEqual(status, 200)
            self.assertEqual(profiles[0].follow_speed, 0.6)
            self.assertEqual(profiles[0].onvif_password, "private")
            self.assertEqual(
                self.request(
                    "/v1/cameras/cam/settings", self.started["key"],
                    "PATCH", {"follow_speed": 1.5},
                )[0],
                422,
            )
            self.assertEqual(
                self.request(
                    "/v1/cameras/cam/settings", self.started["key"],
                    "PATCH", {"onvif_password": "new"},
                )[0],
                422,
            )
            self.assertEqual(profiles[0].follow_speed, 0.6)

    def test_zoom_speed_range_via_network_api(self):
        profiles = [app.CameraProfile(id="cam", name="Kamera", zoom_speed=0.15)]

        def mutate(transform):
            profiles[:] = transform(profiles)

        with patch.object(app, "mutate_camera_profiles", side_effect=mutate):
            for speed in (0, 0.36, 1):
                with self.subTest(speed=speed):
                    status, _ = self.request(
                        "/v1/cameras/cam/settings", self.started["key"],
                        "PATCH", {"zoom_speed": speed},
                    )
                    self.assertEqual(status, 200)
                    self.assertEqual(profiles[0].zoom_speed, speed)
            for speed in (-0.01, 1.01):
                with self.subTest(speed=speed):
                    status, _ = self.request(
                        "/v1/cameras/cam/settings", self.started["key"],
                        "PATCH", {"zoom_speed": speed},
                    )
                    self.assertEqual(status, 422)

    def test_camera_status_and_failures_do_not_expose_exception_details(self):
        profile = app.CameraProfile(id="cam", name="Kamera", onvif_host="camera")
        runtime = app.CameraRuntime(profile)
        runtime.update_state(connected=True, error="rtsp://user:secret@camera/stream")
        runtime.selected_target_id = 1
        runtime.update_state(targets=[{"id": 1, "x": 1, "y": 2, "w": 3, "h": 4}])
        runtime.ptz_context = unittest.mock.Mock(side_effect=RuntimeError("secret"))
        with patch.object(app, "get_camera_runtime", return_value=runtime):
            key = self.started["key"]
            status, body = self.request("/v1/cameras/cam/status", key)
            self.assertEqual(status, 200)
            self.assertEqual(body["error"], "Details in der App")
            status, body = self.request(
                "/v1/cameras/cam/follow", key, "POST", {"enabled": True}
            )
            self.assertEqual(status, 409)  # A fallback preset is required before connecting.
            runtime.update_profile(profile.model_copy(update={"lost_target_action": "hold"}))
            status, body = self.request(
                "/v1/cameras/cam/follow", key, "POST", {"enabled": True}
            )
            self.assertEqual(status, 502)
            self.assertNotIn("secret", body["detail"])

    def test_stopping_revokes_key_and_restart_creates_new_one(self):
        old_key = self.started["key"]
        self.server.stop()
        self.assertFalse(self.server.status()["running"])
        self.started = self.server.start(0)
        self.base_url = f"http://127.0.0.1:{self.started['port']}"
        self.assertNotEqual(self.started["key"], old_key)
        self.assertEqual(self.request("/v1/cameras", old_key)[0], 401)
        self.assertEqual(self.request("/v1/cameras", self.started["key"])[0], 200)

    def test_follow_and_director_control_use_existing_runtime(self):
        profile = app.CameraProfile(
            id="cam", name="Kamera", onvif_host="camera", lost_target_action="hold"
        )
        runtime = app.CameraRuntime(profile)
        runtime.update_state(
            connected=True, targets=[{"id": 1, "x": 1, "y": 2, "w": 3, "h": 4}]
        )
        runtime.selected_target_id = 1
        runtime.ptz_context = lambda: (None, None, "profile")
        runtime.perform_ptz = unittest.mock.Mock()
        settings = app.DirectorSettings(vmix_host="vmix.local", vmix_port=8080, switch_dwell_ms=750)
        director = unittest.mock.Mock()
        director.get_settings.return_value = settings
        director.snapshot.side_effect = lambda: director.get_settings.return_value.model_dump()

        def apply_settings(data):
            director.get_settings.return_value = app.DirectorSettings.model_validate(data["director"])

        with patch.object(app, "get_camera_runtime", return_value=runtime), patch.object(
            app, "director_runtime", director
        ), patch.object(app, "persist_vault_settings", side_effect=lambda data: data), patch.object(
            app, "apply_vault_settings", side_effect=apply_settings
        ):
            key = self.started["key"]
            self.assertEqual(self.request("/v1/cameras/cam/follow", key, "POST", {"enabled": True})[0], 200)
            self.assertTrue(runtime.state.follow_enabled)
            self.assertEqual(self.request("/v1/cameras/cam/follow", key, "POST", {"enabled": False})[0], 200)
            runtime.perform_ptz.assert_called_once_with(stop=True)
            status, body = self.request("/v1/director/enabled", key, "POST", {"enabled": True})
            self.assertEqual(status, 200)
            self.assertTrue(body["enabled"])
            self.assertEqual((body["vmix_host"], body["vmix_port"], body["switch_dwell_ms"]),
                             ("vmix.local", 8080, 750))

    def test_slow_camera_follow_does_not_block_another_camera_status(self):
        slow = app.CameraRuntime(app.CameraProfile(
            id="slow", name="Slow", onvif_host="camera", lost_target_action="hold"
        ))
        fast = app.CameraRuntime(app.CameraProfile(id="fast", name="Fast"))
        slow.update_state(
            connected=True, targets=[{"id": 1, "x": 1, "y": 2, "w": 3, "h": 4}]
        )
        slow.selected_target_id = 1
        entered = threading.Event()
        release = threading.Event()
        completed = threading.Event()
        result = []

        def ptz_context():
            entered.set()
            release.wait(timeout=5)
            return None, None, "profile"

        slow.ptz_context = ptz_context
        runtimes = {"slow": slow, "fast": fast}

        def follow():
            result.append(self.request(
                "/v1/cameras/slow/follow", self.started["key"], "POST", {"enabled": True}
            ))

        def status():
            try:
                result.append(self.request("/v1/cameras/fast/status", self.started["key"]))
            finally:
                completed.set()

        with patch.object(app, "get_camera_runtime", side_effect=runtimes.__getitem__):
            follow_thread = threading.Thread(target=follow)
            status_thread = threading.Thread(target=status)
            try:
                follow_thread.start()
                self.assertTrue(entered.wait(timeout=2))
                status_thread.start()
                self.assertTrue(completed.wait(timeout=1.5), "slow camera blocked the API")
            finally:
                release.set()
                follow_thread.join(timeout=3)
                if status_thread.ident is not None:
                    status_thread.join(timeout=3)
            self.assertFalse(follow_thread.is_alive())
            self.assertFalse(status_thread.is_alive())
        self.assertEqual([status for status, _ in result].count(200), 2)

    def test_slow_camera_settings_do_not_block_director_status(self):
        entered = threading.Event()
        release = threading.Event()
        completed = threading.Event()
        result = []

        def mutate(_transform):
            entered.set()
            release.wait(timeout=5)

        def update():
            result.append(self.request(
                "/v1/cameras/cam/settings", self.started["key"], "PATCH", {"follow_speed": 0.6}
            ))

        def status():
            try:
                result.append(self.request("/v1/director", self.started["key"]))
            finally:
                completed.set()

        with patch.object(app, "mutate_camera_profiles", side_effect=mutate):
            update_thread = threading.Thread(target=update)
            status_thread = threading.Thread(target=status)
            try:
                update_thread.start()
                self.assertTrue(entered.wait(timeout=2))
                status_thread.start()
                self.assertTrue(completed.wait(timeout=1.5), "settings update blocked the API")
            finally:
                release.set()
                update_thread.join(timeout=3)
                if status_thread.ident is not None:
                    status_thread.join(timeout=3)
            self.assertFalse(update_thread.is_alive())
            self.assertFalse(status_thread.is_alive())
        self.assertEqual([status for status, _ in result].count(200), 2)

    def test_follow_stop_waits_for_an_inflight_start_on_the_same_camera(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="cam", name="Kamera", onvif_host="camera", lost_target_action="hold"
        ))
        runtime.update_state(
            connected=True, targets=[{"id": 1, "x": 1, "y": 2, "w": 3, "h": 4}]
        )
        runtime.selected_target_id = 1
        entered = threading.Event()
        release = threading.Event()
        stopped = threading.Event()
        result = []

        def ptz_context():
            entered.set()
            release.wait(timeout=5)
            return None, None, "profile"

        runtime.ptz_context = ptz_context
        runtime.perform_ptz = unittest.mock.Mock()

        def follow(enabled):
            try:
                result.append(self.request(
                    "/v1/cameras/cam/follow", self.started["key"], "POST", {"enabled": enabled}
                ))
            finally:
                if not enabled:
                    stopped.set()

        with patch.object(app, "get_camera_runtime", return_value=runtime):
            start_thread = threading.Thread(target=follow, args=(True,))
            stop_thread = threading.Thread(target=follow, args=(False,))
            try:
                start_thread.start()
                self.assertTrue(entered.wait(timeout=2))
                stop_thread.start()
                self.assertFalse(stopped.wait(timeout=0.1))
                release.set()
                start_thread.join(timeout=3)
                stop_thread.join(timeout=3)
            finally:
                release.set()
                start_thread.join(timeout=3)
                if stop_thread.ident is not None:
                    stop_thread.join(timeout=3)
            self.assertFalse(start_thread.is_alive())
            self.assertFalse(stop_thread.is_alive())
        self.assertEqual([status for status, _ in result].count(200), 2)
        self.assertFalse(runtime.state.follow_enabled)
        runtime.perform_ptz.assert_called_once_with(stop=True)

    def test_removed_camera_cannot_finish_an_inflight_follow_start(self):
        runtime = app.CameraRuntime(app.CameraProfile(
            id="cam", name="Kamera", onvif_host="camera", lost_target_action="hold"
        ))
        runtime.update_state(
            connected=True, targets=[{"id": 1, "x": 1, "y": 2, "w": 3, "h": 4}]
        )
        runtime.selected_target_id = 1
        entered = threading.Event()
        release = threading.Event()
        result = []

        def ptz_context():
            entered.set()
            release.wait(timeout=5)
            return None, None, "profile"

        runtime.ptz_context = ptz_context
        runtime.perform_ptz = unittest.mock.Mock()
        with patch.object(app, "get_camera_runtime", return_value=runtime):
            start_thread = threading.Thread(target=lambda: result.append(self.request(
                "/v1/cameras/cam/follow", self.started["key"], "POST", {"enabled": True}
            )))
            stop_thread = threading.Thread(target=runtime.stop)
            try:
                start_thread.start()
                self.assertTrue(entered.wait(timeout=2))
                stop_thread.start()
                self.assertTrue(runtime.stop_event.wait(timeout=1))
                release.set()
            finally:
                release.set()
                start_thread.join(timeout=3)
                if stop_thread.ident is not None:
                    stop_thread.join(timeout=3)
            self.assertFalse(start_thread.is_alive())
            self.assertFalse(stop_thread.is_alive())
        self.assertEqual(result[0][0], 409)
        self.assertFalse(runtime.state.follow_enabled)
        runtime.perform_ptz.assert_called_once_with(stop=True)

    def test_lock_stops_listener_before_clearing_vault(self):
        with patch.object(app, "remote_api_server", self.server), patch.object(
            app, "clear_unlocked_settings", side_effect=lambda: self.assertFalse(
                self.server.status()["running"]
            )
        ):
            result = asyncio.run(app.lock_vault())
        self.assertTrue(result["ok"])
        self.assertFalse(self.server.status()["running"])

    def test_rotating_key_revokes_old_key_without_restarting_server(self):
        old_key = self.started["key"]
        new_key = "A" * 43
        self.server.replace_key(new_key)
        self.assertEqual(self.request("/v1/cameras", old_key)[0], 401)
        self.assertEqual(self.request("/v1/cameras", new_key)[0], 200)

    def test_application_persists_key_and_rotates_it(self):
        self.server.stop()

        def persist(settings):
            app.vault_data = app.VaultSettings.model_validate(settings).model_dump()
            return app.vault_data.copy()

        request = app.NetworkApiStart.model_construct(port=0)
        with patch.object(app, "remote_api_server", self.server), patch.object(
            app, "persist_vault_settings", side_effect=persist
        ):
            first = json.loads(app.start_network_api(request).body)
            self.server.stop()
            second = json.loads(app.start_network_api(request).body)
            self.assertEqual(first["key"], second["key"])
            rotated = json.loads(app.rotate_network_api_key().body)
            self.assertNotEqual(first["key"], rotated["key"])
            self.assertEqual(app.vault_data["network_api_key"], rotated["key"])
            self.base_url = f"http://127.0.0.1:{second['port']}"
            self.assertEqual(self.request("/v1/cameras", first["key"])[0], 401)
            self.assertEqual(self.request("/v1/cameras", rotated["key"])[0], 200)


if __name__ == "__main__":
    unittest.main()
