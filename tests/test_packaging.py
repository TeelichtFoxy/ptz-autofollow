import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app


class PackagingResourceTests(unittest.TestCase):
    def test_source_assets_resolve_relative_to_app_module(self):
        with patch.object(sys, "frozen", False, create=True):
            self.assertEqual(
                app.resource_path("static/index.html"),
                Path(app.__file__).parent / "static/index.html",
            )

    def test_windows_assets_resolve_from_pyinstaller_bundle(self):
        with (
            patch.object(sys, "frozen", True, create=True),
            patch.object(sys, "platform", "win32"),
            patch.object(sys, "_MEIPASS", "/bundle/_internal", create=True),
        ):
            self.assertEqual(
                app.resource_path("static/index.html"),
                Path("/bundle/_internal/static/index.html"),
            )

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS path semantics")
    def test_macos_assets_resolve_from_app_resources_directory(self):
        with (
            patch.object(sys, "frozen", True, create=True),
            patch.object(sys, "platform", "darwin"),
            patch.object(
                sys,
                "executable",
                "/Applications/PTZ RTSP Autofollow.app/Contents/MacOS/PTZ RTSP Autofollow",
            ),
        ):
            self.assertEqual(
                app.resource_path("static/index.html"),
                Path(
                    "/Applications/PTZ RTSP Autofollow.app/Contents/Resources/static/index.html"
                ),
            )

    def test_frozen_onvif_client_uses_bundled_wsdl_directory(self):
        profile = SimpleNamespace(
            onvif_host="http://192.0.2.10",
            onvif_port=80,
            onvif_username="operator",
            onvif_password="test-secret",
        )
        with (
            patch.object(sys, "frozen", True, create=True),
            patch.object(app, "vault_unlocked", True),
            patch.object(app, "resource_path", return_value=Path("/bundle/wsdl")) as path,
            patch("onvif.ONVIFCamera") as camera,
        ):
            app.create_ptz_connection(profile)

        path.assert_called_once_with("wsdl")
        camera.assert_called_once_with(
            "192.0.2.10",
            80,
            "operator",
            "test-secret",
            wsdl_dir=str(Path("/bundle/wsdl")),
            transport=camera.call_args.kwargs["transport"],
        )


if __name__ == "__main__":
    unittest.main()
