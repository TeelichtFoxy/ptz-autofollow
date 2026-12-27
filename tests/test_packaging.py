import sys
import unittest
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
