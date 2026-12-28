import base64
import errno
import os
import socket
import subprocess
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from stream_capture import FFmpegStreamCapture, stop_process


@unittest.skipUnless(os.environ.get("PTZ_FFMPEG_TEST_BUNDLE"), "FFmpeg bundle not configured")
class BundledSRTIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = Path(os.environ["PTZ_FFMPEG_TEST_BUNDLE"]).resolve()
        cls.ffmpeg = bundle / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not cls.ffmpeg.is_file():
            raise RuntimeError(f"Bundled FFmpeg not found: {cls.ffmpeg}")
        cls.env = os.environ.copy()
        cls.env["LD_LIBRARY_PATH"] = os.pathsep.join(
            part for part in (str(bundle), cls.env.get("LD_LIBRARY_PATH", "")) if part
        )

    def wait_for_listener(self, port, process):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if process.poll() is not None:
                self.fail(f"FFmpeg exited before opening SRT listener: {process.returncode}")
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError as exc:
                    if exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                        raise
                    return
            time.sleep(0.1)
        self.fail("FFmpeg did not open the SRT listener")

    def check_stream(self, codec, mode, passphrase=""):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        options = f"&passphrase={passphrase}" if passphrase else ""
        receiver_url = f"srt://127.0.0.1:{port}?mode={mode}{options}"
        sender_mode = "listener" if mode == "caller" else "caller"
        sender_url = f"srt://127.0.0.1:{port}?mode={sender_mode}{options}"
        fixture = Path(__file__).parent / "fixtures" / f"{codec}.ts.zlib.b64"
        with tempfile.TemporaryDirectory() as temp_dir:
            sample = Path(temp_dir) / "sample.ts"
            sample.write_bytes(zlib.decompress(base64.b64decode(fixture.read_bytes())))
            sender = None
            capture = None
            try:
                if mode == "listener":
                    with patch.dict(os.environ, self.env, clear=True):
                        capture = FFmpegStreamCapture(str(self.ffmpeg), receiver_url)
                    self.wait_for_listener(port, capture.process)
                sender = subprocess.Popen(
                    [
                        str(self.ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-re", "-stream_loop", "-1", "-i", str(sample), "-an",
                        "-c:v", "copy", "-f", "mpegts", sender_url,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=self.env,
                )
                if mode == "caller":
                    self.wait_for_listener(port, sender)
                    with patch.dict(os.environ, self.env, clear=True):
                        capture = FFmpegStreamCapture(str(self.ffmpeg), receiver_url)
                for _ in range(4):
                    ok, frame, _ = capture.read_with_timestamp()
                    if ok is not None:
                        break
                self.assertTrue(ok, capture.error or "No video frame received")
                self.assertEqual(frame.shape, (64, 64, 3))
            finally:
                if capture:
                    capture.release()
                if sender:
                    stop_process(sender)

    def test_srt_codecs_and_modes(self):
        for codec in ("h264", "h265"):
            for mode in ("caller", "listener"):
                with self.subTest(codec=codec, mode=mode):
                    self.check_stream(codec, mode)

    def test_srt_passphrase(self):
        self.check_stream("h264", "caller", passphrase="test-passphrase")
