import base64
import io
import unittest
from unittest.mock import Mock, patch

import numpy as np

import stream_capture


class StreamCaptureTests(unittest.TestCase):
    def test_srt_and_rtmp_inputs_keep_urls_in_pipe_data(self):
        source = "rtmp://user:password@camera/live"
        input_format, data = stream_capture.stream_input(source)
        self.assertEqual(input_format, "concat")
        self.assertIn(source.encode(), data)
        self.assertIn(b"rtmp_enhanced_codecs hvc1,avc1", data)
        with self.assertRaises(ValueError):
            stream_capture.stream_input("srt://camera:1234\nfile 'other'")

    def test_sdp_requires_valid_bounded_base64(self):
        data = b"v=0\ns=Test\n"
        encoded = base64.b64encode(data).decode()
        self.assertEqual(stream_capture.stream_input("sdp://" + encoded), ("sdp", data))
        for value in ("sdp://not-base64", "sdp://", "sdp://" + base64.b64encode(
            b"x" * (stream_capture.MAX_SDP_BYTES + 1)
        ).decode()):
            with self.subTest(value=value[:32]), self.assertRaises(ValueError):
                stream_capture.stream_input(value)

    def test_ppm_frames_are_decoded_as_bgr_and_limits_are_enforced(self):
        frame = stream_capture.read_frame(io.BytesIO(b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00"))
        np.testing.assert_array_equal(frame, [[[0, 0, 255], [0, 255, 0]]])
        with self.assertRaises(ValueError):
            stream_capture.read_frame(io.BytesIO(b"P6\n100000 100000\n255\n"))
        with self.assertRaises(EOFError):
            stream_capture.read_frame(io.BytesIO(b"P6\n1 1\n255\n\x00"))

    def test_ppm_pixel_data_handles_partial_reads(self):
        class ShortReadStream(io.BytesIO):
            def readinto(self, buffer):
                return super().readinto(buffer[:2])

        frame = stream_capture.read_frame(
            ShortReadStream(b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00")
        )
        np.testing.assert_array_equal(frame, [[[0, 0, 255], [0, 255, 0]]])
        with self.assertRaises(EOFError):
            stream_capture.read_frame(ShortReadStream(b"P6\n2 1\n255\n\xff\x00\x00"))

    def test_protocol_probe_errors_are_explicit(self):
        stream_capture.supported_protocols.cache_clear()
        with patch("stream_capture.subprocess.run", side_effect=OSError("unavailable")):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg konnte nicht überprüft"):
                stream_capture.supported_protocols("/unavailable")

    def test_ffmpeg_process_never_receives_stream_credentials_in_arguments(self):
        process = Mock()
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO(b"P6\n1 1\n255\n\xff\x00\x00")
        process.poll.return_value = 0
        url = "srt://example:9000?mode=caller&passphrase=test-secret"
        with (
            patch("stream_capture.supported_protocols", return_value={"srt"}),
            patch("stream_capture.subprocess.Popen", return_value=process) as popen,
        ):
            capture = stream_capture.FFmpegStreamCapture("/ffmpeg", url)
            try:
                ok, frame, _ = capture.read_with_timestamp()
                self.assertTrue(ok)
                np.testing.assert_array_equal(frame, [[[0, 0, 255]]])
                self.assertNotIn("test-secret", str(popen.call_args))
                self.assertNotIn(url, str(popen.call_args))
            finally:
                capture.release()


if __name__ == "__main__":
    unittest.main()
