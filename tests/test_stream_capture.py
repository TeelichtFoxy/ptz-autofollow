import base64
import ctypes
import io
import unittest
import uuid
from unittest.mock import Mock, patch

import numpy as np

import stream_capture


class StreamCaptureTests(unittest.TestCase):
    def test_missing_cuda_driver_fails_before_starting_a_stream(self):
        with (
            patch("stream_capture.ctypes.CDLL", side_effect=OSError("missing")),
            patch("stream_capture.subprocess.Popen") as popen,
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA-Treiber"):
                stream_capture.FFmpegStreamCapture(
                    "/ffmpeg", "rtsp://host/live",
                    cuda_device="GPU-12345678-1234-1234-1234-123456789abc",
                )
            popen.assert_not_called()

    def test_driver_uuid_maps_to_cuda_ordinal_not_nvidia_smi_index(self):
        first = uuid.UUID("11111111-1111-1111-1111-111111111111")
        second = uuid.UUID("12345678-1234-1234-1234-123456789abc")
        driver = Mock()
        driver.cuDeviceGetUuid_v2 = Mock()
        driver.cuInit = Mock(return_value=0)

        def count(pointer):
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 2
            return 0

        def get_device(pointer, ordinal):
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = ordinal
            return 0

        def get_uuid(pointer, device):
            ctypes.memmove(pointer, (first, second)[device].bytes, 16)
            return 0

        driver.cuDeviceGetCount = Mock(side_effect=count)
        driver.cuDeviceGet = Mock(side_effect=get_device)
        driver.cuDeviceGetUuid_v2.side_effect = get_uuid
        with patch("stream_capture.ctypes.CDLL", return_value=driver):
            self.assertEqual(stream_capture.cuda_device_ordinal(f"GPU-{second}"), 1)
            with self.assertRaisesRegex(RuntimeError, "nicht verfügbar"):
                stream_capture.cuda_device_ordinal("GPU-22222222-2222-2222-2222-222222222222")

    def test_nvidia_rtsp_uses_selected_uuid_and_gpu_conversion_without_url_in_arguments(self):
        process = Mock()
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO(b"P6\n1 1\n255\n\xff\x00\x00")
        process.poll.return_value = 0
        gpu = "GPU-12345678-1234-1234-1234-123456789abc"
        url = "rtsp://user:secret@camera/live"
        with (
            patch("stream_capture.cuda_device_ordinal", return_value=1),
            patch("stream_capture.subprocess.Popen", return_value=process) as popen,
        ):
            capture = stream_capture.FFmpegStreamCapture("/ffmpeg", url, cuda_device=gpu)
            try:
                ok, frame, _ = capture.read_with_timestamp()
                self.assertTrue(ok)
                np.testing.assert_array_equal(frame, [[[0, 0, 255]]])
                command = popen.call_args.args[0]
                self.assertIn("cuda=ptz:1", command)
                self.assertIn("scale_cuda=format=rgb0,hwdownload,format=rgb0,format=rgb24", command)
                self.assertNotIn(url, str(command))
                self.assertNotIn("secret", str(command))
            finally:
                capture.release()

    def test_nvidia_requires_rtsp_and_valid_gpu_uuid(self):
        gpu = "GPU-12345678-1234-1234-1234-123456789abc"
        with patch("stream_capture.supported_protocols", return_value={"srt"}):
            with self.assertRaises(ValueError):
                stream_capture.FFmpegStreamCapture("/ffmpeg", "srt://host:1234", cuda_device=gpu)
        with self.assertRaises(ValueError):
            stream_capture.FFmpegStreamCapture("/ffmpeg", "rtsp://host/live", cuda_device="0")

    def test_nvidia_stream_failure_is_reported_without_cpu_fallback(self):
        process = Mock()
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO()
        process.poll.return_value = 1
        with (
            patch("stream_capture.cuda_device_ordinal", return_value=1),
            patch("stream_capture.subprocess.Popen", return_value=process) as popen,
        ):
            capture = stream_capture.FFmpegStreamCapture(
                "/ffmpeg", "rtsp://host/live",
                cuda_device="GPU-12345678-1234-1234-1234-123456789abc",
            )
            try:
                ok, _, _ = capture.read_with_timestamp()
                self.assertFalse(ok)
                self.assertIn("NVIDIA", capture.error)
                self.assertEqual(popen.call_count, 1)
            finally:
                capture.release()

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
