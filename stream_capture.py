import base64
import binascii
import functools
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np


MAX_SDP_BYTES = 16_384
MAX_FRAME_PIXELS = 33_554_432


def ffmpeg_path(resource_path):
    if getattr(sys, "frozen", False):
        executable = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        path = resource_path(f"ffmpeg/{executable}")
        if not path.is_file():
            raise RuntimeError("Das mitgelieferte FFmpeg wurde nicht gefunden")
        return str(path)
    configured = os.environ.get("PTZ_FFMPEG")
    path = configured or shutil.which("ffmpeg")
    if not path or not Path(path).is_file():
        raise RuntimeError("FFmpeg wurde nicht gefunden")
    return str(path)


def ffmpeg_environment(executable):
    env = os.environ.copy()
    if getattr(sys, "frozen", False) and sys.platform.startswith("linux"):
        original = env.get("LD_LIBRARY_PATH_ORIG", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            part for part in (str(Path(executable).parent), original) if part
        )
    return env


def stop_process(process):
    if process.poll() is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@functools.lru_cache(maxsize=8)
def supported_protocols(executable):
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-protocols"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=10,
            env=ffmpeg_environment(executable),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("FFmpeg konnte nicht überprüft werden") from exc
    return frozenset(result.stdout.decode("utf-8", errors="replace").split())


def stream_input(url):
    if "\n" in url or "\r" in url or "\x00" in url:
        raise ValueError("Die Videoquelle enthält ungültige Zeichen")
    if url.startswith("sdp://"):
        if len(url) > 6 + ((MAX_SDP_BYTES + 2) // 3) * 4:
            raise ValueError("Ungültige RTP-SDP-Konfiguration")
        try:
            data = base64.b64decode(url[6:], validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Ungültige RTP-SDP-Konfiguration") from exc
        if not data or len(data) > MAX_SDP_BYTES or b"\x00" in data:
            raise ValueError("Ungültige RTP-SDP-Konfiguration")
        return "sdp", data
    scheme = url.partition("://")[0].lower()
    if scheme not in {"rtmp", "srt"}:
        raise ValueError("Nicht unterstütztes Stream-Protokoll")
    escaped = url.replace("'", "'\\''")
    options = "option rtmp_enhanced_codecs hvc1,avc1\n" if scheme == "rtmp" else ""
    return "concat", f"ffconcat version 1.0\nfile '{escaped}'\n{options}".encode()


def read_token(stream):
    token = bytearray()
    while True:
        char = stream.read(1)
        if not char:
            raise EOFError("Videostream beendet")
        if char in b" \t\r\n":
            if token:
                return bytes(token)
            continue
        if not token and char == b"#":
            while char not in (b"", b"\n"):
                char = stream.read(1)
            continue
        token.extend(char)
        if len(token) > 32:
            raise ValueError("Ungültiger Videoframe")


def read_frame(stream):
    if read_token(stream) != b"P6":
        raise ValueError("Ungültiges Videoframe-Format")
    width = int(read_token(stream))
    height = int(read_token(stream))
    if int(read_token(stream)) != 255 or width <= 0 or height <= 0:
        raise ValueError("Ungültige Videoframe-Abmessungen")
    if width * height > MAX_FRAME_PIXELS:
        raise ValueError("Videoframe ist zu groß")
    size = width * height * 3
    data = bytearray(size)
    remaining = memoryview(data)
    while remaining:
        count = stream.readinto(remaining)
        if not count:
            raise EOFError("Videostream unterbrochen")
        remaining = remaining[count:]
    rgb = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class FFmpegStreamCapture:
    def __init__(self, executable, url):
        input_format, input_data = stream_input(url)
        required_protocol = "rtp" if input_format == "sdp" else url.partition("://")[0]
        if required_protocol not in supported_protocols(executable):
            raise RuntimeError(
                f"Das verwendete FFmpeg unterstützt {required_protocol.upper()} nicht"
            )
        command = [
            executable,
            "-hide_banner",
            "-nostdin",
            "-loglevel", "error",
            "-protocol_whitelist", "file,pipe,udp,tcp,rtp,rtmp,srt",
        ]
        if input_format == "concat":
            command.extend(("-safe", "0"))
        command.extend((
            "-f", input_format,
            "-i", "pipe:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode", "passthrough",
            "-c:v", "ppm",
            "-f", "image2pipe",
            "pipe:1",
        ))
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                env=ffmpeg_environment(executable),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as exc:
            raise RuntimeError("FFmpeg konnte nicht gestartet werden") from exc
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.frame = None
        self.received_at = 0.0
        self.sequence = 0
        self.consumed = 0
        self.failed = False
        self.error = ""
        self.fps = 0.0
        self.release_lock = threading.Lock()
        try:
            remaining = memoryview(input_data)
            while remaining:
                written = self.process.stdin.write(remaining)
                if not written:
                    raise OSError("FFmpeg input pipe closed")
                remaining = remaining[written:]
            self.process.stdin.close()
        except OSError as exc:
            stop_process(self.process)
            self.process.stdout.close()
            raise RuntimeError("FFmpeg konnte die Videoquelle nicht öffnen") from exc
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def _read_loop(self):
        sample_started = time.monotonic()
        sample_count = 0
        try:
            while not self.stop_event.is_set():
                frame = read_frame(self.process.stdout)
                received_at = time.monotonic()
                sample_count += 1
                elapsed = received_at - sample_started
                with self.condition:
                    self.frame = frame
                    self.received_at = received_at
                    self.sequence += 1
                    if elapsed >= 1:
                        self.fps = sample_count / elapsed
                        sample_started = received_at
                        sample_count = 0
                    self.condition.notify_all()
        except (EOFError, OSError, ValueError, cv2.error):
            if not self.stop_event.is_set():
                self.error = "Videostream unterbrochen oder FFmpeg konnte ihn nicht öffnen"
        finally:
            with self.condition:
                self.failed = True
                self.condition.notify_all()

    def read_with_timestamp(self):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence != self.consumed or self.failed or self.stop_event.is_set(),
                timeout=6,
            )
            if self.sequence != self.consumed:
                self.consumed = self.sequence
                return True, self.frame, self.received_at
            if self.failed or self.stop_event.is_set() or self.sequence:
                return False, None, 0.0
            return None, None, 0.0

    def isOpened(self):
        return not self.stop_event.is_set()

    def release(self):
        with self.release_lock:
            if self.stop_event.is_set():
                return
            self.stop_event.set()
            stop_process(self.process)
            with self.condition:
                self.condition.notify_all()
            if self.thread is not threading.current_thread():
                self.thread.join(timeout=2)
            self.process.stdout.close()
