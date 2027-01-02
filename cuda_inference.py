import logging
import os
import pickle
import secrets
import select
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


LOGGER = logging.getLogger(__name__)
CUDA_REQUEST_TIMEOUT_SECONDS = 60
MAX_MESSAGE_BYTES = 256 * 1024 * 1024


def cuda_worker_path(resource_path):
    configured = os.environ.get("PTZ_CUDA_WORKER")
    if configured:
        path = Path(configured)
    elif getattr(sys, "frozen", False) and sys.platform == "win32":
        path = resource_path("cuda_worker/PTZ-CUDA-Worker.exe")
    else:
        return None
    return path if path.is_file() else None


class CudaWorkerNet:
    def __init__(self, executable, model_path, device_index, visible_device=None):
        self.input = None
        self.output_names = None
        self.closed = threading.Event()
        self.close_lock = threading.Lock()
        self.connection = None
        self.token = secrets.token_bytes(32)
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.listener.setblocking(False)
        env = os.environ.copy()
        env["PTZ_CUDA_IPC_TOKEN"] = self.token.hex()
        if visible_device is not None:
            env["CUDA_VISIBLE_DEVICES"] = visible_device
        try:
            self.process = subprocess.Popen(
                [
                    str(executable), "--model", str(model_path), "--device",
                    str(device_index), "--ipc-port", str(self.listener.getsockname()[1]),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as exc:
            self.listener.close()
            raise RuntimeError(f"CUDA-Prozess konnte nicht gestartet werden: {exc}") from exc

    def _wait(self, sock, *, write, deadline):
        while not self.closed.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("CUDA-Prozess antwortet nicht innerhalb des Zeitlimits")
            try:
                readable, writable, _ = select.select(
                    [] if write else [sock], [sock] if write else [], [],
                    min(remaining, 0.1),
                )
            except (OSError, ValueError) as exc:
                raise RuntimeError("CUDA-Verbindung wurde beendet") from exc
            if readable or writable:
                return
            if self.process.poll() is not None:
                raise RuntimeError("CUDA-Prozess wurde beendet; NVIDIA-Treiber und CUDA-Laufzeit prüfen")
        raise RuntimeError("CUDA-Prozess wurde beendet")

    def _read_exact(self, sock, size, deadline):
        data = bytearray()
        while len(data) < size:
            self._wait(sock, write=False, deadline=deadline)
            try:
                chunk = sock.recv(min(size - len(data), 1024 * 1024))
            except BlockingIOError:
                continue
            except OSError as exc:
                raise RuntimeError("CUDA-Verbindung wurde beendet") from exc
            if not chunk:
                raise RuntimeError("CUDA-Prozess wurde beendet; NVIDIA-Treiber und CUDA-Laufzeit prüfen")
            data.extend(chunk)
        return data

    def _connect(self, deadline):
        self._wait(self.listener, write=False, deadline=deadline)
        try:
            connection, _ = self.listener.accept()
        except OSError as exc:
            raise RuntimeError("CUDA-Verbindung konnte nicht angenommen werden") from exc
        connection.setblocking(False)
        with self.close_lock:
            if self.closed.is_set():
                connection.close()
                raise RuntimeError("CUDA-Prozess wurde beendet")
            self.connection = connection
        token = self._read_exact(connection, len(self.token), deadline)
        if not secrets.compare_digest(token, self.token):
            raise RuntimeError("CUDA-Prozess konnte nicht authentifiziert werden")
        self.listener.close()

    def _receive(self, deadline):
        header = self._read_exact(self.connection, 8, deadline)
        size = struct.unpack("!Q", header)[0]
        if size > MAX_MESSAGE_BYTES:
            raise RuntimeError("CUDA-Antwort überschreitet die maximale Größe")
        try:
            result = pickle.loads(self._read_exact(self.connection, size, deadline))
        except (pickle.UnpicklingError, EOFError, ValueError) as exc:
            raise RuntimeError("Ungültige Antwort vom CUDA-Prozess") from exc
        if "error" in result:
            raise RuntimeError(f"CUDA-Inferenz fehlgeschlagen: {result['error']}")
        return result

    def _ensure_ready(self):
        if self.output_names is None:
            deadline = time.monotonic() + CUDA_REQUEST_TIMEOUT_SECONDS
            try:
                self._connect(deadline)
                self.output_names = self._receive(deadline)["outputs"]
            except RuntimeError:
                self.close()
                raise

    def setInput(self, input_tensor):
        self.input = input_tensor

    def getUnconnectedOutLayersNames(self):
        self._ensure_ready()
        return self.output_names

    def forward(self, output_names=None):
        if self.input is None:
            raise RuntimeError("Inferenz-Eingabe wurde nicht gesetzt")
        self._ensure_ready()
        deadline = time.monotonic() + CUDA_REQUEST_TIMEOUT_SECONDS
        try:
            payload = pickle.dumps(
                {"input": self.input, "outputs": output_names},
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            if len(payload) > MAX_MESSAGE_BYTES:
                raise RuntimeError("CUDA-Eingabe überschreitet die maximale Größe")
            data = memoryview(struct.pack("!Q", len(payload)) + payload)
            while data:
                self._wait(self.connection, write=True, deadline=deadline)
                try:
                    sent = self.connection.send(data)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    raise RuntimeError("CUDA-Prozess ist nicht mehr erreichbar") from exc
                if not sent:
                    raise RuntimeError("CUDA-Prozess ist nicht mehr erreichbar")
                data = data[sent:]
            outputs = self._receive(deadline)["outputs"]
        except RuntimeError:
            self.close()
            raise
        if output_names is not None:
            return outputs
        return outputs[0] if len(outputs) == 1 else outputs

    def close(self):
        with self.close_lock:
            if self.closed.is_set():
                return
            self.closed.set()
            self.listener.close()
            if self.connection is not None:
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    LOGGER.debug("CUDA-Verbindung war bereits beendet", exc_info=True)
                self.connection.close()
            if self.process.poll() is None:
                try:
                    self.process.terminate()
                except ProcessLookupError:
                    pass
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
