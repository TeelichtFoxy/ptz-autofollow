import os
import socket
import sys
import threading

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

os.environ["PTZ_NATIVE_DESKTOP"] = "1"

if not os.environ.get("PORT"):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        os.environ["PORT"] = str(probe.getsockname()[1])

import uvicorn

import app as backend
from native_ui import NativeWindow


class DesktopApplication:
    def __init__(self):
        self.qt_app = QApplication(sys.argv)
        self.qt_app.setApplicationName("PTZ RTSP Autofollow")
        self.qt_app.setOrganizationName("TeelichtFoxy")
        self.server = uvicorn.Server(
            uvicorn.Config(
                backend.app,
                host="127.0.0.1",
                port=backend.PORT,
                log_config=None,
                access_log=False,
            )
        )
        self.server_error = None
        self.server_thread = threading.Thread(target=self._run_server, daemon=True)
        self.window = NativeWindow(
            f"http://127.0.0.1:{backend.PORT}",
            backend,
        )
        self.window.setEnabled(False)
        self.window.closing.connect(self._stop_server)
        self.server_thread.start()

        self.startup_timer = QTimer()
        self.startup_timer.timeout.connect(self._check_server)
        self.startup_timer.start(100)
        self.window.show()

    def _run_server(self):
        try:
            self.server.run()
        except Exception as exc:
            self.server_error = str(exc)

    def _check_server(self):
        if self.server.started:
            self.startup_timer.stop()
            self.window.setEnabled(True)
            self.window.statusBar().showMessage("Lokaler Dienst bereit", 3000)
            self.window.start()
        elif not self.server_thread.is_alive():
            self.startup_timer.stop()
            detail = self.server_error or f"Port {backend.PORT} konnte nicht geöffnet werden."
            QMessageBox.critical(
                self.window,
                "App konnte nicht gestartet werden",
                detail,
            )
            self.qt_app.quit()

    def _stop_server(self):
        self.server.should_exit = True

    def run(self):
        result = self.qt_app.exec()
        self.server.should_exit = True
        self.server_thread.join(timeout=3)
        return result


if __name__ == "__main__":
    raise SystemExit(DesktopApplication().run())
