import threading
import tkinter as tk
import webbrowser
from tkinter import ttk

import uvicorn

from app import app, PORT


class DesktopLauncher:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("PTZ RTSP Autofollow")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.stop)

        self.address = f"http://127.0.0.1:{PORT}"
        self.status = tk.StringVar(value="App wird gestartet …")
        self.server_error = None
        self.browser_opened = False
        self.closing = False

        frame = ttk.Frame(self.root, padding=20)
        frame.grid(sticky="nsew")
        ttk.Label(
            frame,
            text="PTZ RTSP Autofollow",
            font=("TkDefaultFont", 16, "bold"),
        ).grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(frame, textvariable=self.status, wraplength=360).grid(
            row=1, column=0, columnspan=2, pady=(12, 16), sticky="w"
        )

        self.open_button = ttk.Button(
            frame, text="Weboberfläche öffnen", command=self.open_dashboard, state="disabled"
        )
        self.open_button.grid(row=2, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(frame, text="App beenden", command=self.stop).grid(
            row=2, column=1, sticky="ew"
        )

        self.server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=PORT,
                log_config=None,
                access_log=False,
            )
        )
        self.server_thread = threading.Thread(target=self.run_server, daemon=True)
        self.server_thread.start()
        self.root.after(100, self.poll_server)

    def run_server(self):
        try:
            self.server.run()
        except Exception as exc:
            self.server_error = str(exc)

    def open_dashboard(self):
        try:
            opened = webbrowser.open(self.address)
        except (OSError, webbrowser.Error) as exc:
            self.status.set(f"Browser konnte nicht geöffnet werden: {exc}")
            return
        if not opened:
            self.status.set(
                f"Server läuft. Öffne den Browser unter {self.address}"
            )
        else:
            self.status.set(f"Server läuft unter {self.address}")

    def poll_server(self):
        if self.closing:
            if self.server_thread.is_alive():
                self.root.after(100, self.poll_server)
            else:
                self.root.destroy()
            return

        if not self.server_thread.is_alive():
            self.open_button.state(["disabled"])
            detail = f": {self.server_error}" if self.server_error else ""
            self.status.set(
                f"Server wurde beendet{detail}. Prüfe, ob Port {PORT} bereits belegt ist."
            )
        elif self.server.started:
            self.open_button.state(["!disabled"])
            if not self.browser_opened:
                self.browser_opened = True
                self.open_dashboard()
        else:
            self.root.after(100, self.poll_server)
            return

        if self.server_thread.is_alive():
            self.root.after(100, self.poll_server)

    def stop(self):
        if self.closing:
            return
        self.closing = True
        self.status.set("App wird beendet …")
        self.open_button.state(["disabled"])
        self.server.should_exit = True
        self.root.after(100, self.poll_server)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    DesktopLauncher().run()
