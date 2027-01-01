import asyncio
import ipaddress
import logging
import os
import secrets
import socket
import threading
import time
from typing import Literal

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, ValidationError


LOGGER = logging.getLogger("uvicorn.error")
ALLOWED_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


class RemoteCameraSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    tracking_mode: Literal["full_body", "upper_body", "face"] | None = None
    detection_interval_ms: int | None = None
    person_model_id: Literal["yolo11n", "mediapipe_person"] | None = None
    vmix_fullscreen_input: str | None = None
    vmix_presentation_input: str | None = None
    target_frame_height: float | None = None
    center_tolerance_px: int | None = None
    follow_speed: float | None = None
    zoom_tolerance_percent: int | None = None
    zoom_delay_seconds: float | None = None
    zoom_speed: float | None = None
    zoom_pulse_ms: int | None = None
    zoom_pause_ms: int | None = None
    pan_pulse_ms: int | None = None
    pan_pause_ms: int | None = None
    lost_target_action: Literal["hold", "preset"] | None = None
    lost_target_delay_seconds: float | None = None
    preset_token: str | None = None


class RemoteTargetSelection(BaseModel):
    target_id: int | None


class RemoteFollowToggle(BaseModel):
    enabled: bool


class RemoteApiServer:
    def __init__(self, backend):
        self.backend = backend
        self.lock = threading.RLock()
        self.key = None
        self.server = None
        self.thread = None
        self.port = None
        self.error = ""
        self.app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        async def authenticate(request: Request, x_api_key: str = Header(default="")):
            try:
                address = ipaddress.ip_address(request.client.host)
            except (AttributeError, ValueError):
                raise HTTPException(status_code=403, detail="Netzwerkzugriff nicht erlaubt") from None
            if not any(address in network for network in ALLOWED_NETWORKS):
                raise HTTPException(status_code=403, detail="Netzwerkzugriff nicht erlaubt")
            with self.lock:
                key = self.key
            if not key or not secrets.compare_digest(x_api_key.encode("utf-8"), key.encode("ascii")):
                raise HTTPException(status_code=401, detail="Ungültiger API-Schlüssel")
            if not backend.vault_unlocked:
                raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")

        protected = [Depends(authenticate)]
        for path, endpoint, methods in (
            ("/v1/director", backend.get_director_status, ["GET"]),
            ("/v1/director", backend.update_director_settings, ["PUT"]),
            ("/v1/director/enabled", backend.toggle_director, ["POST"]),
            ("/v1/inference", backend.get_inference_settings, ["GET"]),
            ("/v1/inference", backend.update_inference_settings, ["PUT"]),
        ):
            self.app.add_api_route(path, endpoint, methods=methods, dependencies=protected)

        def sanitize_camera_status(status):
            status = status.copy()
            for name in ("error", "ptz_error", "follow_error", "detection_error", "head_pose_error"):
                if status.get(name):
                    status[name] = "Details in der App"
            calibration = status.get("calibration", {})
            if calibration.get("phase") == "error" or "fehlgeschlagen" in calibration.get("message", ""):
                status["calibration"] = {**status["calibration"], "message": "Details in der App"}
            return status

        @self.app.get("/v1/cameras", dependencies=protected)
        async def list_cameras():
            result = await backend.list_cameras()
            result["cameras"] = [sanitize_camera_status(item) for item in result["cameras"]]
            return result

        @self.app.get("/v1/cameras/{camera_id}/status", dependencies=protected)
        async def camera_status(camera_id: str):
            return sanitize_camera_status(await backend.get_camera_status(camera_id))

        @self.app.post("/v1/cameras/{camera_id}/target", dependencies=protected)
        async def select_target(camera_id: str, selection: RemoteTargetSelection):
            try:
                return await backend.select_camera_target(
                    camera_id, backend.TargetSelection(target_id=selection.target_id)
                )
            except HTTPException as exc:
                if exc.status_code >= 500:
                    raise HTTPException(status_code=exc.status_code, detail="PTZ-Fehler; Details in der App") from exc
                raise

        @self.app.post("/v1/cameras/{camera_id}/follow", dependencies=protected)
        async def toggle_follow(camera_id: str, toggle: RemoteFollowToggle):
            try:
                return await backend.toggle_camera_follow(
                    camera_id, backend.FollowToggle(enabled=toggle.enabled)
                )
            except HTTPException as exc:
                if exc.status_code >= 500:
                    raise HTTPException(status_code=exc.status_code, detail="PTZ-Fehler; Details in der App") from exc
                raise

        @self.app.patch("/v1/cameras/{camera_id}/settings", dependencies=protected)
        async def update_camera_settings(camera_id: str, changes: RemoteCameraSettings):
            values = changes.model_dump(exclude_unset=True)

            def update(profiles):
                current = next((profile for profile in profiles if profile.id == camera_id), None)
                if current is None:
                    raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
                data = current.model_dump()
                data.update(values)
                if isinstance(data["name"], str):
                    data["name"] = data["name"].strip()
                try:
                    updated = backend.CameraProfile.model_validate(data)
                except ValidationError as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=exc.errors(include_url=False, include_context=False),
                    ) from exc
                backend.ensure_unique_camera_name(updated.name, profiles, exclude_id=camera_id)
                result = [updated if profile.id == camera_id else profile for profile in profiles]
                backend.ensure_unique_vmix_inputs(result)
                return result

            await asyncio.to_thread(backend.mutate_camera_profiles, update)
            return {"ok": True}

    def status(self):
        with self.lock:
            running = bool(self.server and self.server.started and self.thread and self.thread.is_alive())
            return {"running": running, "port": self.port if running else None, "error": self.error}

    def start(self, port, key=None):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("Die Netzwerk-API läuft bereits")
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                if os.name == "nt":
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("0.0.0.0", port))
                listener.listen(128)
            except OSError:
                listener.close()
                raise
            self.port = listener.getsockname()[1]
            self.key = key or secrets.token_urlsafe(32)
            self.error = ""
            self.server = uvicorn.Server(uvicorn.Config(
                self.app, host="0.0.0.0", port=self.port, access_log=False,
                log_config=None, proxy_headers=False, lifespan="off",
            ))
            server = self.server

            def run():
                try:
                    server.run(sockets=[listener])
                except Exception as exc:
                    LOGGER.exception("Netzwerk-API fehlgeschlagen")
                    with self.lock:
                        self.error = str(exc)
                        self.key = None
                finally:
                    listener.close()
                    with self.lock:
                        if not server.should_exit and not self.error:
                            self.error = "Netzwerk-API wurde unerwartet beendet"
                        self.key = None

            self.thread = threading.Thread(target=run, daemon=True)
            self.thread.start()
            key = self.key
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and self.thread.is_alive() and not server.started:
            time.sleep(0.01)
        if not server.started:
            self.stop()
            raise RuntimeError(self.error or "Netzwerk-API konnte nicht gestartet werden")
        return {"running": True, "port": self.port, "key": key}

    def replace_key(self, key):
        with self.lock:
            if not self.server or not self.server.started or not self.thread.is_alive():
                raise RuntimeError("Netzwerk-API ist nicht gestartet")
            self.key = key

    def stop(self):
        with self.lock:
            self.key = None
            server, thread = self.server, self.thread
            if server:
                server.should_exit = True
        if thread and thread is not threading.current_thread():
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("Netzwerk-API konnte noch nicht beendet werden")
        with self.lock:
            self.server = None
            self.thread = None
            self.port = None
