import asyncio
import base64
import binascii
import csv
import functools
import hashlib
import json
import logging
import math
import os
import re
import secrets
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlsplit

import certifi
import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from director import (
    DirectorDecisionEngine,
    DirectorSettings,
    cut_vmix_input,
    face_frontalness,
    fetch_vmix_status,
)
from cuda_inference import CudaWorkerNet, cuda_worker_path
from calibration import CalibrationError, CameraCalibration
from remote_api import RemoteApiServer
from stream_capture import FFmpegStreamCapture, GPU_UUID_PATTERN, ffmpeg_path
from yolo_filter import YoloScoreFilter

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "fflags;nobuffer|flags;low_delay|max_delay;100000",
)

PORT = int(os.getenv("PORT", "8765"))
LOGGER = logging.getLogger("uvicorn.error")
RTSP_URL = os.getenv("RTSP_URL", "")
ONVIF_HOST = os.getenv("ONVIF_HOST", "")
ONVIF_PORT = int(os.getenv("ONVIF_PORT", "80"))
ONVIF_USERNAME = os.getenv("ONVIF_USERNAME", "")
ONVIF_PASSWORD = os.getenv("ONVIF_PASSWORD", "")
if os.name == "nt":
    CACHE_ROOT = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData/Local"))
elif sys.platform == "darwin":
    CACHE_ROOT = Path.home() / "Library/Caches"
else:
    CACHE_ROOT = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
MODEL_DIR = CACHE_ROOT / "ptz-rtsp-autofollow" / "models"
if os.name == "nt":
    CONFIG_ROOT = Path(os.getenv("APPDATA", Path.home() / "AppData/Roaming"))
elif sys.platform == "darwin":
    CONFIG_ROOT = Path.home() / "Library/Application Support"
else:
    CONFIG_ROOT = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
VAULT_PATH = CONFIG_ROOT / "ptz-rtsp-autofollow" / "vault.json"
VAULT_ITERATIONS = 600_000
DEFAULT_PERSON_MODEL_ID = "yolo11n"
PREVIEW_INTERVAL_SECONDS = 1 / 20
TARGET_SMOOTHING_SECONDS = 0.6
RTSP_OPEN_TIMEOUT_MS = 5_000
RTSP_READ_TIMEOUT_MS = 5_000
NATIVE_DESKTOP = os.getenv("PTZ_NATIVE_DESKTOP") == "1"
FACE_MODEL_ID = "yunet_face"
MAX_CAMERAS = 8
MODEL_CATALOG = {
    "yolo11n": {
        "name": "YOLO11n",
        "target": "person",
        "description": "Vielseitiger COCO-Personendetektor mit 640-Pixel-Eingabe.",
        "license": "AGPL-3.0",
        "filename": "yolo11n.onnx",
        "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx",
        "sha256": "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
    },
    "mediapipe_person": {
        "name": "MediaPipe Person",
        "target": "person",
        "description": "Kompakter, auf Personen spezialisierter OpenCV-Zoo-Detektor.",
        "license": "Apache-2.0",
        "filename": "person_detection_mediapipe_2023mar.onnx",
        "url": (
            "https://github.com/opencv/opencv_zoo/raw/"
            "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
            "person_detection_mediapipe/person_detection_mediapipe_2023mar.onnx"
        ),
        "sha256": "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f",
    },
    "yunet_face": {
        "name": "YuNet Face",
        "target": "face",
        "description": "Leichter OpenCV-Gesichtsdetektor für die Gesichts-Option.",
        "license": "MIT",
        "filename": "face_detection_yunet_2023mar.onnx",
        "url": (
            "https://github.com/opencv/opencv_zoo/raw/"
            "48b10fa505aeb51fbd127fc60a5c660040e823b7/"
            "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
}


def resource_path(relative_path: str) -> Path:
    if not getattr(sys, "frozen", False):
        return Path(__file__).parent / relative_path
    if sys.platform == "darwin":
        resource_root = Path(sys.executable).resolve().parent.parent / "Resources"
    else:
        bundle_root = getattr(sys, "_MEIPASS", None)
        if bundle_root is None:
            raise RuntimeError("PyInstaller bundle path is unavailable")
        resource_root = Path(bundle_root)
    return resource_root / relative_path


def create_model_download_ssl_context():
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context


def stream_protocol(url):
    scheme, separator, _ = url.partition("://")
    if separator and scheme.lower() in {"rtsp", "rtmp", "srt", "sdp", "udp", "tcp"}:
        return scheme.lower()
    return "rtsp"


def srt_mode(url):
    if stream_protocol(url) != "srt":
        return "caller"
    try:
        mode = parse_qs(urlsplit(url).query).get("mode", ["caller"])[0]
    except ValueError:
        return "caller"
    return mode if mode in {"caller", "listener"} else "caller"


class CameraConfig(BaseModel):
    rtsp_url: str = ""
    onvif_host: str = ""
    onvif_port: int = 80
    onvif_username: str = ""
    onvif_password: str = ""
    tracking_mode: Literal["full_body", "upper_body", "face"] = "full_body"
    detection_interval_ms: int = Field(default=500, ge=20, le=5000)
    person_model_id: Literal["yolo11n", "mediapipe_person"] = DEFAULT_PERSON_MODEL_ID


class PTZCommand(BaseModel):
    pan: float = 0
    tilt: float = 0
    zoom: float = 0
    stop: bool = False


class TargetSelection(BaseModel):
    target_id: int | None


class FollowToggle(BaseModel):
    enabled: bool


class Zone(BaseModel):
    left: float = Field(0.3, ge=0, le=0.9)
    top: float = Field(0.15, ge=0, le=0.9)
    right: float = Field(0.7, ge=0.1, le=1)
    bottom: float = Field(0.85, ge=0.1, le=1)

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.right - self.left < 0.1 or self.bottom - self.top < 0.1:
            raise ValueError("Follow-Zone muss mindestens 10% breit und hoch sein")
        return self


class FollowSettings(BaseModel):
    zone: Zone
    speed: float = Field(default=0.15, ge=0.01, le=1.0)
    lost_target_action: Literal["hold", "preset"] = "preset"
    lost_target_delay_seconds: float = Field(default=3, ge=1, le=30)
    preset_token: str | None = None


class CameraFollowSettings(BaseModel):
    speed: float = Field(default=0.15, ge=0.01, le=1.0)
    lost_target_action: Literal["hold", "preset"] = "preset"
    lost_target_delay_seconds: float = Field(default=3, ge=1, le=30)
    preset_token: str | None = None
    target_frame_height: float | None = Field(default=None, ge=0.2, le=0.96)
    center_tolerance_px: int | None = Field(default=None, ge=10, le=200)
    zoom_tolerance_percent: int | None = Field(default=None, ge=0, le=50)
    zoom_delay_seconds: float | None = Field(default=None, ge=0, le=10)
    zoom_speed: float | None = Field(default=None, ge=0.0, le=1.0)
    zoom_pulse_ms: int | None = Field(default=None, ge=50, le=2000)
    zoom_pause_ms: int | None = Field(default=None, ge=0, le=5000)
    pan_pulse_ms: int | None = Field(default=None, ge=80, le=1000)
    pan_pause_ms: int | None = Field(default=None, ge=100, le=5000)


class CameraProfile(BaseModel):
    id: str
    name: str = Field(min_length=1, max_length=64)
    rtsp_url: str = ""
    video_device: str = Field(default="cpu", pattern=rf"^(cpu|cuda:{GPU_UUID_PATTERN})$")
    onvif_host: str = ""
    onvif_port: int = Field(default=80, ge=1, le=65535)
    onvif_username: str = ""
    onvif_password: str = ""
    tracking_mode: Literal["full_body", "upper_body", "face"] = "full_body"
    detection_interval_ms: int = Field(default=500, ge=20, le=5000)
    person_model_id: Literal["yolo11n", "mediapipe_person"] = DEFAULT_PERSON_MODEL_ID
    vmix_fullscreen_input: str = Field(default="", max_length=128)
    vmix_presentation_input: str = Field(default="", max_length=128)
    zone: Zone = Field(default_factory=Zone)
    target_frame_height: float = Field(default=0.82, ge=0.2, le=0.96)
    center_tolerance_px: int = Field(default=150, ge=10, le=200)
    follow_speed: float = Field(default=0.15, ge=0.01, le=1.0)
    zoom_tolerance_percent: int = Field(default=10, ge=0, le=50)
    zoom_delay_seconds: float = Field(default=0, ge=0, le=10)
    zoom_speed: float | None = Field(default=None, ge=0.0, le=1.0)
    zoom_pulse_ms: int = Field(default=200, ge=50, le=2000)
    zoom_pause_ms: int = Field(default=500, ge=0, le=5000)
    pan_pulse_ms: int = Field(default=300, ge=80, le=1000)
    pan_pause_ms: int = Field(default=100, ge=100, le=5000)
    lost_target_action: Literal["hold", "preset"] = "preset"
    lost_target_delay_seconds: float = Field(default=3, ge=1, le=30)
    preset_token: str | None = None


class CameraProfileInput(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    rtsp_url: str = ""
    video_device: str | None = Field(default=None, pattern=rf"^(cpu|cuda:{GPU_UUID_PATTERN})$")
    onvif_host: str = ""
    onvif_port: int = Field(default=80, ge=1, le=65535)
    onvif_username: str = ""
    onvif_password: str = ""
    tracking_mode: Literal["full_body", "upper_body", "face"] = "full_body"
    detection_interval_ms: int = Field(default=500, ge=20, le=5000)
    person_model_id: Literal["yolo11n", "mediapipe_person"] = DEFAULT_PERSON_MODEL_ID
    vmix_fullscreen_input: str = Field(default="", max_length=128)
    vmix_presentation_input: str = Field(default="", max_length=128)
    zone: Zone = Field(default_factory=Zone)
    target_frame_height: float | None = Field(default=None, ge=0.2, le=0.96)
    center_tolerance_px: int | None = Field(default=None, ge=10, le=200)
    follow_speed: float = Field(default=0.15, ge=0.01, le=1.0)
    zoom_tolerance_percent: int | None = Field(default=None, ge=0, le=50)
    zoom_delay_seconds: float | None = Field(default=None, ge=0, le=10)
    zoom_speed: float | None = Field(default=None, ge=0.0, le=1.0)
    zoom_pulse_ms: int | None = Field(default=None, ge=50, le=2000)
    zoom_pause_ms: int | None = Field(default=None, ge=0, le=5000)
    pan_pulse_ms: int | None = Field(default=None, ge=80, le=1000)
    pan_pause_ms: int | None = Field(default=None, ge=100, le=5000)
    lost_target_action: Literal["hold", "preset"] = "preset"
    lost_target_delay_seconds: float = Field(default=3, ge=1, le=30)
    preset_token: str | None = None


class PresetRequest(BaseModel):
    token: str


class SavePresetRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)


class VaultSettings(BaseModel):
    rtsp_url: str = ""
    onvif_host: str = ""
    onvif_port: int = 80
    onvif_username: str = ""
    onvif_password: str = ""
    tracking_mode: Literal["full_body", "upper_body", "face"] = "full_body"
    detection_interval_ms: int = Field(default=500, ge=20, le=5000)
    person_model_id: Literal["yolo11n", "mediapipe_person"] = DEFAULT_PERSON_MODEL_ID
    zone: Zone = Field(default_factory=Zone)
    follow_speed: float = Field(default=0.15, ge=0.01, le=1.0)
    lost_target_action: Literal["hold", "preset"] = "preset"
    lost_target_delay_seconds: float = Field(default=3, ge=1, le=30)
    preset_token: str | None = None
    inference_device: str = Field(default="cpu", min_length=3, max_length=64)
    legacy_imported: bool = False
    cameras: list[CameraProfile] = Field(default_factory=list, max_length=MAX_CAMERAS)
    director: DirectorSettings = Field(default_factory=DirectorSettings)
    network_api_key: str = Field(default="", pattern=r"^([A-Za-z0-9_-]{43})?$")

    @model_validator(mode="after")
    def migrate_legacy_camera(self):
        if not self.cameras and any(
            (self.rtsp_url, self.onvif_host, self.onvif_username, self.onvif_password)
        ):
            self.cameras = [
                CameraProfile(
                    id="00000000000000000000000000000001",
                    name="Kamera 1",
                    rtsp_url=self.rtsp_url,
                    onvif_host=self.onvif_host,
                    onvif_port=self.onvif_port,
                    onvif_username=self.onvif_username,
                    onvif_password=self.onvif_password,
                    tracking_mode=self.tracking_mode,
                    detection_interval_ms=self.detection_interval_ms,
                    person_model_id=self.person_model_id,
                    zone=self.zone,
                    follow_speed=self.follow_speed,
                    lost_target_action=self.lost_target_action,
                    lost_target_delay_seconds=self.lost_target_delay_seconds,
                    preset_token=self.preset_token,
                )
            ]
        return self


class InferenceSettings(BaseModel):
    device: str = Field(default="cpu", min_length=3, max_length=64)


class BrowserCameraSettings(BaseModel):
    rtsp_url: str = ""
    onvif_host: str = ""
    onvif_port: int = 80
    onvif_username: str = ""
    onvif_password: str = ""


class LegacyBrowserSettings(BaseModel):
    remember_credentials: bool = False
    camera: BrowserCameraSettings | None = None
    tracking_mode: Literal["full_body", "upper_body", "face"] = "full_body"
    detection_interval_ms: int = Field(default=500, ge=20, le=5000)
    person_model_id: Literal["yolo11n", "mediapipe_person"] = DEFAULT_PERSON_MODEL_ID
    zone: Zone = Field(default_factory=Zone)
    follow_speed: float = Field(default=0.15, ge=0.01, le=1.0)
    lost_target_action: Literal["hold", "preset"] = "preset"
    lost_target_delay_seconds: float = Field(default=3, ge=1, le=30)
    preset_token: str | None = None


class LegacyImportRequest(BaseModel):
    settings: LegacyBrowserSettings


class VaultCreate(BaseModel):
    master_password: str = Field(min_length=1, max_length=1024)
    confirmation: str
    legacy_settings: LegacyBrowserSettings | None = None


class VaultUnlock(BaseModel):
    master_password: str = Field(min_length=1, max_length=1024)


class VaultPasswordChange(BaseModel):
    current_password: str = Field(min_length=1, max_length=1024)
    new_password: str = Field(min_length=1, max_length=1024)
    confirmation: str


class VaultPasswordCheck(BaseModel):
    master_password: str = Field(min_length=1, max_length=1024)


class CredentialRemoval(BaseModel):
    kind: Literal["rtsp", "onvif"]


class VaultDeleteRequest(VaultPasswordCheck):
    pass


class NetworkApiStart(BaseModel):
    port: int = Field(default=8766, ge=1, le=65535)


@dataclass
class CameraState:
    connected: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0
    people: int = 0
    last_frame_at: float = 0
    error: str = ""
    detection_duration_ms: float = 0
    detection_cycle_ms: float = 0
    detection_runs: int = 0
    detection_last_at: float = 0
    detection_frame_received_at: float = 0
    detection_error: str = ""
    targets: list = field(default_factory=list)
    head_pose_score: float = 0.0
    head_pose_last_at: float = 0.0
    head_pose_error: str = ""
    follow_enabled: bool = False
    follow_state: str = "Aus"
    follow_error: str = ""
    vault_unlocked: bool = False
    ptz_connected: bool = False
    ptz_error: str = ""
    ptz_last_check_at: float = 0
    ptz_roundtrip_ms: float | None = None


app = FastAPI(title="PTZ Autofollow")
state = CameraState()
state_lock = threading.Lock()
frame_lock = threading.Lock()
latest_frame = None
detection_lock = threading.Lock()
target_tracks = []
next_target_id = 1

rtsp_url = RTSP_URL
onvif_host = ONVIF_HOST
onvif_port = ONVIF_PORT
onvif_username = ONVIF_USERNAME
onvif_password = ONVIF_PASSWORD
tracking_mode = "full_body"
detection_interval_ms = 500
person_model_id = DEFAULT_PERSON_MODEL_ID
follow_zone = Zone().model_dump()
follow_speed = 0.15
lost_target_action = "preset"
lost_target_delay_seconds = 3
fallback_preset_token = None
selected_target_id = None
follow_lock = threading.Lock()
vault_lock = threading.RLock()
vault_key = None
vault_salt = None
vault_unlocked = False
vault_data = VaultSettings(
    rtsp_url=RTSP_URL,
    onvif_host=ONVIF_HOST,
    onvif_port=ONVIF_PORT,
    onvif_username=ONVIF_USERNAME,
    onvif_password=ONVIF_PASSWORD,
).model_dump()
inference_device = "cpu"
model_locks = {model_id: threading.Lock() for model_id in MODEL_CATALOG}
ptz_cache = None
ptz_cache_key = None
ptz_cache_lock = threading.Lock()
motion_lock = threading.Lock()

capture = None
capture_lock = threading.Lock()
stop_capture = threading.Event()
camera_runtimes = {}
camera_runtimes_lock = threading.RLock()
camera_runtimes_sync_lock = threading.RLock()


def update_state(**changes):
    with state_lock:
        for key, value in changes.items():
            setattr(state, key, value)


def derive_vault_key(password, salt):
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=VAULT_ITERATIONS,
    )
    return base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))


def persist_vault_settings(settings, key=None, salt=None):
    global vault_key, vault_salt, vault_data
    with vault_lock:
        encryption_key = key or vault_key
        encryption_salt = salt or vault_salt
        if encryption_key is None or encryption_salt is None:
            raise HTTPException(status_code=423, detail="Tresor ist gesperrt")
        validated = VaultSettings.model_validate(settings)
        encrypted = Fernet(encryption_key).encrypt(
            json.dumps(validated.model_dump(), ensure_ascii=False).encode("utf-8")
        )
        temporary_path = VAULT_PATH.with_suffix(".tmp")
        document = {
            "version": 1,
            "salt": base64.urlsafe_b64encode(encryption_salt).decode("ascii"),
            "check": Fernet(encryption_key).encrypt(b"ptz-vault-check-v1").decode("ascii"),
            "ciphertext": encrypted.decode("ascii"),
        }
        try:
            VAULT_PATH.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(json.dumps(document), encoding="utf-8")
            if os.name != "nt":
                temporary_path.chmod(0o600)
            os.replace(temporary_path, VAULT_PATH)
        except OSError as exc:
            temporary_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail=f"Verschlüsselter Tresor konnte nicht gespeichert werden: {exc}",
            ) from exc
        vault_key = encryption_key
        vault_salt = encryption_salt
        vault_data = validated.model_dump()
        return vault_data.copy()


def decrypt_vault(password):
    try:
        document = json.loads(VAULT_PATH.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("version") != 1:
            raise HTTPException(status_code=500, detail="Tresorformat wird nicht unterstützt")
        if not isinstance(document.get("salt"), str) or not isinstance(
            document.get("ciphertext"), str
        ):
            raise HTTPException(status_code=500, detail="Tresor-Datei ist beschädigt")
        if "check" in document and not isinstance(document["check"], str):
            raise HTTPException(status_code=500, detail="Tresor-Prüfwert ist beschädigt")
        salt = base64.urlsafe_b64decode(document["salt"])
        key = derive_vault_key(password, salt)
        cipher = Fernet(key)
        if "check" in document:
            try:
                check = cipher.decrypt(document["check"].encode("ascii"))
            except InvalidToken as exc:
                raise HTTPException(status_code=401, detail="Master-Passwort ist falsch") from exc
            if check != b"ptz-vault-check-v1":
                raise HTTPException(status_code=500, detail="Der Tresor-Prüfwert ist beschädigt")
        try:
            plaintext = cipher.decrypt(document["ciphertext"].encode("ascii"))
        except InvalidToken as exc:
            if "check" not in document:
                raise HTTPException(status_code=401, detail="Master-Passwort ist falsch") from exc
            raise HTTPException(status_code=500, detail="Die verschlüsselten Tresor-Daten sind beschädigt") from exc
        settings = VaultSettings.model_validate(json.loads(plaintext.decode("utf-8")))
        return settings.model_dump(), key, salt
    except InvalidToken as exc:
        raise HTTPException(status_code=401, detail="Master-Passwort ist falsch") from exc
    except (OSError, KeyError, TypeError, ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=500, detail=f"Der Tresor ist beschädigt: {exc}") from exc


def apply_vault_settings(settings, key=None, salt=None):
    global rtsp_url, onvif_host, onvif_port, onvif_username, onvif_password
    global tracking_mode, detection_interval_ms, person_model_id, follow_zone, follow_speed
    global lost_target_action, lost_target_delay_seconds, fallback_preset_token
    global inference_device, selected_target_id, vault_key, vault_salt, vault_data, vault_unlocked
    validated = VaultSettings.model_validate(settings)
    with vault_lock:
        if key is not None:
            vault_key = key
        if salt is not None:
            vault_salt = salt
        vault_data = validated.model_dump()
        vault_unlocked = False

    rtsp_url = validated.rtsp_url
    onvif_host = validated.onvif_host
    onvif_port = validated.onvif_port
    onvif_username = validated.onvif_username
    onvif_password = validated.onvif_password
    tracking_mode = validated.tracking_mode
    detection_interval_ms = validated.detection_interval_ms
    person_model_id = validated.person_model_id
    follow_zone = validated.zone.model_dump()
    follow_speed = validated.follow_speed
    lost_target_action = validated.lost_target_action
    lost_target_delay_seconds = validated.lost_target_delay_seconds
    fallback_preset_token = validated.preset_token
    inference_device = validated.inference_device
    with follow_lock:
        selected_target_id = None
    with vault_lock:
        vault_unlocked = True
    update_state(
        vault_unlocked=True,
        follow_enabled=False,
        follow_state="Aus",
        follow_error="",
        targets=[],
        people=0,
    )
    sync_camera_runtimes()


def verify_master_password(password):
    if not vault_unlocked or vault_key is None or vault_salt is None:
        raise HTTPException(status_code=423, detail="Tresor ist gesperrt")
    candidate_key = derive_vault_key(password, vault_salt)
    if not secrets.compare_digest(candidate_key, vault_key):
        raise HTTPException(status_code=401, detail="Master-Passwort ist falsch")


def clear_unlocked_settings():
    global rtsp_url, onvif_host, onvif_port, onvif_username, onvif_password
    global tracking_mode, detection_interval_ms, person_model_id, follow_zone, follow_speed
    global lost_target_action, lost_target_delay_seconds, fallback_preset_token
    global inference_device, selected_target_id, vault_key, vault_salt, vault_data, vault_unlocked
    global capture, latest_frame, ptz_cache, ptz_cache_key
    director_runtime.configure(DirectorSettings())
    stop_camera_runtimes()
    stop_error = None
    with state_lock:
        was_following = state.follow_enabled
        state.follow_enabled = False
        state.follow_state = "Tresor gesperrt"
    if was_following:
        try:
            with motion_lock:
                perform_ptz(stop=True)
        except Exception as exc:
            LOGGER.exception("PTZ konnte beim Sperren nicht gestoppt werden")
            stop_error = str(exc)
    with capture_lock:
        if capture is not None:
            capture.release()
            capture = None
    with frame_lock:
        latest_frame = None
    with ptz_cache_lock:
        ptz_cache = None
        ptz_cache_key = None
    with follow_lock:
        selected_target_id = None
        follow_zone = Zone().model_dump()
        follow_speed = 0.15
        lost_target_action = "preset"
        lost_target_delay_seconds = 3
        fallback_preset_token = None
    rtsp_url = ""
    onvif_host = ""
    onvif_port = 80
    onvif_username = ""
    onvif_password = ""
    tracking_mode = "full_body"
    detection_interval_ms = 500
    person_model_id = DEFAULT_PERSON_MODEL_ID
    inference_device = "cpu"
    with vault_lock:
        vault_key = None
        vault_salt = None
        vault_data = {}
        vault_unlocked = False
    update_state(
        vault_unlocked=False,
        connected=False,
        width=0,
        height=0,
        fps=0,
        people=0,
        targets=[],
        detection_last_at=0,
        ptz_connected=False,
        ptz_error="Tresor gesperrt",
    )
    return stop_error


@app.get("/api/vault/status")
async def vault_status():
    return {"has_vault": VAULT_PATH.is_file(), "unlocked": vault_unlocked}


@app.post("/api/vault/create")
async def create_vault(request: VaultCreate):
    if request.master_password != request.confirmation:
        raise HTTPException(status_code=422, detail="Master-Passwörter stimmen nicht überein")
    if VAULT_PATH.exists():
        raise HTTPException(status_code=409, detail="Es existiert bereits ein Tresor")

    settings = VaultSettings(
        rtsp_url=RTSP_URL,
        onvif_host=ONVIF_HOST,
        onvif_port=ONVIF_PORT,
        onvif_username=ONVIF_USERNAME,
        onvif_password=ONVIF_PASSWORD,
    ).model_dump()
    legacy = request.legacy_settings
    if legacy is not None:
        if legacy.remember_credentials and legacy.camera is not None:
            settings.update(legacy.camera.model_dump())
        settings.update(
            tracking_mode=legacy.tracking_mode,
            detection_interval_ms=legacy.detection_interval_ms,
            person_model_id=legacy.person_model_id,
            zone=legacy.zone.model_dump(),
            follow_speed=legacy.follow_speed,
            lost_target_action=legacy.lost_target_action,
            lost_target_delay_seconds=legacy.lost_target_delay_seconds,
            preset_token=legacy.preset_token,
        )
        settings["legacy_imported"] = True

    salt = secrets.token_bytes(16)
    key = derive_vault_key(request.master_password, salt)
    saved = persist_vault_settings(settings, key=key, salt=salt)
    apply_vault_settings(saved, key=key, salt=salt)
    return {"ok": True}


@app.post("/api/vault/unlock")
async def unlock_vault(request: VaultUnlock):
    if not VAULT_PATH.is_file():
        raise HTTPException(status_code=404, detail="Noch kein Tresor angelegt")
    settings, key, salt = decrypt_vault(request.master_password)
    apply_vault_settings(settings, key=key, salt=salt)
    return {"ok": True}


@app.post("/api/vault/import-legacy")
async def import_legacy_settings(request: LegacyImportRequest):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    current = VaultSettings.model_validate(vault_data)
    if current.legacy_imported:
        return {"ok": True, "imported": False}
    legacy = request.settings
    settings = vault_data.copy()
    if legacy.remember_credentials and legacy.camera is not None:
        settings.update(legacy.camera.model_dump())
    settings.update(
        tracking_mode=legacy.tracking_mode,
        detection_interval_ms=legacy.detection_interval_ms,
        person_model_id=legacy.person_model_id,
        zone=legacy.zone.model_dump(),
        follow_speed=legacy.follow_speed,
        lost_target_action=legacy.lost_target_action,
        lost_target_delay_seconds=legacy.lost_target_delay_seconds,
        preset_token=legacy.preset_token,
        legacy_imported=True,
    )
    saved = persist_vault_settings(settings)
    apply_vault_settings(saved)
    return {"ok": True, "imported": True}


@app.get("/api/vault/config")
async def get_vault_config():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    settings = VaultSettings.model_validate(vault_data)
    return {
        "rtsp_saved": bool(settings.rtsp_url),
        "onvif_host": settings.onvif_host,
        "onvif_port": settings.onvif_port,
        "onvif_username": settings.onvif_username,
        "onvif_password_saved": bool(settings.onvif_password),
        "tracking_mode": settings.tracking_mode,
        "detection_interval_ms": settings.detection_interval_ms,
        "person_model_id": settings.person_model_id,
        "zone": settings.zone.model_dump(),
        "follow_speed": settings.follow_speed,
        "lost_target_action": settings.lost_target_action,
        "lost_target_delay_seconds": settings.lost_target_delay_seconds,
        "preset_token": settings.preset_token,
    }


def save_camera_profiles(profiles):
    with vault_lock:
        settings = vault_data.copy()
        settings.update(
            cameras=[profile.model_dump() for profile in profiles],
            rtsp_url="",
            onvif_host="",
            onvif_port=80,
            onvif_username="",
            onvif_password="",
        )
        saved = persist_vault_settings(settings)
        apply_vault_settings(saved)
        return saved


def mutate_camera_profiles(transform):
    with vault_lock:
        if not vault_unlocked:
            raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
        return save_camera_profiles(transform(camera_profiles()))


def camera_profiles():
    return VaultSettings.model_validate(vault_data).cameras


def get_camera_profile(camera_id):
    profile = next((item for item in camera_profiles() if item.id == camera_id), None)
    if profile is None:
        raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
    return profile


def ensure_unique_camera_name(name, profiles=None, exclude_id=None):
    profiles = camera_profiles() if profiles is None else profiles
    normalized = name.strip().casefold()
    if any(
        profile.id != exclude_id and profile.name.strip().casefold() == normalized
        for profile in profiles
    ):
        raise HTTPException(status_code=409, detail="Dieser Kameraname wird bereits verwendet")


def ensure_unique_vmix_inputs(profiles):
    used = {}
    for profile in profiles:
        for field_name, label in (
            ("vmix_fullscreen_input", "Full-Screen"),
            ("vmix_presentation_input", "Presentation"),
        ):
            input_key = getattr(profile, field_name)
            if not input_key:
                continue
            if input_key in used:
                raise HTTPException(
                    status_code=409,
                    detail=f"Der vMix-Input ist bereits {used[input_key]} zugeordnet",
                )
            used[input_key] = f"{profile.name} · {label}"


def worker_endpoint(function):
    @functools.wraps(function)
    async def run(*args, **kwargs):
        return await asyncio.to_thread(function, *args, **kwargs)

    return run


def camera_control_endpoint(function):
    @functools.wraps(function)
    async def run(camera_id, *args, **kwargs):
        def execute():
            runtime = get_camera_runtime(camera_id)
            with runtime.control_lock:
                if runtime.stop_event.is_set() or get_camera_runtime(camera_id) is not runtime:
                    raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
                return function(camera_id, *args, **kwargs)

        return await asyncio.to_thread(execute)

    return run


@app.get("/api/cameras")
async def list_cameras():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    result = []
    for profile in camera_profiles():
        try:
            runtime = get_camera_runtime(profile.id)
            status = runtime.snapshot()
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            status = {}
        result.append(
            {
                **status,
                "id": profile.id,
                "name": profile.name,
                "rtsp_saved": bool(profile.rtsp_url),
                "video_device": profile.video_device,
                "stream_protocol": stream_protocol(profile.rtsp_url),
                "stream_mode": srt_mode(profile.rtsp_url),
                "onvif_host": profile.onvif_host,
                "onvif_port": profile.onvif_port,
                "onvif_username": profile.onvif_username,
                "onvif_password_saved": bool(profile.onvif_password),
                "tracking_mode": profile.tracking_mode,
                "detection_interval_ms": profile.detection_interval_ms,
                "person_model_id": profile.person_model_id,
                "vmix_fullscreen_input": profile.vmix_fullscreen_input,
                "vmix_presentation_input": profile.vmix_presentation_input,
                "zone": profile.zone.model_dump(),
                "target_frame_height": profile.target_frame_height,
                "center_tolerance_px": profile.center_tolerance_px,
                "follow_speed": profile.follow_speed,
                "zoom_tolerance_percent": profile.zoom_tolerance_percent,
                "zoom_delay_seconds": profile.zoom_delay_seconds,
                "zoom_speed": profile.zoom_speed,
                "zoom_pulse_ms": profile.zoom_pulse_ms,
                "zoom_pause_ms": profile.zoom_pause_ms,
                "pan_pulse_ms": profile.pan_pulse_ms,
                "pan_pause_ms": profile.pan_pause_ms,
                "lost_target_action": profile.lost_target_action,
                "lost_target_delay_seconds": profile.lost_target_delay_seconds,
                "fallback_preset_token": profile.preset_token,
            }
        )
    return {"cameras": result, "max_cameras": MAX_CAMERAS}


@app.get("/api/director")
@worker_endpoint
def get_director_status():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    return director_runtime.snapshot()


@app.put("/api/director")
@worker_endpoint
def update_director_settings(settings: DirectorSettings):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    with vault_lock:
        if not vault_unlocked:
            raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
        saved_settings = vault_data.copy()
        saved_settings["director"] = settings.model_dump()
        saved = persist_vault_settings(saved_settings)
        apply_vault_settings(saved)
    return director_runtime.snapshot()


@app.post("/api/director/enabled")
@worker_endpoint
def toggle_director(toggle: FollowToggle):
    with vault_lock:
        if not vault_unlocked:
            raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
        settings = director_runtime.get_settings().model_copy(update={"enabled": toggle.enabled})
        saved_settings = vault_data.copy()
        saved_settings["director"] = settings.model_dump()
        saved = persist_vault_settings(saved_settings)
        apply_vault_settings(saved)
    return director_runtime.snapshot()


@app.get("/api/director/inputs")
@worker_endpoint
def list_vmix_inputs():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    settings = director_runtime.get_settings()
    try:
        vmix_state = fetch_vmix_status(settings)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "inputs": [
            {"key": item.key, "number": item.number, "title": item.title}
            for item in vmix_state.inputs
        ],
        "active_input_key": vmix_state.active_input_key,
        "active_input_title": vmix_state.active_input_title,
    }


@app.post("/api/cameras")
async def create_camera(config: CameraProfileInput):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    if not config.rtsp_url.strip():
        raise HTTPException(status_code=422, detail="Videoquelle darf nicht leer sein")
    if not config.name.strip():
        raise HTTPException(status_code=422, detail="Kameraname darf nicht leer sein")
    profile = CameraProfile(
        id=uuid.uuid4().hex,
        **{
            **config.model_dump(exclude_none=True),
            "name": config.name.strip(),
            "rtsp_url": config.rtsp_url.strip(),
            "onvif_host": config.onvif_host.strip(),
            "onvif_username": config.onvif_username.strip(),
            "onvif_password": config.onvif_password,
        },
    )
    if profile.video_device != "cpu" and stream_protocol(profile.rtsp_url) != "rtsp":
        raise HTTPException(status_code=422, detail="NVIDIA-Videodekodierung unterstützt nur RTSP")
    def add_profile(profiles):
        if len(profiles) >= MAX_CAMERAS:
            raise HTTPException(
                status_code=409,
                detail=f"Maximal {MAX_CAMERAS} Kameras sind möglich",
            )
        ensure_unique_camera_name(config.name, profiles)
        updated = [*profiles, profile]
        ensure_unique_vmix_inputs(updated)
        return updated

    await asyncio.to_thread(mutate_camera_profiles, add_profile)
    return {"ok": True, "id": profile.id}


@app.put("/api/cameras/{camera_id}")
async def update_camera(camera_id: str, config: CameraProfileInput):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    if not config.name.strip():
        raise HTTPException(status_code=422, detail="Kameraname darf nicht leer sein")
    def update_profile(profiles):
        current = next((profile for profile in profiles if profile.id == camera_id), None)
        if current is None:
            raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
        ensure_unique_camera_name(config.name, profiles, exclude_id=camera_id)
        values = config.model_dump(exclude_none=True)
        values.update(
            id=camera_id,
            name=config.name.strip(),
            rtsp_url=config.rtsp_url.strip() or current.rtsp_url,
            video_device=config.video_device if config.video_device is not None else current.video_device,
            onvif_host=config.onvif_host.strip(),
            onvif_username=config.onvif_username.strip(),
            onvif_password=config.onvif_password or current.onvif_password,
            target_frame_height=(
                config.target_frame_height
                if config.target_frame_height is not None
                else current.target_frame_height
            ),
            center_tolerance_px=(
                config.center_tolerance_px
                if config.center_tolerance_px is not None
                else current.center_tolerance_px
            ),
            zoom_tolerance_percent=(
                config.zoom_tolerance_percent
                if config.zoom_tolerance_percent is not None
                else current.zoom_tolerance_percent
            ),
            zoom_delay_seconds=(
                config.zoom_delay_seconds
                if config.zoom_delay_seconds is not None
                else current.zoom_delay_seconds
            ),
            zoom_speed=(
                config.zoom_speed
                if config.zoom_speed is not None
                else current.zoom_speed
            ),
            zoom_pulse_ms=(
                config.zoom_pulse_ms
                if config.zoom_pulse_ms is not None
                else current.zoom_pulse_ms
            ),
            zoom_pause_ms=(
                config.zoom_pause_ms
                if config.zoom_pause_ms is not None
                else current.zoom_pause_ms
            ),
            pan_pulse_ms=config.pan_pulse_ms if config.pan_pulse_ms is not None else current.pan_pulse_ms,
            pan_pause_ms=config.pan_pause_ms if config.pan_pause_ms is not None else current.pan_pause_ms,
        )
        updated = CameraProfile.model_validate(values)
        if updated.video_device != "cpu" and stream_protocol(updated.rtsp_url) != "rtsp":
            raise HTTPException(status_code=422, detail="NVIDIA-Videodekodierung unterstützt nur RTSP")
        result = [updated if profile.id == camera_id else profile for profile in profiles]
        ensure_unique_vmix_inputs(result)
        return result

    await asyncio.to_thread(mutate_camera_profiles, update_profile)
    return {"ok": True}


@app.delete("/api/cameras/{camera_id}")
async def delete_camera(camera_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    def delete_profile(profiles):
        if not any(profile.id == camera_id for profile in profiles):
            raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
        return [profile for profile in profiles if profile.id != camera_id]

    await asyncio.to_thread(mutate_camera_profiles, delete_profile)
    return {"ok": True}


@app.post("/api/cameras/{camera_id}/reveal")
async def reveal_camera_credentials(camera_id: str, request: VaultPasswordCheck):
    verify_master_password(request.master_password)
    profile = get_camera_profile(camera_id)
    return JSONResponse(
        {
            "rtsp_url": profile.rtsp_url,
            "onvif_password": profile.onvif_password,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/cameras/{camera_id}/credentials/delete")
async def delete_camera_credential(camera_id: str, request: CredentialRemoval):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    def clear_credential(profiles):
        current = next((profile for profile in profiles if profile.id == camera_id), None)
        if current is None:
            raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
        updated = current.model_copy(deep=True)
        if request.kind == "rtsp":
            updated.rtsp_url = ""
        else:
            updated.onvif_password = ""
        return [updated if profile.id == camera_id else profile for profile in profiles]

    await asyncio.to_thread(mutate_camera_profiles, clear_credential)
    return {"ok": True}


@app.get("/api/cameras/{camera_id}/status")
async def get_camera_status(camera_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    return get_camera_runtime(camera_id).snapshot()


@app.post("/api/cameras/{camera_id}/video/retry")
@camera_control_endpoint
def retry_camera_video(camera_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    if not runtime.video_stopped.is_set():
        raise HTTPException(status_code=409, detail="Die NVIDIA-Videodekodierung ist nicht gestoppt")
    runtime.update_state(error="Videoverbindung wird erneut aufgebaut")
    runtime.video_stopped.clear()
    return {"ok": True}


@app.post("/api/cameras/{camera_id}/target")
@camera_control_endpoint
def select_camera_target(camera_id: str, selection: TargetSelection):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    if runtime.calibration.active() and runtime.calibration.snapshot()["phase"] != "awaiting_person":
        raise HTTPException(status_code=409, detail="Während dieser Kalibrierungsphase ist keine Zielauswahl möglich")
    with runtime.state_lock:
        targets = runtime.state.targets
        connected = runtime.state.connected
        was_following = runtime.state.follow_enabled
    if selection.target_id is not None and not any(
        target["id"] == selection.target_id for target in targets
    ):
        raise HTTPException(status_code=404, detail="Dieses Ziel ist nicht mehr im Bild")
    if not connected:
        raise HTTPException(status_code=409, detail="RTSP-Stream ist nicht verbunden")
    if was_following:
        runtime.update_state(follow_enabled=False)
        try:
            runtime.perform_ptz(stop=True)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"PTZ konnte nicht gestoppt werden: {exc}") from exc
    with runtime.follow_lock:
        runtime.selected_target_id = selection.target_id
    runtime.update_state(
        follow_state="Ziel ausgewählt" if selection.target_id is not None else "Kein Ziel ausgewählt",
        follow_error="",
    )
    return {"ok": True, "selected_target_id": selection.target_id}


@app.post("/api/cameras/{camera_id}/follow/config")
async def configure_camera_follow(camera_id: str, settings: CameraFollowSettings):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    def update_follow_settings(profiles):
        current = next((profile for profile in profiles if profile.id == camera_id), None)
        if current is None:
            raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
        updated = current.model_copy(
            update={
                "target_frame_height": (
                    settings.target_frame_height
                    if settings.target_frame_height is not None
                    else current.target_frame_height
                ),
                "center_tolerance_px": (
                    settings.center_tolerance_px
                    if settings.center_tolerance_px is not None
                    else current.center_tolerance_px
                ),
                "follow_speed": settings.speed,
                "zoom_tolerance_percent": (
                    settings.zoom_tolerance_percent
                    if settings.zoom_tolerance_percent is not None
                    else current.zoom_tolerance_percent
                ),
                "zoom_delay_seconds": (
                    settings.zoom_delay_seconds
                    if settings.zoom_delay_seconds is not None
                    else current.zoom_delay_seconds
                ),
                "zoom_speed": (
                    settings.zoom_speed
                    if settings.zoom_speed is not None
                    else current.zoom_speed
                ),
                "zoom_pulse_ms": (
                    settings.zoom_pulse_ms
                    if settings.zoom_pulse_ms is not None
                    else current.zoom_pulse_ms
                ),
                "zoom_pause_ms": (
                    settings.zoom_pause_ms
                    if settings.zoom_pause_ms is not None
                    else current.zoom_pause_ms
                ),
                "pan_pulse_ms": settings.pan_pulse_ms if settings.pan_pulse_ms is not None else current.pan_pulse_ms,
                "pan_pause_ms": settings.pan_pause_ms if settings.pan_pause_ms is not None else current.pan_pause_ms,
                "lost_target_action": settings.lost_target_action,
                "lost_target_delay_seconds": settings.lost_target_delay_seconds,
                "preset_token": settings.preset_token,
            },
            deep=True,
        )
        return [updated if profile.id == camera_id else profile for profile in profiles]

    await asyncio.to_thread(mutate_camera_profiles, update_follow_settings)
    return {"ok": True}


@app.post("/api/cameras/{camera_id}/follow")
@camera_control_endpoint
def toggle_camera_follow(camera_id: str, toggle: FollowToggle):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    if toggle.enabled and runtime.calibration.active():
        raise HTTPException(status_code=409, detail="Bitte zuerst die Kalibrierung beenden")
    profile = runtime.get_profile()
    with runtime.state_lock:
        connected = runtime.state.connected
        targets = runtime.state.targets
        currently_following = runtime.state.follow_enabled
    with runtime.follow_lock:
        target_id = runtime.selected_target_id
    if toggle.enabled:
        if not connected:
            raise HTTPException(status_code=409, detail="RTSP-Stream ist nicht verbunden")
        if not profile.onvif_host:
            raise HTTPException(status_code=409, detail="ONVIF/PTZ ist nicht konfiguriert")
        if target_id is None or not any(target["id"] == target_id for target in targets):
            raise HTTPException(status_code=409, detail="Bitte zuerst ein Ziel im Bild auswählen")
        if profile.lost_target_action == "preset" and not profile.preset_token:
            raise HTTPException(status_code=409, detail="Bitte ein Rückkehr-Preset auswählen")
        try:
            with runtime.motion_lock:
                runtime.ptz_context()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"ONVIF-Verbindung fehlgeschlagen: {exc}") from exc
        if runtime.stop_event.is_set() or not vault_unlocked:
            raise HTTPException(status_code=409, detail="Kamera wurde gestoppt")
        runtime.update_state(
            follow_enabled=True,
            follow_state="Folgt dem ausgewählten Ziel",
            follow_error="",
        )
    else:
        runtime.update_state(follow_enabled=False, follow_state="Pausiert")
        if currently_following:
            try:
                runtime.perform_ptz(stop=True)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"PTZ konnte nicht gestoppt werden: {exc}") from exc
    return {"ok": True, "enabled": toggle.enabled}


@app.post("/api/cameras/{camera_id}/ptz")
@camera_control_endpoint
def move_camera_ptz(camera_id: str, command: PTZCommand):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    if runtime.calibration.active():
        if not command.stop:
            raise HTTPException(status_code=409, detail="Bitte zuerst die Kalibrierung abbrechen")
        runtime.calibration.cancel()
    was_following = runtime.state.follow_enabled
    runtime.update_state(follow_enabled=False, follow_state="Manuell", follow_error="")
    try:
        if was_following:
            runtime.perform_ptz(stop=True)
        runtime.perform_ptz(command.pan, command.tilt, command.zoom, command.stop)
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"PTZ-Steuerung fehlgeschlagen: {exc}") from exc


@app.get("/api/cameras/{camera_id}/presets")
@camera_control_endpoint
def list_camera_presets(camera_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    try:
        return get_camera_runtime(camera_id).list_presets()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Presets konnten nicht geladen werden: {exc}") from exc


@app.post("/api/cameras/{camera_id}/presets/goto")
@camera_control_endpoint
def goto_camera_preset(camera_id: str, request: PresetRequest):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    if runtime.calibration.active():
        raise HTTPException(status_code=409, detail="Bitte zuerst die Kalibrierung beenden")
    runtime.update_state(follow_enabled=False, follow_state="Manuell · Preset-Fahrt")
    try:
        runtime.perform_ptz(stop=True)
        runtime.goto_preset(request.token)
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Preset-Fahrt fehlgeschlagen: {exc}") from exc


@app.post("/api/cameras/{camera_id}/presets/save")
@camera_control_endpoint
def save_camera_preset(camera_id: str, request: SavePresetRequest):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    if runtime.calibration.active():
        raise HTTPException(status_code=409, detail="Bitte zuerst die Kalibrierung beenden")
    runtime.update_state(follow_enabled=False, follow_state="Manuell · Preset speichern")
    try:
        runtime.perform_ptz(stop=True)
        with runtime.motion_lock:
            _, ptz, profile_token = runtime.ptz_context()
            preset_request = ptz.create_type("SetPreset")
            preset_request.ProfileToken = profile_token
            preset_request.PresetName = request.name.strip()
            token = ptz.SetPreset(preset_request)
        runtime.update_state(follow_enabled=False, follow_state="Preset gespeichert")
        return {"ok": True, "token": token}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Preset konnte nicht gespeichert werden: {exc}") from exc


@app.post("/api/cameras/{camera_id}/calibration/start")
@camera_control_endpoint
def start_camera_calibration(camera_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    profile = runtime.get_profile()
    with runtime.state_lock:
        if runtime.state.follow_enabled:
            raise HTTPException(status_code=409, detail="Auto-Follow vor der Kalibrierung stoppen")
        if not runtime.state.connected:
            raise HTTPException(status_code=409, detail="Videostream ist nicht verbunden")
    if not profile.onvif_host:
        raise HTTPException(status_code=409, detail="ONVIF/PTZ ist nicht konfiguriert")
    if profile.detection_interval_ms > 2000:
        raise HTTPException(
            status_code=409,
            detail="Erkennungsintervall vor der Kalibrierung auf höchstens 2000 ms stellen",
        )
    try:
        runtime.calibration.start()
    except CalibrationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True}


@app.post("/api/cameras/{camera_id}/calibration/observe")
@camera_control_endpoint
def observe_camera_calibration(camera_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    with runtime.follow_lock:
        target_id = runtime.selected_target_id
    try:
        runtime.calibration.observe(target_id)
    except CalibrationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True}


@app.post("/api/cameras/{camera_id}/calibration/cancel")
@camera_control_endpoint
def cancel_camera_calibration(camera_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)
    if runtime.calibration.active():
        runtime.calibration.cancel()
        try:
            runtime.perform_ptz(stop=True)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"PTZ-Stopp fehlgeschlagen: {exc}") from exc
    return {"ok": True}


@app.post("/api/cameras/{camera_id}/calibration/apply")
async def apply_camera_calibration(camera_id: str):
    def apply():
        with vault_lock:
            if not vault_unlocked:
                raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
            runtime = get_camera_runtime(camera_id)
            with runtime.control_lock:
                try:
                    values = runtime.calibration.begin_apply()
                except CalibrationError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc

                def update(profiles):
                    current = next((p for p in profiles if p.id == camera_id), None)
                    if current is None:
                        raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
                    data = current.model_dump()
                    for key in ("follow_speed", "pan_pulse_ms", "pan_pause_ms",
                                "zoom_speed", "zoom_pulse_ms", "zoom_pause_ms", "preset_token"):
                        data[key] = values[key]
                    updated = CameraProfile.model_validate(data)
                    return [updated if p.id == camera_id else p for p in profiles]

                success = False
                try:
                    mutate_camera_profiles(update)
                    success = True
                finally:
                    runtime.calibration.finish_apply(success)
        return {"ok": True}

    return await asyncio.to_thread(apply)


@app.get("/api/cameras/{camera_id}/stream")
async def camera_video_stream(camera_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    runtime = get_camera_runtime(camera_id)

    async def generate():
        boundary = b"--frame\r\n"
        while vault_unlocked and not runtime.stop_event.is_set():
            with runtime.frame_lock:
                frame = runtime.frame
            if frame:
                yield (
                    boundary
                    + b"Content-Type: image/jpeg\r\n"
                    + b"Content-Length: "
                    + str(len(frame)).encode()
                    + b"\r\n\r\n"
                    + frame
                    + b"\r\n"
                )
            await asyncio.sleep(PREVIEW_INTERVAL_SECONDS)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/models")
async def list_models():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    model_ids = list(MODEL_CATALOG)
    installed = await asyncio.gather(
        *(asyncio.to_thread(model_is_installed, model_id) for model_id in model_ids)
    )
    return {
        "models": [
            {
                "id": model_id,
                "name": MODEL_CATALOG[model_id]["name"],
                "target": MODEL_CATALOG[model_id]["target"],
                "description": MODEL_CATALOG[model_id]["description"],
                "license": MODEL_CATALOG[model_id]["license"],
                "installed": is_installed,
            }
            for model_id, is_installed in zip(model_ids, installed)
        ]
    }


@app.get("/api/inference")
async def get_inference_settings():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    devices = await asyncio.to_thread(available_inference_devices)
    return {
        "devices": devices,
        "selected_device": inference_device,
        "selected_available": any(
            device["id"] == inference_device for device in devices
        ),
    }


@app.get("/api/video-devices")
@worker_endpoint
def get_video_devices():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    devices = [{"id": "cpu", "name": "CPU"}]
    if sys.platform == "win32":
        for device in nvidia_devices():
            if re.fullmatch(GPU_UUID_PATTERN, device["uuid"]):
                devices.append({
                    "id": f"cuda:{device['uuid']}",
                    "name": f"NVIDIA · {device['name']} (GPU {device['index']})",
                })
    return {"devices": devices}


@app.put("/api/inference")
async def update_inference_settings(settings: InferenceSettings):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    devices = await asyncio.to_thread(available_inference_devices)
    if not any(device["id"] == settings.device for device in devices):
        raise HTTPException(
            status_code=422,
            detail="Das ausgewählte Inferenzgerät ist auf diesem System nicht verfügbar",
        )
    def save():
        with vault_lock:
            if not vault_unlocked:
                raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
            saved_settings = vault_data.copy()
            saved_settings["inference_device"] = settings.device
            saved = persist_vault_settings(saved_settings)
            apply_vault_settings(saved)

    await asyncio.to_thread(save)
    return await get_inference_settings()


@app.post("/api/models/{model_id}/download")
async def download_model(model_id: str):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    if model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=404, detail="Modell ist nicht im geprüften Katalog")

    def download():
        return load_model_file(model_id)

    try:
        path = await asyncio.to_thread(download)
    except (OSError, RuntimeError) as exc:
        LOGGER.exception("Modell-Download fehlgeschlagen: %s", model_id)
        raise HTTPException(
            status_code=502,
            detail=f"{MODEL_CATALOG[model_id]['name']} konnte nicht geladen werden: {exc}",
        ) from exc
    return {
        "ok": True,
        "model_id": model_id,
        "size_bytes": path.stat().st_size,
    }


@app.post("/api/vault/reveal")
async def reveal_vault_credentials(request: VaultPasswordCheck):
    verify_master_password(request.master_password)
    settings = VaultSettings.model_validate(vault_data)
    if settings.cameras:
        profile = settings.cameras[0]
        rtsp_url = profile.rtsp_url
        onvif_password = profile.onvif_password
    else:
        rtsp_url = settings.rtsp_url
        onvif_password = settings.onvif_password
    return JSONResponse(
        {
            "rtsp_url": rtsp_url,
            "onvif_password": onvif_password,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/vault/credentials/delete")
async def delete_vault_credential(request: CredentialRemoval):
    global capture, ptz_cache, ptz_cache_key
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    settings = vault_data.copy()
    if request.kind == "rtsp":
        settings["rtsp_url"] = ""
    else:
        settings["onvif_password"] = ""
    profiles = VaultSettings.model_validate(settings).cameras
    for profile in profiles:
        if request.kind == "rtsp":
            profile.rtsp_url = ""
        else:
            profile.onvif_password = ""
    settings["cameras"] = [profile.model_dump() for profile in profiles]
    settings = persist_vault_settings(settings)
    apply_vault_settings(settings)
    if request.kind == "rtsp":
        with capture_lock:
            if capture is not None:
                capture.release()
                capture = None
        update_state(connected=False, targets=[], people=0, error="RTSP-Verbindung gelöscht")
    else:
        with ptz_cache_lock:
            ptz_cache = None
            ptz_cache_key = None
        update_state(ptz_connected=False, ptz_error="ONVIF-Passwort gelöscht")
    return {"ok": True}


@app.post("/api/vault/change-password")
async def change_vault_password(request: VaultPasswordChange):
    if request.new_password != request.confirmation:
        raise HTTPException(status_code=422, detail="Neue Master-Passwörter stimmen nicht überein")
    verify_master_password(request.current_password)
    salt = secrets.token_bytes(16)
    key = derive_vault_key(request.new_password, salt)
    persist_vault_settings(vault_data, key=key, salt=salt)
    return {"ok": True}


@app.post("/api/vault/lock")
async def lock_vault():
    with remote_api_lifecycle_lock:
        stop_network_api()
        with vault_lock:
            if not vault_unlocked:
                return {"ok": True}
            stop_error = clear_unlocked_settings()
            return {"ok": True, "warning": f"PTZ-Stop fehlgeschlagen: {stop_error}" if stop_error else ""}


@app.post("/api/vault/delete")
async def delete_vault(request: VaultDeleteRequest):
    with remote_api_lifecycle_lock:
        with vault_lock:
            verify_master_password(request.master_password)
        stop_network_api()
        with vault_lock:
            try:
                VAULT_PATH.unlink()
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"Tresor konnte nicht gelöscht werden: {exc}") from exc
            stop_error = clear_unlocked_settings()
            return {"ok": True, "warning": f"PTZ-Stop fehlgeschlagen: {stop_error}" if stop_error else ""}


def record_detection(people, duration_ms, cycle_ms, targets):
    with state_lock:
        state.people = people
        state.detection_duration_ms = duration_ms
        state.detection_cycle_ms = cycle_ms
        state.detection_runs += 1
        state.detection_last_at = time.time()
        state.targets = targets


def model_file_path(model_id):
    return MODEL_DIR / MODEL_CATALOG[model_id]["filename"]


def model_is_installed(model_id):
    path = model_file_path(model_id)
    if not path.is_file():
        return False
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest == MODEL_CATALOG[model_id]["sha256"]


def load_model_file(model_id):
    with model_locks[model_id]:
        return _load_model_file(model_id)


def _load_model_file(model_id):
    model = MODEL_CATALOG[model_id]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = model_file_path(model_id)
    if model_path.exists():
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest == model["sha256"]:
            return model_path
        model_path.unlink()

    temporary_path = model_path.with_suffix(model_path.suffix + ".download")
    try:
        request = urllib.request.Request(
            model["url"],
            headers={"User-Agent": "PTZ-RTSP-Autofollow/1.0"},
        )
        with urllib.request.urlopen(
            request,
            timeout=60,
            context=create_model_download_ssl_context(),
        ) as response:
            digest = hashlib.sha256()
            with temporary_path.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != model["sha256"]:
            raise RuntimeError(f"SHA-256-Prüfung für {model['filename']} fehlgeschlagen")
        temporary_path.replace(model_path)
        return model_path
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def create_face_detector():
    model_path = load_model_file(FACE_MODEL_ID)
    return cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (640, 480),
        0.8,
        0.3,
        5000,
        cv2.dnn.DNN_BACKEND_OPENCV,
        cv2.dnn.DNN_TARGET_CPU,
    )


def nvidia_devices():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,uuid", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("NVIDIA-Geräte konnten nicht abgefragt werden: %s", exc)
        return []
    if result.returncode != 0:
        LOGGER.warning("NVIDIA-Geräte konnten nicht abgefragt werden")
        return []
    devices = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) >= 2 and row[0].strip().isdigit():
            devices.append({
                "index": row[0].strip(),
                "name": row[1].strip() or f"Gerät {row[0].strip()}",
                "uuid": row[2].strip() if len(row) >= 3 else "",
            })
    return devices


def available_inference_devices():
    devices = [{"id": "cpu", "name": "CPU"}]
    providers = set(ort.get_available_providers())
    if "CoreMLExecutionProvider" in providers:
        devices.extend(
            [
                {"id": "coreml:gpu", "name": "Apple GPU · Core ML"},
                {"id": "coreml:ane", "name": "Neural Engine · Core ML"},
                {"id": "coreml:auto", "name": "Core ML · automatisch"},
            ]
        )
    if "CUDAExecutionProvider" in providers or cuda_worker_path(resource_path):
        nvidia = nvidia_devices()
        if not nvidia and "CUDAExecutionProvider" in providers:
            nvidia = [{"index": "0", "name": "NVIDIA GPU", "uuid": ""}]
        for device in nvidia:
            devices.append(
                {
                    "id": f"cuda:{device['index']}",
                    "name": f"NVIDIA · {device['name']} (GPU {device['index']})",
                }
            )
    if "DmlExecutionProvider" in providers:
        devices.append(
            {"id": "directml:0", "name": "DirectML · Standardadapter (0)"}
        )
    if "OpenVINOExecutionProvider" in providers:
        devices.append(
            {"id": "openvino:gpu", "name": "OpenVINO · GPU"}
        )
    return devices


def ensure_inference_device_available(device_id):
    if not any(
        device["id"] == device_id for device in available_inference_devices()
    ):
        raise ValueError(
            f"Das ausgewählte Inferenzgerät ist auf diesem System nicht verfügbar: {device_id}"
        )


def providers_for_device(device_id):
    if device_id == "cpu":
        return [("CPUExecutionProvider", {})]
    if device_id.startswith("coreml:"):
        compute_unit = {
            "coreml:gpu": "CPUAndGPU",
            "coreml:ane": "CPUAndNeuralEngine",
            "coreml:auto": "ALL",
        }.get(device_id)
        if compute_unit is None:
            raise ValueError(f"Unbekanntes Core-ML-Gerät: {device_id}")
        return [
            ("CoreMLExecutionProvider", {"MLComputeUnits": compute_unit}),
            "CPUExecutionProvider",
        ]
    backend, separator, device_index = device_id.partition(":")
    if backend == "cuda" and separator and device_index.isdigit():
        return [
            ("CUDAExecutionProvider", {"device_id": device_index}),
            "CPUExecutionProvider",
        ]
    if backend == "directml" and separator and device_index.isdigit():
        return [
            ("DmlExecutionProvider", {"device_id": device_index}),
            "CPUExecutionProvider",
        ]
    if device_id == "openvino:gpu":
        return [
            ("OpenVINOExecutionProvider", {"device_type": "GPU"}),
            "CPUExecutionProvider",
        ]
    raise ValueError(f"Unbekanntes Inferenzgerät: {device_id}")


class OnnxRuntimeNet:
    def __init__(self, model_path, device_id):
        self.input = None
        selected_providers = providers_for_device(device_id)
        session_options = ort.SessionOptions()
        if device_id.startswith("directml:"):
            session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session_options.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=selected_providers,
        )
        expected_provider = selected_providers[0]
        expected_name = (
            expected_provider[0]
            if isinstance(expected_provider, tuple)
            else expected_provider
        )
        if expected_name not in self.session.get_providers():
            raise RuntimeError(
                f"ONNX Runtime konnte {expected_name} nicht aktivieren"
            )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

    def setInput(self, input_tensor):
        self.input = input_tensor

    def forward(self, output_names=None):
        if self.input is None:
            raise RuntimeError("Inferenz-Eingabe wurde nicht gesetzt")
        outputs = self.session.run(
            output_names,
            {self.input_name: self.input},
        )
        if output_names is not None:
            return outputs
        return outputs[0] if len(outputs) == 1 else outputs

    def getUnconnectedOutLayersNames(self):
        return self.output_names


class Detector:
    def __init__(self):
        self.person_net = None
        self.person_model_id = None
        self.person_device = None
        self.face_detector = None
        self.yolo_score_filter = YoloScoreFilter(resource_path)
        self.lock = threading.Lock()
        self.resource_lock = threading.Lock()
        self.closed = threading.Event()

    def ensure_models(self, mode, selected_person_model_id):
        if self.closed.is_set():
            raise RuntimeError("Die Kameraerkennung wurde beendet")
        device = inference_device
        if mode in ("full_body", "upper_body") and (
            self.person_net is None
            or self.person_model_id != selected_person_model_id
            or self.person_device != device
        ):
            ensure_inference_device_available(device)
            model = MODEL_CATALOG.get(selected_person_model_id)
            if model is None or model["target"] != "person":
                raise ValueError(f"Unbekanntes Personenmodell: {selected_person_model_id}")
            model_path = load_model_file(selected_person_model_id)
            worker = cuda_worker_path(resource_path) if device.startswith("cuda:") else None
            if worker and (sys.platform == "win32" or "CUDAExecutionProvider" not in ort.get_available_providers()):
                index = device.partition(":")[2]
                if sys.platform == "win32":
                    selected = next((item for item in nvidia_devices() if item["index"] == index), None)
                    if not selected or not re.fullmatch(GPU_UUID_PATTERN, selected["uuid"]):
                        raise RuntimeError("Die eindeutige NVIDIA-GPU-Kennung konnte nicht ermittelt werden")
                    loaded_net = CudaWorkerNet(worker, model_path, 0, visible_device=selected["uuid"])
                else:
                    loaded_net = CudaWorkerNet(worker, model_path, int(index))
            else:
                loaded_net = OnnxRuntimeNet(model_path, device)
            with self.resource_lock:
                stopped = self.closed.is_set()
                previous_net = self.person_net
                if not stopped:
                    self.person_net = loaded_net
                    self.person_model_id = selected_person_model_id
                    self.person_device = device
            if stopped:
                if isinstance(loaded_net, CudaWorkerNet):
                    loaded_net.close()
                raise RuntimeError("Die Kameraerkennung wurde beendet")
            if isinstance(previous_net, CudaWorkerNet):
                previous_net.close()
        if mode == "face":
            if self.person_net is not None:
                self.reset_person_model()
            if self.face_detector is None:
                self.face_detector = create_face_detector()

    def close(self):
        with self.resource_lock:
            self.closed.set()
            net = self.person_net
        if isinstance(net, CudaWorkerNet):
            net.close()

    def reset_person_model(self):
        with self.resource_lock:
            net = self.person_net
            self.person_net = None
            self.person_model_id = None
            self.person_device = None
        if isinstance(net, CudaWorkerNet):
            net.close()


legacy_detector = Detector()


def detect_head_pose_score(frame, target_bounds=None, detector=None):
    detector = detector or legacy_detector
    with detector.lock:
        detector.ensure_models("face", None)
        height, width = frame.shape[:2]
        detector.face_detector.setInputSize((width, height))
        _, faces = detector.face_detector.detect(frame)
    if faces is None:
        return 0.0
    scores = []
    for face in faces:
        if target_bounds is not None:
            center_x = (float(face[0]) + float(face[2]) / 2) / width
            center_y = (float(face[1]) + float(face[3]) / 2) / height
            target_x, target_y, target_width, target_height = target_bounds
            padding_x = target_width * 0.1
            padding_y = target_height * 0.1
            if not (
                target_x - padding_x <= center_x <= target_x + target_width + padding_x
                and target_y - padding_y <= center_y <= target_y + target_height + padding_y
            ):
                continue
        frontal = face_frontalness(face)
        face_size = min(float(face[2]), float(face[3]))
        size_factor = min(1.0, face_size / 100)
        scores.append(frontal * (0.75 + 0.25 * size_factor))
    return max(scores, default=0.0)


def generate_mediapipe_anchors():
    anchors = []
    for grid_size, anchors_per_cell in ((28, 2), (14, 2), (7, 6)):
        for row in range(grid_size):
            y = (row + 0.5) / grid_size
            for column in range(grid_size):
                x = (column + 0.5) / grid_size
                anchors.extend([(x, y)] * anchors_per_cell)
    return np.asarray(anchors, dtype=np.float32)


MEDIAPIPE_ANCHORS = generate_mediapipe_anchors()


def decode_mediapipe_outputs(outputs, width, height, ratio, pad_left, pad_top, mode):
    outputs = [np.asarray(output) for output in outputs]
    if len(outputs) != 2 or any(output.ndim != 3 for output in outputs):
        raise RuntimeError("MediaPipe-Modell hat ein unerwartetes Ausgabeformat")
    box_outputs = [output for output in outputs if output.shape[-1] >= 4]
    score_outputs = [output for output in outputs if output.shape[-1] == 1]
    if len(box_outputs) != 1 or len(score_outputs) != 1:
        raise RuntimeError("MediaPipe-Modell hat ein unerwartetes Ausgabeformat")
    box_output, score_output = box_outputs[0], score_outputs[0]
    if (
        box_output.shape[:2] != (1, len(MEDIAPIPE_ANCHORS))
        or score_output.shape[:2] != (1, len(MEDIAPIPE_ANCHORS))
    ):
        raise RuntimeError("MediaPipe-Modell liefert eine unerwartete Anzahl Anker")

    score_logits = np.asarray(score_output, dtype=np.float64)[0, :, 0]
    scores = 1 / (1 + np.exp(-np.clip(score_logits, -100, 100)))
    candidates = np.flatnonzero(~(scores < 0.5))
    box_deltas = box_output[0, candidates, :4]
    anchors = MEDIAPIPE_ANCHORS[candidates]
    center_deltas = box_deltas[:, :2] / 224
    size_deltas = box_deltas[:, 2:4] / 224
    scale = max(width, height)
    pad_bias_x = int(pad_left / ratio)
    pad_bias_y = int(pad_top / ratio)
    top_left = (center_deltas - size_deltas / 2 + anchors) * scale
    bottom_right = (center_deltas + size_deltas / 2 + anchors) * scale
    top_left[:, 0] -= pad_bias_x
    top_left[:, 1] -= pad_bias_y
    bottom_right[:, 0] -= pad_bias_x
    bottom_right[:, 1] -= pad_bias_y

    boxes = []
    confidences = []
    for index, confidence in enumerate(scores[candidates]):
        left = max(0, min(width, round(float(top_left[index, 0]))))
        top = max(0, min(height, round(float(top_left[index, 1]))))
        right = max(0, min(width, round(float(bottom_right[index, 0]))))
        bottom = max(0, min(height, round(float(bottom_right[index, 1]))))
        if right <= left or bottom <= top:
            continue
        boxes.append([left, top, right - left, bottom - top])
        confidences.append(float(confidence))

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.3)
    results = []
    for index in np.asarray(indices).flatten():
        x, y, box_width, box_height = boxes[int(index)]
        if mode == "upper_body":
            y += round(box_height * 0.08)
            box_height = round(box_height * 0.58)
        if box_width > 0 and box_height > 0:
            results.append((x, y, box_width, box_height))
    return results


def detect_mediapipe_targets(frame, mode, person_net):
    height, width = frame.shape[:2]
    ratio = min(224 / height, 224 / width)
    resized_height = max(1, int(height * ratio))
    resized_width = max(1, int(width * ratio))
    normalized = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
    normalized /= 255
    normalized -= 0.5
    normalized *= 2
    resized = cv2.resize(normalized, (resized_width, resized_height))
    pad_height = 224 - resized_height
    pad_width = 224 - resized_width
    pad_top = pad_height // 2
    pad_left = pad_width // 2
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_height - pad_top,
        pad_left,
        pad_width - pad_left,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    blob = padded.transpose(2, 0, 1)[np.newaxis, ...]
    person_net.setInput(blob)
    outputs = person_net.forward(person_net.getUnconnectedOutLayersNames())
    return decode_mediapipe_outputs(
        outputs,
        width,
        height,
        ratio,
        pad_left,
        pad_top,
        mode,
    )


def open_capture(url):
    if not url:
        update_state(connected=False, error="RTSP URL is not configured")
        return None

    try:
        new_capture = create_rtsp_capture(url)
    except cv2.error as exc:
        LOGGER.exception("RTSP-Verbindung konnte nicht geöffnet werden")
        update_state(connected=False, error=str(exc))
        return None
    new_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not new_capture.isOpened():
        new_capture.release()
        update_state(connected=False, error="Could not connect to the RTSP stream")
        return None

    update_state(
        connected=True,
        width=int(new_capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(new_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(new_capture.get(cv2.CAP_PROP_FPS) or 0),
        error="",
    )
    return new_capture


def create_rtsp_capture(url):
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        RTSP_OPEN_TIMEOUT_MS,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        RTSP_READ_TIMEOUT_MS,
    ]
    try:
        return cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
    except cv2.error:
        LOGGER.warning(
            "FFmpeg-RTSP-Timeouts konnten nicht gesetzt werden; "
            "verwende die Standard-Capture-Konfiguration",
            exc_info=True,
        )
        return cv2.VideoCapture(url)


def detect_targets(frame, mode, selected_person_model_id=None, detector=None):
    detector = detector or legacy_detector
    with detector.lock:
        return _detect_targets(frame, mode, selected_person_model_id, detector)


def _detect_targets(frame, mode, selected_person_model_id, detector):
    selected_person_model_id = selected_person_model_id or person_model_id
    detector.ensure_models(mode, selected_person_model_id)
    height, width = frame.shape[:2]

    if mode == "face":
        scale = min(1.0, 960 / max(width, height))
        resized = (
            cv2.resize(
                frame,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1 else frame
        )
        detector.face_detector.setInputSize((resized.shape[1], resized.shape[0]))
        _, faces = detector.face_detector.detect(resized)
        if faces is None:
            return []
        return [
            (
                round(x / scale),
                round(y / scale),
                round(w / scale),
                round(h / scale),
            )
            for x, y, w, h in faces[:, :4]
        ]

    if selected_person_model_id == "mediapipe_person":
        return detect_mediapipe_targets(frame, mode, detector.person_net)

    input_size = 640
    scale = min(input_size / width, input_size / height)
    resized_width = round(width * scale)
    resized_height = round(height * scale)
    resized = (
        frame if (resized_width, resized_height) == (width, height)
        else cv2.resize(
            frame,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
    )
    pad_x = (input_size - resized_width) // 2
    pad_y = (input_size - resized_height) // 2
    letterboxed = cv2.copyMakeBorder(
        resized,
        pad_y,
        input_size - resized_height - pad_y,
        pad_x,
        input_size - resized_width - pad_x,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    blob = cv2.dnn.blobFromImage(
        letterboxed,
        1 / 255.0,
        (input_size, input_size),
        swapRB=True,
    )
    detector.person_net.setInput(blob)
    predictions = detector.person_net.forward()[0].T
    boxes = []
    scores = []
    for index in detector.yolo_score_filter.select(predictions):
        prediction = predictions[index]
        confidence = float(prediction[4])
        center_x, center_y, box_width, box_height = prediction[:4]
        x = (float(center_x) - float(box_width) / 2 - pad_x) / scale
        y = (float(center_y) - float(box_height) / 2 - pad_y) / scale
        w = float(box_width) / scale
        h = float(box_height) / scale
        if mode == "upper_body":
            y += h * 0.08
            h *= 0.58
        left = max(0, min(width, round(x)))
        top = max(0, min(height, round(y)))
        right = max(0, min(width, round(x + w)))
        bottom = max(0, min(height, round(y + h)))
        if right <= left or bottom <= top:
            continue
        x, y = left, top
        w, h = right - left, bottom - top
        boxes.append([x, y, w, h])
        scores.append(confidence)

    indices = cv2.dnn.NMSBoxes(boxes, scores, 0.35, 0.45)
    return [tuple(boxes[int(index)]) for index in np.array(indices).flatten()]


def box_iou(first, second):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0


def assign_target_ids(boxes):
    global next_target_id, target_tracks
    with detection_lock:
        previous = target_tracks
        unmatched = set(range(len(previous)))
        targets = []
        for box in boxes:
            best_index = None
            best_iou = 0.1
            for index in unmatched:
                overlap = box_iou(box, previous[index]["box"])
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index
            if best_index is None:
                target_id = next_target_id
                next_target_id += 1
            else:
                target_id = previous[best_index]["id"]
                unmatched.remove(best_index)
            targets.append({"id": target_id, "box": box})
        target_tracks = targets
        return [
            {"id": target["id"], "x": target["box"][0], "y": target["box"][1],
             "w": target["box"][2], "h": target["box"][3]}
            for target in targets
        ]


def follow_velocity(target, width, height, zone, speed):
    x1 = target["x"] / max(width, 1)
    y1 = target["y"] / max(height, 1)
    x2 = (target["x"] + target["w"]) / max(width, 1)
    y2 = (target["y"] + target["h"]) / max(height, 1)
    target_center_x = (target["x"] + target["w"] / 2) / max(width, 1)
    target_center_y = (target["y"] + target["h"] / 2) / max(height, 1)
    pan = (
        -speed if target_center_x < zone["left"]
        else speed if target_center_x > zone["right"]
        else 0
    )
    tilt = (
        speed if target_center_y < zone["top"]
        else -speed if target_center_y > zone["bottom"]
        else 0
    )
    zoom = -min(speed, 0.15) if (
        x2 - x1 > zone["right"] - zone["left"]
        or y2 - y1 > zone["bottom"] - zone["top"]
    ) else 0
    return pan, tilt, zoom


def camera_follow_error(target, width, height, center_tolerance_px):
    tolerance = center_tolerance_px / 2

    def axis_error(offset, half_size):
        distance = abs(offset) - tolerance
        if distance <= 0:
            return 0
        return min(1.0, distance / max(half_size - tolerance, 1)) * (
            1 if offset > 0 else -1
        )

    half_width = max(width, 1) / 2
    half_height = max(height, 1) / 2
    return (
        axis_error(target["x"] + target["w"] / 2 - half_width, half_width),
        axis_error(target["y"] + target["h"] / 2 - half_height, half_height),
    )


def camera_follow_velocity(
    target,
    width,
    height,
    target_frame_height,
    speed,
    center_tolerance_px=150,
    zoom_tolerance_percent=10,
    zoom_speed=None,
):
    image_height = max(height, 1)
    error_x, error_y = camera_follow_error(target, width, height, center_tolerance_px)

    def axis_speed(error):
        if not error:
            return 0
        minimum = min(speed, max(0.01, speed * 0.2))
        return (minimum + (speed - minimum) * abs(error)) * (1 if error > 0 else -1)

    pan = axis_speed(error_x)
    tilt = -axis_speed(error_y)

    desired_height = target_frame_height * image_height
    frame_top = (image_height - desired_height) / 2
    frame_bottom = (image_height + desired_height) / 2
    zoom_tolerance = desired_height * zoom_tolerance_percent / 100
    zoom_rate = min(speed, 0.15) if zoom_speed is None else zoom_speed
    zoom_target = target.get("raw_box", target)
    zoom = (
        -zoom_rate if (
            zoom_target["y"] < frame_top - zoom_tolerance
            or zoom_target["y"] + zoom_target["h"] > frame_bottom + zoom_tolerance
            or (zoom_target["y"] <= 0 and frame_top > 0)
            or (zoom_target["y"] + zoom_target["h"] >= image_height and frame_bottom < image_height)
        )
        else 0
    )
    return pan, tilt, zoom


class PanTiltPulse:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pan = 0
        self.tilt = 0
        self.deadline = 0
        self.ready_at = 0
        self.stop_pending = False

    def expire(self, now):
        if (self.pan or self.tilt) and now >= self.deadline:
            self.pan = self.tilt = 0
            self.stop_pending = True
            return True
        return False

    def apply(self, pan, tilt, distance, now, frame_received_at, max_duration=0.3):
        if self.pan or self.tilt:
            self.pan = self.pan if self.pan * pan > 0 else 0
            self.tilt = self.tilt if self.tilt * tilt > 0 else 0
            if not self.pan and not self.tilt:
                self.stop_pending = True
        elif not self.stop_pending and frame_received_at > self.ready_at and (pan or tilt):
            self.pan, self.tilt = pan, tilt
            self.deadline = now + 0.08 + (max_duration - 0.08) * distance
        return self.pan, self.tilt

    def stopped(self, now, pause=0.1):
        if self.stop_pending:
            self.stop_pending = False
            self.ready_at = now + pause


class ZoomDelay:
    def __init__(self):
        self.reset()

    def reset(self):
        self.direction = 0
        self.since = None

    def apply(self, zoom, delay, now):
        direction = (zoom > 0) - (zoom < 0)
        if direction == 0:
            self.reset()
            return 0
        if direction != self.direction:
            self.direction = direction
            self.since = now
        return zoom if now - self.since >= delay else 0


class ZoomPulse:
    def __init__(self):
        self.reset()

    def reset(self):
        self.zoom = 0
        self.deadline = 0
        self.ready_at = 0

    def expire(self, now, pause):
        if self.zoom and now >= self.deadline:
            self.zoom = 0
            self.ready_at = now + pause
            return True
        return False

    def apply(self, zoom, now, duration, pause):
        if self.zoom:
            if not zoom or (zoom > 0) != (self.zoom > 0):
                self.zoom = 0
                self.ready_at = now + pause
            else:
                self.zoom = zoom
        elif zoom and now >= self.ready_at:
            self.zoom = zoom
            self.deadline = now + duration
        return self.zoom


class LatestFrameCapture:
    def __init__(self, capture):
        self.capture = capture
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.latest_frame = None
        self.latest_received_at = 0.0
        self.sequence = 0
        self.consumed_sequence = 0
        self.failed = False
        self.release_lock = threading.Lock()
        self.thread = threading.Thread(target=self.read_loop, daemon=True)
        self.thread.start()

    def read_loop(self):
        try:
            while not self.stop_event.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    break
                received_at = time.monotonic()
                with self.condition:
                    self.latest_frame = frame
                    self.latest_received_at = received_at
                    self.sequence += 1
                    self.condition.notify_all()
        except cv2.error:
            LOGGER.exception("Fehler beim Lesen des Videostreams")
        finally:
            try:
                self.capture.release()
            finally:
                with self.condition:
                    self.failed = True
                    self.condition.notify_all()

    def read(self):
        ok, frame, _ = self.read_with_timestamp()
        return ok, frame

    def read_with_timestamp(self):
        with self.condition:
            self.condition.wait_for(
                lambda: (
                    self.sequence != self.consumed_sequence
                    or self.failed
                    or self.stop_event.is_set()
                ),
                timeout=RTSP_READ_TIMEOUT_MS / 1000 + 1,
            )
            if self.sequence == self.consumed_sequence:
                return False, None, 0.0
            self.consumed_sequence = self.sequence
            return True, self.latest_frame, self.latest_received_at

    def isOpened(self):
        return not self.stop_event.is_set() and not self.failed

    def release(self):
        with self.release_lock:
            if not self.stop_event.is_set():
                self.stop_event.set()
                with self.condition:
                    self.condition.notify_all()
        if self.thread is not threading.current_thread():
            self.thread.join(timeout=1)


class StaleDetectionError(RuntimeError):
    pass


def detection_is_fresh(profile, detection_at, frame_at, detection_error, now):
    max_age = max(1.0, 2 * profile.detection_interval_ms / 1000)
    return bool(detection_at and frame_at and not detection_error and now - frame_at <= max_age)


class CameraRuntime:
    def __init__(self, profile):
        self.profile = profile
        self.profile_lock = threading.RLock()
        self.state = CameraState()
        self.state_lock = threading.Lock()
        self.capture = None
        self.capture_lock = threading.Lock()
        self.frame = None
        self.frame_lock = threading.Lock()
        self.native_preview_frame = None
        self.native_preview_received_at = 0.0
        self.native_preview_targets = None
        self.native_preview_selected = None
        self.director_frame = None
        self.director_frame_at = 0.0
        self.director_frame_lock = threading.Lock()
        self.detector = Detector()
        self.pose_detector = Detector()
        self.detection_condition = threading.Condition()
        self.detection_generation = 0
        self.pending_detection = None
        self.tracks = []
        self.next_target_id = 1
        self.track_lock = threading.Lock()
        self.selected_target_id = None
        self.follow_lock = threading.Lock()
        self.control_lock = threading.RLock()
        self.motion_lock = threading.Lock()
        self.ptz_cache = None
        self.ptz_cache_key = None
        self.ptz_cache_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.video_stopped = threading.Event()
        self.calibration = CameraCalibration(self)
        self.threads = []

    def get_profile(self):
        with self.profile_lock:
            return self.profile.model_copy(deep=True)

    def update_profile(self, profile):
        if self.get_profile() == profile:
            return
        with self.control_lock:
            if self.calibration.active():
                self.calibration.cancel()
                if not self.calibration.wait():
                    raise RuntimeError("Kalibrierung konnte nicht rechtzeitig gestoppt werden")
            self._update_profile(profile)

    def _update_profile(self, profile):
        old = self.get_profile()
        if old == profile:
            return
        ptz_changed = (
            old.onvif_host,
            old.onvif_port,
            old.onvif_username,
            old.onvif_password,
        ) != (
            profile.onvif_host,
            profile.onvif_port,
            profile.onvif_username,
            profile.onvif_password,
        )
        video_changed = (
            old.rtsp_url != profile.rtsp_url
            or old.video_device != profile.video_device
        )
        detection_changed = (
            video_changed
            or old.tracking_mode != profile.tracking_mode
            or old.person_model_id != profile.person_model_id
        )
        with self.state_lock:
            was_following = self.state.follow_enabled
        if was_following and (ptz_changed or detection_changed) and old.onvif_host:
            try:
                self.perform_ptz(stop=True)
            except Exception:
                LOGGER.exception("PTZ konnte beim Ändern der Kameradaten nicht gestoppt werden")
        with self.profile_lock:
            self.profile = profile
        if detection_changed:
            self.invalidate_detection()
        if video_changed:
            self.video_stopped.clear()
            with self.capture_lock:
                if self.capture is not None:
                    self.capture.release()
                    self.capture = None
            with self.frame_lock:
                self.frame = None
                self.native_preview_frame = None
                self.native_preview_received_at = 0.0
                self.native_preview_targets = None
                self.native_preview_selected = None
            with self.state_lock:
                self.state.connected = False
                self.state.error = ""
        if (
            old.onvif_host,
            old.onvif_port,
            old.onvif_username,
            old.onvif_password,
        ) != (
            profile.onvif_host,
            profile.onvif_port,
            profile.onvif_username,
            profile.onvif_password,
        ):
            with self.ptz_cache_lock:
                self.ptz_cache = None
                self.ptz_cache_key = None
            with self.state_lock:
                self.state.ptz_connected = False
                self.state.ptz_error = "Verbindung wird geprüft"
                self.state.ptz_roundtrip_ms = None
        if detection_changed:
            with self.track_lock:
                self.tracks.clear()
                self.next_target_id = 1
            with self.follow_lock:
                self.selected_target_id = None
            with self.state_lock:
                self.state.targets = []
                self.state.people = 0
                self.state.detection_last_at = 0
                self.state.head_pose_score = 0
                self.state.head_pose_last_at = 0
                self.state.head_pose_error = ""
        if ptz_changed or detection_changed:
            with self.state_lock:
                self.state.follow_enabled = False
                self.state.follow_state = "Einstellungen geändert"

    def start(self):
        if self.threads:
            return
        self.threads = [
            threading.Thread(target=self.capture_loop, daemon=True),
            threading.Thread(target=self.detection_loop, daemon=True),
            threading.Thread(target=self.head_pose_loop, daemon=True),
            threading.Thread(target=self.ptz_keepalive_loop, daemon=True),
            threading.Thread(target=self.auto_follow_loop, daemon=True),
        ]
        for thread in self.threads:
            thread.start()

    def stop(self):
        self.stop_event.set()
        self.calibration.cancel()
        self.invalidate_detection()
        self.detector.close()
        self.pose_detector.close()
        with self.state_lock:
            self.state.follow_enabled = False
            self.state.follow_state = "Kamera entfernt oder Tresor gesperrt"
        with self.control_lock:
            self._finish_stop()

    def _finish_stop(self):
        profile = self.get_profile()
        with self.state_lock:
            self.state.follow_enabled = False
            self.state.follow_state = "Kamera entfernt oder Tresor gesperrt"
        if profile.onvif_host:
            try:
                self.perform_ptz(stop=True)
            except Exception:
                LOGGER.exception("PTZ konnte beim Entfernen/Sperren nicht gestoppt werden")
        with self.capture_lock:
            if self.capture is not None:
                self.capture.release()
                self.capture = None
        with self.director_frame_lock:
            self.director_frame = None
            self.director_frame_at = 0.0
        with self.frame_lock:
            self.frame = None
            self.native_preview_frame = None
            self.native_preview_received_at = 0.0
            self.native_preview_targets = None
            self.native_preview_selected = None
        for thread in self.threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2)
        self.threads.clear()

    def invalidate_detection(self):
        with self.detection_condition:
            self.detection_generation += 1
            self.pending_detection = None
            with self.director_frame_lock:
                self.director_frame = None
                self.director_frame_at = 0.0
            self.detection_condition.notify_all()

    def snapshot(self):
        profile = self.get_profile()
        with self.state_lock:
            status = vars(self.state).copy()
        status["vault_unlocked"] = vault_unlocked
        with self.follow_lock:
            selected_target_id = self.selected_target_id
        return {
            "id": profile.id,
            "name": profile.name,
            **status,
            "rtsp_configured": bool(profile.rtsp_url),
            "video_stopped": self.video_stopped.is_set(),
            "onvif_configured": bool(profile.onvif_host),
            "tracking_mode": profile.tracking_mode,
            "detection_interval_ms": profile.detection_interval_ms,
            "person_model_id": profile.person_model_id,
            "zone": profile.zone.model_dump(),
            "target_frame_height": profile.target_frame_height,
            "center_tolerance_px": profile.center_tolerance_px,
            "follow_speed": profile.follow_speed,
            "zoom_tolerance_percent": profile.zoom_tolerance_percent,
            "zoom_delay_seconds": profile.zoom_delay_seconds,
            "zoom_speed": profile.zoom_speed,
            "zoom_pulse_ms": profile.zoom_pulse_ms,
            "zoom_pause_ms": profile.zoom_pause_ms,
            "pan_pulse_ms": profile.pan_pulse_ms,
            "pan_pause_ms": profile.pan_pause_ms,
            "calibration": self.calibration.snapshot(),
            "lost_target_action": profile.lost_target_action,
            "lost_target_delay_seconds": profile.lost_target_delay_seconds,
            "fallback_preset_token": profile.preset_token,
            "selected_target_id": selected_target_id,
            "rtsp_saved": bool(profile.rtsp_url),
            "onvif_password_saved": bool(profile.onvif_password),
        }

    def get_director_frame(self):
        with self.director_frame_lock:
            return self.director_frame, self.director_frame_at

    def get_native_preview(self):
        with self.frame_lock:
            return (
                self.native_preview_frame,
                self.native_preview_received_at,
                self.native_preview_targets,
                self.native_preview_selected,
            )

    def get_director_target_bounds(self):
        profile = self.get_profile()
        with self.state_lock:
            if not self.state.connected or self.state.width <= 0 or self.state.height <= 0:
                return None
            targets = [target.copy() for target in self.state.targets]
            width, height = self.state.width, self.state.height
        with self.follow_lock:
            selected_target_id = self.selected_target_id
        target = next(
            (item for item in targets if item["id"] == selected_target_id),
            None,
        )
        if target is None and targets:
            target = max(targets, key=lambda item: item["w"] * item["h"])
        if target is None:
            return None
        return (
            target["x"] / width,
            target["y"] / height,
            target["w"] / width,
            target["h"] / height,
        )

    def assign_target_ids(self, boxes, frame_received_at=None):
        if frame_received_at is None:
            frame_received_at = time.monotonic()
        with self.track_lock:
            unmatched = set(range(len(self.tracks)))
            targets = []
            for box in boxes:
                best_index = None
                best_iou = 0.1
                for index in unmatched:
                    overlap = box_iou(box, self.tracks[index]["box"])
                    if overlap > best_iou:
                        best_iou = overlap
                        best_index = index
                if best_index is None:
                    target_id = self.next_target_id
                    self.next_target_id += 1
                    smoothed_box = tuple(float(value) for value in box)
                else:
                    previous = self.tracks[best_index]
                    target_id = previous["id"]
                    unmatched.remove(best_index)
                    elapsed = frame_received_at - previous["frame_received_at"]
                    if elapsed <= 0:
                        smoothed_box = tuple(float(value) for value in box)
                    else:
                        alpha = -math.expm1(-elapsed / TARGET_SMOOTHING_SECONDS)
                        smoothed_box = tuple(
                            old + alpha * (new - old)
                            for old, new in zip(previous["smoothed_box"], box)
                        )
                targets.append({
                    "id": target_id,
                    "box": box,
                    "smoothed_box": smoothed_box,
                    "frame_received_at": frame_received_at,
                })
            self.tracks = targets
            return [
                {
                    "id": target["id"],
                    **dict(zip(("x", "y", "w", "h"), map(round, target["smoothed_box"]))),
                    "raw_box": dict(zip(("x", "y", "w", "h"), target["box"])),
                }
                for target in targets
            ]

    def reselect_missing_target(self, expected_target_id, detection_at):
        with self.state_lock:
            if (
                not self.state.follow_enabled
                or not self.state.connected
                or self.state.detection_last_at != detection_at
                or detection_at <= 0
                or self.state.width <= 0
                or self.state.height <= 0
                or not self.state.targets
            ):
                return None
            with self.follow_lock:
                if (
                    expected_target_id is None
                    or self.selected_target_id != expected_target_id
                    or any(
                        target["id"] == expected_target_id
                        for target in self.state.targets
                    )
                ):
                    return None
                center_x = self.state.width / 2
                center_y = self.state.height / 2
                target = min(
                    self.state.targets,
                    key=lambda item: (
                        (item["x"] + item["w"] / 2 - center_x) ** 2
                        + (item["y"] + item["h"] / 2 - center_y) ** 2
                    ),
                )
                self.selected_target_id = target["id"]
                return target.copy()

    def open_capture(self, url, video_device="cpu"):
        if not url:
            self.update_state(connected=False, error="Videoquelle nicht konfiguriert")
            return None
        if video_device != "cpu" and sys.platform != "win32":
            self.update_state(connected=False, error="NVIDIA-Videodekodierung ist nur unter Windows verfügbar")
            return None
        if video_device != "cpu" or stream_protocol(url) in {"rtmp", "srt", "sdp"}:
            try:
                new_capture = FFmpegStreamCapture(
                    ffmpeg_path(resource_path), url,
                    cuda_device=video_device.removeprefix("cuda:") if video_device != "cpu" else None,
                )
            except (RuntimeError, ValueError) as exc:
                LOGGER.error("Videoverbindung konnte nicht gestartet werden: %s", exc)
                self.update_state(connected=False, error=str(exc))
                return None
            self.update_state(connected=False, fps=0, error="Warte auf Videostream")
            return new_capture
        try:
            new_capture = create_rtsp_capture(url)
        except cv2.error as exc:
            LOGGER.exception("Videoverbindung konnte nicht geöffnet werden")
            self.update_state(connected=False, error=str(exc))
            return None
        new_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not new_capture.isOpened():
            new_capture.release()
            self.update_state(connected=False, error="Videoverbindung fehlgeschlagen")
            return None
        self.update_state(
            connected=True,
            width=int(new_capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(new_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(new_capture.get(cv2.CAP_PROP_FPS) or 0),
            error="",
        )
        return LatestFrameCapture(new_capture)

    def update_state(self, **changes):
        with self.state_lock:
            for key, value in changes.items():
                setattr(self.state, key, value)

    def capture_loop(self):
        reconnect_at = 0
        next_preview_at = 0
        while not self.stop_event.is_set():
            if not vault_unlocked:
                time.sleep(0.25)
                continue
            profile = self.get_profile()
            if not profile.rtsp_url:
                self.update_state(connected=False, error="Videoquelle nicht konfiguriert")
                time.sleep(0.5)
                continue
            if self.video_stopped.is_set():
                self.stop_event.wait(0.25)
                continue
            with self.capture_lock:
                current_capture = self.capture
                is_open = current_capture is not None and current_capture.isOpened()
            if not is_open:
                now = time.time()
                if now >= reconnect_at:
                    new_capture = self.open_capture(profile.rtsp_url, profile.video_device)
                    with self.capture_lock:
                        current_profile = self.get_profile()
                        if (
                            profile.rtsp_url == current_profile.rtsp_url
                            and profile.video_device == current_profile.video_device
                        ):
                            self.capture = new_capture
                            if new_capture is None and profile.video_device != "cpu":
                                self.video_stopped.set()
                        elif new_capture is not None:
                            new_capture.release()
                    reconnect_at = now + 3
                time.sleep(0.1)
                continue
            ok, frame, frame_received_at = current_capture.read_with_timestamp()
            if ok is None:
                continue
            if not ok:
                with self.capture_lock:
                    if self.capture is not current_capture:
                        continue
                self.invalidate_detection()
                self.update_state(
                    connected=False,
                    error=getattr(current_capture, "error", "") or "Stream unterbrochen",
                    targets=[],
                    people=0,
                    detection_duration_ms=0,
                    detection_cycle_ms=0,
                    detection_last_at=0,
                )
                with self.frame_lock:
                    self.frame = None
                    self.native_preview_frame = None
                    self.native_preview_received_at = 0.0
                    self.native_preview_targets = None
                    self.native_preview_selected = None
                with self.track_lock:
                    self.tracks.clear()
                with self.capture_lock:
                    current_capture.release()
                    if self.capture is current_capture:
                        self.capture = None
                        if profile.video_device != "cpu":
                            self.video_stopped.set()
                reconnect_at = time.time() + 2
                continue

            if isinstance(current_capture, FFmpegStreamCapture):
                height, width = frame.shape[:2]
                self.update_state(
                    connected=True,
                    width=width,
                    height=height,
                    fps=current_capture.fps,
                    error="",
                )
            director_enabled = director_runtime.is_enabled()
            if not director_enabled and self.director_frame is not None:
                with self.director_frame_lock:
                    self.director_frame = None
                    self.director_frame_at = 0.0
                self.update_state(
                    head_pose_score=0.0,
                    head_pose_last_at=0.0,
                    head_pose_error="",
                )
            with self.detection_condition:
                current_profile = self.get_profile()
                if (
                    profile.rtsp_url == current_profile.rtsp_url
                    and profile.tracking_mode == current_profile.tracking_mode
                    and profile.person_model_id == current_profile.person_model_id
                ):
                    if director_enabled:
                        with self.director_frame_lock:
                            self.director_frame = frame
                            self.director_frame_at = frame_received_at
                    self.pending_detection = (
                        frame, frame_received_at, current_profile, self.detection_generation
                    )
                    self.detection_condition.notify()

            preview_at = time.monotonic()
            if preview_at >= next_preview_at:
                with self.state_lock:
                    targets_to_draw = [target.copy() for target in self.state.targets]
                with self.follow_lock:
                    selected = self.selected_target_id
                if not NATIVE_DESKTOP:
                    mode_label = {
                        "full_body": "Ganzkörper",
                        "upper_body": "Oberkörper",
                        "face": "Kopf",
                    }[profile.tracking_mode]
                    frame = frame.copy()
                    for target in targets_to_draw:
                        x, y, w, h = target["x"], target["y"], target["w"], target["h"]
                        color = (0, 220, 255) if target["id"] == selected else (0, 255, 120)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                        cv2.putText(
                            frame,
                            f"{mode_label} #{target['id']}",
                            (x, max(y - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                preview = frame
                preview_scale = min(1.0, 960 / max(frame.shape[:2]))
                if preview_scale < 1:
                    preview = cv2.resize(
                        frame,
                        (
                            round(frame.shape[1] * preview_scale),
                            round(frame.shape[0] * preview_scale),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )
                with self.frame_lock:
                    self.native_preview_frame = preview
                    self.native_preview_received_at = frame_received_at
                    self.native_preview_targets = targets_to_draw
                    self.native_preview_selected = selected
                if not NATIVE_DESKTOP:
                    ok, encoded = cv2.imencode(
                        ".jpg",
                        preview,
                        [cv2.IMWRITE_JPEG_QUALITY, 75],
                    )
                    if ok:
                        with self.frame_lock:
                            self.frame = encoded.tobytes()
                self.update_state(last_frame_at=time.time())
                next_preview_at = preview_at + PREVIEW_INTERVAL_SECONDS

    def detection_loop(self):
        next_detection_at = 0.0
        previous_detection_at = 0.0
        previous_generation = None
        while not self.stop_event.is_set():
            with self.detection_condition:
                while not self.stop_event.is_set():
                    if previous_generation != self.detection_generation:
                        previous_generation = self.detection_generation
                        next_detection_at = 0.0
                        previous_detection_at = 0.0
                    remaining = next_detection_at - time.monotonic()
                    if self.pending_detection is not None and remaining <= 0:
                        frame, received_at, profile, generation = self.pending_detection
                        self.pending_detection = None
                        break
                    self.detection_condition.wait(
                        timeout=max(remaining, 0.0) if self.pending_detection is not None else None
                    )
                else:
                    return

            started_at = time.monotonic()
            try:
                boxes = detect_targets(
                    frame, profile.tracking_mode, profile.person_model_id, self.detector
                )
            except Exception as exc:
                LOGGER.exception("Personenerkennung fehlgeschlagen: Kamera %s", profile.id)
                self.detector.reset_person_model()
                with self.detection_condition:
                    if generation == self.detection_generation and not self.stop_event.is_set():
                        with self.track_lock:
                            self.tracks.clear()
                        self.update_state(targets=[], people=0, detection_error=str(exc))
                next_detection_at = time.monotonic() + 5
                continue

            finished_at = time.monotonic()
            with self.detection_condition:
                if generation != self.detection_generation or self.stop_event.is_set():
                    continue
                targets = self.assign_target_ids(boxes, received_at)
                with self.state_lock:
                    self.state.people = len(boxes)
                    self.state.detection_duration_ms = (finished_at - started_at) * 1000
                    self.state.detection_cycle_ms = (
                        (started_at - previous_detection_at) * 1000
                        if previous_detection_at else 0
                    )
                    self.state.detection_runs += 1
                    self.state.detection_last_at = time.time()
                    self.state.detection_frame_received_at = received_at
                    self.state.targets = targets
                    self.state.detection_error = ""
            previous_detection_at = started_at
            next_detection_at = finished_at + profile.detection_interval_ms / 1000

    def head_pose_loop(self):
        active = False
        while not self.stop_event.wait(DirectorRuntime.head_pose_sample_interval):
            if not director_runtime.is_enabled():
                if active:
                    self.update_state(
                        head_pose_score=0.0, head_pose_last_at=0.0, head_pose_error=""
                    )
                    active = False
                continue
            active = True
            with self.detection_condition:
                generation = self.detection_generation
            frame, frame_at = self.get_director_frame()
            if frame is None or time.monotonic() - frame_at > 0.75:
                self.update_state(
                    head_pose_score=0.0,
                    head_pose_last_at=0.0,
                    head_pose_error="Kein aktuelles Kamerabild",
                )
                continue
            target_bounds = self.get_director_target_bounds()
            if target_bounds is None:
                self.update_state(
                    head_pose_score=0.0,
                    head_pose_last_at=time.time(),
                    head_pose_error="Keine Person erkannt",
                )
                continue
            try:
                height, width = frame.shape[:2]
                scale = min(1.0, 640 / max(width, height))
                if scale < 1:
                    frame = cv2.resize(
                        frame,
                        (round(width * scale), round(height * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                with self.detection_condition:
                    if (
                        generation != self.detection_generation
                        or self.stop_event.is_set()
                        or not director_runtime.is_enabled()
                        or time.monotonic() - frame_at > 0.75
                    ):
                        continue
                score = detect_head_pose_score(frame, target_bounds, self.pose_detector)
            except Exception as exc:
                LOGGER.exception(
                    "Kopfpose konnte nicht bewertet werden: Kamera %s", self.get_profile().name
                )
                with self.detection_condition:
                    current = generation == self.detection_generation
                    if current and director_runtime.is_enabled() and not self.stop_event.is_set():
                        self.update_state(
                            head_pose_score=0.0, head_pose_last_at=0.0, head_pose_error=str(exc)
                        )
                if current:
                    self.stop_event.wait(5)
                continue
            with self.detection_condition:
                if (
                    generation == self.detection_generation
                    and director_runtime.is_enabled()
                    and not self.stop_event.is_set()
                    and time.monotonic() - frame_at <= 0.75
                ):
                    self.update_state(
                        head_pose_score=score, head_pose_last_at=time.time(), head_pose_error=""
                    )

    def ptz_context(self):
        profile = self.get_profile()
        if not vault_unlocked:
            raise HTTPException(status_code=423, detail="Tresor ist gesperrt")
        if not profile.onvif_host:
            raise HTTPException(status_code=400, detail="ONVIF ist nicht konfiguriert")
        config_key = (
            profile.onvif_host,
            profile.onvif_port,
            profile.onvif_username,
            profile.onvif_password,
        )
        with self.ptz_cache_lock:
            if self.ptz_cache is not None and self.ptz_cache_key == config_key:
                return self.ptz_cache
            camera = create_ptz_connection(profile)
            media = camera.create_media_service()
            profiles = media.GetProfiles()
            if not profiles:
                raise RuntimeError("Kamera hat keine Medienprofile")
            context = (camera, camera.create_ptz_service(), profiles[0].token)
            self.ptz_cache = context
            self.ptz_cache_key = config_key
            return context

    def perform_ptz(self, pan=0, tilt=0, zoom=0, stop=False):
        with self.motion_lock:
            self._perform_ptz_locked(pan, tilt, zoom, stop)

    def perform_auto_ptz(self, pan=0, tilt=0, zoom=0, stop=False, fresh_frame_at=None):
        with self.motion_lock:
            with self.state_lock:
                if not self.state.follow_enabled:
                    return False
            self._perform_ptz_locked(pan, tilt, zoom, stop, fresh_frame_at)
            return True

    def require_fresh_detection(self, frame_at):
        profile = self.get_profile()
        with self.state_lock:
            fresh = (
                self.state.connected
                and self.state.detection_frame_received_at == frame_at
                and detection_is_fresh(
                    profile, self.state.detection_last_at,
                    self.state.detection_frame_received_at,
                    self.state.detection_error, time.monotonic(),
                )
            )
        if not fresh:
            raise StaleDetectionError("Erkennung ist nicht mehr aktuell")

    def _perform_ptz_locked(self, pan=0, tilt=0, zoom=0, stop=False, fresh_frame_at=None):
        _, ptz, profile_token = self.ptz_context()
        try:
            if stop:
                request = ptz.create_type("Stop")
                request.ProfileToken = profile_token
                request.PanTilt = True
                request.Zoom = True
                ptz.Stop(request)
                return
            if fresh_frame_at is not None:
                self.require_fresh_detection(fresh_frame_at)
            request = ptz.create_type("ContinuousMove")
            request.ProfileToken = profile_token
            request.Velocity = {
                "PanTilt": {
                    "x": max(-1.0, min(1.0, pan)),
                    "y": max(-1.0, min(1.0, tilt)),
                },
                "Zoom": {"x": max(-1.0, min(1.0, zoom))},
            }
            request.Timeout = "PT1S"
            ptz.ContinuousMove(request)
        except StaleDetectionError:
            raise
        except Exception:
            with self.ptz_cache_lock:
                self.ptz_cache = None
                self.ptz_cache_key = None
            raise

    def goto_preset(self, token):
        with self.motion_lock:
            self._goto_preset_locked(token)

    def save_calibration_preset(self, cancel_event):
        with self.motion_lock:
            if cancel_event.is_set() or self.stop_event.is_set():
                raise CalibrationError("Kalibrierung abgebrochen")
            _, ptz, profile_token = self.ptz_context()
            request = ptz.create_type("SetPreset")
            request.ProfileToken = profile_token
            request.PresetName = f"Auto-Follow Kalibrierung {uuid.uuid4().hex[:8]}"
            return ptz.SetPreset(request)

    def auto_goto_preset(self, token, fresh_frame_at=None):
        with self.motion_lock:
            with self.state_lock:
                if not self.state.follow_enabled:
                    return False
            self._goto_preset_locked(token, fresh_frame_at)
            return True

    def _goto_preset_locked(self, token, fresh_frame_at=None):
        _, ptz, profile_token = self.ptz_context()
        if fresh_frame_at is not None:
            self.require_fresh_detection(fresh_frame_at)
        request = ptz.create_type("GotoPreset")
        request.ProfileToken = profile_token
        request.PresetToken = token
        ptz.GotoPreset(request)

    def list_presets(self):
        with self.motion_lock:
            _, ptz, profile_token = self.ptz_context()
            request = ptz.create_type("GetPresets")
            request.ProfileToken = profile_token
            return [
                {"token": preset.token, "name": preset.Name or preset.token}
                for preset in ptz.GetPresets(request)
            ]

    def ptz_keepalive_loop(self):
        from zeep.transports import Transport

        probe = None
        probe_key = None
        while not self.stop_event.is_set():
            profile = self.get_profile()
            if vault_unlocked and profile.onvif_host:
                config_key = (
                    profile.onvif_host, profile.onvif_port,
                    profile.onvif_username, profile.onvif_password,
                )
                try:
                    if probe is None or probe_key != config_key:
                        camera = create_ptz_connection(
                            profile, transport=Transport(timeout=2, operation_timeout=2)
                        )
                        profiles = camera.create_media_service().GetProfiles()
                        if not profiles:
                            raise RuntimeError("Kamera hat keine Medienprofile")
                        probe = (camera.create_ptz_service(), profiles[0].token)
                        probe_key = config_key
                    ptz, token = probe
                    request = ptz.create_type("GetStatus")
                    request.ProfileToken = token
                    started = time.monotonic()
                    ptz.GetStatus(request)
                    elapsed_ms = (time.monotonic() - started) * 1000
                    changes = dict(
                        ptz_connected=True, ptz_error="",
                        ptz_last_check_at=time.time(), ptz_roundtrip_ms=elapsed_ms,
                    )
                except Exception as exc:
                    probe = None
                    probe_key = None
                    changes = dict(
                        ptz_connected=False, ptz_error=str(exc),
                        ptz_last_check_at=time.time(), ptz_roundtrip_ms=None,
                    )
                with self.profile_lock:
                    current = self.profile
                    current_key = (
                        current.onvif_host, current.onvif_port,
                        current.onvif_username, current.onvif_password,
                    )
                    if current_key == config_key and not self.stop_event.is_set():
                        self.update_state(**changes)
            else:
                probe = None
                probe_key = None
                self.update_state(
                    ptz_connected=False,
                    ptz_error="Tresor gesperrt" if not vault_unlocked else "Nicht konfiguriert",
                    ptz_last_check_at=time.time(),
                    ptz_roundtrip_ms=None,
                )
            self.stop_event.wait(10)

    def auto_follow_loop(self):
        last_velocity = None
        last_command_at = 0
        last_evaluated_detection_at = 0
        lost_since = None
        preset_returned = False
        stale_stop_pending = False
        pan_tilt_pulse = PanTiltPulse()
        zoom_delay = ZoomDelay()
        zoom_pulse = ZoomPulse()
        zoom_context = None
        while not self.stop_event.is_set():
            profile = self.get_profile()
            with self.state_lock:
                enabled = self.state.follow_enabled
                connected = self.state.connected
                width, height = self.state.width, self.state.height
                targets = [target.copy() for target in self.state.targets]
                detection_at = self.state.detection_last_at
                detection_frame_at = self.state.detection_frame_received_at
                detection_error = self.state.detection_error
            with self.follow_lock:
                target_id = self.selected_target_id
            if not enabled:
                pan_tilt_pulse.reset()
                zoom_delay.reset()
                zoom_pulse.reset()
                zoom_context = None
                last_velocity = None
                last_evaluated_detection_at = 0
                lost_since = None
                preset_returned = False
                stale_stop_pending = False
                self.stop_event.wait(0.2)
                continue
            if not connected or not profile.onvif_host:
                pan_tilt_pulse.reset()
                zoom_delay.reset()
                zoom_pulse.reset()
                zoom_context = None
                if last_velocity is not None:
                    try:
                        self.perform_auto_ptz(stop=True)
                        last_velocity = None
                    except Exception as exc:
                        LOGGER.exception("PTZ-Stop bei Streamverlust fehlgeschlagen")
                        self.update_state(follow_error=str(exc))
                self.update_state(follow_state="Wartet auf Kamera oder ONVIF")
                self.stop_event.wait(0.2)
                continue
            now = time.monotonic()
            stale = not detection_is_fresh(
                profile, detection_at, detection_frame_at, detection_error, now
            )
            if stale:
                pan_tilt_pulse.reset()
                zoom_delay.reset()
                zoom_pulse.reset()
                zoom_context = None
                lost_since = None
                if last_velocity not in (None, (0, 0, 0)) or preset_returned:
                    stale_stop_pending = True
            if stale_stop_pending:
                try:
                    if not self.perform_auto_ptz(stop=True):
                        stale_stop_pending = False
                        last_velocity = None
                        preset_returned = False
                        continue
                except Exception as exc:
                    LOGGER.exception("PTZ-Stop bei veralteter Erkennung fehlgeschlagen")
                    self.update_state(
                        follow_state="Wartet auf PTZ-Stopp",
                        follow_error=str(exc),
                    )
                    self.stop_event.wait(0.2)
                    continue
                stale_stop_pending = False
                last_velocity = None
                preset_returned = False
            if stale:
                self.update_state(
                    follow_state="Wartet auf frische Erkennung",
                    follow_error="",
                )
                self.stop_event.wait(0.2)
                continue
            target = next((item for item in targets if item["id"] == target_id), None)
            reselected = False
            if target is None and detection_at > last_evaluated_detection_at:
                target = self.reselect_missing_target(target_id, detection_at)
                if target is not None:
                    target_id = target["id"]
                    reselected = True
            if target is None:
                pan_tilt_pulse.reset()
                zoom_delay.reset()
                zoom_pulse.reset()
                zoom_context = None
                now = time.monotonic()
                lost_since = lost_since or now
                if last_velocity is not None:
                    try:
                        self.perform_auto_ptz(stop=True)
                        last_velocity = None
                    except Exception as exc:
                        LOGGER.exception("PTZ-Stop nach Zielverlust fehlgeschlagen")
                        self.update_state(follow_error=str(exc))
                elapsed = now - lost_since
                if (
                    profile.lost_target_action == "preset"
                    and profile.preset_token
                    and elapsed >= profile.lost_target_delay_seconds
                    and not preset_returned
                ):
                    try:
                        if self.auto_goto_preset(
                            profile.preset_token, fresh_frame_at=detection_frame_at
                        ):
                            preset_returned = True
                            self.update_state(
                                follow_state="Ziel verloren · zurück zum Preset",
                                follow_error="",
                            )
                    except StaleDetectionError:
                        continue
                    except Exception as exc:
                        LOGGER.exception("Preset-Rückkehr fehlgeschlagen")
                        self.update_state(
                            follow_state="Preset-Rückkehr fehlgeschlagen",
                            follow_error=str(exc),
                        )
                else:
                    self.update_state(follow_state="Ziel verloren · halte Position")
                self.stop_event.wait(0.2)
                continue
            if (reselected and last_velocity is not None) or preset_returned:
                try:
                    if not self.perform_auto_ptz(stop=True):
                        last_velocity = None
                        continue
                except Exception as exc:
                    LOGGER.exception("PTZ-Stop bei neuem Ziel fehlgeschlagen")
                    self.update_state(
                        follow_enabled=False,
                        follow_state="Auto-Follow gestoppt",
                        follow_error=str(exc),
                    )
                    last_velocity = None
                    continue
                last_velocity = None
                pan_tilt_pulse.reset()
                zoom_delay.reset()
                zoom_pulse.reset()
                zoom_context = None
            lost_since = None
            preset_returned = False
            now = time.monotonic()
            pan_tilt_expired = pan_tilt_pulse.expire(now)
            zoom_expired = zoom_pulse.expire(now, profile.zoom_pause_ms / 1000)
            new_detection = detection_at > last_evaluated_detection_at
            if not new_detection and not pan_tilt_expired and not zoom_expired:
                wait = 0.05
                if pan_tilt_pulse.pan or pan_tilt_pulse.tilt:
                    wait = min(wait, max(0.001, pan_tilt_pulse.deadline - now))
                if zoom_pulse.zoom:
                    wait = min(wait, max(0.001, zoom_pulse.deadline - now))
                self.stop_event.wait(wait)
                continue
            current_zoom_context = (
                target_id,
                profile.target_frame_height,
                profile.zoom_tolerance_percent,
                profile.zoom_delay_seconds,
                profile.zoom_speed,
                profile.zoom_pulse_ms,
                profile.zoom_pause_ms,
            )
            if current_zoom_context != zoom_context:
                zoom_delay.reset()
                zoom_pulse.reset()
                zoom_context = current_zoom_context
            if new_detection:
                last_evaluated_detection_at = detection_at
                velocity = camera_follow_velocity(
                    target,
                    width,
                    height,
                    profile.target_frame_height,
                    profile.follow_speed,
                    profile.center_tolerance_px,
                    profile.zoom_tolerance_percent,
                    profile.zoom_speed,
                )
                requested_zoom = zoom_delay.apply(
                    velocity[2], profile.zoom_delay_seconds, now
                )
                error = camera_follow_error(
                    target, width, height, profile.center_tolerance_px
                )
                pan, tilt = pan_tilt_pulse.apply(
                    velocity[0], velocity[1], max(abs(error[0]), abs(error[1])),
                    now, detection_frame_at, profile.pan_pulse_ms / 1000,
                )
                zoom = (
                    0 if zoom_expired else zoom_pulse.apply(
                        requested_zoom,
                        now,
                        profile.zoom_pulse_ms / 1000,
                        profile.zoom_pause_ms / 1000,
                    )
                )
                velocity = (pan, tilt, zoom)
            else:
                velocity = (pan_tilt_pulse.pan, pan_tilt_pulse.tilt, zoom_pulse.zoom)
            waiting_for_frame = pan_tilt_pulse.stop_pending or (
                pan_tilt_pulse.ready_at > 0
                and detection_frame_at <= pan_tilt_pulse.ready_at
            )
            if (
                velocity != last_velocity
                or pan_tilt_pulse.stop_pending
                or (velocity != (0, 0, 0) and now - last_command_at >= 0.35)
            ):
                try:
                    if velocity == (0, 0, 0):
                        if last_velocity not in (None, (0, 0, 0)):
                            if not self.perform_auto_ptz(stop=True):
                                last_velocity = None
                                pan_tilt_pulse.reset()
                                zoom_pulse.reset()
                                continue
                        self.update_state(
                            follow_state=(
                                "Wartet auf neue Erkennung" if waiting_for_frame
                                else "Ziel innerhalb der Toleranzen"
                            ),
                            follow_error="",
                        )
                    else:
                        if not self.perform_auto_ptz(
                            pan=velocity[0],
                            tilt=velocity[1],
                            zoom=velocity[2],
                            fresh_frame_at=detection_frame_at,
                        ):
                            last_velocity = None
                            pan_tilt_pulse.reset()
                            zoom_pulse.reset()
                            continue
                        self.update_state(
                            follow_state="Folgt dem ausgewählten Ziel",
                            follow_error="",
                        )
                    last_velocity = velocity
                    last_command_at = time.monotonic()
                    pan_tilt_pulse.stopped(last_command_at, profile.pan_pause_ms / 1000)
                except StaleDetectionError:
                    stale_stop_pending = last_velocity not in (None, (0, 0, 0))
                    continue
                except Exception as exc:
                    LOGGER.exception("Auto-Follow konnte PTZ nicht steuern")
                    error = str(exc)
                    try:
                        self.perform_auto_ptz(stop=True)
                    except Exception as stop_exc:
                        LOGGER.exception("PTZ-Stop nach Steuerungsfehler fehlgeschlagen")
                        error = f"{error}; PTZ-Stop fehlgeschlagen: {stop_exc}"
                    self.update_state(
                        follow_enabled=False,
                        follow_state="Auto-Follow gestoppt",
                        follow_error=error,
                    )
                    last_velocity = None
                    pan_tilt_pulse.reset()
                    zoom_pulse.reset()
            elif new_detection and velocity == (0, 0, 0):
                self.update_state(
                    follow_state=(
                        "Wartet auf neue Erkennung" if waiting_for_frame
                        else "Ziel innerhalb der Toleranzen"
                    ),
                    follow_error="",
                )
            self.stop_event.wait(0.05)


class DirectorRuntime:
    head_pose_sample_interval = 0.25

    def __init__(self):
        self.settings = DirectorSettings()
        self.settings_lock = threading.RLock()
        self.cut_lock = threading.Lock()
        self.enabled_event = threading.Event()
        self.status = {
            "connected": False,
            "error": "Director aus",
            "active_input_title": "",
            "active_mode": "",
            "active_camera_name": "",
            "candidate_camera_name": "",
            "candidate_score": None,
            "last_switch_at": 0.0,
            "last_switch_camera": "",
            "switch_count": 0,
        }
        self.status_lock = threading.Lock()
        self.decision = DirectorDecisionEngine()
        self.decision_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

    def configure(self, settings):
        settings = DirectorSettings.model_validate(settings)
        with self.settings_lock:
            if settings == self.settings and (
                not settings.enabled or (self.thread is not None and self.thread.is_alive())
            ):
                return
        with self.cut_lock:
            with self.settings_lock:
                if settings == self.settings and (
                    not settings.enabled or (self.thread is not None and self.thread.is_alive())
                ):
                    return
                self.settings = settings.model_copy(deep=True)
                if settings.enabled:
                    self.enabled_event.set()
                else:
                    self.enabled_event.clear()
                if settings.enabled and (
                    self.thread is None or not self.thread.is_alive()
                ):
                    self.stop_event.clear()
                    self.thread = threading.Thread(target=self.run, daemon=True)
                    self.thread.start()
            if not settings.enabled:
                with self.decision_lock:
                    self.decision.reset()
                self.update_status(
                    connected=False,
                    error="Director aus",
                    active_input_title="",
                    active_mode="",
                    active_camera_name="",
                    candidate_camera_name="",
                    candidate_score=None,
                )
            else:
                self.update_status(enabled=True, error="vMix wird verbunden …")

    def is_enabled(self):
        return self.enabled_event.is_set() and vault_unlocked

    def get_settings(self):
        with self.settings_lock:
            return self.settings.model_copy(deep=True)

    def update_status(self, **changes):
        with self.status_lock:
            self.status.update(changes)

    def snapshot(self):
        with self.status_lock:
            status = self.status.copy()
        status.update(self.get_settings().model_dump())
        status["head_pose_sample_interval_ms"] = round(
            self.head_pose_sample_interval * 1000
        )
        return status

    def stop(self):
        self.stop_event.set()
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3)
        self.thread = None

    @staticmethod
    def score_camera(runtime, now):
        profile = runtime.get_profile()
        with runtime.state_lock:
            connected = runtime.state.connected
            width = runtime.state.width
            height = runtime.state.height
            detection_at = runtime.state.detection_last_at
            pose_at = runtime.state.head_pose_last_at
            frontalness = runtime.state.head_pose_score
            targets = [target.copy() for target in runtime.state.targets]
        if (
            not connected
            or width <= 0
            or height <= 0
            or not targets
            or now - detection_at > 1.5
            or now - pose_at > 1.0
            or frontalness < 0.1
        ):
            return None

        with runtime.follow_lock:
            selected_target_id = runtime.selected_target_id
        target = next(
            (item for item in targets if item["id"] == selected_target_id),
            None,
        )
        if target is None:
            target = max(targets, key=lambda item: item["w"] * item["h"])

        zone = profile.zone
        center_x = (target["x"] + target["w"] / 2) / width
        center_y = (target["y"] + target["h"] / 2) / height
        zone_center_x = (zone.left + zone.right) / 2
        zone_center_y = (zone.top + zone.bottom) / 2
        delta_x = (center_x - zone_center_x) / max((zone.right - zone.left) / 2, 0.05)
        delta_y = (center_y - zone_center_y) / max((zone.bottom - zone.top) / 2, 0.05)
        centeredness = max(0.0, 1.0 - min(1.0, (delta_x**2 + delta_y**2) ** 0.5 / 2**0.5))
        area = target["w"] * target["h"] / (width * height)
        ideal_area = {
            "full_body": 0.08,
            "upper_body": 0.18,
            "face": 0.035,
        }[profile.tracking_mode]
        framing = min(1.0, area / ideal_area)
        freshness = max(0.0, 1.0 - (now - pose_at))
        return (0.7 * frontalness + 0.2 * centeredness + 0.1 * framing) * freshness

    @staticmethod
    def mapping_for(active_input_key, profiles):
        for profile in profiles:
            if profile.vmix_fullscreen_input == active_input_key and active_input_key:
                return profile, "fullscreen"
            if profile.vmix_presentation_input == active_input_key and active_input_key:
                return profile, "presentation"
        return None, ""

    def run(self):
        while not self.stop_event.is_set():
            settings = self.get_settings()
            if not settings.enabled or not vault_unlocked:
                self.stop_event.wait(0.2)
                continue
            try:
                vmix_state = fetch_vmix_status(settings)
            except RuntimeError as exc:
                self.update_status(
                    connected=False,
                    error=str(exc),
                    active_input_title="",
                    active_mode="",
                    active_camera_name="",
                    candidate_camera_name="",
                    candidate_score=None,
                )
                self.stop_event.wait(0.5)
                continue

            profiles = camera_profiles()
            with camera_runtimes_lock:
                runtimes = tuple(camera_runtimes.values())
            active_profile, mode = self.mapping_for(
                vmix_state.active_input_key,
                profiles,
            )
            scores = {
                runtime.get_profile().id: score
                for runtime in runtimes
                if (score := self.score_camera(runtime, time.time())) is not None
            }
            input_keys = {item.key for item in vmix_state.inputs}
            with self.decision_lock:
                decision = self.decision.choose(
                    vmix_state.active_input_key,
                    profiles,
                    scores,
                    now=time.monotonic(),
                    dwell_ms=settings.switch_dwell_ms,
                    available_input_keys=input_keys,
                )
                candidate_id = (
                    self.decision.candidate[0]
                    if self.decision.candidate is not None
                    else None
                )
            names_by_id = {profile.id: profile.name for profile in profiles}
            self.update_status(
                enabled=True,
                connected=True,
                error=(
                    "Aktiver PGM-Input ist keiner Kamera zugeordnet"
                    if active_profile is None
                    else ""
                ),
                active_input_title=vmix_state.active_input_title,
                active_mode=mode,
                active_camera_name=active_profile.name if active_profile else "",
                candidate_camera_name=names_by_id.get(candidate_id, ""),
                candidate_score=scores.get(candidate_id),
            )
            if decision is not None:
                with self.cut_lock:
                    with self.settings_lock:
                        if (
                            self.stop_event.is_set()
                            or not self.settings.enabled
                            or self.settings != settings
                            or not vault_unlocked
                        ):
                            continue
                        cut_settings = self.settings.model_copy(deep=True)
                    try:
                        cut_vmix_input(cut_settings, decision.input_key)
                    except RuntimeError as exc:
                        self.update_status(error=str(exc))
                    else:
                        status = self.snapshot()
                        self.update_status(
                            last_switch_at=time.time(),
                            last_switch_camera=names_by_id.get(
                                decision.camera_id,
                                decision.camera_id,
                            ),
                            switch_count=status["switch_count"] + 1,
                        )
            self.stop_event.wait(0.1)


director_runtime = DirectorRuntime()


def sync_camera_runtimes():
    with camera_runtimes_sync_lock:
        settings = VaultSettings.model_validate(vault_data) if vault_unlocked else VaultSettings()
        director_runtime.configure(settings.director)
        desired = {profile.id: profile for profile in settings.cameras}
        to_stop = []
        to_start = []
        to_update = []
        with camera_runtimes_lock:
            for camera_id in tuple(camera_runtimes):
                if camera_id not in desired:
                    to_stop.append(camera_runtimes.pop(camera_id))
            for camera_id, profile in desired.items():
                runtime = camera_runtimes.get(camera_id)
                if runtime is None:
                    runtime = CameraRuntime(profile)
                    camera_runtimes[camera_id] = runtime
                    to_start.append(runtime)
                else:
                    to_update.append((runtime, profile))
        for runtime in to_start:
            runtime.start()
        for runtime in to_stop:
            runtime.stop()
        for runtime, profile in to_update:
            runtime.update_profile(profile)


def stop_camera_runtimes():
    with camera_runtimes_sync_lock:
        with camera_runtimes_lock:
            runtimes = tuple(camera_runtimes.values())
            camera_runtimes.clear()
        for runtime in runtimes:
            runtime.stop()


def get_camera_runtime(camera_id):
    with camera_runtimes_lock:
        runtime = camera_runtimes.get(camera_id)
    if runtime is None:
        raise HTTPException(status_code=404, detail="Kamera nicht gefunden")
    return runtime


def capture_loop():
    global capture, latest_frame
    reconnect_at = 0
    next_detection_at = 0
    previous_detection_at = 0

    while not stop_capture.is_set():
        if vault_unlocked and vault_data.get("cameras"):
            time.sleep(0.5)
            continue
        if not vault_unlocked:
            time.sleep(0.5)
            continue
        if not rtsp_url:
            time.sleep(0.5)
            continue

        if capture is None or not capture.isOpened():
            now = time.time()
            if now >= reconnect_at:
                with capture_lock:
                    capture = open_capture(rtsp_url)
                reconnect_at = now + 3
            time.sleep(0.1)
            continue

        ok, frame = capture.read()
        if not ok:
            update_state(
                connected=False,
                error="Stream interrupted",
                targets=[],
                people=0,
                detection_duration_ms=0,
                detection_cycle_ms=0,
                detection_last_at=0,
            )
            with detection_lock:
                target_tracks.clear()
            previous_detection_at = 0
            with capture_lock:
                capture.release()
                capture = None
            reconnect_at = time.time() + 2
            continue

        now = time.monotonic()
        if now >= next_detection_at:
            detection_started_at = time.monotonic()
            mode = tracking_mode
            selected_person_model_id = person_model_id
            try:
                boxes = detect_targets(frame, mode, selected_person_model_id)
            except Exception as exc:
                LOGGER.exception("Personenerkennung fehlgeschlagen")
                with detection_lock:
                    target_tracks.clear()
                update_state(targets=[], people=0, detection_error=str(exc))
                next_detection_at = time.monotonic() + 5
            else:
                detection_finished_at = time.monotonic()
                targets = assign_target_ids(boxes)
                record_detection(
                    len(boxes),
                    (detection_finished_at - detection_started_at) * 1000,
                    (detection_started_at - previous_detection_at) * 1000
                    if previous_detection_at
                    else 0,
                    targets,
                )
                update_state(detection_error="")
                previous_detection_at = detection_started_at
                next_detection_at = detection_finished_at + detection_interval_ms / 1000

        with state_lock:
            targets_to_draw = [target.copy() for target in state.targets]
        label = {
            "full_body": "Ganzkörper",
            "upper_body": "Oberkörper",
            "face": "Kopf",
        }[tracking_mode]
        with follow_lock:
            selected = selected_target_id
        for target in targets_to_draw:
            x, y, w, h = target["x"], target["y"], target["w"], target["h"]
            color = (0, 220, 255) if target["id"] == selected else (0, 255, 120)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            cv2.putText(
                frame,
                f"{label} #{target['id']}",
                (x, max(y - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            with frame_lock:
                latest_frame = encoded.tobytes()
            update_state(last_frame_at=time.time())

        time.sleep(0.01)


def ptz_keepalive_loop():
    while not stop_capture.is_set():
        if vault_unlocked and vault_data.get("cameras"):
            time.sleep(0.5)
            continue
        if vault_unlocked and onvif_host:
            try:
                camera = ptz_connect()
                media = camera.create_media_service()
                profiles = media.GetProfiles()
                if not profiles:
                    raise RuntimeError("Kamera hat keine Medienprofile")
                update_state(
                    ptz_connected=True,
                    ptz_error="",
                    ptz_last_check_at=time.time(),
                )
            except HTTPException as exc:
                update_state(
                    ptz_connected=False,
                    ptz_error=str(exc.detail),
                    ptz_last_check_at=time.time(),
                )
            except Exception as exc:
                update_state(
                    ptz_connected=False,
                    ptz_error=str(exc),
                    ptz_last_check_at=time.time(),
                )
        else:
            update_state(
                ptz_connected=False,
                ptz_error="Tresor gesperrt" if not vault_unlocked else "Nicht konfiguriert",
                ptz_last_check_at=time.time(),
            )
        time.sleep(10)


def auto_follow_loop():
    last_velocity = None
    last_command_at = 0
    last_evaluated_detection_at = 0
    lost_since = None
    preset_returned = False

    while not stop_capture.is_set():
        if vault_unlocked and vault_data.get("cameras"):
            time.sleep(0.5)
            continue
        with state_lock:
            enabled = state.follow_enabled
            connected = state.connected
            width, height = state.width, state.height
            targets = [target.copy() for target in state.targets]
            detection_at = state.detection_last_at
        with follow_lock:
            target_id = selected_target_id
            zone = follow_zone.copy()
            speed = follow_speed
            action = lost_target_action
            delay = lost_target_delay_seconds
            preset_token = fallback_preset_token

        if not enabled:
            last_velocity = None
            last_evaluated_detection_at = 0
            lost_since = None
            preset_returned = False
            time.sleep(0.2)
            continue

        if not connected or not onvif_host:
            if last_velocity is not None:
                try:
                    perform_auto_ptz(stop=True)
                except Exception:
                    LOGGER.exception("PTZ konnte bei Streamverlust nicht gestoppt werden")
                last_velocity = None
            update_state(follow_state="Wartet auf Kamera oder ONVIF")
            time.sleep(0.2)
            continue

        target = next((item for item in targets if item["id"] == target_id), None)
        if target is None:
            now = time.monotonic()
            lost_since = lost_since or now
            if last_velocity is not None:
                try:
                    perform_auto_ptz(stop=True)
                    last_velocity = None
                except Exception as exc:
                    LOGGER.exception("PTZ konnte nach Zielverlust nicht stoppen")
                    update_state(follow_error=str(exc))

            elapsed = now - lost_since
            if action == "preset" and preset_token and elapsed >= delay and not preset_returned:
                try:
                    if auto_goto_preset(preset_token):
                        preset_returned = True
                        update_state(follow_state="Ziel verloren · zurück zum Preset", follow_error="")
                except Exception as exc:
                    LOGGER.exception("Rückkehr zum ONVIF-Preset fehlgeschlagen")
                    update_state(follow_state="Preset-Rückkehr fehlgeschlagen", follow_error=str(exc))
            else:
                update_state(follow_state="Ziel verloren · halte Position")
            time.sleep(0.2)
            continue

        lost_since = None
        preset_returned = False
        if detection_at <= last_evaluated_detection_at:
            time.sleep(0.1)
            continue
        last_evaluated_detection_at = detection_at

        pan, tilt, zoom = follow_velocity(target, width, height, zone, speed)
        velocity = (pan, tilt, zoom)

        if velocity == (0, 0, 0) or time.monotonic() - last_command_at >= 0.35:
            try:
                if velocity == (0, 0, 0):
                    if last_velocity is not None:
                        if not perform_auto_ptz(stop=True):
                            last_velocity = None
                            continue
                    update_state(follow_state="Ziel im roten Bereich", follow_error="")
                else:
                    if not perform_auto_ptz(pan=pan, tilt=tilt, zoom=zoom):
                        last_velocity = None
                        continue
                    update_state(follow_state="Folgt dem ausgewählten Ziel", follow_error="")
                last_velocity = velocity
                last_command_at = time.monotonic()
            except Exception as exc:
                LOGGER.exception("Auto-Follow konnte PTZ nicht steuern")
                update_state(follow_enabled=False, follow_state="Auto-Follow gestoppt", follow_error=str(exc))
                last_velocity = None
        time.sleep(0.2)


@app.on_event("startup")
async def startup():
    capture_thread = threading.Thread(target=capture_loop, daemon=True)
    ptz_thread = threading.Thread(target=ptz_keepalive_loop, daemon=True)
    follow_thread = threading.Thread(target=auto_follow_loop, daemon=True)
    capture_thread.start()
    ptz_thread.start()
    follow_thread.start()


@app.on_event("shutdown")
async def shutdown():
    global capture
    try:
        stop_network_api()
    except HTTPException:
        LOGGER.exception("Netzwerk-API konnte beim Beenden nicht gestoppt werden")
    stop_capture.set()
    director_runtime.stop()
    stop_camera_runtimes()
    legacy_detector.close()
    if vault_unlocked and onvif_host:
        try:
            with motion_lock:
                perform_ptz(stop=True)
        except Exception:
            LOGGER.exception("PTZ konnte beim Beenden nicht gestoppt werden")
    with capture_lock:
        if capture is not None:
            capture.release()
            capture = None


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(resource_path("static/index.html"))


@app.get("/api/status")
async def get_status():
    with state_lock:
        snapshot = vars(state).copy()
    with follow_lock:
        selected = selected_target_id
        zone = follow_zone.copy()
        speed = follow_speed
        action = lost_target_action
        delay = lost_target_delay_seconds
        preset = fallback_preset_token
    return {
        **snapshot,
        "vault_unlocked": vault_unlocked,
        "rtsp_configured": vault_unlocked and bool(rtsp_url),
        "onvif_configured": vault_unlocked and bool(onvif_host),
        "tracking_mode": tracking_mode,
        "detection_interval_ms": detection_interval_ms,
        "person_model_id": person_model_id,
        "zone": zone,
        "follow_speed": speed,
        "lost_target_action": action,
        "lost_target_delay_seconds": delay,
        "fallback_preset_token": preset,
        "selected_target_id": selected,
    }


@app.post("/api/config")
async def set_config(config: CameraConfig):
    global ptz_cache, ptz_cache_key, target_tracks, next_target_id, capture, selected_target_id
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")

    with state_lock:
        was_following = state.follow_enabled
        state.follow_enabled = False
        state.follow_state = "Aus"
    if was_following:
        with motion_lock:
            perform_ptz(stop=True)

    settings = vault_data.copy()
    if config.rtsp_url.strip():
        settings["rtsp_url"] = config.rtsp_url.strip()
    if config.onvif_host.strip():
        settings["onvif_host"] = config.onvif_host.strip()
    settings["onvif_port"] = config.onvif_port
    if config.onvif_username.strip():
        settings["onvif_username"] = config.onvif_username.strip()
    if config.onvif_password:
        settings["onvif_password"] = config.onvif_password
    settings["tracking_mode"] = config.tracking_mode
    settings["detection_interval_ms"] = config.detection_interval_ms
    settings["person_model_id"] = config.person_model_id
    apply_vault_settings(persist_vault_settings(settings))

    with ptz_cache_lock:
        ptz_cache = None
        ptz_cache_key = None
    with follow_lock:
        selected_target_id = None
    with detection_lock:
        target_tracks = []
        next_target_id = 1

    with capture_lock:
        if capture is not None:
            capture.release()
            capture = None
    update_state(
        people=0,
        error="",
        detection_duration_ms=0,
        detection_cycle_ms=0,
        detection_runs=0,
        detection_last_at=0,
        detection_error="",
        targets=[],
        ptz_connected=False,
        ptz_error="Verbindung wird geprüft",
        ptz_last_check_at=0,
    )
    return {"ok": True}


def create_ptz_connection(profile, transport=None):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    if not profile.onvif_host:
        raise HTTPException(status_code=400, detail="ONVIF is not configured")
    try:
        from onvif import ONVIFCamera
        from zeep.transports import Transport
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="ONVIF support is not installed",
        ) from exc

    host = profile.onvif_host.replace("http://", "").replace("https://", "").rstrip("/")
    options = {}
    if getattr(sys, "frozen", False):
        options["wsdl_dir"] = str(resource_path("wsdl"))
    options["transport"] = transport if transport is not None else Transport(
        timeout=2, operation_timeout=2
    )
    return ONVIFCamera(
        host, profile.onvif_port, profile.onvif_username, profile.onvif_password, **options
    )


def ptz_connect():
    return create_ptz_connection(
        CameraProfile(
            id="legacy",
            name="Legacy",
            onvif_host=onvif_host,
            onvif_port=onvif_port,
            onvif_username=onvif_username,
            onvif_password=onvif_password,
        )
    )


def ptz_context():
    global ptz_cache, ptz_cache_key
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    config_key = (onvif_host, onvif_port, onvif_username, onvif_password)
    with ptz_cache_lock:
        if ptz_cache is not None and ptz_cache_key == config_key:
            return ptz_cache
        camera = ptz_connect()
        media = camera.create_media_service()
        profiles = media.GetProfiles()
        if not profiles:
            raise RuntimeError("Kamera hat keine Medienprofile")
        context = (camera, camera.create_ptz_service(), profiles[0].token)
        ptz_cache = context
        ptz_cache_key = config_key
        return context


def invalidate_ptz_context():
    global ptz_cache, ptz_cache_key
    with ptz_cache_lock:
        ptz_cache = None
        ptz_cache_key = None


def perform_ptz(pan=0, tilt=0, zoom=0, stop=False):
    _, ptz, profile_token = ptz_context()
    try:
        if stop:
            request = ptz.create_type("Stop")
            request.ProfileToken = profile_token
            request.PanTilt = True
            request.Zoom = True
            ptz.Stop(request)
            return

        request = ptz.create_type("ContinuousMove")
        request.ProfileToken = profile_token
        request.Velocity = {
            "PanTilt": {
                "x": max(-1.0, min(1.0, pan)),
                "y": max(-1.0, min(1.0, tilt)),
            },
            "Zoom": {"x": max(-1.0, min(1.0, zoom))},
        }
        request.Timeout = "PT1S"
        ptz.ContinuousMove(request)
    except Exception:
        invalidate_ptz_context()
        raise


def goto_preset(token):
    _, ptz, profile_token = ptz_context()
    request = ptz.create_type("GotoPreset")
    request.ProfileToken = profile_token
    request.PresetToken = token
    ptz.GotoPreset(request)


def perform_auto_ptz(pan=0, tilt=0, zoom=0, stop=False):
    with motion_lock:
        with state_lock:
            if not state.follow_enabled:
                return False
        perform_ptz(pan=pan, tilt=tilt, zoom=zoom, stop=stop)
        return True


def auto_goto_preset(token):
    with motion_lock:
        with state_lock:
            if not state.follow_enabled:
                return False
        goto_preset(token)
        return True


@app.get("/api/ptz/presets")
async def list_ptz_presets():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    try:
        with motion_lock:
            _, ptz, profile_token = ptz_context()
            request = ptz.create_type("GetPresets")
            request.ProfileToken = profile_token
            return [
                {"token": preset.token, "name": preset.Name or preset.token}
                for preset in ptz.GetPresets(request)
            ]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Presets konnten nicht geladen werden: {exc}") from exc


@app.post("/api/ptz/presets/goto")
async def move_to_preset(request: PresetRequest):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    try:
        update_state(follow_enabled=False, follow_state="Manuell · Preset-Fahrt", follow_error="")
        with motion_lock:
            goto_preset(request.token)
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Preset-Fahrt fehlgeschlagen: {exc}") from exc


@app.post("/api/ptz/presets/save")
async def save_ptz_preset(request: SavePresetRequest):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    try:
        update_state(follow_enabled=False, follow_state="Manuell · Preset speichern", follow_error="")
        with motion_lock:
            perform_ptz(stop=True)
            _, ptz, profile_token = ptz_context()
            preset_request = ptz.create_type("SetPreset")
            preset_request.ProfileToken = profile_token
            preset_request.PresetName = request.name.strip()
            token = ptz.SetPreset(preset_request)
        return {"ok": True, "token": token}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Preset konnte nicht gespeichert werden: {exc}") from exc


@app.post("/api/ptz")
async def move_ptz(command: PTZCommand):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    update_state(follow_enabled=False, follow_state="Manuell", follow_error="")
    try:
        with motion_lock:
            perform_ptz(command.pan, command.tilt, command.zoom, command.stop)
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"PTZ-Steuerung fehlgeschlagen: {exc}") from exc


@app.post("/api/follow/target")
async def select_follow_target(selection: TargetSelection):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    with state_lock:
        targets = state.targets
        connected = state.connected
    if selection.target_id is not None and not any(
        target["id"] == selection.target_id for target in targets
    ):
        raise HTTPException(status_code=404, detail="Dieses Ziel ist nicht mehr im Bild")
    if not connected:
        raise HTTPException(status_code=409, detail="RTSP-Stream ist nicht verbunden")
    was_following = state.follow_enabled
    update_state(follow_enabled=False)
    if was_following:
        with motion_lock:
            perform_ptz(stop=True)
    global selected_target_id
    with follow_lock:
        selected_target_id = selection.target_id
    update_state(
        follow_enabled=False,
        follow_state="Ziel ausgewählt" if selection.target_id is not None else "Kein Ziel ausgewählt",
        follow_error="",
    )
    return {"ok": True, "selected_target_id": selection.target_id}


@app.post("/api/follow/config")
async def configure_follow(settings: FollowSettings):
    global follow_zone, follow_speed, lost_target_action
    global lost_target_delay_seconds, fallback_preset_token
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    saved_settings = vault_data.copy()
    saved_settings.update(
        zone=settings.zone.model_dump(),
        follow_speed=settings.speed,
        lost_target_action=settings.lost_target_action,
        lost_target_delay_seconds=settings.lost_target_delay_seconds,
        preset_token=settings.preset_token,
    )
    persist_vault_settings(saved_settings)
    with follow_lock:
        follow_zone = settings.zone.model_dump()
        follow_speed = settings.speed
        lost_target_action = settings.lost_target_action
        lost_target_delay_seconds = settings.lost_target_delay_seconds
        fallback_preset_token = settings.preset_token
    return {"ok": True}


@app.post("/api/follow")
async def toggle_follow(toggle: FollowToggle):
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    if toggle.enabled:
        with state_lock:
            connected = state.connected
            targets = state.targets
        with follow_lock:
            target_id = selected_target_id
            action = lost_target_action
            preset = fallback_preset_token
        if not connected:
            raise HTTPException(status_code=409, detail="Zuerst den RTSP-Stream verbinden")
        if not onvif_host:
            raise HTTPException(status_code=409, detail="ONVIF/PTZ ist nicht konfiguriert")
        if target_id is None:
            raise HTTPException(status_code=409, detail="Bitte zuerst eine Person im Bild anklicken")
        if not any(target["id"] == target_id for target in targets):
            raise HTTPException(status_code=409, detail="Ausgewähltes Ziel ist nicht im Bild")
        if action == "preset" and not preset:
            raise HTTPException(status_code=409, detail="Bitte ein Rückkehr-Preset auswählen")
        try:
            ptz_context()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"ONVIF-Verbindung fehlgeschlagen: {exc}") from exc
    elif state.follow_enabled:
        update_state(follow_enabled=False)
        with motion_lock:
            perform_ptz(stop=True)
    update_state(
        follow_enabled=toggle.enabled,
        follow_state="Folgt dem ausgewählten Ziel" if toggle.enabled else "Pausiert",
        follow_error="",
    )
    return {"ok": True, "enabled": toggle.enabled}


@app.get("/stream")
async def video_stream():
    async def generate():
        boundary = b"--frame\r\n"
        while True:
            with frame_lock:
                frame = latest_frame
            if frame:
                yield (
                    boundary
                    + b"Content-Type: image/jpeg\r\n"
                    + b"Content-Length: "
                    + str(len(frame)).encode()
                    + b"\r\n\r\n"
                    + frame
                    + b"\r\n"
                )
            await asyncio.sleep(0.06)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


remote_api_lifecycle_lock = threading.RLock()
remote_api_server = RemoteApiServer(sys.modules[__name__])


def stop_network_api():
    try:
        remote_api_server.stop()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/network/status")
def network_api_status():
    if not vault_unlocked:
        raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
    return remote_api_server.status()


@app.post("/api/network/start")
def start_network_api(request: NetworkApiStart):
    with remote_api_lifecycle_lock:
        with vault_lock:
            if not vault_unlocked:
                raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
            key = VaultSettings.model_validate(vault_data).network_api_key
            if not key:
                key = secrets.token_urlsafe(32)
                persist_vault_settings({**vault_data, "network_api_key": key})
            try:
                result = remote_api_server.start(request.port, key)
            except (OSError, RuntimeError) as exc:
                raise HTTPException(status_code=503, detail=f"Netzwerk-API: {exc}") from exc
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.post("/api/network/rotate-key")
def rotate_network_api_key():
    with remote_api_lifecycle_lock:
        with vault_lock:
            if not vault_unlocked:
                raise HTTPException(status_code=423, detail="Tresor zuerst entsperren")
            if not remote_api_server.status()["running"]:
                raise HTTPException(status_code=409, detail="Netzwerk-API ist nicht gestartet")
            key = secrets.token_urlsafe(32)
            persist_vault_settings({**vault_data, "network_api_key": key})
            try:
                remote_api_server.replace_key(key)
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse({"key": key}, headers={"Cache-Control": "no-store"})


@app.post("/api/network/stop")
def stop_network_api_endpoint():
    with remote_api_lifecycle_lock:
        stop_network_api()
    return {"running": False}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=PORT)
