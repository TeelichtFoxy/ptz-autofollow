import ipaddress
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from pydantic import BaseModel, Field, field_validator


class DirectorSettings(BaseModel):
    enabled: bool = False
    vmix_host: str = "127.0.0.1"
    vmix_port: int = Field(default=8088, ge=1, le=65535)
    switch_dwell_ms: int = Field(default=500, ge=50, le=5000)

    @field_validator("vmix_host")
    @classmethod
    def validate_vmix_host(cls, value):
        host = value.strip().strip("[]")
        if not host or len(host) > 253:
            raise ValueError("vMix-Host muss ein Hostname oder eine IP-Adresse sein")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            if not all(
                re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
                for label in host.rstrip(".").split(".")
            ):
                raise ValueError("vMix-Host muss ein Hostname oder eine IP-Adresse sein")
        return host


@dataclass(frozen=True)
class VmixInput:
    key: str
    number: int
    title: str


@dataclass(frozen=True)
class VmixState:
    inputs: tuple[VmixInput, ...]
    active_input_key: str | None
    active_input_title: str


@dataclass(frozen=True)
class CutDecision:
    camera_id: str
    input_key: str
    mode: str
    score: float


def parse_vmix_status(payload):
    root = ET.fromstring(payload)
    if root.tag != "vmix":
        raise ValueError("vMix lieferte keinen gültigen Status")
    inputs_element = root.find("inputs")
    if inputs_element is None:
        raise ValueError("vMix-Status enthält keine Inputs")

    inputs = []
    active_number = root.findtext("active")
    active_input = None
    for element in inputs_element.findall("input"):
        number = element.get("number")
        key = element.get("key") or number
        if not number or not key:
            continue
        try:
            input_number = int(number)
        except ValueError:
            continue
        item = VmixInput(
            key=key,
            number=input_number,
            title=element.get("title") or (element.text or "").strip(),
        )
        inputs.append(item)
        if number == active_number:
            active_input = item

    return VmixState(
        inputs=tuple(inputs),
        active_input_key=active_input.key if active_input else None,
        active_input_title=active_input.title if active_input else "",
    )


def _vmix_base_url(settings):
    host = settings.vmix_host
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{settings.vmix_port}/api/"


def fetch_vmix_status(settings, timeout=1.5):
    request = urllib.request.Request(
        _vmix_base_url(settings),
        headers={"Accept": "application/xml"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read(2_000_001)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"vMix-Verbindung fehlgeschlagen: {exc}") from exc
    if len(payload) > 2_000_000:
        raise RuntimeError("vMix-Status ist unerwartet groß")
    try:
        return parse_vmix_status(payload)
    except (ET.ParseError, ValueError) as exc:
        raise RuntimeError(f"vMix-Status konnte nicht gelesen werden: {exc}") from exc


def cut_vmix_input(settings, input_key, timeout=1.5):
    if not input_key or len(input_key) > 128:
        raise ValueError("Ungültige vMix-Input-ID")
    query = urllib.parse.urlencode(
        {"Function": "CutDirect", "Input": input_key}
    )
    request = urllib.request.Request(f"{_vmix_base_url(settings)}?{query}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read(1024)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"vMix-Schnitt fehlgeschlagen: {exc}") from exc


def face_frontalness(face):
    if len(face) < 15:
        return 0.0
    eye_one_x, eye_one_y = float(face[4]), float(face[5])
    eye_two_x, eye_two_y = float(face[6]), float(face[7])
    nose_x, nose_y = float(face[8]), float(face[9])
    confidence = max(0.0, min(1.0, float(face[14])))
    eye_distance = ((eye_one_x - eye_two_x) ** 2 + (eye_one_y - eye_two_y) ** 2) ** 0.5
    if eye_distance < 1:
        return 0.0

    eye_mid_x = (eye_one_x + eye_two_x) / 2
    horizontal_offset = abs(nose_x - eye_mid_x) / eye_distance
    alignment = max(0.0, min(1.0, 1.0 - 2.0 * horizontal_offset))
    eye_one_distance = ((nose_x - eye_one_x) ** 2 + (nose_y - eye_one_y) ** 2) ** 0.5
    eye_two_distance = ((nose_x - eye_two_x) ** 2 + (nose_y - eye_two_y) ** 2) ** 0.5
    symmetry = min(eye_one_distance, eye_two_distance) / max(
        eye_one_distance, eye_two_distance, 1.0
    )
    return confidence * (alignment + symmetry) / 2


class DirectorDecisionEngine:
    score_margin = 0.05
    pending_timeout_seconds = 2.0

    def __init__(self):
        self.candidate = None
        self.candidate_since = 0.0
        self.pending_input_key = None
        self.pending_since = 0.0

    def reset(self):
        self.candidate = None
        self.candidate_since = 0.0
        self.pending_input_key = None
        self.pending_since = 0.0

    def choose(
        self,
        active_input_key,
        profiles,
        scores,
        now=None,
        dwell_ms=500,
        available_input_keys=None,
    ):
        now = time.monotonic() if now is None else now
        available_input_keys = (
            None if available_input_keys is None else set(available_input_keys)
        )
        input_mapping = {}
        for profile in profiles:
            if profile.vmix_fullscreen_input:
                input_mapping[profile.vmix_fullscreen_input] = (profile.id, "fullscreen")
            if profile.vmix_presentation_input:
                input_mapping[profile.vmix_presentation_input] = (
                    profile.id,
                    "presentation",
                )

        active = input_mapping.get(active_input_key)
        if active is None:
            self.candidate = None
            return None
        active_camera_id, mode = active

        if self.pending_input_key:
            if active_input_key == self.pending_input_key:
                self.pending_input_key = None
            elif now - self.pending_since < self.pending_timeout_seconds:
                return None
            else:
                self.pending_input_key = None

        eligible = []
        for profile in profiles:
            input_key = (
                profile.vmix_fullscreen_input
                if mode == "fullscreen"
                else profile.vmix_presentation_input
            )
            score = scores.get(profile.id)
            if (
                input_key
                and score is not None
                and (
                    available_input_keys is None
                    or input_key in available_input_keys
                )
            ):
                eligible.append((float(score), profile.id, input_key))
        if not eligible:
            self.candidate = None
            return None

        best_score, best_camera_id, best_input_key = max(
            eligible,
            key=lambda item: (
                item[0],
                item[1] == active_camera_id,
            ),
        )
        active_score = scores.get(active_camera_id)
        if (
            best_camera_id == active_camera_id
            or (
                active_score is not None
                and best_score < float(active_score) + self.score_margin
            )
        ):
            self.candidate = None
            return None

        candidate = (best_camera_id, mode)
        if self.candidate != candidate:
            self.candidate = candidate
            self.candidate_since = now
            return None
        if (now - self.candidate_since) * 1000 < dwell_ms:
            return None

        self.candidate = None
        self.pending_input_key = best_input_key
        self.pending_since = now
        return CutDecision(best_camera_id, best_input_key, mode, best_score)
