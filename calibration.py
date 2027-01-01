"""Image and motion analysis used by camera calibration."""

import math
import logging
import threading
import time

import cv2
import numpy as np


class CalibrationError(ValueError):
    pass


LOGGER = logging.getLogger("uvicorn.error")


def gray_frame(frame):
    if frame is None or frame.ndim not in (2, 3):
        raise CalibrationError("Kein gültiges Kamerabild vorhanden")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    scale = min(1.0, 640 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray


def image_features(frame):
    gray = gray_frame(frame)
    points = cv2.goodFeaturesToTrack(gray, 200, 0.01, 8)
    if points is None or len(points) < 15:
        raise CalibrationError("Zu wenige feste Bildpunkte; Kamera auf eine detailreiche Szene richten")
    return gray, points


def scene_motion(reference, points, frame):
    current = gray_frame(frame)
    if current.shape != reference.shape:
        raise CalibrationError("Die Videoauflösung hat sich während der Messung geändert")
    moved, status, _ = cv2.calcOpticalFlowPyrLK(reference, current, points, None)
    if moved is None or status is None:
        raise CalibrationError("Bildpunkte konnten nicht verfolgt werden")
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(current, reference, moved, None)
    if back is None or back_status is None:
        raise CalibrationError("Bildpunkte konnten nicht zurückverfolgt werden")
    valid = (
        (status.reshape(-1) != 0)
        & (back_status.reshape(-1) != 0)
        & (np.linalg.norm(back.reshape(-1, 2) - points.reshape(-1, 2), axis=1) < 1.5)
    )
    source = points.reshape(-1, 2)[valid]
    target = moved.reshape(-1, 2)[valid]
    if len(source) < 12:
        raise CalibrationError("Zu wenige zuverlässige Bildpunkte")
    transform, inliers = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.0
    )
    if transform is None or inliers is None:
        raise CalibrationError("Kamerabewegung konnte nicht bestimmt werden")
    count = int(inliers.sum())
    if count < 10 or count / len(points) < 0.25 or count / len(source) < 0.7:
        raise CalibrationError("Bildpunkte sind verdeckt oder bewegen sich uneinheitlich")
    a, b = float(transform[0, 0]), float(transform[1, 0])
    scale = math.hypot(a, b)
    center = np.array([reference.shape[1] / 2, reference.shape[0] / 2, 1.0])
    displacement = transform @ center - center[:2]
    return float(displacement[0]), float(displacement[1]), scale


def pulse_measurement(samples, started_at, axis, check=None):
    if len(samples) < 8:
        raise CalibrationError("Zu wenige Videobilder während der Messung")
    reference, points = image_features(samples[0][1])
    observations = []
    failures = 0
    for received_at, frame in samples[1:]:
        if check is not None:
            check()
        if received_at <= started_at:
            continue
        try:
            x, y, scale = scene_motion(reference, points, frame)
        except CalibrationError:
            failures += 1
            continue
        if axis == "pan":
            value = x / reference.shape[1]
        elif axis == "tilt":
            value = y / reference.shape[0]
        else:
            value = math.log(scale)
        observations.append((received_at, value))
    if len(observations) < 6 or failures > len(observations):
        raise CalibrationError("Bildpunkte waren während der Messung zu oft verdeckt")
    threshold = 0.004 if axis == "zoom" else 0.003
    onset = None
    for first, second in zip(observations, observations[1:]):
        if abs(first[1]) >= threshold and first[1] * second[1] > 0 and abs(second[1]) >= threshold:
            onset = first[0] - started_at
            break
    if onset is None:
        raise CalibrationError(
            "Keine zuverlässige Bewegung erkannt; Bildpunkte und Zoomposition prüfen"
        )
    recent = [(stamp, value) for stamp, value in observations if stamp >= observations[-1][0] - 0.5]
    if len(recent) < 3:
        raise CalibrationError("Zu wenige aktuelle Videobilder nach dem Impuls")
    final = float(np.median([value for _, value in recent]))
    if abs(final) < threshold:
        raise CalibrationError("Die Bewegung war zu klein oder das Bild nicht stabil")
    if max(abs(value - final) for _, value in recent) > threshold:
        raise CalibrationError("Das Kamerabild bewegt sich nach dem Impuls weiterhin")
    intervals = np.diff([item[0] for item in observations])
    return {
        "latency": max(0.0, onset),
        "displacement": abs(final),
        "frame_interval": float(np.percentile(intervals, 90)),
    }


def recommend_settings(pan_results, tilt_results, zoom_result, person_speeds, previous_speed):
    if len(pan_results) != 2 or len(tilt_results) != 2 or not person_speeds:
        raise CalibrationError("Für einen Vorschlag fehlen Messwerte")
    axes = [*pan_results, *tilt_results]
    pan_latency = max(result["latency"] for result in axes)
    if any(result["displacement"] <= 0 or result["duration"] <= 0 for result in axes):
        raise CalibrationError("Die gemessene Kamerabewegung ist zu klein")
    if zoom_result["displacement"] <= 0 or zoom_result["duration"] <= 0:
        raise CalibrationError("Die gemessene Zoombewegung ist zu klein")
    person_x = float(np.percentile([speed[0] for speed in person_speeds], 80))
    person_y = float(np.percentile([speed[1] for speed in person_speeds], 80))
    person_speed = math.hypot(person_x, person_y)
    warnings = []
    if max(result["latency"] for result in axes) - min(result["latency"] for result in axes) > 0.25:
        warnings.append("Die gemessene Reaktionszeit schwankt; Messung wiederholen.")
    if max(result["frame_interval"] for result in [*axes, zoom_result]) > 0.25:
        warnings.append("Die Videobildabstände schwanken stark; Netzwerk und Stream prüfen.")
    if person_speed < 0.005:
        follow_speed = previous_speed
        warnings.append("Kaum Personenbewegung erkannt; bisherige Follow-Geschwindigkeit beibehalten.")
    else:
        pan_rate = min(result["displacement"] / result["duration"] for result in pan_results)
        tilt_rate = min(result["displacement"] / result["duration"] for result in tilt_results)
        estimated = 0.15 * 1.5 * max(person_x / pan_rate, person_y / tilt_rate)
        if estimated > 1:
            warnings.append("Die Kamera könnte für die gemessene Bewegung zu langsam sein.")
        follow_speed = min(1.0, max(0.01, estimated))
    pan_pause = max(100, min(5000, round(1000 * (pan_latency + max(
        result["frame_interval"] for result in axes
    )))))
    zoom_pause = max(0, min(5000, round(1000 * (
        zoom_result["latency"] + zoom_result["frame_interval"]
    ))))
    return {
        "follow_speed": round(follow_speed, 3),
        "pan_pulse_ms": max(80, min(1000, round(
            1000 * 0.05 / max(result["displacement"] / result["duration"] for result in axes)
        ))),
        "pan_pause_ms": pan_pause,
        "zoom_speed": 0.15,
        "zoom_pulse_ms": max(50, min(2000, round(
            1000 * zoom_result["duration"] * math.log(1.03) / zoom_result["displacement"]
        ))),
        "zoom_pause_ms": zoom_pause,
        "warnings": warnings,
        "pan_latency_ms": round(pan_latency * 1000),
        "zoom_latency_ms": round(zoom_result["latency"] * 1000),
        "person_speed_percent_per_second": round(person_speed * 100, 1),
    }


class CameraCalibration:
    PULSE_SECONDS = 0.2
    OBSERVATION_SECONDS = 20

    def __init__(self, runtime):
        self.runtime = runtime
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.thread = None
        self.phase = "idle"
        self.message = ""
        self.preset_token = None
        self.results = None
        self.pan_results = None
        self.tilt_results = None
        self.zoom_result = None

    def snapshot(self):
        with self.lock:
            return {
                "phase": self.phase, "message": self.message,
                "results": self.results.copy() if self.results else None,
            }

    def active(self):
        with self.lock:
            return self.phase in {"measuring", "awaiting_person", "observing", "ready"}

    def _set(self, phase, message, results=None):
        with self.lock:
            if self.cancel_event.is_set() and phase in {"measuring", "awaiting_person", "observing", "ready"}:
                self.phase, self.message, self.results = "cancelled", "Kalibrierung abgebrochen", None
            else:
                self.phase, self.message, self.results = phase, message, results

    def begin_apply(self):
        with self.lock:
            if self.phase != "ready" or self.results is None:
                raise CalibrationError("Keine abgeschlossene Kalibrierung vorhanden")
            self.phase = "applying"
            return self.results.copy()

    def finish_apply(self, success):
        with self.lock:
            self.phase = "applied" if success else "ready"
            self.message = "Kalibrierung gespeichert" if success else "Speichern fehlgeschlagen; erneut versuchen"

    def _check(self):
        if self.cancel_event.is_set() or self.runtime.stop_event.is_set():
            raise CalibrationError("Kalibrierung abgebrochen")

    def start(self):
        with self.lock:
            if self.phase in {"measuring", "awaiting_person", "observing", "ready"}:
                raise CalibrationError("Kalibrierung läuft bereits")
            self.cancel_event.clear()
            self.phase = "measuring"
            self.message = "Kamera wird vermessen"
            self.results = None
            self.thread = threading.Thread(target=self._measure, daemon=True)
            self.thread.start()

    def cancel(self):
        self.cancel_event.set()
        with self.lock:
            if self.phase in {"awaiting_person", "ready"}:
                self.phase = "cancelled"
                self.message = "Kalibrierung abgebrochen"
                self.results = None

    def wait(self, timeout=5):
        thread = self.thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def _frame(self):
        self._check()
        frame, received, _, _ = self.runtime.get_native_preview()
        with self.runtime.state_lock:
            connected = self.runtime.state.connected
        if not connected or frame is None or received <= 0 or time.monotonic() - received > 1:
            raise CalibrationError("Kein aktuelles Videobild verfügbar")
        return received, frame

    def _pulse(self, axis, direction):
        received, frame = self._frame()
        reference, points = image_features(frame)
        stable_count = 0
        deadline = time.monotonic() + 0.4
        while time.monotonic() < deadline:
            if self.cancel_event.wait(0.05):
                self._check()
            stamp, current = self._frame()
            if stamp <= received:
                continue
            x, y, scale = scene_motion(reference, points, current)
            if math.hypot(x, y) / reference.shape[1] > 0.003 or abs(math.log(scale)) > 0.003:
                raise CalibrationError("Das Bild bewegt sich bereits vor dem Test; Kamera und Hintergrund ruhig halten")
            received, frame = stamp, gray_frame(current)
            stable_count += 1
        if stable_count < 2:
            raise CalibrationError("Zu wenige aktuelle Videobilder vor dem Test")
        samples = [(received, frame.copy())]
        collecting = threading.Event()
        collector_failed = threading.Event()
        collector_error = []

        def collect():
            last = received
            try:
                while not collecting.wait(0.03):
                    stamp, current = self._frame()
                    if stamp > last:
                        samples.append((stamp, gray_frame(current).copy()))
                        last = stamp
            except Exception as exc:
                if not self.cancel_event.is_set() and not self.runtime.stop_event.is_set():
                    LOGGER.exception("Video während der Kalibrierung nicht verfügbar")
                collector_error.append(exc)
                collector_failed.set()

        collector = threading.Thread(target=collect, daemon=True)
        collector.start()
        try:
            with self.runtime.motion_lock:
                self._check()
                started = time.monotonic()
                try:
                    self.runtime._perform_ptz_locked(
                        pan=direction * 0.15 if axis == "pan" else 0,
                        tilt=direction * 0.15 if axis == "tilt" else 0,
                        zoom=direction * 0.15 if axis == "zoom" else 0,
                    )
                    pulse_deadline = time.monotonic() + self.PULSE_SECONDS
                    while time.monotonic() < pulse_deadline:
                        if collector_failed.is_set() or self.cancel_event.wait(
                            min(0.02, max(0.0, pulse_deadline - time.monotonic()))
                        ):
                            break
                finally:
                    duration = time.monotonic() - started
                    try:
                        self.runtime._perform_ptz_locked(stop=True)
                    except Exception as exc:
                        raise CalibrationError(
                            f"PTZ-Stopp fehlgeschlagen: {exc}; Kamera sofort prüfen"
                        ) from exc
            if duration > 0.7:
                raise CalibrationError("PTZ-Befehl dauerte zu lange für eine zuverlässige Messung")
            self._check()
            if collector_error:
                raise CalibrationError(f"Videomessung fehlgeschlagen: {collector_error[0]}") from collector_error[0]
            if self.cancel_event.wait(3.0):
                self._check()
        finally:
            collecting.set()
            collector.join(timeout=2)
        if collector.is_alive():
            raise CalibrationError("Bildsammlung konnte nicht beendet werden")
        if collector_error:
            raise collector_error[0]
        result = pulse_measurement(samples, started, axis, self._check)
        result["duration"] = duration
        return result

    def _measure(self):
        try:
            self._check()
            with self.runtime.motion_lock:
                self._check()
                try:
                    self.runtime._perform_ptz_locked(stop=True)
                except Exception as exc:
                    raise CalibrationError(f"PTZ-Stopp vor der Messung fehlgeschlagen: {exc}") from exc
            if self.cancel_event.wait(1):
                self._check()
            self.preset_token = self.runtime.save_calibration_preset(self.cancel_event)
            if not self.preset_token:
                raise CalibrationError("Die Kamera hat kein Preset-Token zurückgegeben")
            self._set("measuring", "Schwenk nach rechts wird gemessen")
            first = self._pulse("pan", 1)
            self._set("measuring", "Schwenk nach links wird gemessen")
            second = self._pulse("pan", -1)
            self._set("measuring", "Neigen nach oben wird gemessen")
            up = self._pulse("tilt", 1)
            self._set("measuring", "Neigen nach unten wird gemessen")
            down = self._pulse("tilt", -1)
            self._set("measuring", "Herauszoomen wird gemessen")
            zoom = self._pulse("zoom", -1)
            self._check()
            with self.runtime.motion_lock:
                self._check()
                try:
                    self.runtime._goto_preset_locked(self.preset_token)
                except Exception as exc:
                    try:
                        self.runtime._perform_ptz_locked(stop=True)
                    except Exception as stop_exc:
                        raise CalibrationError(
                            f"Preset-Rückkehr und PTZ-Stopp fehlgeschlagen: {stop_exc}; Kamera sofort prüfen"
                        ) from exc
                    raise CalibrationError(f"Preset-Rückkehr fehlgeschlagen: {exc}") from exc
            self.pan_results, self.tilt_results, self.zoom_result = [first, second], [up, down], zoom
            self._set(
                "awaiting_person",
                "Rückkehr zum Preset abwarten, Person im Bild auswählen und Personenmessung starten.",
            )
        except Exception as exc:
            cancelled = self.cancel_event.is_set() or self.runtime.stop_event.is_set()
            if cancelled:
                LOGGER.info("Kamerakalibrierung abgebrochen")
            else:
                LOGGER.exception("Kamerakalibrierung fehlgeschlagen")
            self._set("cancelled" if cancelled else "error", str(exc))

    def observe(self, target_id):
        with self.lock:
            if self.phase != "awaiting_person":
                raise CalibrationError("Kameramessung ist noch nicht abgeschlossen")
            if target_id is None:
                raise CalibrationError("Bitte zuerst eine Person im Bild auswählen")
            if self.runtime.get_profile().detection_interval_ms > 2000:
                raise CalibrationError("Erkennungsintervall für die Personenmessung auf höchstens 2000 ms stellen")
            self.phase = "observing"
            self.message = "Person soll sich 20 Sekunden lang wie üblich bewegen"
            self.thread = threading.Thread(target=self._observe, args=(target_id,), daemon=True)
            self.thread.start()

    def _observe(self, target_id):
        speeds = []
        previous = None
        last_seen = time.monotonic()
        deadline = last_seen + self.OBSERVATION_SECONDS
        max_gap = max(2.5, 2 * self.runtime.get_profile().detection_interval_ms / 1000)
        stale_limit = max(3.0, max_gap + 0.5)
        try:
            while time.monotonic() < deadline:
                self._check()
                with self.runtime.state_lock:
                    state = self.runtime.state
                    if not state.connected or state.detection_error:
                        raise CalibrationError("Stream oder Personenerkennung ist nicht verfügbar")
                    width, height = state.width, state.height
                    frame_at = state.detection_frame_received_at
                    target = next((item.copy() for item in state.targets if item["id"] == target_id), None)
                if target and width > 0 and height > 0 and frame_at > 0:
                    if time.monotonic() - frame_at > stale_limit:
                        raise CalibrationError("Personenerkennung liefert keine aktuellen Bilder")
                    box = target.get("raw_box", target)
                    center = ((box["x"] + box["w"] / 2) / width, (box["y"] + box["h"] / 2) / height)
                    if previous is None or frame_at > previous[0]:
                        if previous is not None:
                            elapsed = frame_at - previous[0]
                            if elapsed <= max_gap:
                                speeds.append((
                                    abs(center[0] - previous[1][0]) / elapsed,
                                    abs(center[1] - previous[1][1]) / elapsed,
                                ))
                        previous = frame_at, center
                        last_seen = time.monotonic()
                if time.monotonic() - last_seen > stale_limit:
                    raise CalibrationError("Ausgewählte Person verloren; bitte erneut messen")
                self.cancel_event.wait(0.05)
            if len(speeds) < 6:
                raise CalibrationError("Zu wenige aktuelle Personenerkennungen")
            result = recommend_settings(
                self.pan_results, self.tilt_results, self.zoom_result, speeds,
                self.runtime.get_profile().follow_speed,
            )
            result["preset_token"] = self.preset_token
            self._set("ready", "Messung abgeschlossen; Vorschläge prüfen und übernehmen.", result)
        except Exception as exc:
            cancelled = self.cancel_event.is_set() or self.runtime.stop_event.is_set()
            if cancelled:
                LOGGER.info("Personenmessung abgebrochen")
            else:
                LOGGER.exception("Personenmessung fehlgeschlagen")
            self._set(
                "cancelled" if cancelled else "awaiting_person",
                str(exc) if cancelled else f"Personenmessung fehlgeschlagen: {exc}. Bitte erneut versuchen.",
            )
