import base64
import binascii
import ipaddress
import json
import re
import sys
import time
from collections import deque
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtCore import QPointF, QRect, QRectF
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkInterface, QNetworkRequest
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from stream_capture import MAX_SDP_BYTES
from remote_api import ALLOWED_NETWORKS

CALIBRATION_ACTIVE_PHASES = frozenset({"measuring", "awaiting_person", "observing", "ready", "applying"})


def network_stream_url(protocol, address, port):
    address = address.strip()
    if protocol not in {"udp", "tcp", "srt"} or not address or not 1 <= port <= 65535:
        raise ValueError("Adresse und gültigen Port für den Stream eingeben")
    try:
        ip = ipaddress.ip_address(address.strip("[]"))
    except ValueError:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", address):
            raise ValueError("Ungültige Stream-Adresse") from None
        host = address
    else:
        host = f"[{ip}]" if ip.version == 6 else str(ip)
    return f"{protocol}://{host}:{port}"


class ApiClient:
    def __init__(self, base_url, parent):
        self.base_url = base_url.rstrip("/")
        self.manager = QNetworkAccessManager(parent)

    def request(self, method, path, payload=None, callback=None):
        request = QNetworkRequest(QUrl(f"{self.base_url}{path}"))
        request.setHeader(QNetworkRequest.ContentTypeHeader, "application/json")
        body = json.dumps(payload or {}).encode("utf-8")
        if method == "GET":
            reply = self.manager.get(request)
        elif method == "DELETE":
            reply = self.manager.deleteResource(request)
        else:
            reply = self.manager.sendCustomRequest(request, method.encode("ascii"), body)

        def finish():
            status = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
            raw = bytes(reply.readAll())
            try:
                data = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                data = {}
            error = ""
            if status is None or status == 0:
                error = reply.errorString()
            elif status >= 400:
                error = data.get("detail", f"Anfrage fehlgeschlagen ({status})")
            reply.deleteLater()
            if callback is not None:
                callback(data, error)

        reply.finished.connect(finish)


class CameraTile(QWidget):
    activated = Signal(str)
    target_activated = Signal(str, int)
    follow_requested = Signal(str)

    def __init__(self, camera_id, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id
        self.camera = {}
        self.image = QImage()
        self.frame_received_at = 0.0
        self.frame_targets = None
        self.frame_selected_target_id = None
        self.latency_samples = deque()
        self.last_sampled_frame_at = 0.0
        self.image_rect = None
        self.selected = False
        self.follow_button = QPushButton("Auto-Follow starten", self)
        self.follow_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.follow_button.setMinimumHeight(32)
        self.follow_button.setStyleSheet(
            "QPushButton { color: #f5f5f5; background: #4a4a4a; "
            "border: 1px solid #777; border-radius: 5px; padding: 4px 8px; }"
            "QPushButton:hover { background: #5a5a5a; }"
            "QPushButton:disabled { color: #999; background: #353535; border-color: #555; }"
        )
        self.follow_button.clicked.connect(lambda: self.follow_requested.emit(self.camera_id))
        self.setMinimumSize(300, 210)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_camera(self, camera, follow_pending=False):
        self.camera = camera or {}
        active = self.camera.get("follow_enabled", False)
        self.follow_button.setText("Auto-Follow stoppen" if active else "Auto-Follow starten")
        self.follow_button.setEnabled(
            not follow_pending
            and (active or self.camera.get("calibration", {}).get("phase") not in CALIBRATION_ACTIVE_PHASES)
            and bool(active or (self.camera.get("connected") and self.camera.get("onvif_configured")))
        )
        self._layout_follow_button()
        self.update()

    def set_selected(self, selected):
        if self.selected != selected:
            self.selected = selected
            self.update()

    def _layout_follow_button(self):
        size = self.follow_button.sizeHint()
        width = min(max(1, self.width() - 12), max(152, size.width()))
        height = max(32, size.height())
        self.follow_button.setGeometry(self.width() - width - 6, 6, width, height)

    def resizeEvent(self, event):
        self._layout_follow_button()
        super().resizeEvent(event)

    def set_frame(self, frame, received_at, targets=None, selected_target_id=None):
        if frame is None:
            self.image = QImage()
            self.frame_received_at = 0.0
            self.frame_targets = None
            self.frame_selected_target_id = None
            self.latency_samples.clear()
            self.last_sampled_frame_at = 0.0
            self.update()
            return
        if received_at == self.frame_received_at:
            return
        height, width = frame.shape[:2]
        self.image = QImage(
            frame.data,
            width,
            height,
            frame.strides[0],
            QImage.Format.Format_BGR888,
        ).copy()
        self.frame_received_at = received_at
        self.frame_targets = targets
        self.frame_selected_target_id = selected_target_id
        self.update()

    def _latency_values(self, now):
        while self.latency_samples and now - self.latency_samples[0][0] > 5:
            self.latency_samples.popleft()
        if not self.frame_received_at:
            return None, None
        age_ms = max(0, (now - self.frame_received_at) * 1000)
        if self.frame_received_at != self.last_sampled_frame_at:
            self.latency_samples.append((now, age_ms))
            self.last_sampled_frame_at = self.frame_received_at
        average = (
            sum(sample[1] for sample in self.latency_samples) / len(self.latency_samples)
            if self.latency_samples else None
        )
        return age_ms, average

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        header_height = max(44, self.follow_button.height() + 12)
        footer_height = 2 * painter.fontMetrics().height() + 12
        painter.fillRect(0, 0, self.width(), header_height, QColor("#303030"))
        painter.fillRect(
            0,
            self.height() - footer_height,
            self.width(),
            footer_height,
            QColor("#303030"),
        )
        name = self.camera.get("name", "Kamera")
        state = "Verbunden" if self.camera.get("connected") else "Getrennt"
        painter.setPen(Qt.GlobalColor.white)
        header = QRect(12, 0, max(0, self.follow_button.x() - 20), header_height)
        title = painter.fontMetrics().elidedText(
            f"{name} · {state}", Qt.TextElideMode.ElideRight, header.width()
        )
        painter.drawText(header, Qt.AlignmentFlag.AlignVCenter, title)

        content = self.rect().adjusted(0, header_height, 0, -footer_height)
        if not self.image.isNull():
            scaled = self.image.size().scaled(
                content.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
            )
            x = content.x() + (content.width() - scaled.width()) // 2
            y = content.y() + (content.height() - scaled.height()) // 2
            self.image_rect = QRect(x, y, scaled.width(), scaled.height())
            painter.drawImage(self.image_rect, self.image)
            self._draw_overlays(painter)
        else:
            self.image_rect = None
            message = self.camera.get("error") or (
                "Stream verbindet …"
                if self.camera.get("rtsp_configured")
                else "Kein Stream konfiguriert"
            )
            painter.drawText(content, Qt.AlignmentFlag.AlignCenter, message)

        fps = self.camera.get("fps", 0)
        age_ms, average_ms = self._latency_values(time.monotonic())
        age_text = "–" if age_ms is None else str(round(age_ms))
        average_text = "–" if average_ms is None else str(round(average_ms))
        ptz_ms = self.camera.get("ptz_roundtrip_ms")
        ptz_text = "–" if ptz_ms is None else str(round(ptz_ms))
        painter.setPen(Qt.GlobalColor.white)
        footer = QRect(10, self.height() - footer_height, self.width() - 20, footer_height)
        painter.drawText(
            footer,
            Qt.AlignmentFlag.AlignVCenter,
            f"{self.camera.get('width', 0)}×{self.camera.get('height', 0)} · {round(fps)} fps"
            f" · ONVIF: {ptz_text} ms\n"
            f"App ab Decoder: {age_text} ms · Ø 5 s: {average_text} ms",
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#f28c28" if self.selected else "#555555"), 2))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def _draw_overlays(self, painter):
        camera = self.camera
        if self.image_rect is None:
            return
        width = max(1, camera.get("width", self.image.width()))
        height = max(1, camera.get("height", self.image.height()))
        target_height = camera.get("target_frame_height", 0.82) * height
        target_width = target_height / 2
        center = self.image_rect.center()
        frame_width = target_width / width * self.image_rect.width()
        frame_height = target_height / height * self.image_rect.height()
        target_frame = QRectF(
            center.x() - frame_width / 2,
            center.y() - frame_height / 2,
            frame_width,
            frame_height,
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#dc4b4b"), 2))
        painter.drawRect(target_frame)

        tolerance_px = camera.get("center_tolerance_px", 150)
        tolerance_side = tolerance_px / width * self.image_rect.width()
        tolerance_rect = QRectF(
            center.x() - tolerance_side / 2,
            center.y() - tolerance_side / 2,
            tolerance_side,
            tolerance_side,
        )
        painter.setPen(QPen(QColor("#f28c28"), 2))
        painter.drawRect(tolerance_rect)

        targets = self.frame_targets if self.frame_targets is not None else camera.get("targets", [])
        selected_target_id = (
            self.frame_selected_target_id
            if self.frame_targets is not None else camera.get("selected_target_id")
        )
        for target in targets:
            x = self.image_rect.x() + round(target["x"] / width * self.image_rect.width())
            y = self.image_rect.y() + round(target["y"] / height * self.image_rect.height())
            w = round(target["w"] / width * self.image_rect.width())
            h = round(target["h"] / height * self.image_rect.height())
            selected = target["id"] == selected_target_id
            line_style = Qt.PenStyle.DashLine if selected else Qt.PenStyle.SolidLine
            painter.setPen(QPen(QColor("#dc4b4b" if selected else "#52c98a"), 2, line_style))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(x, y, w, h)
            painter.drawText(x + 4, y + 16, f"#{target['id']}")
            if selected:
                point_x = x + round(w / 2)
                point_y = y + round(h / 2)
                painter.setPen(QPen(QColor("#f28c28"), 3))
                painter.drawLine(point_x - 8, point_y, point_x + 8, point_y)
                painter.drawLine(point_x, point_y - 8, point_x, point_y + 8)
                painter.setBrush(QColor("#f28c28"))
                painter.drawEllipse(QPointF(point_x, point_y), 3, 3)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        camera = self.camera
        if self.image_rect and self.image_rect.contains(event.position().toPoint()):
            point = event.position().toPoint()
            width = max(1, camera.get("width", self.image.width()))
            height = max(1, camera.get("height", self.image.height()))
            source_x = (point.x() - self.image_rect.x()) * width / self.image_rect.width()
            source_y = (point.y() - self.image_rect.y()) * height / self.image_rect.height()
            targets = self.frame_targets if self.frame_targets is not None else camera.get("targets", [])
            for target in targets:
                if (
                    target["x"] <= source_x <= target["x"] + target["w"]
                    and target["y"] <= source_y <= target["y"] + target["h"]
                ):
                    self.target_activated.emit(self.camera_id, target["id"])
                    return
        self.activated.emit(self.camera_id)


class TrackingCompositionPreview(QWidget):
    target_frame_height_changed = Signal(float)
    MIN_TARGET_HEIGHT = 0.2
    MAX_TARGET_HEIGHT = 0.96
    PREVIEW_SOURCE_WIDTH = 1920

    def __init__(self, parent=None):
        super().__init__(parent)
        self.target_frame_height = 0.82
        self.center_tolerance_px = 150
        self.frame_rect = QRectF()
        self.target_rect = QRectF()
        self.dragging_frame_edge = None
        self.silhouette = QSvgRenderer(str(app_resource_path("static/tracking-silhouette.svg")))
        if not self.silhouette.isValid():
            raise RuntimeError("Die Tracking-Silhouette konnte nicht geladen werden")
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_composition(self, target_frame_height, center_tolerance_px):
        self.target_frame_height = min(
            self.MAX_TARGET_HEIGHT,
            max(self.MIN_TARGET_HEIGHT, target_frame_height),
        )
        self.center_tolerance_px = min(200, max(10, int(center_tolerance_px)))
        self.update()

    def _target_rect(self):
        height = self.target_frame_height * self.frame_rect.height()
        width = height / 2
        center = self.frame_rect.center()
        return QRectF(
            center.x() - width / 2,
            center.y() - height / 2,
            width,
            height,
        )

    def _tolerance_rect(self):
        side = (
            self.center_tolerance_px
            * self.frame_rect.width()
            / self.PREVIEW_SOURCE_WIDTH
        )
        center = self.frame_rect.center()
        return QRectF(center.x() - side / 2, center.y() - side / 2, side, side)

    def _target_edge_at(self, point):
        target = self._target_rect()
        hit_distance = max(9.0, self.frame_rect.width() / 70)
        if target.top() - hit_distance <= point.y() <= target.bottom() + hit_distance:
            if abs(point.x() - target.left()) <= hit_distance:
                return "left"
            if abs(point.x() - target.right()) <= hit_distance:
                return "right"
        if target.left() - hit_distance <= point.x() <= target.right() + hit_distance:
            if abs(point.y() - target.top()) <= hit_distance:
                return "top"
            if abs(point.y() - target.bottom()) <= hit_distance:
                return "bottom"
        return None

    def _layout_preview(self):
        available = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        frame_width = min(available.width(), available.height() * 16 / 9)
        frame_height = frame_width * 9 / 16
        self.frame_rect = QRectF(
            available.center().x() - frame_width / 2,
            available.center().y() - frame_height / 2,
            frame_width,
            frame_height,
        )
        self.target_rect = self._target_rect()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#f2f2f2"))
        self._layout_preview()
        frame = self.frame_rect
        if frame.isEmpty():
            return

        painter.fillRect(frame, QColor("#ffffff"))
        painter.setPen(QPen(QColor("#60656b"), 1))
        painter.drawRect(frame)

        self.silhouette.render(painter, frame)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#dc4b4b"), max(2.0, frame.width() / 180)))
        painter.drawRect(self.target_rect)
        handle_radius = max(4.0, frame.width() / 100)
        painter.setBrush(QColor("#f2f2f2"))
        for handle in (
            QPointF(self.target_rect.left(), self.target_rect.center().y()),
            QPointF(self.target_rect.right(), self.target_rect.center().y()),
            QPointF(self.target_rect.center().x(), self.target_rect.top()),
            QPointF(self.target_rect.center().x(), self.target_rect.bottom()),
        ):
            painter.drawEllipse(handle, handle_radius, handle_radius)

        tolerance = self._tolerance_rect()
        painter.setPen(QPen(QColor("#f28c28"), max(2.0, frame.width() / 220)))
        painter.drawRect(tolerance)
        center = frame.center()
        cross_size = max(4.0, frame.width() / 100)
        painter.drawLine(
            QPointF(center.x() - cross_size, center.y()),
            QPointF(center.x() + cross_size, center.y()),
        )
        painter.drawLine(
            QPointF(center.x(), center.y() - cross_size),
            QPointF(center.x(), center.y() + cross_size),
        )

    def mousePressEvent(self, event):
        point = event.position().toPoint()
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        self.dragging_frame_edge = self._target_edge_at(point)
        if self.dragging_frame_edge is not None:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        point = event.position()
        if self.dragging_frame_edge is not None:
            center = self.frame_rect.center()
            if self.dragging_frame_edge in ("left", "right"):
                height = abs(point.x() - center.x()) * 4
            else:
                height = abs(point.y() - center.y()) * 2
            self.target_frame_height = min(
                self.MAX_TARGET_HEIGHT,
                max(self.MIN_TARGET_HEIGHT, height / self.frame_rect.height()),
            )
            self.update()
            self.target_frame_height_changed.emit(self.target_frame_height)
            event.accept()
            return
        edge = self._target_edge_at(point.toPoint())
        if edge in ("left", "right"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif edge in ("top", "bottom"):
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging_frame_edge = None
            event.accept()
            return
        super().mouseReleaseEvent(event)


def scrollable(widget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    return area


def app_resource_path(relative_path):
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return root / relative_path


def app_icon_path():
    return app_resource_path("static/app-icon.svg")


class NativeWindow(QMainWindow):
    closing = Signal()

    def __init__(self, api_url, backend):
        super().__init__()
        self.backend = backend
        self.api = ApiClient(api_url, self)
        self.camera_profiles = []
        self.camera_tiles = {}
        self.selected_camera_id = ""
        self.max_cameras = 8
        self.vmix_inputs = []
        self.model_catalog = []
        self.pending_preset_token = ""
        self.vault_unlocked = False
        self._loading_camera = False
        self._follow_pending = {}
        self._calibration_pending = set()
        self._director_running = False
        self._director_pending = False
        self._director_generation = 0
        self._network_running = False
        self._network_pending = False
        self._network_generation = 0

        self.setWindowTitle("PTZ Autofollow")
        self.setWindowIcon(QIcon(str(app_icon_path())))
        self.resize(1500, 960)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self._build_vault_page()
        self._build_dashboard()
        self.stack.setCurrentWidget(self.vault_page)

        self.statusBar().showMessage("Lokaler Dienst wird gestartet …")
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.refresh_status)
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.refresh_frames)

    def _build_vault_page(self):
        self.vault_page = QWidget()
        outer = QVBoxLayout(self.vault_page)
        outer.addStretch()
        card = QGroupBox("PTZ Autofollow")
        card.setMinimumWidth(400)
        card.setMaximumWidth(540)
        form = QVBoxLayout(card)
        form.setContentsMargins(24, 28, 24, 24)
        form.setSpacing(16)
        self.vault_heading = QLabel("Tresor")
        self.vault_heading.setStyleSheet("font-size: 18px; font-weight: 600")
        form.addWidget(self.vault_heading)
        self.vault_intro = QLabel(
            "Der Tresor schützt Kamera-Zugangsdaten und Einstellungen auf diesem Gerät."
        )
        self.vault_intro.setWordWrap(True)
        form.addWidget(self.vault_intro)

        self.vault_create_password = QLineEdit()
        self.vault_create_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.vault_confirm_password = QLineEdit()
        self.vault_confirm_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.vault_unlock_password = QLineEdit()
        self.vault_unlock_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.vault_unlock_password.returnPressed.connect(self.unlock_vault)
        for field in (
            self.vault_create_password, self.vault_confirm_password, self.vault_unlock_password
        ):
            field.setMinimumHeight(34)
        self.vault_error = QLabel()
        self.vault_error.setWordWrap(True)
        self.vault_error.setStyleSheet("color: #b00020")

        self.vault_create_group = QWidget()
        create_form = QFormLayout(self.vault_create_group)
        create_form.addRow("Master-Passwort", self.vault_create_password)
        create_form.addRow("Wiederholen", self.vault_confirm_password)
        self.create_button = QPushButton("Tresor erstellen")
        self.create_button.setMinimumHeight(38)
        self.create_button.clicked.connect(self.create_vault)
        create_form.addRow(self.create_button)

        self.vault_unlock_group = QWidget()
        unlock_form = QFormLayout(self.vault_unlock_group)
        unlock_form.addRow("Master-Passwort", self.vault_unlock_password)
        self.unlock_button = QPushButton("Entsperren")
        self.unlock_button.setMinimumHeight(38)
        self.unlock_button.clicked.connect(self.unlock_vault)
        unlock_form.addRow(self.unlock_button)
        unlock_form.addRow(QLabel("Mit der Eingabetaste entsperren"))

        form.addWidget(self.vault_create_group)
        form.addWidget(self.vault_unlock_group)
        form.addWidget(self.vault_error)
        outer.addWidget(card, alignment=Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch()
        self.stack.addWidget(self.vault_page)

    def _build_dashboard(self):
        self.dashboard = QWidget()
        root = QVBoxLayout(self.dashboard)
        root.setContentsMargins(16, 14, 16, 10)
        root.setSpacing(10)
        header = QHBoxLayout()
        title = QLabel("PTZ Autofollow")
        title.setStyleSheet("font-size: 20px; font-weight: 600")
        header.addWidget(title)
        header.addStretch()
        self.rtsp_status = QLabel("Stream: getrennt")
        self.ptz_status = QLabel("PTZ: getrennt")
        self.tracker_status = QLabel("Tracker: wartet")
        for label in (self.rtsp_status, self.ptz_status, self.tracker_status):
            header.addWidget(label)
        self.director_toggle_button = QPushButton("Auto-Director starten")
        self.director_toggle_button.setEnabled(False)
        self.director_toggle_button.clicked.connect(self.toggle_director)
        header.addWidget(self.director_toggle_button)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.preview_scroll = QScrollArea()
        self.preview_scroll.setWidgetResizable(True)
        self.preview_content = QWidget()
        self.preview_grid = QGridLayout(self.preview_content)
        self.preview_grid.setSpacing(8)
        self.preview_scroll.setWidget(self.preview_content)
        splitter.addWidget(self.preview_scroll)

        self.tabs = QTabWidget()
        self._build_camera_tab()
        self._build_follow_tab()
        self._build_director_tab()
        self._build_models_tab()
        self._build_performance_tab()
        self._build_network_api_tab()
        self._build_vault_management_tab()
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([450, 450])
        root.addWidget(splitter)
        self.stack.addWidget(self.dashboard)

    def _build_camera_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.camera_selector = QComboBox()
        self.camera_selector.currentIndexChanged.connect(self._camera_selected)
        selector_row = QHBoxLayout()
        selector_row.addWidget(self.camera_selector, 1)
        self.new_camera_button = QPushButton("Neue Kamera")
        self.new_camera_button.clicked.connect(self.new_camera)
        selector_row.addWidget(self.new_camera_button)
        layout.addLayout(selector_row)

        form_widget = QWidget()
        form = QFormLayout(form_widget)
        self.camera_name = QLineEdit()
        self.video_device = QComboBox()
        self.video_device.addItem("CPU", "cpu")
        self.video_device.setToolTip(
            "NVIDIA-Dekodierung und Farbkonvertierung sind experimentell und nur für RTSP unter Windows "
            "verfügbar. Bei einem Fehler stoppt der Stream ohne CPU-Rückfall."
        )
        self.stream_type = QComboBox()
        self.stream_type.addItem("RTSP", "rtsp")
        self.stream_type.addItem("RTMP", "rtmp")
        self.stream_type.addItem("SRT", "srt")
        self.stream_type.addItem("RTP (SDP)", "sdp")
        self.stream_type.addItem("MPEG-TS über UDP", "udp")
        self.stream_type.addItem("MPEG-TS über TCP", "tcp")
        self.stream_type.currentIndexChanged.connect(self._stream_type_changed)
        self._revealed_network_stream = None
        self.rtsp_url = QLineEdit()
        self.rtsp_url.setPlaceholderText("Leer lassen, um die gespeicherte URL beizubehalten")
        self.stream_address = QLineEdit()
        self.stream_address.setPlaceholderText("IP-Adresse oder Hostname")
        self.stream_port = QSpinBox()
        self.stream_port.setRange(0, 65535)
        self.stream_port.setSpecialValueText("Port auswählen")
        self.stream_mode = QComboBox()
        self.stream_mode.addItem("Caller (verbinden)", "caller")
        self.stream_mode.addItem("Listener (warten)", "listener")
        self.stream_id = QLineEdit()
        self.stream_passphrase = QLineEdit()
        self.stream_passphrase.setEchoMode(QLineEdit.EchoMode.Password)
        self.stream_passphrase.setPlaceholderText("Optional")
        self.stream_sdp = QPlainTextEdit()
        self.stream_sdp.setPlaceholderText("SDP-Beschreibung des RTP-Senders einfügen")
        self.stream_sdp.setMaximumHeight(120)
        self.onvif_host = QLineEdit()
        self.onvif_port = QSpinBox()
        self.onvif_port.setRange(1, 65535)
        self.onvif_port.setValue(80)
        self.onvif_username = QLineEdit()
        self.onvif_password = QLineEdit()
        self.onvif_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.onvif_password.setPlaceholderText("Leer lassen, um beizubehalten")
        self.tracking_mode = QComboBox()
        for label, value in (
            ("Person · Ganzkörper", "full_body"),
            ("Person · Oberkörper", "upper_body"),
            ("Kopf", "face"),
        ):
            self.tracking_mode.addItem(label, value)
        self.detection_interval = QSpinBox()
        self.detection_interval.setRange(20, 5000)
        self.detection_interval.setSingleStep(10)
        self.person_model = QComboBox()
        self.fullscreen_input = QComboBox()
        self.fullscreen_input.setEditable(True)
        self.presentation_input = QComboBox()
        self.presentation_input.setEditable(True)

        for label, widget in (
            ("Kameraname", self.camera_name),
            ("Videoquelle", self.stream_type),
            ("Videodekodierung", self.video_device),
            ("Stream-URL", self.rtsp_url),
            ("Stream-Adresse", self.stream_address),
            ("Stream-Port", self.stream_port),
            ("SRT-Modus", self.stream_mode),
            ("SRT Stream-ID", self.stream_id),
            ("SRT Passphrase", self.stream_passphrase),
            ("RTP-SDP", self.stream_sdp),
            ("ONVIF Host", self.onvif_host),
            ("ONVIF Port", self.onvif_port),
            ("Benutzer", self.onvif_username),
            ("ONVIF-Passwort", self.onvif_password),
            ("Erkennungsziel", self.tracking_mode),
            ("Erkennungsintervall (ms)", self.detection_interval),
            ("Personenmodell", self.person_model),
            ("vMix Full-Screen-Input", self.fullscreen_input),
            ("vMix Presentation-Input", self.presentation_input),
        ):
            form.addRow(label, widget)
        self.stream_form = form
        self._stream_type_changed()
        layout.addWidget(scrollable(form_widget), 1)

        actions = QGridLayout()
        save = QPushButton("Kamera speichern")
        save.clicked.connect(self.save_camera)
        self.delete_camera_button = QPushButton("Kamera löschen")
        self.delete_camera_button.clicked.connect(self.delete_camera)
        reveal = QPushButton("Zugangsdaten anzeigen")
        reveal.clicked.connect(self.reveal_camera_credentials)
        delete_rtsp = QPushButton("Videoquelle löschen")
        delete_rtsp.clicked.connect(lambda: self.delete_camera_credential("rtsp"))
        delete_password = QPushButton("ONVIF-Passwort löschen")
        delete_password.clicked.connect(lambda: self.delete_camera_credential("onvif"))
        self.video_retry_button = QPushButton("Videostream erneut verbinden")
        self.video_retry_button.setEnabled(False)
        self.video_retry_button.clicked.connect(self.retry_camera_video)
        for index, button in enumerate(
            (save, self.delete_camera_button, reveal, delete_rtsp, delete_password, self.video_retry_button)
        ):
            actions.addWidget(button, index // 2, index % 2)
        layout.addLayout(actions)
        self.tabs.addTab(page, "Kamera")

    def _build_follow_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.legacy_zone = {"left": 0.3, "top": 0.15, "right": 0.7, "bottom": 0.85}
        self.follow_status = QLabel("Auto-Follow aus")
        self.follow_status.setWordWrap(True)
        layout.addWidget(self.follow_status)
        row = QHBoxLayout()
        self.follow_button = QPushButton("Auto-Follow starten")
        self.follow_button.clicked.connect(self.toggle_follow)
        deselect = QPushButton("Ziel lösen")
        deselect.clicked.connect(lambda: self.select_target(None))
        row.addWidget(self.follow_button)
        row.addWidget(deselect)
        layout.addLayout(row)

        pad = QGridLayout()
        directions = (
            ("▲", 0, 1, {"pan": 0, "tilt": 0.5}),
            ("◀", 1, 0, {"pan": -0.5, "tilt": 0}),
            ("■", 1, 1, {"stop": True}),
            ("▶", 1, 2, {"pan": 0.5, "tilt": 0}),
            ("▼", 2, 1, {"pan": 0, "tilt": -0.5}),
        )
        for label, row_index, column, command in directions:
            button = QPushButton(label)
            button.setMinimumSize(54, 42)
            if command.get("stop"):
                button.clicked.connect(lambda _checked=False: self.send_ptz({"stop": True}))
            else:
                button.pressed.connect(lambda cmd=command: self.send_ptz(cmd))
                button.released.connect(lambda: self.send_ptz({"stop": True}))
            pad.addWidget(button, row_index, column)
        layout.addLayout(pad)

        zoom_row = QHBoxLayout()
        for label, value in (("− Zoom", -0.5), ("+ Zoom", 0.5)):
            button = QPushButton(label)
            button.pressed.connect(lambda zoom=value: self.send_ptz({"zoom": zoom}))
            button.released.connect(lambda: self.send_ptz({"stop": True}))
            zoom_row.addWidget(button)
        layout.addLayout(zoom_row)

        self.follow_speed = QSpinBox()
        self.follow_speed.setRange(1, 100)
        self.follow_speed.setSuffix(" %")
        self.pan_pulse = QSpinBox()
        self.pan_pulse.setRange(80, 1000)
        self.pan_pulse.setSingleStep(10)
        self.pan_pulse.setSuffix(" ms")
        self.pan_pause = QSpinBox()
        self.pan_pause.setRange(100, 5000)
        self.pan_pause.setSingleStep(50)
        self.pan_pause.setSuffix(" ms")
        self.lost_action = QComboBox()
        self.lost_action.addItem("Zum Preset zurück", "preset")
        self.lost_action.addItem("Position halten", "hold")
        self.lost_delay = QSpinBox()
        self.lost_delay.setRange(1, 30)
        self.center_tolerance = QSpinBox()
        self.center_tolerance.setRange(10, 200)
        self.center_tolerance.setSingleStep(1)
        self.center_tolerance.setValue(150)
        self.center_tolerance.setSuffix(" Quellpixel")
        self.zoom_tolerance = QSpinBox()
        self.zoom_tolerance.setRange(0, 50)
        self.zoom_tolerance.setValue(10)
        self.zoom_tolerance.setSuffix(" %")
        self.zoom_tolerance.setToolTip(
            "Zulässige Überschreitung ober- oder unterhalb des roten Rahmens "
            "in Prozent seiner Höhe, bevor herausgezoomt wird."
        )
        self.zoom_delay = QDoubleSpinBox()
        self.zoom_delay.setRange(0, 10)
        self.zoom_delay.setDecimals(1)
        self.zoom_delay.setSingleStep(0.1)
        self.zoom_delay.setSuffix(" s")
        self.zoom_delay.setToolTip(
            "Die Abweichung muss so lange in derselben Richtung bestehen, "
            "bevor der Zoom startet."
        )
        self.zoom_speed = QSpinBox()
        self.zoom_speed.setRange(0, 100)
        self.zoom_speed.setValue(15)
        self.zoom_speed.setSuffix(" %")
        self.zoom_speed.setToolTip("Bei 0 % ist der automatische Zoom ausgeschaltet.")
        self.zoom_pulse = QSpinBox()
        self.zoom_pulse.setRange(50, 2000)
        self.zoom_pulse.setSingleStep(50)
        self.zoom_pulse.setValue(200)
        self.zoom_pulse.setSuffix(" ms")
        self.zoom_pulse.setToolTip("Maximale Dauer eines automatischen Zoom-Impulses.")
        self.zoom_pause = QSpinBox()
        self.zoom_pause.setRange(0, 5000)
        self.zoom_pause.setSingleStep(50)
        self.zoom_pause.setValue(500)
        self.zoom_pause.setSuffix(" ms")
        self.zoom_pause.setToolTip(
            "Pause nach einem Zoom-Impuls; danach wird auf eine neue Erkennung gewartet."
        )
        self.preset_selector = QComboBox()
        self.preset_selector.currentIndexChanged.connect(self._preset_changed)
        zone_form_widget = QWidget()
        zone_form = QFormLayout(zone_form_widget)
        zone_form.addRow("Schwenk-/Neigegeschwindigkeit", self.follow_speed)
        zone_form.addRow("Maximaler Schwenkimpuls", self.pan_pulse)
        zone_form.addRow("Schwenkpause", self.pan_pause)
        zone_form.addRow("Anker-Toleranz", self.center_tolerance)
        zone_form.addRow("Zoom-Toleranz", self.zoom_tolerance)
        zone_form.addRow("Zoom-Verzögerung", self.zoom_delay)
        zone_form.addRow("Zoomgeschwindigkeit", self.zoom_speed)
        zone_form.addRow("Zoom-Impulsdauer", self.zoom_pulse)
        zone_form.addRow("Zoom-Pause", self.zoom_pause)
        zone_form.addRow("Bei Zielverlust", self.lost_action)
        zone_form.addRow("Wartezeit (Sekunden)", self.lost_delay)
        zone_form.addRow("Rückkehr-Preset", self.preset_selector)
        layout.addWidget(zone_form_widget)

        composition_group = QGroupBox("Tracking-Komposition · 16:9")
        composition_layout = QVBoxLayout(composition_group)
        composition_description = QLabel(
            "Der rote Rahmen gibt die gewünschte Personengröße vor (Höhe/Breite "
            "2:1). Ziehe eine Kante zum Anpassen. Der Personenmittelpunkt bleibt "
            "fest in der Bildmitte; das orange Quadrat zeigt die einstellbare "
            "Anker-Toleranz in Quellpixeln."
        )
        composition_description.setWordWrap(True)
        composition_layout.addWidget(composition_description)
        self.tracking_preview = TrackingCompositionPreview()
        self.tracking_preview.target_frame_height_changed.connect(
            self._composition_target_frame_changed
        )
        composition_layout.addWidget(
            self.tracking_preview,
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        self.target_frame_status = QLabel()
        composition_layout.addWidget(self.target_frame_status)
        layout.insertWidget(2, composition_group)

        self.tracking_mode.currentIndexChanged.connect(self._update_tracking_preview)
        self.center_tolerance.valueChanged.connect(self._update_tracking_preview)
        self._update_tracking_preview()

        preset_row = QHBoxLayout()
        save_preset = QPushButton("Aktuelle Position speichern")
        save_preset.clicked.connect(self.save_preset)
        goto_preset = QPushButton("Preset anfahren")
        goto_preset.clicked.connect(self.goto_preset)
        preset_row.addWidget(save_preset)
        preset_row.addWidget(goto_preset)
        layout.addLayout(preset_row)
        calibration = QGroupBox("Kamera automatisch einrichten · experimentell")
        calibration_layout = QVBoxLayout(calibration)
        self.calibration_status = QLabel(
            "Kamera vorbereiten: sicheren Bildausschnitt wählen und etwas hineinzoomen."
        )
        self.calibration_status.setWordWrap(True)
        calibration_layout.addWidget(self.calibration_status)
        calibration_buttons = QHBoxLayout()
        self.calibration_start = QPushButton("Kalibrierung starten")
        self.calibration_observe = QPushButton("Personenmessung starten")
        self.calibration_apply = QPushButton("Vorschläge übernehmen")
        self.calibration_cancel = QPushButton("Abbrechen / Stopp")
        self.calibration_start.clicked.connect(self.start_calibration)
        self.calibration_observe.clicked.connect(self.observe_calibration)
        self.calibration_apply.clicked.connect(self.apply_calibration)
        self.calibration_cancel.clicked.connect(lambda: self._calibration_action("cancel"))
        for button in (self.calibration_start, self.calibration_observe,
                       self.calibration_apply, self.calibration_cancel):
            calibration_buttons.addWidget(button)
        calibration_layout.addLayout(calibration_buttons)
        layout.addWidget(calibration)
        save_follow = QPushButton("Follow-Einstellungen speichern")
        save_follow.clicked.connect(self.save_follow_settings)
        layout.addWidget(save_follow)
        layout.addStretch()
        self.tabs.addTab(scrollable(page), "Follow / PTZ")

    def _build_director_tab(self):
        page = QWidget()
        form = QFormLayout(page)
        self.vmix_host = QLineEdit("127.0.0.1")
        self.vmix_port = QSpinBox()
        self.vmix_port.setRange(1, 65535)
        self.vmix_port.setValue(8088)
        self.director_dwell = QSpinBox()
        self.director_dwell.setRange(50, 5000)
        self.director_dwell.setSingleStep(50)
        self.director_enabled = QCheckBox("Auto-Director aktiv")
        self.director_status = QLabel("Auto-Director aus")
        self.director_status.setWordWrap(True)
        load_inputs = QPushButton("vMix verbinden und Inputs laden")
        load_inputs.clicked.connect(self.load_vmix_inputs)
        save = QPushButton("Director-Einstellungen speichern")
        save.clicked.connect(self.save_director_settings)
        form.addRow("vMix-Host oder IP", self.vmix_host)
        form.addRow("Web-API-Port", self.vmix_port)
        form.addRow("Szenen-Dwell (ms)", self.director_dwell)
        form.addRow(self.director_enabled)
        form.addRow(self.director_status)
        form.addRow(load_inputs)
        form.addRow(save)
        self.tabs.addTab(page, "vMix")

    def _build_models_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.model_search = QLineEdit()
        self.model_search.setPlaceholderText("Modell suchen")
        self.model_search.textChanged.connect(self.render_models)
        layout.addWidget(self.model_search)
        self.model_list = QListWidget()
        self.model_list.currentItemChanged.connect(self._model_selected)
        layout.addWidget(self.model_list, 1)
        self.model_detail = QLabel(
            "Nur geprüfte, kompatible Modelle werden angeboten. Downloads werden per SHA-256 geprüft."
        )
        self.model_detail.setWordWrap(True)
        layout.addWidget(self.model_detail)
        refresh = QPushButton("Modellkatalog aktualisieren")
        refresh.clicked.connect(self.load_models)
        layout.addWidget(refresh)
        model_actions = QHBoxLayout()
        select_model = QPushButton("Als Modell für diese Kamera wählen")
        select_model.clicked.connect(self.select_model_for_camera)
        download_model = QPushButton("Ausgewähltes Modell herunterladen")
        download_model.clicked.connect(self.download_selected_model)
        model_actions.addWidget(select_model)
        model_actions.addWidget(download_model)
        layout.addLayout(model_actions)
        self.tabs.addTab(page, "Modelle")

    def _build_network_api_tab(self):
        page = QWidget()
        form = QFormLayout(page)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.network_api_port = QSpinBox()
        self.network_api_port.setRange(1, 65535)
        self.network_api_port.setValue(8766)
        self.network_api_status = QLabel("Netzwerk-API aus")
        self.network_api_status.setWordWrap(True)
        self.network_api_status.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )
        self.network_api_status.setMinimumHeight(
            self.network_api_status.fontMetrics().lineSpacing() * 3
        )
        self.network_api_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.network_api_key = QLineEdit()
        self.network_api_key.setReadOnly(True)
        self.network_api_key.setPlaceholderText("Wird beim Start erzeugt")
        self.network_api_button = QPushButton("Netzwerk-API starten")
        self.network_api_button.clicked.connect(self.toggle_network_api)
        self.network_api_rotate = QPushButton("Neuen API-Schlüssel erzeugen")
        self.network_api_rotate.setEnabled(False)
        self.network_api_rotate.clicked.connect(self.rotate_network_api_key)
        warning = QLabel(
            "Nur für vertrauenswürdige lokale Netze: HTTP ist unverschlüsselt. "
            "Nicht ins Internet freigeben. Der API-Schlüssel wird im Tresor gespeichert; "
            "ein neuer Schlüssel macht den alten ungültig."
        )
        warning.setWordWrap(True)
        form.addRow("Port", self.network_api_port)
        form.addRow("Status", self.network_api_status)
        form.addRow("API-Schlüssel", self.network_api_key)
        form.addRow(self.network_api_button)
        form.addRow(self.network_api_rotate)
        form.addRow(warning)
        self.tabs.addTab(page, "Netzwerk-API")

    def _build_performance_tab(self):
        page = QWidget()
        form = QFormLayout(page)
        self.inference_device = QComboBox()
        self.inference_device.currentIndexChanged.connect(self._inference_device_changed)
        self.inference_status = QLabel()
        self.inference_status.setWordWrap(True)
        refresh = QPushButton("Verfügbare Geräte erkennen")
        refresh.clicked.connect(self.load_inference_devices)
        refresh.clicked.connect(self.load_video_devices)
        save = QPushButton("Rechengerät speichern")
        save.clicked.connect(self.save_inference_device)
        form.addRow("Personen-Erkennung", self.inference_device)
        form.addRow(self.inference_status)
        form.addRow(refresh)
        form.addRow(save)
        form.addRow(
            QLabel(
                "Die Personenerkennung nutzt das ausgewählte Gerät. YuNet für Gesicht/Kopfausrichtung läuft derzeit über OpenCV auf der CPU. "
                "Die Geräteauswahl hängt von Runtime, Treiber und Hardware ab."
            )
        )
        self.tabs.addTab(page, "Leistung")

    def _build_vault_management_tab(self):
        page = QWidget()
        form = QFormLayout(page)
        self.master_current = QLineEdit()
        self.master_current.setEchoMode(QLineEdit.EchoMode.Password)
        self.master_new = QLineEdit()
        self.master_new.setEchoMode(QLineEdit.EchoMode.Password)
        self.master_new_confirm = QLineEdit()
        self.master_new_confirm.setEchoMode(QLineEdit.EchoMode.Password)
        lock = QPushButton("Tresor sperren")
        lock.clicked.connect(self.lock_vault)
        change = QPushButton("Master-Passwort ändern")
        change.clicked.connect(self.change_master_password)
        delete = QPushButton("Tresor dauerhaft löschen")
        delete.clicked.connect(self.delete_vault)
        form.addRow(lock)
        form.addRow("Aktuelles Passwort", self.master_current)
        form.addRow("Neues Passwort", self.master_new)
        form.addRow("Wiederholen", self.master_new_confirm)
        form.addRow(change)
        form.addRow(delete)
        form.addRow(
            QLabel("Der Tresor liegt verschlüsselt im Benutzer-Konfigurationsordner. Die Deinstallation löscht ihn nicht.")
        )
        self.tabs.addTab(page, "Tresor")

    def initialize_vault(self):
        self.api.request("GET", "/api/vault/status", callback=self._vault_status_received)

    def _vault_status_received(self, data, error):
        if error:
            self.vault_error.setText(error)
            return
        self.vault_create_group.setVisible(not data.get("has_vault", False))
        self.vault_unlock_group.setVisible(data.get("has_vault", False))
        self.vault_heading.setText(
            "Tresor entsperren" if data.get("has_vault", False) else "Tresor erstellen"
        )
        self.vault_error.setText("")
        if data.get("unlocked"):
            self.show_dashboard()
        elif data.get("has_vault", False):
            self.vault_unlock_password.setFocus()

    def create_vault(self):
        password = self.vault_create_password.text()
        if not password:
            self.vault_error.setText("Bitte ein Master-Passwort eingeben.")
            return
        if password != self.vault_confirm_password.text():
            self.vault_error.setText("Master-Passwörter stimmen nicht überein.")
            return
        self.api.request(
            "POST",
            "/api/vault/create",
            {"master_password": password, "confirmation": self.vault_confirm_password.text()},
            lambda data, error: self._vault_action_finished(data, error, "Tresor erstellt"),
        )

    def unlock_vault(self):
        if not self.unlock_button.isEnabled():
            return
        self.unlock_button.setEnabled(False)

        def finished(data, error):
            self.unlock_button.setEnabled(True)
            self._vault_action_finished(data, error, "Tresor entsperrt")

        self.api.request(
            "POST",
            "/api/vault/unlock",
            {"master_password": self.vault_unlock_password.text()},
            finished,
        )

    def _vault_action_finished(self, _data, error, success):
        if error:
            self.vault_error.setText(error)
            return
        self.vault_create_password.clear()
        self.vault_confirm_password.clear()
        self.vault_unlock_password.clear()
        self.vault_error.clear()
        self.statusBar().showMessage(success, 5000)
        self.show_dashboard()

    def start(self):
        self.initialize_vault()

    def show_dashboard(self):
        self.vault_unlocked = True
        self.stack.setCurrentWidget(self.dashboard)
        self.status_timer.start(1000)
        self.frame_timer.start(33)
        self.load_models()
        self.load_inference_devices()
        self.load_video_devices()
        self.load_director_settings()
        self.refresh_status()

    def show_vault(self, message=""):
        self.vault_unlocked = False
        self.status_timer.stop()
        self.frame_timer.stop()
        self.camera_profiles = []
        self.selected_camera_id = ""
        self._follow_pending.clear()
        self._calibration_pending.clear()
        self._director_running = False
        self._director_pending = False
        self._director_generation += 1
        self.director_toggle_button.setEnabled(False)
        self._network_running = False
        self._network_pending = False
        self._network_generation += 1
        self.network_api_key.clear()
        self.network_api_status.setText("Netzwerk-API aus")
        self.network_api_button.setText("Netzwerk-API starten")
        self.network_api_button.setEnabled(True)
        self.network_api_rotate.setEnabled(False)
        self.network_api_port.setEnabled(True)
        for tile in self.camera_tiles.values():
            tile.set_camera({})
            tile.set_frame(None, 0)
        self.camera_selector.clear()
        self.vault_error.setText(message)
        self.initialize_vault()
        self.stack.setCurrentWidget(self.vault_page)

    def refresh_status(self):
        if not self.vault_unlocked:
            return
        self.api.request("GET", "/api/cameras", callback=self._cameras_received)
        director_generation = self._director_generation
        network_generation = self._network_generation
        self.api.request(
            "GET", "/api/director",
            callback=lambda data, error: self._director_status_received(data, error)
            if director_generation == self._director_generation else None,
        )
        self.api.request(
            "GET", "/api/network/status",
            callback=lambda data, error: self._network_status_received(data, error)
            if network_generation == self._network_generation else None,
        )

    def _cameras_received(self, data, error):
        if error:
            self.statusBar().showMessage(error, 5000)
            return
        cameras = data.get("cameras", [])
        self.max_cameras = data.get("max_cameras", 8)
        self.camera_profiles = cameras
        valid_ids = {camera["id"] for camera in cameras}
        if self.selected_camera_id not in valid_ids:
            self.selected_camera_id = cameras[0]["id"] if cameras else ""
            self._load_selected_camera()
        self._refresh_camera_selector()
        self._refresh_camera_tiles()
        self._update_selected_status()

    def _refresh_camera_selector(self):
        items = [(camera["name"], camera["id"]) for camera in self.camera_profiles]
        existing = [
            (self.camera_selector.itemText(index), self.camera_selector.itemData(index))
            for index in range(self.camera_selector.count())
        ]
        self.camera_selector.blockSignals(True)
        if existing != items:
            self.camera_selector.clear()
            for name, camera_id in items:
                self.camera_selector.addItem(name, camera_id)
        index = self.camera_selector.findData(self.selected_camera_id)
        self.camera_selector.setCurrentIndex(index)
        self.camera_selector.blockSignals(False)
        self.delete_camera_button.setEnabled(bool(self.selected_camera_id))
        self.new_camera_button.setEnabled(len(items) < self.max_cameras)
        self.new_camera_button.setText(
            "Neue Kamera"
            if len(items) < self.max_cameras
            else f"Kameralimit erreicht ({self.max_cameras})"
        )

    def _refresh_camera_tiles(self):
        ids = {camera["id"] for camera in self.camera_profiles}
        for camera_id in tuple(self.camera_tiles):
            if camera_id not in ids:
                tile = self.camera_tiles.pop(camera_id)
                self.preview_grid.removeWidget(tile)
                tile.deleteLater()
        for index, camera in enumerate(self.camera_profiles):
            tile = self.camera_tiles.get(camera["id"])
            if tile is None:
                tile = CameraTile(camera["id"])
                tile.activated.connect(self.select_camera)
                tile.target_activated.connect(self._tile_target_selected)
                tile.follow_requested.connect(self._toggle_camera_follow)
                self.camera_tiles[camera["id"]] = tile
            self.preview_grid.addWidget(tile, index // 2, index % 2)
            tile.set_camera(camera, camera["id"] in self._follow_pending)
            tile.set_selected(camera["id"] == self.selected_camera_id)

    def refresh_frames(self):
        if not self.vault_unlocked:
            return
        with self.backend.camera_runtimes_lock:
            runtimes = dict(self.backend.camera_runtimes)
        for camera_id, tile in self.camera_tiles.items():
            runtime = runtimes.get(camera_id)
            if runtime is not None:
                frame, received_at, targets, selected = runtime.get_native_preview()
                tile.set_frame(frame, received_at, targets, selected)

    def _camera_selected(self, index):
        camera_id = self.camera_selector.itemData(index)
        if camera_id and camera_id != self.selected_camera_id:
            self.select_camera(camera_id)

    def select_camera(self, camera_id):
        if camera_id == self.selected_camera_id:
            return
        self.selected_camera_id = camera_id
        for tile_id, tile in self.camera_tiles.items():
            tile.set_selected(tile_id == camera_id)
        self._refresh_camera_selector()
        self._load_selected_camera()
        self._update_selected_status()
        if camera_id:
            self.load_presets()

    def _stream_type_changed(self, *_args):
        protocol = self.stream_type.currentData()
        for widget, visible in (
            (self.rtsp_url, protocol in {"rtsp", "rtmp"}),
            (self.stream_address, protocol in {"udp", "tcp", "srt"}),
            (self.stream_port, protocol in {"udp", "tcp", "srt"}),
            (self.stream_mode, protocol == "srt"),
            (self.stream_id, protocol == "srt"),
            (self.stream_passphrase, protocol == "srt"),
            (self.stream_sdp, protocol == "sdp"),
        ):
            widget.setVisible(visible)
            self.stream_form.labelForField(widget).setVisible(visible)

    def _load_selected_camera(self):
        camera = self._selected_camera()
        self._loading_camera = True
        self._revealed_network_stream = None
        self.stream_address.clear()
        self.stream_port.setValue(0)
        self.stream_mode.setCurrentIndex(0)
        self.stream_id.clear()
        self.stream_passphrase.clear()
        self.stream_sdp.clear()
        if camera is None:
            self.camera_name.clear()
            self.rtsp_url.clear()
            self.stream_type.setCurrentIndex(0)
            self._select_video_device("cpu")
            self.onvif_host.clear()
            self.onvif_port.setValue(80)
            self.onvif_username.clear()
            self.onvif_password.clear()
            self.tracking_mode.setCurrentIndex(0)
            self.detection_interval.setValue(500)
            self.person_model.setCurrentIndex(max(0, self.person_model.findData("yolo11n")))
            self._set_input_combo(self.fullscreen_input, "")
            self._set_input_combo(self.presentation_input, "")
            self._loading_camera = False
            self._load_follow_form({})
            return
        self.camera_name.setText(camera.get("name", ""))
        self._select_video_device(camera.get("video_device", "cpu"))
        self.stream_type.setCurrentIndex(
            max(0, self.stream_type.findData(camera.get("stream_protocol", "rtsp")))
        )
        self.stream_mode.setCurrentIndex(
            max(0, self.stream_mode.findData(camera.get("stream_mode", "caller")))
        )
        self.rtsp_url.clear()
        self.rtsp_url.setPlaceholderText(
            "Gespeichert · leer lassen zum Beibehalten"
            if camera.get("rtsp_saved")
            else "rtsp://…"
        )
        self.onvif_host.setText(camera.get("onvif_host", ""))
        self.onvif_port.setValue(camera.get("onvif_port", 80))
        self.onvif_username.setText(camera.get("onvif_username", ""))
        self.onvif_password.clear()
        self.onvif_password.setPlaceholderText(
            "Gespeichert · leer lassen zum Beibehalten"
            if camera.get("onvif_password_saved")
            else ""
        )
        self.tracking_mode.setCurrentIndex(
            max(0, self.tracking_mode.findData(camera.get("tracking_mode", "full_body")))
        )
        self.detection_interval.setValue(camera.get("detection_interval_ms", 500))
        self.person_model.setCurrentIndex(
            max(0, self.person_model.findData(camera.get("person_model_id", "yolo11n")))
        )
        self._set_input_combo(self.fullscreen_input, camera.get("vmix_fullscreen_input", ""))
        self._set_input_combo(
            self.presentation_input,
            camera.get("vmix_presentation_input", ""),
        )
        self._load_follow_form(camera)
        self._loading_camera = False

    def _set_input_combo(self, combo, selected):
        combo.clear()
        combo.addItem("Nicht zugeordnet", "")
        for item in self.vmix_inputs:
            combo.addItem(f"{item['number']} · {item['title']}", item["key"])
        if selected and combo.findData(selected) < 0:
            combo.addItem(selected, selected)
        index = combo.findData(selected or "")
        combo.setCurrentIndex(max(0, index))
        if combo.isEditable():
            combo.setEditText(combo.currentText())

    def new_camera(self):
        self.selected_camera_id = ""
        self.camera_selector.setCurrentIndex(-1)
        self._load_selected_camera()
        self.statusBar().showMessage("Neue Kamera hinzufügen", 4000)

    def save_camera(self):
        camera = self._selected_camera()
        protocol = self.stream_type.currentData()
        if protocol in {"rtsp", "rtmp"}:
            stream_url = self.rtsp_url.text().strip()
            if stream_url and protocol == "rtmp" and not stream_url.startswith("rtmp://"):
                self.statusBar().showMessage("Eine RTMP-URL eingeben", 8000)
                return
        elif protocol == "sdp":
            sdp = self.stream_sdp.toPlainText().strip().encode("utf-8")
            if len(sdp) > MAX_SDP_BYTES or b"\x00" in sdp:
                self.statusBar().showMessage("RTP-SDP ist ungültig oder zu groß", 8000)
                return
            stream_url = "sdp://" + base64.b64encode(sdp).decode("ascii") if sdp else ""
        elif (
            self.stream_address.text().strip()
            or self.stream_port.value()
            or (protocol == "srt" and (self.stream_id.text() or self.stream_passphrase.text()))
        ):
            try:
                stream_url = network_stream_url(
                    protocol, self.stream_address.text(), self.stream_port.value()
                )
            except ValueError as exc:
                self.statusBar().showMessage(str(exc), 8000)
                return
            if protocol == "srt":
                options = {"mode": self.stream_mode.currentData()}
                if self.stream_id.text():
                    options["streamid"] = self.stream_id.text()
                if self.stream_passphrase.text():
                    options["passphrase"] = self.stream_passphrase.text()
                stream_url += "?" + urlencode(options)
            if self._revealed_network_stream:
                original_url, original_base = self._revealed_network_stream
                if stream_url == original_base:
                    stream_url = original_url
        else:
            stream_url = ""
        if (
            not stream_url
            and camera
            and camera.get("rtsp_saved")
            and (
                protocol != camera.get("stream_protocol", "rtsp")
                or (
                    protocol == "srt"
                    and self.stream_mode.currentData() != camera.get("stream_mode", "caller")
                )
            )
        ):
            self.statusBar().showMessage(
                "Für das neue Protokoll die Videoquelle eingeben", 8000
            )
            return
        payload = {
            "name": self.camera_name.text().strip(),
            "rtsp_url": stream_url,
            "video_device": self.video_device.currentData() or "cpu",
            "onvif_host": self.onvif_host.text().strip(),
            "onvif_port": self.onvif_port.value(),
            "onvif_username": self.onvif_username.text().strip(),
            "onvif_password": self.onvif_password.text(),
            "tracking_mode": self.tracking_mode.currentData(),
            "detection_interval_ms": self.detection_interval.value(),
            "person_model_id": self.person_model.currentData() or "yolo11n",
            "vmix_fullscreen_input": self.fullscreen_input.currentData() or self.fullscreen_input.currentText(),
            "vmix_presentation_input": self.presentation_input.currentData() or self.presentation_input.currentText(),
            **self._follow_values(),
        }
        if self.selected_camera_id:
            path = f"/api/cameras/{self.selected_camera_id}"
            method = "PUT"
        else:
            path = "/api/cameras"
            method = "POST"

        def finished(data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
                return
            if data.get("id"):
                self.selected_camera_id = data["id"]
            self.rtsp_url.clear()
            self.stream_address.clear()
            self.stream_port.setValue(0)
            self.stream_id.clear()
            self.stream_passphrase.clear()
            self.stream_sdp.clear()
            self._revealed_network_stream = None
            self.onvif_password.clear()
            self.refresh_status()
            self.statusBar().showMessage("Kamera gespeichert", 5000)

        self.api.request(method, path, payload, finished)

    def delete_camera(self):
        camera = self._selected_camera()
        if not camera:
            return
        answer = QMessageBox.question(
            self,
            "Kamera löschen",
            f"„{camera['name']}“ und ihre Einstellungen löschen?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.api.request(
            "DELETE",
            f"/api/cameras/{camera['id']}",
            callback=lambda _data, error: self._after_camera_delete(camera, error),
        )

    def _after_camera_delete(self, camera, error):
        if error:
            self.statusBar().showMessage(error, 8000)
        else:
            self.selected_camera_id = ""
            self.refresh_status()
            self.statusBar().showMessage(f"„{camera['name']}“ gelöscht", 5000)

    def reveal_camera_credentials(self):
        if not self.selected_camera_id:
            return
        password, ok = QInputDialog.getText(
            self,
            "Zugangsdaten anzeigen",
            "Master-Passwort:",
            QLineEdit.EchoMode.Password,
        )
        if not ok:
            return
        self.api.request(
            "POST",
            f"/api/cameras/{self.selected_camera_id}/reveal",
            {"master_password": password},
            self._credentials_received,
        )

    def _credentials_received(self, data, error):
        if error:
            self.statusBar().showMessage(error, 8000)
            return
        url = data.get("rtsp_url", "")
        protocol = self.stream_type.currentData()
        camera = self._selected_camera()
        if url and camera and protocol != camera.get("stream_protocol", "rtsp"):
            self.statusBar().showMessage(
                "Zum Anzeigen zuerst das gespeicherte Protokoll wählen", 8000
            )
            return
        if url and protocol == "sdp":
            try:
                data_bytes = base64.b64decode(url[6:], validate=True)
                text = data_bytes.decode("utf-8")
                if not url.startswith("sdp://") or len(data_bytes) > MAX_SDP_BYTES:
                    raise ValueError("Ungültiges RTP-SDP")
            except (ValueError, UnicodeDecodeError, binascii.Error):
                self.statusBar().showMessage("Gespeicherte RTP-SDP ist ungültig", 8000)
                return
            self.stream_sdp.setPlainText(text)
        elif url:
            try:
                parts = urlsplit(url)
                if protocol != "rtsp" and parts.scheme != protocol:
                    raise ValueError("Protokoll stimmt nicht mit gespeicherter Quelle überein")
                if protocol in {"udp", "tcp", "srt"}:
                    base = network_stream_url(
                        protocol, parts.hostname or "", parts.port or 0
                    )
                    if protocol == "srt":
                        options = parse_qs(parts.query, keep_blank_values=True)
                        mode = options.get("mode", ["caller"])[0]
                        self.stream_mode.setCurrentIndex(
                            max(0, self.stream_mode.findData(mode))
                        )
                        self.stream_id.setText(options.get("streamid", [""])[0])
                        self.stream_passphrase.setText(options.get("passphrase", [""])[0])
                        params = {"mode": mode}
                        if self.stream_id.text():
                            params["streamid"] = self.stream_id.text()
                        if self.stream_passphrase.text():
                            params["passphrase"] = self.stream_passphrase.text()
                        base += "?" + urlencode(params)
            except ValueError:
                self.statusBar().showMessage("Gespeicherte Stream-Adresse ist ungültig", 8000)
                return
        if protocol in {"udp", "tcp", "srt"} and url:
            self.stream_address.setText(parts.hostname or "")
            self.stream_port.setValue(parts.port or 0)
            self._revealed_network_stream = (url, base)
        elif protocol != "sdp":
            self.rtsp_url.setText(url)
        self.onvif_password.setText(data.get("onvif_password", ""))
        self.statusBar().showMessage("Zugangsdaten nur für diese Sitzung angezeigt", 5000)

    def delete_camera_credential(self, kind):
        if not self.selected_camera_id:
            return
        label = "Videoquelle" if kind == "rtsp" else "ONVIF-Passwort"
        answer = QMessageBox.question(
            self,
            f"{label} löschen",
            f"{label} dauerhaft aus dem Tresor löschen?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.api.request(
            "POST",
            f"/api/cameras/{self.selected_camera_id}/credentials/delete",
            {"kind": kind},
            lambda _data, error: self._credential_deleted(kind, error),
        )

    def _credential_deleted(self, kind, error):
        if error:
            self.statusBar().showMessage(error, 8000)
            return
        (self.rtsp_url if kind == "rtsp" else self.onvif_password).clear()
        if kind == "rtsp":
            self.stream_address.clear()
            self.stream_port.setValue(0)
            self.stream_id.clear()
            self.stream_passphrase.clear()
            self.stream_sdp.clear()
            self._revealed_network_stream = None
        self.refresh_status()

    def _follow_values(self):
        return {
            "zone": self.legacy_zone.copy(),
            "target_frame_height": self.tracking_preview.target_frame_height,
            "center_tolerance_px": self.center_tolerance.value(),
            "follow_speed": self.follow_speed.value() / 100,
            "pan_pulse_ms": self.pan_pulse.value(),
            "pan_pause_ms": self.pan_pause.value(),
            "zoom_tolerance_percent": self.zoom_tolerance.value(),
            "zoom_delay_seconds": self.zoom_delay.value(),
            "zoom_speed": self.zoom_speed.value() / 100,
            "zoom_pulse_ms": self.zoom_pulse.value(),
            "zoom_pause_ms": self.zoom_pause.value(),
            "lost_target_action": self.lost_action.currentData(),
            "lost_target_delay_seconds": self.lost_delay.value(),
            "preset_token": self.preset_selector.currentData() or None,
        }

    def _load_follow_form(self, camera):
        self.legacy_zone = camera.get(
            "zone",
            {"left": 0.3, "top": 0.15, "right": 0.7, "bottom": 0.85},
        ).copy()
        self.tracking_preview.set_composition(
            camera.get("target_frame_height", 0.82),
            camera.get("center_tolerance_px", 150),
        )
        self.center_tolerance.setValue(camera.get("center_tolerance_px", 150))
        self.follow_speed.setValue(round(camera.get("follow_speed", 0.15) * 100))
        self.pan_pulse.setValue(camera.get("pan_pulse_ms", 300))
        self.pan_pause.setValue(camera.get("pan_pause_ms", 100))
        self.zoom_tolerance.setValue(camera.get("zoom_tolerance_percent", 10))
        self.zoom_delay.setValue(camera.get("zoom_delay_seconds", 0))
        zoom_speed = camera.get("zoom_speed")
        self.zoom_speed.setValue(
            round(100 * (
                zoom_speed if zoom_speed is not None
                else min(camera.get("follow_speed", 0.15), 0.15)
            ))
        )
        self.zoom_pulse.setValue(camera.get("zoom_pulse_ms", 200))
        self.zoom_pause.setValue(camera.get("zoom_pause_ms", 500))
        self.lost_action.setCurrentIndex(
            max(0, self.lost_action.findData(camera.get("lost_target_action", "preset")))
        )
        self.lost_delay.setValue(camera.get("lost_target_delay_seconds", 3))
        self.preset_selector.clear()
        self.preset_selector.addItem("Kein Preset", "")
        self.preset_selector.setCurrentIndex(0)
        self._update_tracking_preview()

    def _update_tracking_preview(self, *_args):
        if not hasattr(self, "tracking_preview"):
            return
        self.tracking_preview.set_composition(
            self.tracking_preview.target_frame_height,
            self.center_tolerance.value(),
        )
        self._composition_target_frame_changed(
            self.tracking_preview.target_frame_height
        )

    def _composition_target_frame_changed(self, height):
        self.target_frame_status.setText(
            f"Zielrahmen: Höhe {height:.0%} · Höhe/Breite 2:1 · "
            f"Anker-Toleranz {self.center_tolerance.value()} Quellpixel"
        )

    def save_follow_settings(self):
        if not self.selected_camera_id:
            self.statusBar().showMessage("Bitte zuerst eine Kamera auswählen", 5000)
            return
        values = self._follow_values()
        payload = {
            "target_frame_height": values["target_frame_height"],
            "center_tolerance_px": values["center_tolerance_px"],
            "speed": values["follow_speed"],
            "pan_pulse_ms": values["pan_pulse_ms"],
            "pan_pause_ms": values["pan_pause_ms"],
            "zoom_tolerance_percent": values["zoom_tolerance_percent"],
            "zoom_delay_seconds": values["zoom_delay_seconds"],
            "zoom_speed": values["zoom_speed"],
            "zoom_pulse_ms": values["zoom_pulse_ms"],
            "zoom_pause_ms": values["zoom_pause_ms"],
            "lost_target_action": values["lost_target_action"],
            "lost_target_delay_seconds": values["lost_target_delay_seconds"],
            "preset_token": values["preset_token"],
        }
        self.api.request(
            "POST",
            f"/api/cameras/{self.selected_camera_id}/follow/config",
            payload,
            lambda _data, error: self.statusBar().showMessage(
                error or "Follow-Einstellungen gespeichert",
                6000,
            ),
        )

    def start_calibration(self):
        answer = QMessageBox.question(
            self, "Kamera kalibrieren",
            "Auto-Follow muss ausgeschaltet sein. Die Kamera speichert ein neues Preset, "
            "schwenkt kurz nach rechts und links, neigt sich auf und ab und zoomt heraus. Es gibt keine "
            "Schwenkgrenzen. Nur starten, wenn der Bewegungsbereich frei und sicher ist. "
            "Während der Kameramessung sollen Personen nicht vor der Kamera laufen. "
            "Das Videobild soll feste Details enthalten; etwas hineinzoomen, damit "
            "Herauszoomen möglich ist. Du kannst jederzeit abbrechen.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._calibration_action("start")

    def observe_calibration(self):
        answer = QMessageBox.question(
            self, "Personenbewegung messen",
            "Ist die Kamera zum Preset zurückgekehrt und steht still? Wähle die Person "
            "im Kamerabild aus. Sie soll sich anschließend 20 Sekunden lang wie üblich "
            "bewegen. Auto-Follow bleibt dabei aus.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._calibration_action("observe")

    def apply_calibration(self):
        answer = QMessageBox.question(
            self, "Kalibrierung übernehmen",
            "Die angezeigten Vorschläge und das neue Rückkehr-Preset speichern? "
            "Die Werte sind Näherungen und müssen anschließend praktisch geprüft werden.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._calibration_action("apply")

    def _calibration_action(self, action):
        camera_id = self.selected_camera_id
        if not camera_id or camera_id in self._calibration_pending:
            return
        self._calibration_pending.add(camera_id)
        self._update_selected_status()

        def finished(_data, error):
            self._calibration_pending.discard(camera_id)
            self.statusBar().showMessage(error or "Kalibrierung aktualisiert", 8000)
            if action == "apply" and not error:
                def reload_form(data, request_error):
                    self._cameras_received(data, request_error)
                    if not request_error and self.selected_camera_id == camera_id:
                        self._load_selected_camera()
                        self.load_presets()

                self.api.request("GET", "/api/cameras", callback=reload_form)
            else:
                self.refresh_status()

        self.api.request("POST", f"/api/cameras/{camera_id}/calibration/{action}", {}, finished)

    def _tile_target_selected(self, camera_id, target_id):
        self.select_camera(camera_id)
        self.select_target(target_id)

    def select_target(self, target_id):
        if not self.selected_camera_id:
            return
        self.api.request(
            "POST",
            f"/api/cameras/{self.selected_camera_id}/target",
            {"target_id": target_id},
            lambda _data, error: self.statusBar().showMessage(
                error or ("Ziel ausgewählt" if target_id is not None else "Ziel gelöst"),
                5000,
            ),
        )

    def toggle_follow(self):
        self._toggle_camera_follow(self.selected_camera_id)

    def _toggle_camera_follow(self, camera_id):
        camera = next(
            (item for item in self.camera_profiles if item["id"] == camera_id), None
        )
        if not camera or camera_id in self._follow_pending:
            return
        if not camera.get("follow_enabled") and not (
            camera.get("connected") and camera.get("onvif_configured")
        ):
            return
        ticket = object()
        self._follow_pending[camera_id] = ticket
        self._refresh_camera_tiles()
        self._update_selected_status()

        def finished(data, error):
            if self._follow_pending.get(camera_id) is not ticket:
                return
            del self._follow_pending[camera_id]
            if not error and not isinstance(data.get("enabled"), bool):
                error = "Ungültige Auto-Follow-Antwort"
            if not error:
                current = next(
                    (item for item in self.camera_profiles if item["id"] == camera_id), None
                )
                if current is not None:
                    current["follow_enabled"] = data["enabled"]
            self.statusBar().showMessage(error or "Auto-Follow aktualisiert", 6000)
            self._refresh_camera_tiles()
            self._update_selected_status()
            self.refresh_status()

        self.api.request(
            "POST",
            f"/api/cameras/{camera_id}/follow",
            {"enabled": not camera.get("follow_enabled", False)},
            finished,
        )

    def send_ptz(self, command):
        if not self.selected_camera_id:
            return
        self.api.request(
            "POST",
            f"/api/cameras/{self.selected_camera_id}/ptz",
            command,
            lambda _data, error: self.statusBar().showMessage(error, 6000) if error else None,
        )

    def load_presets(self):
        camera = self._selected_camera()
        if not camera or not camera.get("onvif_configured"):
            return

        def finished(data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
                return
            selected = (
                self.pending_preset_token
                or camera.get("fallback_preset_token")
                or self.preset_selector.currentData()
            )
            self.preset_selector.blockSignals(True)
            self.preset_selector.clear()
            self.preset_selector.addItem("Kein Preset", "")
            for preset in data:
                self.preset_selector.addItem(preset["name"], preset["token"])
            index = self.preset_selector.findData(selected)
            self.preset_selector.setCurrentIndex(max(0, index))
            self.preset_selector.blockSignals(False)
            self.pending_preset_token = ""

        self.api.request(
            "GET",
            f"/api/cameras/{camera['id']}/presets",
            callback=finished,
        )

    def _preset_changed(self, _index):
        if not self._loading_camera and self.selected_camera_id:
            self.save_follow_settings()

    def save_preset(self):
        if not self.selected_camera_id:
            return
        name, ok = QInputDialog.getText(self, "Preset speichern", "Preset-Name:")
        if not ok or not name.strip():
            return

        def saved(data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
                return
            self.pending_preset_token = data.get("token", "")
            self.load_presets()
            self.statusBar().showMessage("Preset gespeichert", 5000)

        self.api.request(
            "POST",
            f"/api/cameras/{self.selected_camera_id}/presets/save",
            {"name": name.strip()},
            saved,
        )

    def goto_preset(self):
        token = self.preset_selector.currentData()
        if not token or not self.selected_camera_id:
            self.statusBar().showMessage("Bitte zuerst ein Preset auswählen", 5000)
            return
        self.api.request(
            "POST",
            f"/api/cameras/{self.selected_camera_id}/presets/goto",
            {"token": token},
            lambda _data, error: self.statusBar().showMessage(
                error or "Preset wird angefahren",
                5000,
            ),
        )

    def load_director_settings(self):
        self.api.request("GET", "/api/director", callback=self._director_settings_received)

    def _director_settings_received(self, data, error):
        if error:
            if "423" not in error:
                self.statusBar().showMessage(error, 6000)
            return
        self.vmix_host.setText(data.get("vmix_host", "127.0.0.1"))
        self.vmix_port.setValue(data.get("vmix_port", 8088))
        self.director_dwell.setValue(data.get("switch_dwell_ms", 500))
        self.director_enabled.setChecked(data.get("enabled", False))
        self._director_status_received(data, "")

    def save_director_settings(self):
        payload = {
            "enabled": self.director_enabled.isChecked(),
            "vmix_host": self.vmix_host.text().strip(),
            "vmix_port": self.vmix_port.value(),
            "switch_dwell_ms": self.director_dwell.value(),
        }
        self.api.request(
            "PUT",
            "/api/director",
            payload,
            lambda data, error: self._director_save_finished(data, error),
        )

    def _director_save_finished(self, data, error):
        if error:
            self.statusBar().showMessage(error, 8000)
        else:
            self._director_status_received(data, "")
            self.statusBar().showMessage("Director-Einstellungen gespeichert", 5000)

    def _director_status_received(self, data, error):
        if error:
            self.director_status.setText(error)
            self.director_toggle_button.setEnabled(False)
            return
        if not self._director_pending:
            self._director_running = bool(data.get("enabled"))
            self.director_toggle_button.setText(
                "Auto-Director stoppen" if self._director_running else "Auto-Director starten"
            )
            self.director_toggle_button.setEnabled(True)
        self.director_status.setText(
            f"{'Aktiv' if data.get('enabled') else 'Aus'} · "
            f"{data.get('error') or data.get('active_input_title') or 'Warte auf vMix'}"
        )

    def toggle_director(self):
        if self._director_pending:
            return
        self._director_generation += 1
        self._director_pending = True
        self.director_toggle_button.setEnabled(False)

        def finished(data, error):
            self._director_pending = False
            if error:
                self.statusBar().showMessage(error, 8000)
                self.director_toggle_button.setEnabled(True)
                return
            self.director_enabled.setChecked(bool(data.get("enabled")))
            self._director_status_received(data, "")

        self.api.request(
            "POST", "/api/director/enabled",
            {"enabled": not self._director_running}, finished,
        )

    def _network_status_received(self, data, error):
        if self._network_pending:
            return
        if error:
            self.network_api_status.setText(error)
            self.network_api_button.setEnabled(False)
            return
        self._network_running = bool(data.get("running"))
        addresses = []
        if self._network_running:
            for address in QNetworkInterface.allAddresses():
                try:
                    ip = ipaddress.ip_address(address.toString())
                except ValueError:
                    continue
                if not ip.is_loopback and any(ip in network for network in ALLOWED_NETWORKS):
                    addresses.append(f"http://{ip}:{data['port']}")
            locations = ", ".join(sorted(set(addresses)))
            status = f"Läuft: {locations}" if locations else f"Läuft auf Port {data['port']} (keine LAN-IP gefunden)"
        else:
            status = data.get("error") or "Netzwerk-API aus"
        self.network_api_status.setText(status)
        if not self._network_running:
            self.network_api_key.clear()
        self.network_api_port.setEnabled(not self._network_running)
        self.network_api_rotate.setEnabled(self._network_running)
        self.network_api_button.setText(
            "Netzwerk-API stoppen" if self._network_running else "Netzwerk-API starten"
        )
        self.network_api_button.setEnabled(True)

    def toggle_network_api(self):
        if self._network_pending:
            return
        self._network_generation += 1
        starting = not self._network_running
        self._network_pending = True
        self.network_api_button.setEnabled(False)
        self.network_api_rotate.setEnabled(False)

        def finished(data, error):
            self._network_pending = False
            if error:
                self.network_api_button.setEnabled(True)
                self.network_api_rotate.setEnabled(self._network_running)
                self.network_api_status.setText(error)
                return
            self._network_status_received(data, "")
            if starting:
                self.network_api_key.setText(data.get("key", ""))

        self.api.request(
            "POST",
            "/api/network/start" if starting else "/api/network/stop",
            {"port": self.network_api_port.value()} if starting else {},
            finished,
        )

    def rotate_network_api_key(self):
        if self._network_pending or not self._network_running:
            return
        self._network_generation += 1
        self._network_pending = True
        self.network_api_button.setEnabled(False)
        self.network_api_rotate.setEnabled(False)

        def finished(data, error):
            self._network_pending = False
            self.network_api_button.setEnabled(True)
            self.network_api_rotate.setEnabled(True)
            if error:
                self.network_api_status.setText(error)
                return
            self.network_api_key.setText(data["key"])
            self.statusBar().showMessage("Neuer API-Schlüssel erzeugt", 5000)

        self.api.request("POST", "/api/network/rotate-key", {}, finished)

    def load_vmix_inputs(self):
        def loaded(data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
                return
            self.vmix_inputs = data.get("inputs", [])
            self._load_selected_camera()
            self.statusBar().showMessage(
                f"{len(self.vmix_inputs)} vMix-Inputs geladen",
                5000,
            )

        def saved(_data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
                return
            self.api.request("GET", "/api/director/inputs", callback=loaded)

        payload = {
            "enabled": self.director_enabled.isChecked(),
            "vmix_host": self.vmix_host.text().strip(),
            "vmix_port": self.vmix_port.value(),
            "switch_dwell_ms": self.director_dwell.value(),
        }
        self.api.request("PUT", "/api/director", payload, saved)

    def load_models(self):
        if not self.vault_unlocked:
            return
        self.api.request("GET", "/api/models", callback=self._models_received)

    def _models_received(self, data, error):
        if error:
            self.statusBar().showMessage(error, 8000)
            return
        self.model_catalog = data.get("models", [])
        current = self.person_model.currentData()
        self.person_model.blockSignals(True)
        self.person_model.clear()
        for model in self.model_catalog:
            if model["target"] == "person":
                self.person_model.addItem(
                    f"{model['name']} · {'lokal' if model['installed'] else 'Download nötig'}",
                    model["id"],
                )
        index = self.person_model.findData(current)
        self.person_model.setCurrentIndex(max(0, index))
        self.person_model.blockSignals(False)
        camera = self._selected_camera()
        if camera:
            camera_model_index = self.person_model.findData(camera.get("person_model_id"))
            if camera_model_index >= 0:
                self.person_model.setCurrentIndex(camera_model_index)
        self.render_models()

    def render_models(self):
        query = self.model_search.text().strip().casefold()
        self.model_list.clear()
        for model in self.model_catalog:
            search_text = " ".join(
                str(model.get(key, ""))
                for key in ("name", "target", "description", "license")
            ).casefold()
            if query and query not in search_text:
                continue
            status = "Installiert" if model["installed"] else "Download nötig"
            item = QListWidgetItem(
                f"{model['name']} · {model['target']} · {model['license']} · {status}"
            )
            item.setData(Qt.ItemDataRole.UserRole, model["id"])
            self.model_list.addItem(item)
        if self.model_catalog:
            self.model_detail.setText(
                f"{len(self.model_catalog)} geprüfte Modelle. Für Personen: YOLO11n oder MediaPipe; Gesicht nutzt YuNet."
            )

    def _model_selected(self, item, _previous):
        model_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        model = next(
            (entry for entry in self.model_catalog if entry["id"] == model_id),
            None,
        )
        if model:
            self.model_detail.setText(
                f"{model['name']} · {model['target']} · {model['license']}\n"
                f"{model['description']}\n"
                f"{'Installiert' if model['installed'] else 'Download erforderlich'}"
            )

    def select_model_for_camera(self):
        item = self.model_list.currentItem()
        if item is None:
            return
        model_id = item.data(Qt.ItemDataRole.UserRole)
        model = next(
            (entry for entry in self.model_catalog if entry["id"] == model_id),
            None,
        )
        if model is None:
            return
        if model["target"] == "person":
            index = self.person_model.findData(model_id)
            if index >= 0:
                self.person_model.setCurrentIndex(index)
            self.tracking_mode.setCurrentIndex(
                max(0, self.tracking_mode.findData("full_body"))
            )
        else:
            self.tracking_mode.setCurrentIndex(
                max(0, self.tracking_mode.findData("face"))
            )
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage(
            "Modellauswahl wird beim Speichern der Kamera übernommen",
            5000,
        )

    def download_selected_model(self):
        item = self.model_list.currentItem()
        if item is None:
            return
        model_id = item.data(Qt.ItemDataRole.UserRole)
        model = next(
            (entry for entry in self.model_catalog if entry["id"] == model_id),
            None,
        )
        if model is None or model["installed"]:
            return

        def downloaded(data, error):
            if error:
                self.model_detail.setText(error)
                return
            self.statusBar().showMessage(
                f"Modell geladen ({data.get('size_bytes', 0) / 1024 / 1024:.1f} MB)",
                7000,
            )
            self.load_models()

        self.api.request(
            "POST",
            f"/api/models/{model_id}/download",
            {},
            downloaded,
        )

    def _inference_device_changed(self, _index):
        if self.vault_unlocked:
            self.inference_status.setText(
                "Änderung noch nicht gespeichert. YuNet für Gesicht/Kopfausrichtung bleibt auf der CPU."
            )

    def _select_video_device(self, device):
        index = self.video_device.findData(device)
        if index < 0:
            self.video_device.addItem(f"{device} · derzeit nicht verfügbar", device)
            index = self.video_device.findData(device)
        self.video_device.setCurrentIndex(index)

    def load_video_devices(self):
        if not self.vault_unlocked:
            return

        def finished(data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
                return
            selected = self.video_device.currentData() or "cpu"
            self.video_device.clear()
            for device in data["devices"]:
                self.video_device.addItem(device["name"], device["id"])
            self._select_video_device(selected)

        self.api.request("GET", "/api/video-devices", callback=finished)

    def retry_camera_video(self):
        camera_id = self.selected_camera_id
        if not camera_id:
            return

        def finished(_data, error):
            self.statusBar().showMessage(
                error or "Videostream wird erneut verbunden", 8000 if error else 4000
            )
            self.refresh_status()

        self.api.request("POST", f"/api/cameras/{camera_id}/video/retry", {}, finished)

    def load_inference_devices(self):
        if not self.vault_unlocked:
            return

        def finished(data, error):
            if error:
                self.inference_status.setText(error)
                return
            selected = data.get("selected_device", "cpu")
            self.inference_device.blockSignals(True)
            self.inference_device.clear()
            for device in data.get("devices", []):
                self.inference_device.addItem(device["name"], device["id"])
            index = self.inference_device.findData(selected)
            if index < 0 and selected:
                self.inference_device.addItem(
                    f"{selected} · derzeit nicht verfügbar",
                    selected,
                )
                index = self.inference_device.count() - 1
            self.inference_device.setCurrentIndex(max(0, index))
            self.inference_device.blockSignals(False)
            if len(data.get("devices", [])) == 1:
                self.inference_status.setText(
                    "Auf diesem Build ist derzeit nur CPU-Inferenz verfügbar."
                )
            elif not data.get("selected_available", True):
                self.inference_status.setText(
                    "Das gespeicherte Gerät ist nicht verfügbar; wähle ein erkanntes Gerät."
                )
            else:
                self.inference_status.setText(
                    "Geräteauswahl gilt für die Personenmodelle; die Änderung wird beim nächsten Modelllauf aktiv."
                )

        self.api.request("GET", "/api/inference", callback=finished)

    def save_inference_device(self):
        device = self.inference_device.currentData()
        if not device:
            return
        self.api.request(
            "PUT",
            "/api/inference",
            {"device": device},
            lambda data, error: self._inference_saved(data, error),
        )

    def _inference_saved(self, data, error):
        if error:
            self.inference_status.setText(error)
            return
        self.load_inference_devices()
        self.statusBar().showMessage("Rechengerät gespeichert", 5000)

    def lock_vault(self):
        def finished(data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
                return
            self.show_vault(data.get("warning", ""))

        self.api.request(
            "POST",
            "/api/vault/lock",
            {},
            finished,
        )

    def change_master_password(self):
        current = self.master_current.text()
        new = self.master_new.text()
        confirmation = self.master_new_confirm.text()
        if not new:
            self.statusBar().showMessage("Bitte ein neues Master-Passwort eingeben", 5000)
            return
        if new != confirmation:
            self.statusBar().showMessage("Neue Master-Passwörter stimmen nicht überein", 5000)
            return

        def finished(_data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
            else:
                self.master_current.clear()
                self.master_new.clear()
                self.master_new_confirm.clear()
                self.statusBar().showMessage("Master-Passwort geändert", 5000)

        self.api.request(
            "POST",
            "/api/vault/change-password",
            {
                "current_password": current,
                "new_password": new,
                "confirmation": confirmation,
            },
            finished,
        )

    def delete_vault(self):
        password = self.master_current.text()
        if not password:
            password, ok = QInputDialog.getText(
                self,
                "Tresor löschen",
                "Master-Passwort:",
                QLineEdit.EchoMode.Password,
            )
            if not ok:
                return
        answer = QMessageBox.question(
            self,
            "Tresor dauerhaft löschen",
            "Tresor und alle gespeicherten Kamera-Einstellungen dauerhaft löschen?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        def finished(data, error):
            if error:
                self.statusBar().showMessage(error, 8000)
            else:
                self.master_current.clear()
                self.show_vault(data.get("warning", "Tresor gelöscht."))

        self.api.request(
            "POST",
            "/api/vault/delete",
            {"master_password": password},
            finished,
        )

    def _selected_camera(self):
        return next(
            (
                camera
                for camera in self.camera_profiles
                if camera["id"] == self.selected_camera_id
            ),
            None,
        )

    def _update_selected_status(self):
        camera = self._selected_camera()
        if camera is None:
            self.video_retry_button.setEnabled(False)
            self.rtsp_status.setText("Stream: getrennt")
            self.ptz_status.setText("PTZ: getrennt")
            self.tracker_status.setText("Tracker: keine Kamera")
            self.follow_status.setText("Auto-Follow aus")
            self.follow_button.setEnabled(False)
            for button in (self.calibration_start, self.calibration_observe,
                           self.calibration_apply, self.calibration_cancel):
                button.setEnabled(False)
            return
        self.video_retry_button.setEnabled(bool(camera.get("video_stopped")))
        calibration = camera.get("calibration", {})
        phase = calibration.get("phase", "idle")
        text = calibration.get("message") or "Kamera vorbereiten und Kalibrierung starten."
        results = calibration.get("results")
        if results:
            text += (
                f"\nSchwenkreaktion ca. {results['pan_latency_ms']} ms · "
                f"Zoomreaktion ca. {results['zoom_latency_ms']} ms · "
                f"Person {results['person_speed_percent_per_second']} % Bild/s"
                f"\nFollow {results['follow_speed']:.0%} · "
                f"Schwenk {results['pan_pulse_ms']}/{results['pan_pause_ms']} ms · "
                f"Zoom {results['zoom_speed']:.0%}, {results['zoom_pulse_ms']}/"
                f"{results['zoom_pause_ms']} ms"
            )
            if results["warnings"]:
                text += "\n" + "\n".join(results["warnings"])
        self.calibration_status.setText(text)
        busy = camera["id"] in self._calibration_pending
        self.calibration_start.setEnabled(
            not busy and phase in {"idle", "error", "cancelled", "applied"}
            and camera.get("connected") and not camera.get("follow_enabled")
            and camera.get("onvif_configured")
        )
        self.calibration_observe.setEnabled(not busy and phase == "awaiting_person")
        self.calibration_apply.setEnabled(not busy and phase == "ready")
        self.calibration_cancel.setEnabled(
            not busy and phase in {"measuring", "awaiting_person", "observing", "ready"}
        )
        self.rtsp_status.setText(
            f"Stream: {camera['width']}×{camera['height']} · {round(camera['fps'])} fps"
            if camera.get("connected")
            else f"Stream: {camera.get('error') or 'Getrennt'}"
        )
        self.ptz_status.setText(
            f"PTZ: verbunden · {round(camera['ptz_roundtrip_ms'])} ms"
            if camera.get("ptz_connected") and camera.get("ptz_roundtrip_ms") is not None
            else "PTZ: verbunden"
            if camera.get("ptz_connected")
            else f"PTZ: {camera.get('ptz_error') or 'getrennt'}"
        )
        tracker_detail = camera.get("detection_error")
        if not tracker_detail:
            tracker_detail = (
                f"{camera.get('people', 0)} Ziele · "
                f"{round(camera.get('detection_duration_ms', 0))} ms"
            )
        self.tracker_status.setText(f"Tracker: {tracker_detail}")
        self.follow_status.setText(
            f"{camera.get('follow_state', 'Auto-Follow aus')} · "
            f"{camera.get('follow_error', '')}"
        )
        self.follow_button.setText(
            "Auto-Follow pausieren"
            if camera.get("follow_enabled")
            else "Auto-Follow starten"
        )
        self.follow_button.setEnabled(
            camera["id"] not in self._follow_pending
            and (camera.get("follow_enabled") or phase not in CALIBRATION_ACTIVE_PHASES)
            and bool(
                camera.get("follow_enabled")
                or (camera.get("connected") and camera.get("onvif_configured"))
            )
        )

    def closeEvent(self, event):
        self.closing.emit()
        event.accept()
