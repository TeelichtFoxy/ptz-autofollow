<p align="center">
  <img src="static/app-icon.svg" alt="PTZ Autofollow Logo" width="112">
</p>

<h1 align="center">PTZ Autofollow</h1>

<p align="center">
  Native Desktop-App für Netzwerk-Livebilder, lokale Personenerkennung und
  automatisches ONVIF-PTZ-Tracking.
</p>

<p align="center">
  <a href="https://github.com/TeelichtFoxy/ptz-autofollow/actions/workflows/test.yml">
    <img alt="Cross-platform tests" src="https://github.com/TeelichtFoxy/ptz-autofollow/actions/workflows/test.yml/badge.svg">
  </a>
  <a href="https://github.com/TeelichtFoxy/ptz-autofollow/releases/latest">
    <img alt="Latest release" src="https://img.shields.io/github/v/release/TeelichtFoxy/ptz-autofollow">
  </a>
</p>

**PTZ Autofollow** verbindet lokale Bildverarbeitung mit direkter
Kamerasteuerung – ohne Browserfenster und ohne Cloud-Erkennung.

- Videoeingänge: RTSP, RTMP, SRT, RTP-Multicast sowie MPEG-TS über UDP und TCP
- H.264- und H.265-Livevorschau und lokale Personenverfolgung
- ONVIF-PTZ, mehrere Kameraprofile, Presets sowie einstellbare Zielgröße und
  Zentriertoleranz
- CPU oder verfügbare ONNX-Runtime-Rechengeräte auswählbar
- Native Installer für Windows, Apple-Silicon-macOS und Linux

[Downloads](https://github.com/TeelichtFoxy/ptz-autofollow/releases/latest) ·
[Installation](#plattformen) · [Quellcode starten](#start-aus-dem-quellcode) ·
[Videoquellen](#videoquellen) · [Auto-Follow](#auto-follow-und-ptz)

Diese README beschreibt den aktuellen Quellcode. Ältere Releases unterstützen
gegebenenfalls noch nicht alle hier beschriebenen Videoquellen.

## Plattformen

Die App läuft unter Windows, macOS und Linux. Vorgefertigte Installer gibt es
auf der [GitHub-Releases-Seite](https://github.com/TeelichtFoxy/ptz-autofollow/releases/latest):

- Windows 10/11 (64 Bit): Setup-`.exe`
- macOS (Apple Silicon, ARM64): `.dmg` (Intel-Macs werden nicht unterstützt)
- Linux (x86_64): `.AppImage`

Installer herunterladen, installieren beziehungsweise starten und
**PTZ Autofollow** öffnen. Die App startet in einem nativen Fenster und
öffnet keinen externen Browser. Eine lokale API verbindet Oberfläche und
Kameradienst und lauscht ausschließlich auf dem eigenen Rechner.
Zu jedem Release gehört `SHA256SUMS` zur Integritätsprüfung der Downloads.

Die Installer werden mit Python und den benötigten Bibliotheken gebaut; für
RTMP, SRT und RTP ist ein eigenes FFmpeg-Bundle vorgesehen. Erkennungsmodelle
werden erst bei ihrer Auswahl heruntergeladen. Tresor und Modelle bleiben im
Benutzerprofil und werden durch eine Deinstallation nicht automatisch gelöscht.
Bestehende interne Datei- und Installationsnamen bleiben aus
Kompatibilitätsgründen vorerst unverändert.

Die Installer sind derzeit nicht code-signiert. Windows SmartScreen oder macOS
Gatekeeper können deshalb beim ersten Öffnen eine Warnung zeigen. Lade Installer
nur aus diesem offiziellen Repository herunter. Für Linux kann die
AppImage-Datei ausführbar gemacht und direkt gestartet werden; einige
Distributionen benötigen dafür das FUSE-2-Kompatibilitätspaket.

Eine GitHub-Actions-Testmatrix prüft Windows, Linux und macOS mit Python 3.11
bis 3.14. Release-Installer werden beim Erstellen eines Versions-Tags gebaut.

## Start aus dem Quellcode

Für die manuelle Installation werden Python 3.11 oder neuer und die
Entwicklungsabhängigkeiten benötigt:

```bash
# macOS / Linux
python3 -m venv .venv

# Windows PowerShell
py -3 -m venv .venv
```

Danach die Umgebung aktivieren:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Anschließend auf allen Plattformen:

```bash
python -m pip install -r requirements.txt
python desktop_launcher.py
```

RTSP und MPEG-TS über UDP/TCP verwenden OpenCV. Für RTMP, SRT und RTP wird
zusätzlich ein FFmpeg mit den entsprechenden Protokollen und den H.264- und
H.265-Decodern benötigt. Standardmäßig wird `ffmpeg` im Suchpfad verwendet;
mit `PTZ_FFMPEG` kann der Pfad zur ausführbaren Datei explizit gesetzt werden.
Für RTMP mit H.265 wird Enhanced-RTMP-Unterstützung benötigt. Nicht jedes
FFmpeg-Paket enthält SRT.

Der native Start verwendet kein Browserfenster. Für den Web-Entwicklungsmodus
kann weiterhin `python app.py` gestartet und anschließend
`http://localhost:8765` geöffnet werden.

Videoquelle, ONVIF, Erkennungsziel (Ganzkörper, Oberkörper oder Gesicht) und
Erkennungsintervall (20 bis 5000 ms) lassen sich in der nativen Oberfläche
konfigurieren. Die Erkennungsmodelle werden bei erster Verwendung mit
SHA-256-Prüfung heruntergeladen und in einem plattformgerechten lokalen Cache
gespeichert. Für Personen sind YOLO11n und MediaPipe Person auswählbar;
Gesichter verwenden YuNet. Der durchsuchbare
Modellkatalog enthält nur geprüfte, kompatible Einträge und lädt keine
beliebigen Dateien aus dem Internet. Bilder und Videodaten werden nicht an
einen Erkennungsdienst übertragen.

## Videoquellen

Im Kamera-Reiter unter „Videoquelle“ das Protokoll wählen und die Angaben des
Senders eintragen. Die App verarbeitet Video, keinen Ton. Die Videoquelle und
enthaltene Zugangsdaten werden im verschlüsselten Tresor gespeichert; beim
Bearbeiten erhalten leere Felder die gespeicherte Quelle.

| Quelle | Eingaben und Funktion |
| --- | --- |
| RTSP | RTSP-URL der Kamera |
| RTMP | RTMP-URL eines Stream-Servers; H.265 benötigt Enhanced RTMP |
| SRT | Adresse, Port und Caller- oder Listener-Modus; Stream-ID und Passphrase optional |
| RTP-Multicast | SDP-Beschreibung des Senders mit Multicast-Adresse, Port, Payload-Typ und Codec |
| MPEG-TS über UDP | IP-Adresse und Port für Unicast oder Multicast |
| MPEG-TS über TCP | Host und Port des TCP-Servers |

Im SRT-Caller-Modus verbindet sich die App mit dem Sender beziehungsweise
Server. Im Listener-Modus bindet sie an die angegebene lokale Adresse und
wartet auf einen Sender. UDP und RTP öffnen ebenfalls Empfangsports. Diese
Ports nur in vertrauenswürdigen Netzen freigeben und die Firewall entsprechend
konfigurieren. Für Multicast müssen Netzwerk und gewählte Schnittstelle die
Gruppe erreichen können; die Schnittstelle wird derzeit vom System gewählt.

Für RTP die SDP-Datei des Senders in das SDP-Feld kopieren. Der Payload-Typ
und `H264/90000` beziehungsweise `H265/90000` müssen zum Sender passen.
Je nach Encoder müssen Codec-Parameter in der SDP stehen oder regelmäßig mit
Keyframes gesendet werden. Beim Umschalten zwischen Protokollen muss die neue
Quelle vollständig eingegeben werden.

Bis zu acht Kameras lassen sich als getrennte Profile im verschlüsselten
Tresor speichern. Das Raster zeigt alle konfigurierten Livebilder gleichzeitig;
Erkennung, Zielrahmen, Zentriertoleranz, ONVIF/PTZ und Presets werden pro Kamera
verwaltet.
Die Modellerkennung wird zwischen Kameras geteilt und nacheinander ausgeführt.
Bei vielen oder hochauflösenden Streams kann deshalb der tatsächlich gemessene
Erkennungsabstand größer als das eingestellte Intervall sein.
Das Intervall ist die Mindestpause zwischen Inferenzläufen, keine Garantie für
eine Ende-zu-Ende-Latenz von 20 ms; Modelllaufzeit, Kamerabildrate und
Stream-Pufferung begrenzen die erreichbare Reaktionszeit.
Der Stream-Leser hält den Stream kontinuierlich aktuell und die Verarbeitung
verwendet jeweils das neueste Bild statt einen Rückstand abzuarbeiten. Die
native Vorschau wird mit bis zu 20 Bildern pro Sekunde aktualisiert und direkt
aus Bilddaten dargestellt, ohne MJPEG-Encoding oder Browser-Dekodierung. Für möglichst
geringe Latenz sollten Kamera und Rechner per Kabel verbunden sein; in der
Kamera helfen H.264 ohne B-Frames, eine kurze GOP und deaktivierte
„Smart Codec“-/Extra-Puffer-Funktionen. Kamera-interne Puffer bleiben
außerhalb des Einflusses der App.
Die Leistungseinstellungen bieten CPU und verfügbare ONNX-Runtime-Anbieter an,
zum Beispiel Apple GPU/Neural Engine über Core ML, CUDA-Geräte oder DirectML.
Welche Auswahl erscheint, hängt von Runtime, Treibern und GPU ab. YuNet für
Gesicht/Kopfausrichtung läuft derzeit auf der CPU. Die Anzeige „App-intern ab
Decoder“ misst nicht die Kamera- oder Netzwerkpufferung.

## vMix Auto-Director

Optional kann der globale Auto-Director vMix über dessen Web-API steuern. Für
jede Kamera lassen sich ein Full-Screen- und ein Presentation-PGM-Input
zuordnen. Der Director schneidet nur, wenn der aktuelle PGM-Input zu einer
zugeordneten Szene gehört, und behält deren Szenentyp beim Wechsel bei. Andere
PGM-Inputs, etwa Liedtexte oder Videos, werden nicht automatisch übernommen.
Der Director ist standardmäßig ausgeschaltet und lässt sich global aktivieren.

Die Umschaltverzögerung ist von 50 bis 5000 ms einstellbar. YuNet schätzt
zusätzlich zur Bildkomposition die horizontale Kopfausrichtung; echte
Augen-Blickrichtung wird nicht erkannt. Dafür wird kein zweiter Videostream
geöffnet, aber die zusätzliche Gesichtserkennung benötigt Rechenzeit. Bei
aktivem Auto-Director werden die Kopfdaten etwa alle 250 ms pro Kamera
aktualisiert; die tatsächliche Schnittreaktion kann wegen Inferenz- und
Kamerabildrate länger sein.

In vMix muss die Web-API aktiviert sein (standardmäßig Port 8088). Die App kann
auf demselben Rechner oder über Host/IP im lokalen Netz darauf zugreifen. Da die
vMix-API Umschaltbefehle erlaubt, sollte sie nur in einem vertrauenswürdigen,
abgeschotteten Netz erreichbar sein. Siehe die
[vMix Developer API](https://www.vmix.com/help24/DeveloperAPI.html).

Beim ersten Öffnen wird ein Tresor mit Master-Passwort eingerichtet. Kamera-
Zugangsdaten und App-Einstellungen werden mit Fernet (AES-128-CBC/HMAC) und
einem aus dem Master-Passwort abgeleiteten Schlüssel (PBKDF2-HMAC-SHA256,
600.000 Iterationen) verschlüsselt. Der Schlüssel bleibt nur im Arbeitsspeicher;
beim nächsten Start muss der Tresor erneut entsperrt werden. Auto-Follow wird
nie automatisch aktiviert.
Das Master-Passwort darf mindestens ein Zeichen lang sein. Ein kurzes Passwort
verringert den Schutz deutlich, falls jemand eine Kopie der Tresordatei erhält.

Der Tresor liegt im Benutzer-Konfigurationsordner:

- Windows: `%APPDATA%\ptz-rtsp-autofollow\vault.json`
- macOS: `~/Library/Application Support/ptz-rtsp-autofollow/vault.json`
- Linux: `$XDG_CONFIG_HOME/ptz-rtsp-autofollow/vault.json` oder
  `~/.config/ptz-rtsp-autofollow/vault.json`

In der Oberfläche lassen sich Zugangsdaten anzeigen, ändern und einzeln
löschen; das Master-Passwort ist änderbar und der ganze Tresor kann gelöscht
werden. Ein vergessenes Master-Passwort kann nicht zurückgesetzt werden.
Für Sicherungen die verschlüsselte `vault.json` kopieren und sicher aufbewahren.
Alte Einstellungen aus der früheren Browser-Speicherung werden beim Einrichten
oder Entsperren einmalig in den Tresor übernommen und anschließend aus dem
Browserprofil entfernt.

## Auto-Follow und PTZ

Für Auto-Follow im Videobild eine Person anklicken. Die PTZ-Bewegung startet
erst nach manuellem Aktivieren. In der 16:9-Silhouettenvorschau umrahmt ein
roter, mittig fixierter Zielrahmen die gewünschte Personengröße. Seine vier
Kanten lassen sich ziehen; das Höhen-Breiten-Verhältnis bleibt 2:1. Das orange
Quadrat markiert die zentrierte Toleranz von 10 bis 200 Quellbildpixeln. Der
Anker ist immer die Mitte der erkannten Person und kann nicht verschoben werden.
Verlässt dieser Mittelpunkt das orange Quadrat, steuert die Kamera zurück zur
Bildmitte. Überschreitet die erkannte Box die obere oder untere Kante des roten
Rahmens über die Zoom-Toleranz hinaus, zoomt die Kamera heraus. Seitliches
Überschreiten beeinflusst den Zoom nicht; Pan folgt der Anker-Toleranz. Ein
automatisches Heranzoomen findet nicht statt. Manuelle PTZ-Tasten pausieren
Auto-Follow. ONVIF-Presets lassen sich speichern, anfahren und als Rückkehrpunkt
bei Zielverlust verwenden.

Die Schwenk-/Neigegeschwindigkeit für Auto-Follow ist von 1–100 % einstellbar
(ONVIF-Wert 0,01–1,00); voreingestellt sind 15 %. Die tatsächliche Bewegung
hängt von der Kamera ab. Die Zoomgeschwindigkeit wird separat eingestellt.

Wird das ausgewählte Ziel bei aktivem Auto-Follow nicht mehr erkannt, wählt
die App automatisch das erkannte Ziel, dessen Mittelpunkt der Bildmitte am
nächsten liegt. Das kann eine andere Person sein; eine Identitätsprüfung
findet nicht statt. Ist niemand zu sehen, hält die Kamera beziehungsweise
fährt nach der eingestellten Wartezeit zum Rückkehr-Preset. Auto-Follow muss
weiterhin zuerst manuell aktiviert werden.

Für ruhigeres Zoomen lassen sich pro Kamera die Zoom-Toleranz (0–50 %), die
Zoom-Verzögerung (0–10 Sekunden), die Zoomgeschwindigkeit, die maximale
Impulsdauer (50–2000 ms) und die Pause (0–5000 ms) einstellen. Standardmäßig
wird höchstens 200 ms gezoomt und danach 500 ms pausiert. Nach der Pause
entscheidet eine neue Erkennung, ob ein weiterer Impuls nötig ist.
Die Zoom-Toleranz ist der zulässige Überstand pro oberer oder unterer Kante,
gemessen in Prozent der roten Rahmenhöhe. Erreicht die erkannte Box den oberen
oder unteren Bildrand, wird trotz Toleranz herausgezoomt. Die Verzögerung
beginnt neu, wenn der Überstand verschwindet. Schwenken und Neigen bleiben
unabhängig davon. Die tatsächlichen Zeiten hängen auch von Netzwerk und Kamera ab.

Alternativ kann der RTSP-Stream beim Start über `RTSP_URL` gesetzt werden.
In macOS/Linux:

```bash
RTSP_URL='rtsp://user:password@camera/stream' python3 app.py
```

In Windows PowerShell:

```powershell
$env:RTSP_URL = "rtsp://user:password@camera/stream"
python app.py
```

ONVIF-Daten können ebenfalls über die Oberfläche oder Umgebungsvariablen
(`ONVIF_HOST`, `ONVIF_PORT`, `ONVIF_USERNAME`, `ONVIF_PASSWORD`) gesetzt werden.

## Lizenz

Der eigene Projektcode steht unter der [MIT-Lizenz](LICENSE). Das erlaubt auch
kommerzielle Nutzung und Weiterverkauf, sofern der Copyright- und Lizenzhinweis
beibehalten wird. Drittkomponenten und Modellgewichte sind davon nicht umfasst
und können eigene Bedingungen haben; siehe die jeweiligen Upstream-Lizenzen
weiter oben.

Die gebündelten FFmpeg-, SRT- und OpenSSL-Komponenten haben eigene Lizenzen.
Die Installer enthalten deren Lizenzhinweise sowie die verwendeten
FFmpeg- und SRT-Quellarchive im `ffmpeg`-Verzeichnis. Die Bedingungen des
Projektcodes ändern diese Drittanbieter-Lizenzen nicht.

Die App bindet sich standardmäßig nur an `127.0.0.1`. Das Tresor-Master-
Passwort ist keine Web-Anmeldung und schützt nicht alle API-Aufrufe, sobald
der Tresor entsperrt ist. Für Zugriff aus einem vertrauenswürdigen LAN kann
`HOST=0.0.0.0` gesetzt werden; zusätzlich sind Firewall und ein TLS-gesicherter,
authentifizierender Reverse Proxy erforderlich. Den PTZ-Zugriff nicht ungeprüft
ins Internet freigeben.

YOLO11n unterliegt AGPL-3.0, MediaPipe Person Apache-2.0 und YuNet MIT. Vor
einer Weitergabe oder kommerziellen Nutzung die
[Ultralytics-Modelllizenz](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
und die jeweiligen Modell-Lizenzen im
[OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models) prüfen.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

Unter Windows PowerShell:

```powershell
.venv\Scripts\python -m unittest discover -s tests
```

Für lokale Installer-Builds zusätzlich `requirements-build.txt`, CMake,
`pkg-config`, einen C/C++-Compiler, `make` und OpenSSL-Entwicklungsdateien
installieren. Zuerst das FFmpeg-Bundle bauen:

```bash
# macOS
bash packaging/build_ffmpeg.sh "$PWD/build/ffmpeg-bundle" "$(brew --prefix openssl@3)"
# Linux
bash packaging/build_ffmpeg.sh "$PWD/build/ffmpeg-bundle" /usr
# Windows: in einer MSYS2-UCRT64-Shell
bash packaging/build_ffmpeg.sh "$PWD/build/ffmpeg-bundle" /ucrt64
```

Danach `python -m PyInstaller --clean --noconfirm ptz_autofollow.spec`
ausführen. Das Build-Skript lädt und prüft feste FFmpeg- und SRT-Quellarchive.
