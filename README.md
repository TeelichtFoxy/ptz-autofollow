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

- Windows 10/11 (64 Bit): Online-Setup-`.exe`
- macOS (Apple Silicon, ARM64): `.dmg` (Intel-Macs werden nicht unterstützt)
- Linux (x86_64): `.AppImage`

Unter Windows die Setup-`.exe` starten. Sie lädt die benötigten `.bin`-Dateien
(zusammen etwa 2,8 GB) automatisch herunter und prüft sie vor der Installation;
dazu ist eine Internetverbindung erforderlich. Danach die App installieren und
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
Beta-Versionen sind auf GitHub als Vorabversion markiert und über ihren
Versions-Tag und ihre Installer später erneut verfügbar. Beta und stabile
Version verwenden dieselben lokalen Benutzerdaten; vor einem Versionswechsel
den Tresor sichern. Unter Windows und macOS ersetzt die Installation derselben
App die vorhandene Version.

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

Unter Windows enthält die Quellcode-Installation DirectML. Für die zusätzliche
CUDA-Auswahl wird der getrennte CUDA-Prozess in einer eigenen Umgebung gebaut:

```powershell
py -3.11 -m venv build/cuda-env
build/cuda-env/Scripts/python -m pip install -r requirements-cuda.txt
build/cuda-env/Scripts/python -m PyInstaller --clean --noconfirm cuda_worker.spec
$env:PTZ_CUDA_WORKER = (Resolve-Path dist/PTZ-CUDA-Worker/PTZ-CUDA-Worker.exe).Path
python desktop_launcher.py
```

Der Windows-Installer enthält diesen Prozess und die benötigten CUDA-Bibliotheken
bereits. Ein kompatibler NVIDIA-Treiber muss installiert sein. Für die
mitgelieferten NVIDIA-Bibliotheken gelten die jeweiligen
[CUDA-](https://docs.nvidia.com/cuda/eula/index.html) und
[cuDNN-Lizenzbedingungen](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html).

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

Die Installer enthalten eine Rust-Beschleunigung für die YOLO11n-Auswertung.
Im Quellcodebetrieb kann sie gebaut werden mit:

```bash
cargo build --release --manifest-path native/yolo_filter/Cargo.toml
```

Ohne die Bibliothek verwendet die App den NumPy-Fallback und protokolliert
dies beim Start. Für Installer-Builds ist die Rust-Bibliothek erforderlich.

## Videoquellen

Im Kamera-Reiter unter „Videoquelle“ das Protokoll wählen und die Angaben des
Senders eintragen. Die App verarbeitet Video, keinen Ton. Die Videoquelle und
enthaltene Zugangsdaten werden im verschlüsselten Tresor gespeichert; beim
Bearbeiten erhalten leere Felder die gespeicherte Quelle.

Nach der Passworteingabe lässt sich der Tresor auch mit der Eingabetaste
entsperren. Ein Klick auf eine Kamera-Vorschau oder deren Namensleiste wählt
die Kamera aus; ein Klick auf eine erkannte Person wählt zusätzlich das Ziel.
Auto-Follow kann direkt in jeder Kamera-Kachel gestartet oder gestoppt werden.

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
verwaltet. Jede Kamera verarbeitet ihre Vorschau und Erkennung unabhängig;
auch die Kopfposenbewertung des Directors läuft separat pro Kamera.
Bei vielen oder hochauflösenden Streams können gemeinsam genutzte CPU, GPU
oder Speicher dennoch den tatsächlich gemessenen Erkennungsabstand vergrößern.
Langsame PTZ-Anfragen der Kameraprofile und vMix-Anfragen des Directors
blockieren nicht den API-Ereignisloop oder die Verarbeitung anderer Kameras.
Befehle und Konfigurationswechsel für dieselbe
Kamera werden zum Schutz der PTZ-Bewegung weiterhin nacheinander ausgeführt;
auch gemeinsame Tresor-Schreibvorgänge bleiben serialisiert. Die Bereiche
teilen sich weiterhin den Anwendungsprozess und die verfügbare Hardware.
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
Die Leistungseinstellungen bieten CPU und verfügbare ONNX-Runtime-Anbieter an.
Der Windows-Installer enthält DirectML sowie einen getrennten CUDA-Prozess;
CUDA benötigt eine unterstützte NVIDIA-GPU und einen passenden NVIDIA-Treiber.
DirectML verwendet derzeit den Windows-Standardadapter 0, der bei mehreren
Grafikkarten nicht unbedingt die NVIDIA-GPU ist. CUDA-Geräte werden einzeln
aufgeführt. Welche Auswahl erscheint, hängt von Runtime, Treibern und GPU ab.
YuNet für
Gesicht/Kopfausrichtung läuft derzeit auf der CPU. Die Anzeige „App ab
Decoder“ zeigt das aktuelle Alter des angezeigten Bildes und den Durchschnitt
der angezeigten Bilder der letzten fünf Sekunden. Sie misst nicht die Kamera-
oder Netzwerkpufferung.

Die CUDA-Inferenz nutzt eine authentifizierte lokale Verbindung zum separaten
Prozess. Schreibvorgang und Antwort haben zusammen ein Zeitlimit von
60 Sekunden; bei einem Fehler wird der Prozess beendet und die Erkennung
meldet den Fehler. Beim nächsten Erkennungsversuch wird er neu gestartet.

### Experimentelle NVIDIA-Videodekodierung

Unter Windows lässt sich im Reiter **Kamera** für jede RTSP-Kamera bei
„Videodekodierung“ die CPU oder eine erkannte NVIDIA-GPU auswählen und mit
„Kamera speichern“ übernehmen. Diese Auswahl ist unabhängig vom Rechengerät
für die Personenerkennung im Reiter **Leistung**. So können Video und Erkennung
auf eine zweite GPU gelegt werden. Die Videoauswahl verwendet die dauerhafte
GPU-Kennung; bei der Erkennung sind die angezeigten GPU-Nummern nach einer
Hardwareänderung oder einem Neustart zu überprüfen.

Der experimentelle NVIDIA-Pfad verwendet NVDEC für H.264/H.265 und konvertiert
YUV auf der GPU nach RGB. Das Ergebnis wird für Vorschau und Erkennung in den
Hauptspeicher übertragen; weitere Bildverarbeitung und Teile der
Formatkonvertierung laufen weiterhin auf der CPU. RTSP wird dabei über TCP
geöffnet. Andere Videoquellen verwenden weiterhin die CPU-Dekodierung.
Voraussetzungen sind ein kompatibler NVIDIA-Treiber, `nvidia-smi` und ein
FFmpeg-Bundle mit CUDA-, NVDEC- und `scale_cuda`-Unterstützung. Ein älteres
Bundle wie das aus Beta 4 enthält diese Funktionen noch nicht.

Wenn GPU oder Stream ausfallen, wird **nicht** automatisch auf die CPU
gewechselt: Der Stream stoppt und zeigt einen Fehler. Nach Behebung kann
„Videostream erneut verbinden“ verwendet oder die CPU ausgewählt werden.
Auto-Follow erhält ohne Video keine neuen Erkennungen und versucht die
PTZ-Bewegung zu stoppen. Bei Verbindungsverlust kann auch dieser Stopp
fehlschlagen. Die Funktion wurde noch nicht mit einer NVIDIA-GPU oder echten
Kameras getestet; GPU-Auslastung, Bildqualität, Latenz und CPU-Ersparnis müssen
vor einem Liveeinsatz unter Aufsicht gemessen werden.

Die Vorschau jeder Kamera zeigt außerdem die ONVIF-Rundlaufzeit: die Dauer
einer `GetStatus`-Anfrage vom Programm zur Kamera und zurück. Die Prüfung
erfolgt alle zehn Sekunden über eine separate Verbindung, damit sie PTZ-Befehle
nicht blockiert. Ein fehlgeschlagener oder nicht unterstützter Statusabruf wird
als Fehler statt als Latenz angezeigt. Diese Messung ist weder ein Netzwerk-Ping
noch die Zeit bis zur sichtbaren Kamerabewegung im Videobild.
Auch die ONVIF-Steuerverbindung verwendet Netzwerk-Timeouts von zwei Sekunden.

## Netzwerk-API

Nach dem Entsperren kann im Tab **Netzwerk-API** ein separater Dienst gestartet
werden (Standardport 8766). Er läuft nur bei laufender App und wird beim
Sperren des Tresors beendet. Der API-Schlüssel wird im verschlüsselten Tresor
gespeichert, beim Start angezeigt und kann dort erneuert werden. Ein erneuerter
Schlüssel macht den bisherigen sofort ungültig.

**Sicherheit:** Die Verbindung verwendet HTTP ohne Verschlüsselung. API-Schlüssel
und übertragene Daten können im Netzwerk mitgelesen werden. Nur in einem
vertrauenswürdigen LAN verwenden, nicht per Router-Portfreigabe ins Internet
stellen. Zugelassen sind IPv4-Loopback sowie die privaten Bereiche 10/8,
172.16/12 und 192.168/16; andere Quelladressen werden abgelehnt. Die interne
Desktop-API bleibt davon getrennt und nur lokal erreichbar.

Jede Anfrage an die Netzwerk-API benötigt den Header `X-API-Key`. Die Kamera-ID
liefert `GET /v1/cameras`. Verfügbar sind:

| Methode und Pfad | Funktion |
| --- | --- |
| `GET /v1/cameras` | Kameras und Status abrufen |
| `GET /v1/cameras/{id}/status` | Status und ONVIF-Rundlaufzeit einer Kamera |
| `PATCH /v1/cameras/{id}/settings` | Kamera-Tracking-, Follow-, Zoom- und vMix-Zuordnungseinstellungen ändern |
| `POST /v1/cameras/{id}/target` | Ziel wählen: `{"target_id": 1}` |
| `POST /v1/cameras/{id}/follow` | Auto-Follow starten/stoppen: `{"enabled": true}` |
| `GET` / `PUT /v1/director` | Director-Status abrufen bzw. Einstellungen speichern |
| `POST /v1/director/enabled` | Auto-Director starten/stoppen: `{"enabled": true}` |
| `GET` / `PUT /v1/inference` | Rechengerät abrufen bzw. setzen |

Beim Ändern der Kameraeinstellungen werden nur angegebene Felder geändert,
zum Beispiel `{"follow_speed": 0.6, "detection_interval_ms": 100}`. Unterstützt
werden `name`, `tracking_mode`, `detection_interval_ms`, `person_model_id`,
`vmix_fullscreen_input`, `vmix_presentation_input`, `target_frame_height`,
`center_tolerance_px`, `follow_speed`, `pan_pulse_ms`, `pan_pause_ms`, `zoom_tolerance_percent`,
`zoom_delay_seconds`, `zoom_speed`, `zoom_pulse_ms`, `zoom_pause_ms`,
`lost_target_action`, `lost_target_delay_seconds` und `preset_token`.
`zoom_speed` wird über die API als Wert von 0,00 bis 1,00 angegeben.
`PUT /v1/director` erwartet die vollständigen Director-Einstellungen
`enabled`, `vmix_host`, `vmix_port` und `switch_dwell_ms`; zum bloßen
Starten/Stoppen den gesonderten `/enabled`-Endpunkt verwenden. Die
Netzwerk-API bietet keinen Zugriff auf Tresoroperationen, Stream-URLs oder
Kamera-Passwörter; diese werden weiterhin lokal verwaltet. Fehlerdetails der
Kameras sind aus Sicherheitsgründen nur in der App sichtbar. Auto-Follow benötigt
wie in der Oberfläche eine verbundene Kamera und ein ausgewähltes Ziel.

Beispiel mit einem separat gesetzten Umgebungswert `PTZ_API_KEY`:

```bash
curl -H "X-API-Key: $PTZ_API_KEY" http://192.168.1.10:8766/v1/cameras
curl -X POST -H "X-API-Key: $PTZ_API_KEY" -H "Content-Type: application/json" \
  -d '{"enabled":true}' http://192.168.1.10:8766/v1/director/enabled
```

IP-Adresse und Schlüssel müssen an die eigene Installation angepasst und der
Schlüssel vertraulich behandelt werden.

## vMix Auto-Director

Optional kann der globale Auto-Director vMix über dessen Web-API steuern. Für
jede Kamera lassen sich ein Full-Screen- und ein Presentation-PGM-Input
zuordnen. Der Director schneidet nur, wenn der aktuelle PGM-Input zu einer
zugeordneten Szene gehört, und behält deren Szenentyp beim Wechsel bei. Andere
PGM-Inputs, etwa Liedtexte oder Videos, werden nicht automatisch übernommen.
Der Director ist standardmäßig ausgeschaltet und lässt sich global im vMix-Tab
oder mit dem Knopf über den Kameravorschauen starten und stoppen.

Die Umschaltverzögerung ist von 50 bis 5000 ms einstellbar. YuNet schätzt
zusätzlich zur Bildkomposition die horizontale Kopfausrichtung; echte
Augen-Blickrichtung wird nicht erkannt. Dafür wird kein zweiter Videostream
geöffnet, aber die zusätzliche Gesichtserkennung benötigt Rechenzeit. Bei
aktivem Auto-Director werden die Kopfdaten etwa alle 250 ms pro Kamera
aktualisiert; die tatsächliche Schnittreaktion kann wegen Inferenz- und
Kamerabildrate länger sein. Das jeweils neueste Bild wird erst für eine
anstehende Kopfposenerkennung verkleinert; zu alte oder durch einen
Kamerawechsel ungültige Bilder werden nicht für Entscheidungen verwendet.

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
Anker ist immer die Mitte der geglätteten Personenbox und kann nicht verschoben
werden. Kurzzeitige Sprünge von Position und Größe werden pro erkanntem Ziel
gedämpft; bei einer neuen Ziel-ID beginnt deren Glättung neu. Die
Glättung kann Bewegungen etwas verzögern und verdeckte Körperteile nicht
zuverlässig rekonstruieren.
Verlässt dieser Mittelpunkt das orange Quadrat, steuert die Kamera zurück zur
Bildmitte. Überschreitet die erkannte Box die obere oder untere Kante des roten
Rahmens über die Zoom-Toleranz hinaus, zoomt die Kamera heraus. Dafür wird die
aktuelle ungeglättete Erkennung verwendet, damit ein Bildrand nicht verzögert
reagiert. Seitliches
Überschreiten beeinflusst den Zoom nicht; Pan folgt der Anker-Toleranz. Ein
automatisches Heranzoomen findet nicht statt. Manuelle PTZ-Tasten pausieren
Auto-Follow. ONVIF-Presets lassen sich speichern, anfahren und als Rückkehrpunkt
bei Zielverlust verwenden.

Die Schwenk-/Neigegeschwindigkeit für Auto-Follow ist von 1–100 % einstellbar
(ONVIF-Höchstwert 0,01–1,00); voreingestellt sind 15 %. Mit kleiner werdendem
Abstand zur Toleranz wird langsamer und in kürzeren Impulsen nachgeführt.
Die angestrebte Impulsdauer beträgt abhängig vom Abstand 80 ms bis zur
einstellbaren Höchstdauer (standardmäßig 300 ms); danach wartet die App die
eingestellte Pause (standardmäßig 100 ms) und auf ein neu empfangenes Bild mit Erkennung.
Die tatsächlichen Zeiten und Bewegungen hängen von Kamera, Netzwerk und
Streamverzögerung ab. Die automatische Zoomgeschwindigkeit wird separat von
0–100 % eingestellt und als ONVIF-Betrag von 0,00–1,00 übertragen. Bei 0 %
ist das automatische Zoomen ausgeschaltet; die manuellen Zoomtasten bleiben
unverändert. Gespeicherte Zoomgeschwindigkeiten bleiben erhalten.

### Experimentelle Kamera-Kalibrierung

Im Reiter „Follow / PTZ“ kann der Einrichtungsassistent für die ausgewählte
Kamera manuell gestartet werden. Auto-Follow muss ausgeschaltet sein. Vorher
einen sicheren Bildausschnitt mit festen Details wählen und etwas hineinzoomen;
während der Kameramessung sollen keine Personen durchs Bild laufen.
Das Erkennungsintervall muss höchstens 2000 ms betragen.
Der Assistent legt ein neues ONVIF-Preset an und bewegt die Kamera kurz nach
rechts, links, oben und unten sowie heraus. Anschließend fährt er das Preset
an. Erst wenn die Kamera sichtbar stillsteht, eine Person im Vorschaubild
auswählen und die 20-sekündige Personenmessung starten.

Die vorgeschlagenen Geschwindigkeiten, Impulse, Pausen und das Rückkehr-Preset
werden angezeigt und erst nach Bestätigung gespeichert. Die Reaktionszeiten
sind Schätzungen vom PTZ-Befehl bis zur sichtbaren Bildänderung, einschließlich
Stream- und Vorschauverzögerung; sie sind keine getrennten Netzwerk- oder
Motorlatenzen. Die Einstellungen hängen unter anderem von Zoom, Bildrate,
Szene und Netzwerk ab. Bei zu wenigen Bildpunkten, fehlender Bewegung,
Streamverlust oder auffälligen Abweichungen bricht die Messung ab oder warnt.
Bei unzuverlässiger Personenerkennung die Messung wiederholen.

**Achtung:** Es werden keine Schwenkgrenzen durchgesetzt. Nur mit freiem,
sicherem Bewegungsbereich und unter Aufsicht starten; „Abbrechen / Stopp“
beendet den Ablauf. Ein Stopp kann bei Verbindungsverlust fehlschlagen, und
nicht jede Kamera beachtet den ONVIF-Bewegungstimeout. Die Funktion wurde bisher
nur mit simulierten Kamerabildern getestet, nicht mit einer echten Kamera. Vorschläge
vor einem Liveeinsatz vorsichtig überprüfen.

Wird das ausgewählte Ziel bei aktivem Auto-Follow nicht mehr erkannt, wählt
die App automatisch das erkannte Ziel, dessen Mittelpunkt der Bildmitte am
nächsten liegt. Das kann eine andere Person sein; eine Identitätsprüfung
findet nicht statt. Ist niemand zu sehen, hält die Kamera beziehungsweise
fährt nach der eingestellten Wartezeit zum Rückkehr-Preset. Auto-Follow muss
weiterhin zuerst manuell aktiviert werden.

Bei einem Erkennungsfehler oder zu alten Bildern stoppt Auto-Follow die
Bewegung und wartet auf eine frische Erkennung, ohne wegen dieses Ausfalls
eine Presetfahrt auszulösen. Der zulässige Bildalter-Grenzwert beträgt
mindestens eine Sekunde beziehungsweise das Doppelte des eingestellten
Erkennungsintervalls, falls dieses höher ist. Längere Intervalle bedeuten
deshalb einen späteren Stopp. Das Bildalter wird ab Empfang durch den Decoder
gemessen; Verzögerungen in Kamera und Netzwerk sind darin nicht enthalten.
Ein fehlgeschlagener Stopp wird angezeigt und erneut versucht, bevor die
Verfolgung weiterläuft. Kamera und Netzwerk müssen den Stopp empfangen;
die App kann eine sichere Bewegung nicht garantieren, wenn die Verbindung
ausfällt oder die Kamera ONVIF-Zeitlimits ignoriert.

Für ruhigeres Zoomen lassen sich pro Kamera die Zoom-Toleranz (0–50 %), die
Zoom-Verzögerung (0–10 Sekunden), die Zoomgeschwindigkeit, die maximale
Impulsdauer (50–2000 ms) und die Pause (0–5000 ms) einstellen. Standardmäßig
wird höchstens 200 ms gezoomt und danach 500 ms pausiert. Nach der Pause
entscheidet eine neue Erkennung, ob ein weiterer Impuls nötig ist.
Die Zoom-Toleranz ist der zulässige Überstand pro oberer oder unterer Kante,
gemessen in Prozent der roten Rahmenhöhe. Erreicht die erkannte Box den oberen
oder unteren Bildrand, wird bei aktivem automatischem Zoom trotz Toleranz
herausgezoomt. Die Verzögerung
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
FFmpeg- und SRT-Quellarchive im `ffmpeg`-Verzeichnis. Das Windows-Bundle
enthält zusätzlich die NVIDIA-Codec-Header mit ihren Lizenzhinweisen und
ihrem Quellarchiv. Die Bedingungen des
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
