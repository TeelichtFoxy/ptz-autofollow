# PTZ RTSP Autofollow

Lokale Web-App zur RTSP-Vorschau, lokalen Personen-Erkennung und ONVIF-PTZ-Steuerung.

## Plattformen

Die App ist für Windows, Linux und macOS vorgesehen. Benötigt wird Python 3.11
oder neuer. Eine GitHub-Actions-Testmatrix ist für alle drei Betriebssysteme
und Python 3.11 bis 3.14 eingerichtet.

## Start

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
python app.py
```

Danach: http://localhost:8765

RTSP/ONVIF, Erkennungsziel (Ganzkörper, Oberkörper oder Gesicht) und
Erkennungsintervall (100 bis 5000 ms) lassen sich in der Web-Oberfläche
konfigurieren. Die Erkennungsmodelle werden bei erster Verwendung mit
SHA-256-Prüfung heruntergeladen und in einem plattformgerechten lokalen Cache
gespeichert. Für Personen sind YOLO11n und MediaPipe Person auswählbar;
Gesichter verwenden YuNet. Der durchsuchbare
Modellkatalog enthält nur geprüfte, kompatible Einträge und lädt keine
beliebigen Dateien aus dem Internet. Bilder und RTSP-Daten werden nicht an
einen Erkennungsdienst übertragen.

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

Für Auto-Follow im Videobild eine Person anklicken. Die PTZ-Bewegung startet
erst nach manuellem Aktivieren. Das rote Rechteck begrenzt den Bildbereich, in
dem das erkannte Ziel gehalten wird; wenn es nicht hineinpasst, zoomt die
Kamera vorsichtig heraus. Manuelle PTZ-Tasten pausieren Auto-Follow. ONVIF-
Presets lassen sich speichern, anfahren und als Rückkehrpunkt bei Zielverlust
verwenden.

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
