# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files


project_root = Path(SPECPATH)
onvif_datas, onvif_binaries, onvif_hiddenimports = collect_all("onvif")
wsdl_datas = collect_data_files("wsdl")
uvicorn_datas, uvicorn_binaries, uvicorn_hiddenimports = collect_all("uvicorn")
certifi_datas = collect_data_files("certifi")

analysis = Analysis(
    [str(project_root / "desktop_launcher.py")],
    pathex=[str(project_root)],
    binaries=onvif_binaries + uvicorn_binaries,
    datas=[
        (str(project_root / "static"), "static"),
        *certifi_datas,
        *onvif_datas,
        *wsdl_datas,
        *uvicorn_datas,
    ],
    hiddenimports=onvif_hiddenimports + uvicorn_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(analysis.pure)
executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="PTZ RTSP Autofollow",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
collection = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="PTZ RTSP Autofollow",
)

if sys.platform == "darwin":
    application = BUNDLE(
        collection,
        name="PTZ RTSP Autofollow.app",
        icon=None,
        bundle_identifier="com.teelichtfoxy.ptz-rtsp-autofollow",
    )
