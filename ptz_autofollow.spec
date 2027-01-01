# -*- mode: python ; coding: utf-8 -*-

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files
from yolo_filter import library_name


project_root = Path(SPECPATH)
app_version = os.environ.get("APP_VERSION", "0.0.0").removeprefix("v").split("-", 1)[0]
rust_filter = project_root / "native" / "yolo_filter" / "target" / "release" / library_name()
if not rust_filter.is_file():
    raise RuntimeError("Rust-YOLO-Beschleunigung fehlt; zuerst das Rust-Modul bauen")
ffmpeg_bundle = Path(
    os.environ.get("PTZ_FFMPEG_BUNDLE_DIR", project_root / "build" / "ffmpeg-bundle")
)
ffmpeg_executable = ffmpeg_bundle / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
if not ffmpeg_executable.is_file():
    raise RuntimeError("FFmpeg-Bundle fehlt; zuerst packaging/build_ffmpeg.sh ausführen")
onvif_datas, onvif_binaries, onvif_hiddenimports = collect_all("onvif")
wsdl_datas = collect_data_files("wsdl")
uvicorn_datas, uvicorn_binaries, uvicorn_hiddenimports = collect_all("uvicorn")
certifi_datas = collect_data_files("certifi")
onnxruntime_datas, onnxruntime_binaries, onnxruntime_hiddenimports = collect_all(
    "onnxruntime"
)
cuda_worker_datas = []
if sys.platform == "win32":
    cuda_worker_bundle = Path(
        os.environ.get("PTZ_CUDA_WORKER_BUNDLE_DIR", project_root / "dist" / "PTZ-CUDA-Worker")
    )
    if not (cuda_worker_bundle / "PTZ-CUDA-Worker.exe").is_file():
        raise RuntimeError("CUDA-Worker fehlt; zuerst cuda_worker.spec bauen")
    cuda_worker_datas.append((str(cuda_worker_bundle), "cuda_worker"))

analysis = Analysis(
    [str(project_root / "desktop_launcher.py")],
    pathex=[str(project_root)],
    binaries=onvif_binaries + uvicorn_binaries + onnxruntime_binaries + [(str(rust_filter), "native")],
    datas=[
        (str(project_root / "static"), "static"),
        (str(ffmpeg_bundle), "ffmpeg"),
        *certifi_datas,
        *onnxruntime_datas,
        *cuda_worker_datas,
        *onvif_datas,
        *wsdl_datas,
        *uvicorn_datas,
    ],
    hiddenimports=(
        onvif_hiddenimports
        + uvicorn_hiddenimports
        + onnxruntime_hiddenimports
    ),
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
        info_plist={
            "CFBundleShortVersionString": app_version,
            "CFBundleVersion": app_version,
        },
    )
