# -*- mode: python ; coding: utf-8 -*-

from importlib.metadata import distribution
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata


project_root = Path(SPECPATH)
onnx_datas, onnx_binaries, onnx_hiddenimports = collect_all("onnxruntime")
cuda_packages = (
    "nvidia-cublas-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cufft-cu12",
    "nvidia-curand-cu12",
    "nvidia-cudnn-cu12",
)
cuda_binaries = []
cuda_metadata = []
for package in cuda_packages:
    dist = distribution(package)
    dlls = [entry for entry in dist.files if entry.suffix.lower() == ".dll"]
    if not dlls:
        raise RuntimeError(f"CUDA-DLLs fehlen im Paket {package}")
    cuda_binaries.extend((str(dist.locate_file(entry)), "cuda_dlls") for entry in dlls)
    cuda_metadata.extend(copy_metadata(package))

analysis = Analysis(
    [str(project_root / "cuda_worker.py")],
    pathex=[str(project_root)],
    binaries=onnx_binaries + cuda_binaries,
    datas=onnx_datas + cuda_metadata,
    hiddenimports=onnx_hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(analysis.pure)
executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="PTZ-CUDA-Worker",
    console=True,
)
collection = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    name="PTZ-CUDA-Worker",
)
