import ctypes
import logging
import sys
from functools import lru_cache

import numpy as np


LOGGER = logging.getLogger("uvicorn.error")


def library_name():
    if sys.platform == "win32":
        return "ptz_yolo_filter.dll"
    if sys.platform == "darwin":
        return "libptz_yolo_filter.dylib"
    return "libptz_yolo_filter.so"


@lru_cache(maxsize=1)
def load_native_filter(resource_path):
    if getattr(sys, "frozen", False):
        path = resource_path(f"native/{library_name()}")
    else:
        path = resource_path(f"native/yolo_filter/target/release/{library_name()}")
    if not path.is_file():
        if getattr(sys, "frozen", False):
            raise RuntimeError("Mitgelieferte Rust-YOLO-Beschleunigung fehlt")
        LOGGER.info("Rust-YOLO-Beschleunigung fehlt; verwende NumPy")
        return None
    try:
        library = ctypes.CDLL(str(path))
        function = library.ptz_yolo_select
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Rust-YOLO-Beschleunigung konnte nicht geladen werden: {exc}") from exc
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    function.restype = ctypes.c_size_t
    return function


class YoloScoreFilter:
    def __init__(self, resource_path):
        self.native = load_native_filter(resource_path)
        self.indices = np.empty(0, dtype=np.uintp)
        self.indices_address = self.indices.ctypes.data

    def select(self, predictions):
        scores = predictions[:, 4]
        if (
            self.native is None
            or scores.dtype != np.float32
            or not scores.flags.c_contiguous
            or not scores.flags.aligned
        ):
            if scores.dtype.kind not in "fiu":
                return [index for index, value in enumerate(scores) if not float(value) < 0.35]
            return np.flatnonzero(~(scores.astype(np.float64, copy=False) < 0.35))
        if not len(scores):
            return self.indices[:0]
        if len(self.indices) < len(scores):
            self.indices = np.empty(len(scores), dtype=np.uintp)
            self.indices_address = self.indices.ctypes.data
        count = self.native(scores.ctypes.data, self.indices_address, len(scores))
        if count > len(scores):
            raise RuntimeError("Rust-YOLO-Beschleunigung lieferte ungültige Indizes")
        return self.indices[:count]
