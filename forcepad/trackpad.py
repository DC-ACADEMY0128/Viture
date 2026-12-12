"""
MacBook Force Touch trackpad as a 1x1 force "pad" (grams).

Reads Apple's private MultitouchSupport.framework via ctypes — the same
`MTTouch.pressure` field TrackWeight uses, which is already in grams.
Only reports while bare skin touches the trackpad (capacitive).

Live check:  python -m forcepad.trackpad
"""

from __future__ import annotations

import ctypes
import ctypes.util
import time
from typing import Tuple

import numpy as np

from forcepad import PadSpec, PressurePad


class _MTPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class _MTVector(ctypes.Structure):
    _fields_ = [("position", _MTPoint), ("velocity", _MTPoint)]


class MTTouch(ctypes.Structure):
    # Layout from OpenMultitouchSupport's OpenMTInternal.h
    _fields_ = [
        ("frame", ctypes.c_int),
        ("timestamp", ctypes.c_double),
        ("identifier", ctypes.c_int),
        ("state", ctypes.c_int),
        ("fingerId", ctypes.c_int),
        ("handId", ctypes.c_int),
        ("normalizedPosition", _MTVector),
        ("total", ctypes.c_float),
        ("pressure", ctypes.c_float),
        ("angle", ctypes.c_float),
        ("majorAxis", ctypes.c_float),
        ("minorAxis", ctypes.c_float),
        ("absolutePosition", _MTVector),
        ("field14", ctypes.c_int),
        ("field15", ctypes.c_int),
        ("density", ctypes.c_float),
    ]


_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(MTTouch), ctypes.c_int, ctypes.c_double, ctypes.c_int
)


class TrackpadForce(PressurePad):
    """Total grams across all fingers on the trackpad, as a 1x1 map."""

    def __init__(self, spec: PadSpec):
        super().__init__(spec)
        self._grams = 0.0
        self._t_ns = time.time_ns()
        self._offset = 0.0
        self._dev = None
        self._cb = _CALLBACK(self._on_frame)  # keep a reference or ctypes frees it

    def _on_frame(self, _dev, touches, n, _ts, _frame) -> int:
        self._grams = float(sum(touches[i].pressure for i in range(n)))
        self._t_ns = time.time_ns()
        return 0

    def open(self) -> None:
        path = "/System/Library/PrivateFrameworks/MultitouchSupport.framework/MultitouchSupport"
        lib = ctypes.CDLL(path)
        lib.MTDeviceCreateDefault.restype = ctypes.c_void_p
        lib.MTRegisterContactFrameCallback.argtypes = [ctypes.c_void_p, _CALLBACK]
        lib.MTDeviceStart.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.MTDeviceStop.argtypes = [ctypes.c_void_p]
        self._dev = lib.MTDeviceCreateDefault()
        if not self._dev:
            raise RuntimeError("No multitouch trackpad found")
        lib.MTRegisterContactFrameCallback(self._dev, self._cb)
        lib.MTDeviceStart(self._dev, 0)
        self._lib = lib

    def close(self) -> None:
        if self._dev:
            self._lib.MTDeviceStop(self._dev)
        self._dev = None

    def tare(self) -> None:
        # Like TrackWeight: rest a finger lightly, then tare. Lifting the finger reads 0 anyway.
        self._offset = self._grams

    def read_frame(self) -> Tuple[np.ndarray, int]:
        # No touch → no callbacks; treat a stale reading (>100 ms) as 0 g.
        stale = time.time_ns() - self._t_ns > 100_000_000
        g = 0.0 if stale else max(0.0, self._grams - self._offset)
        return np.array([[g]], dtype=np.float32), (time.time_ns() if stale else self._t_ns)


if __name__ == "__main__":
    assert ctypes.sizeof(MTTouch) == 96, ctypes.sizeof(MTTouch)  # must match the C struct
    pad = TrackpadForce(PadSpec(rows=1, cols=1))
    pad.open()
    print("Press the trackpad with a bare finger (Ctrl+C to stop)")
    try:
        while True:
            g, _ = pad.read_frame()
            print(f"\r{g[0, 0]:7.1f} g", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pad.close()
        print()
