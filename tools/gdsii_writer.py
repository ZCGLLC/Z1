"""Minimal GDSII writer (enough for BOUNDARY, TEXT, SREF-free layouts)."""

from __future__ import annotations

import struct
from pathlib import Path


# Record types
HEADER, BGNLIB, LIBNAME, UNITS, ENDLIB = 0x00, 0x01, 0x02, 0x03, 0x04
BGNSTR, STRNAME, ENDSTR = 0x05, 0x06, 0x07
BOUNDARY, LAYER, DATATYPE, XY, ENDEL = 0x08, 0x0D, 0x0E, 0x10, 0x11
TEXT, PRESENTATION, STRING, TEXTTYPE = 0x0C, 0x1A, 0x19, 0x16


def _u16(n: int) -> bytes:
    return struct.pack(">H", n & 0xFFFF)


def _i32(n: int) -> bytes:
    return struct.pack(">i", int(n))


def _record(rtype: int, dtype: int, data: bytes = b"") -> bytes:
    # length includes the 4-byte header; pad to even
    if len(data) % 2:
        data += b"\x00"
    length = 4 + len(data)
    return _u16(length) + bytes([rtype, dtype]) + data


def _time_bytes() -> bytes:
    # 12 int16 values: year month day hour min sec twice
    return struct.pack(">12h", 2026, 1, 1, 0, 0, 0, 2026, 1, 1, 0, 0, 0)


def _ascii(s: str) -> bytes:
    b = s.encode("ascii")
    if len(b) % 2:
        b += b"\x00"
    return b


class GdsWriter:
    def __init__(self, libname: str = "Z1") -> None:
        self.libname = libname
        self.structs: list[bytes] = []

    def add_structure(self, name: str, elements: list[bytes]) -> None:
        body = _record(BGNSTR, 0x02, _time_bytes())
        body += _record(STRNAME, 0x06, _ascii(name))
        for el in elements:
            body += el
        body += _record(ENDSTR, 0x00)
        self.structs.append(body)

    def write(self, path: str | Path) -> None:
        # HEADER version 600, UNITS 0.001 user units / 1e-9 m  (1 uu = 1 nm)
        # GDS UNITS are two 8-byte reals (8-byte "real8" used by GDS).
        header = _record(HEADER, 0x02, _u16(600))
        header += _record(BGNLIB, 0x02, _time_bytes())
        header += _record(LIBNAME, 0x06, _ascii(self.libname))
        header += _record(UNITS, 0x05, _real8(1e-3) + _real8(1e-9))
        blob = header + b"".join(self.structs) + _record(ENDLIB, 0x00)
        Path(path).write_bytes(blob)


def _real8(x: float) -> bytes:
    """GDSII 8-byte real (base-16 excess-64 floating point)."""
    if x == 0:
        return bytes(8)
    sign = 0x80 if x < 0 else 0x00
    v = abs(x)
    exp = 0
    while v < 0.0625 and exp > -64:
        v *= 16.0
        exp -= 1
    while v >= 1.0 and exp < 63:
        v /= 16.0
        exp += 1
    mantissa = int(v * (2**56))
    b = bytearray(8)
    b[0] = sign | ((exp + 64) & 0x7F)
    for i in range(7, 0, -1):
        b[i] = mantissa & 0xFF
        mantissa >>= 8
    return bytes(b)


def boundary(layer: int, x0: int, y0: int, x1: int, y1: int, datatype: int = 0) -> bytes:
    xy = b"".join(_i32(v) for v in (x0, y0, x1, y0, x1, y1, x0, y1, x0, y0))
    return (
        _record(BOUNDARY, 0x00)
        + _record(LAYER, 0x02, _u16(layer))
        + _record(DATATYPE, 0x02, _u16(datatype))
        + _record(XY, 0x03, xy)
        + _record(ENDEL, 0x00)
    )


def text(layer: int, x: int, y: int, string: str, datatype: int = 0) -> bytes:
    return (
        _record(TEXT, 0x00)
        + _record(LAYER, 0x02, _u16(layer))
        + _record(TEXTTYPE, 0x02, _u16(datatype))
        + _record(PRESENTATION, 0x01, _u16(0x0005))
        + _record(XY, 0x03, _i32(x) + _i32(y))
        + _record(STRING, 0x06, _ascii(string))
        + _record(ENDEL, 0x00)
    )
