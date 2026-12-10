"""Writing MATLAB MAT-files (level 5) with numpy: what mrTools' sidecars need.

mrTools keeps a scan's motion correction in a MAT-file next to its time series (motionComp
saves evalstr, params, transforms and tseriesFileName). scipy is not a dependency of
dofmricnap, so this module writes the level-5 format itself: uncompressed and little-endian,
which MATLAB's ``load`` reads like any other .mat file (MATLAB's own default, -v7, is the same
format with zlib-compressed elements).

==============================  ================================================
Python value                    MATLAB value
==============================  ================================================
str                             1xN char ('' -> 0x0 char)
bool, int, float                1x1 double
None                            [] (0x0 double)
numpy array (bool/int/float)    double array of the same shape (1-D -> 1xN row)
list or tuple                   1xN cell, each item converted by these rules
dict with str keys              1x1 struct; the keys must be MATLAB field names
==============================  ================================================

Layout (MATLAB's "MAT-File Format", level 5): a 128-byte header, then one miMATRIX element
per variable. Each element's data is padded to 8 bytes; elements of 4 bytes or fewer use the
small-element format, as MATLAB itself writes them.
"""

from __future__ import annotations

import os
import re
import struct
import time
from pathlib import Path

import numpy as np

__all__ = ["savemat", "MATLAB_NAME"]

_MI_INT8, _MI_UINT16, _MI_INT32, _MI_UINT32, _MI_DOUBLE, _MI_MATRIX = 1, 4, 5, 6, 9, 14
_MX_CELL, _MX_STRUCT, _MX_CHAR, _MX_DOUBLE = 1, 2, 4, 6

# variable and field names: a letter, then letters, digits or underscores; 63 at most
MATLAB_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,62}\Z")


def _element(mi_type: int, payload: bytes) -> bytes:
    n = len(payload)
    if n <= 4:
        return struct.pack("<HH", mi_type, n) + payload.ljust(4, b"\0")
    return struct.pack("<II", mi_type, n) + payload + b"\0" * (-n % 8)


def _matrix(mx_class: int, dims, body: bytes, name: str) -> bytes:
    flags = _element(_MI_UINT32, struct.pack("<II", mx_class, 0))
    dims = _element(_MI_INT32, struct.pack(f"<{len(dims)}i", *dims))
    content = flags + dims + _element(_MI_INT8, name.encode("ascii")) + body
    return struct.pack("<II", _MI_MATRIX, len(content)) + content


def _check_name(name, what: str) -> str:
    if not isinstance(name, str) or not MATLAB_NAME.match(name):
        raise ValueError(f"{name!r} is not a valid MATLAB {what} name")
    return name


def _value(v, name: str = "") -> bytes:
    if isinstance(v, str):
        units = v.encode("utf-16-le")
        n = len(units) // 2
        return _matrix(_MX_CHAR, (1, n) if n else (0, 0), _element(_MI_UINT16, units), name)
    if v is None:
        return _matrix(_MX_DOUBLE, (0, 0), _element(_MI_DOUBLE, b""), name)
    if isinstance(v, dict):
        keys = [_check_name(k, "field") for k in v]
        width = max([32] + [len(k) + 1 for k in keys])     # names are NUL-terminated
        names = b"".join(k.encode("ascii").ljust(width, b"\0") for k in keys)
        body = (_element(_MI_INT32, struct.pack("<i", width)) + _element(_MI_INT8, names)
                + b"".join(_value(v[k]) for k in keys))
        return _matrix(_MX_STRUCT, (1, 1), body, name)
    if isinstance(v, (list, tuple)):
        return _matrix(_MX_CELL, (1, len(v)), b"".join(_value(x) for x in v), name)
    a = np.asarray(v)
    if a.dtype.kind not in "biuf":
        raise TypeError(f"cannot write a value of type {type(v).__name__} "
                        f"(dtype {a.dtype}) to a MAT-file")
    a = a.astype("<f8")
    if a.ndim == 0:
        a = a.reshape(1, 1)
    elif a.ndim == 1:
        a = a.reshape(1, -1)
    return _matrix(_MX_DOUBLE, a.shape, _element(_MI_DOUBLE, a.tobytes(order="F")), name)


def _header() -> bytes:
    text = ("MATLAB 5.0 MAT-file, Platform: dofmricnap, Created on: "
            + time.strftime("%a %b %d %H:%M:%S %Y")).encode("ascii", "replace")
    # 116 bytes of text, 8 bytes of subsystem data offset (none), version 0x0100, and the
    # endian indicator 'MI' written as a 16-bit number (so 'IM' in a little-endian file)
    return text[:116].ljust(116, b" ") + b"\0" * 8 + struct.pack("<H", 0x0100) + b"IM"


def savemat(path: str | os.PathLike, variables: dict) -> str:
    """Write ``variables`` (name -> value, in order) to a MAT-file; returns the path.

    The file is written under a temporary name and renamed, so a reader never sees half of it.
    """
    body = b"".join(_value(v, _check_name(k, "variable")) for k, v in variables.items())
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(_header() + body)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return str(path)
