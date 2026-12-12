"""Stand-ins for FSL tools and dcm2niix, for plumbing tests without FSL.

They write files with the names and shapes the real tools would (identity matrices, zero
warps, copied images); they do no registration. The test fixture puts small wrapper scripts
named after each tool on PATH that call ``python fakefsl.py <tool> <args...>``. Every call
is appended to $FAKEFSL_LOG.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def _opts(args):
    """--key=value and -key value pairs (FSL style) -> dict; bare words -> list."""
    out, pos, i = {}, [], 0
    while i < len(args):
        a = args[i]
        if a.startswith("--") and "=" in a:
            k, v = a[2:].split("=", 1)
            out[k] = v
        elif a.startswith("-") and i + 1 < len(args) and not args[i + 1].startswith("-"):
            out[a.lstrip("-")] = args[i + 1]
            i += 1
        elif a.startswith("-"):
            out[a.lstrip("-")] = True
        else:
            pos.append(a)
        i += 1
    return out, pos


def _ext(name):
    """Output file name as FSL makes it: the extension follows FSLOUTPUTTYPE, whatever the
    name given ends with (the real tools behave this way)."""
    base = name[:-7] if name.endswith(".nii.gz") else name[:-4] if name.endswith(".nii") else name
    return base + (".nii" if os.environ.get("FSLOUTPUTTYPE") == "NIFTI" else ".nii.gz")


def _save(data, like, path, dtype=None):
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype or np.float32), like.affine, like.header)
    if dtype is not None:
        img.header.set_data_dtype(dtype)
    else:
        img.header.set_data_dtype(np.float32)
    img.header["scl_slope"], img.header["scl_inter"] = 1.0, 0.0
    nib.save(img, _ext(path))


def _eye(path):
    np.savetxt(path, np.eye(4), fmt="%.6f")


def fslroi(args):
    src, out, t0, n = args[0], args[1], int(args[2]), int(args[3])
    img = nib.load(src)
    nib.save(img.slicer[..., t0:t0 + n], _ext(out))


def fslsplit(args):
    src, prefix = args[0], args[1]
    img = nib.load(src)
    n = img.shape[3] if img.ndim > 3 else 1
    for t in range(n):
        sub = img.slicer[..., t] if img.ndim > 3 else img
        nib.save(sub, _ext(f"{prefix}{t:04d}"))


def fslmerge(args):
    mode, out, rest = args[0], args[1], args[2:]
    tr = None
    if mode == "-tr":
        tr, rest = float(rest[-1]), rest[:-1]
    imgs = [nib.load(p) for p in rest]
    arrs = [np.asarray(i.dataobj, dtype=np.float32).reshape(i.shape[:3] + (-1,)) for i in imgs]
    data = np.concatenate(arrs, axis=3)
    img = nib.Nifti1Image(data, imgs[0].affine, imgs[0].header)
    img.header.set_data_dtype(np.float32)
    if tr:
        zooms = list(img.header.get_zooms()[:3]) + [tr]
        img.header.set_zooms(zooms)
    nib.save(img, _ext(out))


def fslmaths(args):
    src, op = args[0], args[1]
    img = nib.load(src)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if op == "-Tmean":
        out = args[2]
        data = data.mean(axis=3) if data.ndim > 3 else data
    elif op == "-mul":
        other, out = args[2], args[3]
        data = data * np.asarray(nib.load(other).dataobj, dtype=np.float32)
    else:
        raise SystemExit(f"fake fslmaths: {op} not supported")
    _save(data, nib.Nifti1Image(data, img.affine), out)


def _first_volume(img):
    data = np.asarray(img.dataobj, dtype=np.float32)
    return data[..., 0] if data.ndim > 3 else data


def flirt(args):
    o, _ = _opts(args)
    _eye(o["omat"])
    if "out" in o:
        src, ref = nib.load(o["in"]), nib.load(o["ref"])
        data = _first_volume(src)
        if src.shape[:3] != ref.shape[:3]:
            data = np.zeros(ref.shape[:3], np.float32)
        _save(data, ref, o["out"])


def convertwarp(args):
    o, _ = _opts(args)
    ref = nib.load(o["ref"])
    _save(np.zeros(ref.shape[:3] + (3,), np.float32), ref, o["out"])


def applywarp(args):
    o, _ = _opts(args)
    src, ref = nib.load(o["in"]), nib.load(o["ref"])
    data = _first_volume(src)
    if src.shape[:3] != ref.shape[:3]:
        data = np.zeros(ref.shape[:3], np.float32)
    _save(data, ref, o["out"])


def topup(args):
    o, _ = _opts(args)
    if "help" in o:   # like FSL 6.0.7's usage text: lists --nthr, not --dfout/--rbmout/--jacout
        print("topup\n\t--imain\t...\n\t--nthr\t\tNumber of threads to use"
              if not os.environ.get("FAKE_TOPUP_NO_NTHR") else "topup\n\t--imain\t...")
        return
    img = nib.load(o["imain"])
    n = img.shape[3] if img.ndim > 3 else 1
    shape3 = img.shape[:3]
    like = nib.Nifti1Image(np.zeros(shape3, np.float32), img.affine)
    _save(np.zeros(shape3), like, o["out"] + "_fieldcoef")
    np.savetxt(o["out"] + "_movpar.txt", np.zeros((n, 6)), fmt="%.6f")
    # a smooth field that is nowhere 0 (0 marks "outside the map" in the field comparison);
    # the warps stay zero, so the stand-in changes no image geometry
    i = np.arange(shape3[0], dtype=np.float32)[:, None, None]
    _save(np.broadcast_to(1.0 + 0.1 * i, shape3), like, o["fout"])
    nib.save(img, _ext(o["iout"]))
    for k in range(1, n + 1):
        _save(np.zeros(shape3 + (3,)), like, f"{o['dfout']}_{k:02d}")
        _eye(f"{o['rbmout']}_{k:02d}.mat")
        _save(np.ones(shape3), like, f"{o['jacout']}_{k:02d}")
    Path(o.get("logout", "topup.log")).write_text("fake topup\n")


def dcm2niix(args):
    o, pos = _opts(args)
    src, out = Path(pos[-1]), Path(o["o"])
    spec = json.loads((src / "fake_series.json").read_text())
    data = np.load(src / "fake_data.npy")
    img = nib.Nifti1Image(data, np.array(spec["affine"]))
    if data.ndim == 4:
        img.header.set_zooms(tuple(spec["zooms"]) + (spec["meta"].get("RepetitionTime", 1.0),))
    else:
        img.header.set_zooms(tuple(spec["zooms"]))
    img.header.set_qform(img.affine, code=1)
    img.header.set_sform(img.affine, code=1)
    name = spec["name"]
    nib.save(img, out / f"{name}.nii.gz")
    (out / f"{name}.json").write_text(json.dumps(spec["meta"], indent=2))


TOOLS = {f.__name__: f for f in (fslroi, fslsplit, fslmerge, fslmaths, flirt, convertwarp,
                                 applywarp, topup, dcm2niix)}

if __name__ == "__main__":
    tool, rest = sys.argv[1], sys.argv[2:]
    log = os.environ.get("FAKEFSL_LOG")
    if log:
        with open(log, "a") as f:
            f.write(json.dumps([tool] + rest) + "\n")
    TOOLS[tool](rest)
