"""Stand-in for MATLAB running dofmricnap_spm_unwarp: no realignment, no unwarping.

Called as ``matlab -nodisplay -nosplash -batch "addpath(...); dofmricnap_spm_unwarp('<cfg>');"``.
It reads the config and writes what the MATLAB function writes, with SPM's conventions:
mats_before/realigned/final.txt (each image's 1-based voxel-to-world matrix, 16 numbers per row;
FAKEMATLAB_SHIFT="dx dy dz" moves every run volume's final matrix by that world translation),
u<file> for every input (a float copy, with NaN in the first slice as SPM's mask writes; the
reference's too), the mean image when write.mask is 0 (as dofmricnap_spm_unwarp asks then),
unwarp_ds.mat (a placeholder) and rp_reference.txt; like spm_realign it marks every input's
sform 'aligned' (code 2) and leaves a .mat beside each 4-D input. Calls are logged to
FAKEMATLAB_LOG, with the TMPDIR MATLAB was started with (dofmricnap must not change it). A
missing VDM named in the config is an error, like SPM's.
"""

import json
import os
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def _spm_mat(img) -> np.ndarray:
    t = np.eye(4)
    t[:3, 3] = -1.0                       # SPM's voxels are 1-based
    return img.affine @ t


def main(argv):
    if os.environ.get("FAKEMATLAB_LOG"):
        with open(os.environ["FAKEMATLAB_LOG"], "a") as f:
            f.write(json.dumps(argv + ["TMPDIR=" + os.environ.get("TMPDIR", "")]) + "\n")
    code = argv[argv.index("-batch") + 1]
    m = re.search(r"dofmricnap_spm_unwarp\('((?:[^']|'')*)'\)", code)
    if not m:
        print("fakematlab: no dofmricnap_spm_unwarp call in", code, file=sys.stderr)
        return 1
    cfg = json.loads(Path(m.group(1).replace("''", "'")).read_text())
    if cfg["vdm"] and not Path(cfg["vdm"]).exists():
        print(f"fakematlab: VDM {cfg['vdm']} not found", file=sys.stderr)
        return 1
    out = Path(cfg["out_dir"])
    shift = np.array([float(x) for x in os.environ.get("FAKEMATLAB_SHIFT", "0 0 0").split()])
    images = [(cfg["reference"], 1, False)] + [(r["file"], r["n"], True) for r in cfg["runs"]]
    before, final = [], []
    for f, n, is_run in images:
        mat = _spm_mat(nib.load(f))
        for _ in range(n):
            before.append(mat)
            moved = mat.copy()
            if is_run:
                moved[:3, 3] += shift
            final.append(moved)
    for name, mats in (("mats_before.txt", before), ("mats_realigned.txt", final),
                       ("mats_final.txt", final)):
        with open(out / name, "w") as fh:
            for mm in mats:
                fh.write(" ".join(f"{v:.15g}" for v in mm.ravel()) + "\n")
    (out / "unwarp_ds.mat").write_bytes(b"MATLAB 5.0 MAT-file, placeholder")
    np.savetxt(Path(cfg["reference"]).with_name("rp_reference.txt"), np.zeros((len(before), 6)))
    for f, n, _ in images:
        img = nib.load(f, mmap=False)          # rewritten below: not memory-mapped
        data = np.asarray(img.dataobj, dtype=np.float32).copy()
        data[:, :, 0, ...] = np.nan
        u = nib.Nifti1Image(data, img.affine, img.header)
        u.set_sform(img.affine, code=2)
        nib.save(u, str(Path(f).with_name("u" + Path(f).name)))
        aligned = nib.Nifti1Image(np.array(img.dataobj), img.affine, img.header)
        aligned.set_sform(img.affine, code=2)                  # spm_get_space: 'Aligned'
        nib.save(aligned, f)
        if n > 1:
            Path(f).with_suffix(".mat").write_bytes(b"MATLAB 5.0 MAT-file, realigned mats")
    if not cfg["write"]["mask"]:
        ref = Path(cfg["reference"])
        nib.save(nib.load(str(ref)), str(ref.with_name("meanu" + ref.name)))
    print(f"(dofmricnap_spm_unwarp) {len(before)} images realigned, unwarped and written")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
