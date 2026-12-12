# dofmricnap design notes

Status: first version, 2026-12-05. These notes record *why* the pipeline is built the way it is.
The README says how to run it.

## 1. What the pipeline does

```
XNAT .tgz (or .zip)
  -> safe extraction                                  (Pydra python task)
  -> one dcm2niix call per DICOM series folder        (python task, split over folders)
  -> classification of every converted series, BIDS session tree, trailing RF-off
     noise volumes split off as _noRF                 (python task)
  -> published into the BIDS root                     (plain Python, after the workflow)

BIDS session
  -> plan: BOLD runs, motion reference run, TOPUP scheme, geometry/readout checks
  -> motion reference: mean of up to 50 volumes around the middle of the reference run,
     each aligned to the middle volume (FLIRT)                       (sub-workflow)
  -> TOPUP on [reference or same-polarity fmap volumes] + [reverse-polarity volumes]
  -> link: FLIRT reference -> TOPUP volume k (pair scheme only), TOPUP rigid matrix of k
  -> per run (split over runs): fslsplit, FLIRT every volume to the reference (split over
     volumes), compose the volume's matrix with the TOPUP warp into ONE warp (convertwarp),
     apply it once (applywarp), merge, motion parameters/FD
  -> published into derivatives/dofmricnap (plain Python, after the workflow)
```

Everything an analysis needs lands on the motion reference's grid (the BOLD's native grid), in
the reference's head position, undistorted. No slice-timing correction, no anatomical
registration, no smoothing: the outputs are meant for mrTools/mrAlign.

## 2. The per-volume transformation

Spaces (FSL "scaled-voxel" mm coordinates of the named image):

- `D_i`  BOLD volume *i* as acquired (distorted).
- `D_r`  the motion reference (distorted the same way as the BOLD).
- `T_k`  TOPUP input volume *k*, the first one whose phase-encoding polarity and readout match
  the BOLD (distorted the same way as the BOLD).
- `U`    TOPUP's undistorted space; TOPUP aligns it with its first input volume.
- `U_r`  the output space: undistorted, in the reference's head position, on the reference grid.

Transforms, written in the forward direction (FSL's convention: a FLIRT matrix maps the input's
mm coordinates to the reference's):

| symbol | maps | from |
|---|---|---|
| `M_i` | `D_i -> D_r` | FLIRT, 6 dof, volume *i* to the reference |
| `A`   | `D_r -> T_k` | FLIRT, 6 dof, reference to TOPUP volume *k*; identity in the reverse scheme |
| `B`   | rigid part for `T_k` | TOPUP `--rbmout` matrix *k* (identity for *k* = 1, but read, not assumed) |
| `W_k` | `T_k -> U` with `B` | TOPUP `--dfout` volume *k*: `applywarp --premat=B --warp=W_k` unwarps `T_k` |

`A` is estimated between two *distorted* images that carry the same distortion (same polarity,
same readout), the HCP trick that avoids registering a distorted image to an undistorted one.

The single transformation for volume *i* is the chain `D_i -M_i-> D_r -A-> T_k -B-> . -W_k-> U
-(BA)^-1-> U_r`, built by one call per volume:

```
convertwarp --ref=reference --premat=P_i --warp1=W_k --postmat=Q --rel --relout --out=warp_i
    P_i = B A M_i        (exact 4x4 product, numpy)
    Q   = (B A)^-1
interpolate vol_i through warp_i onto the reference grid once: a 5th-order B-spline
    (bspline.py, the default) or applywarp --rel --interp=spline|trilinear|sinc|nn
```

What the interpolation evaluates for each output voxel `y` (in `U_r`): the source position in volume *i*

```
x_i = M_i^-1 A^-1 B^-1 [ B A y + W_k(B A y) ]
```

so with no motion between the reference and TOPUP volume *k* (`BA = I`) this is
`x_i = M_i^-1 (y + W_k(y))`: undo the distortion at `y`, then undo the head motion of volume *i*.
Each output voxel is interpolated exactly once. The postmat `(BA)^-1` returns the result from
TOPUP's head position to the reference's, so the outputs keep the BOLD's own position and header
(mrAlign alignments made on the raw BOLD stay valid up to the small distortion correction).

Two schemes:

- **Pair**: the session has short EPIs of both polarities (e.g. AP and PA). TOPUP input =
  same-polarity fmap volumes first, then the opposite ones; `k = 1`; `A` from FLIRT.
- **Reverse**: only a scan with the polarity opposite to the BOLD. TOPUP input = the motion
  reference itself (as volume 1) followed by the reverse scan's volumes; `k = 1`, `A = B = I`,
  so `P_i = M_i` and `Q = I`. Requires the reverse scan on the BOLD grid (checked).

**The interpolation (since 2026-12-08: a 5th-order B-spline by default).**
A separate comparison of motion-correction tools and kernels on a 7T test session: the kernel
is a trade-off between blur and noise averaging. FSL's spline (applywarp's best, a cubic
B-spline) kept ~90 % of the raw data's power between half and full Nyquist; a 5th-order B-spline
(ANTs BSpline[5] in that comparison) ~97 %, with noise smoothness closest to the raw data, a third
less volume-to-volume variation of the blur as the head moves, and the same run-to-run
reliability of the task's r2 maps in a visual-cortex ROI (time courses -0.01: the noise averaging it
does not do). applywarp has no quintic, so dofmricnap interpolates itself (src/dofmricnap/
bspline.py, numpy only, ~1 s per 120 x 120 x 52 volume) on the per-volume warp that convertwarp
builds -- the geometry stays FSL's. B-spline interpolation as in Unser (1999) and Thevenaz, Blu &
Unser (2000): recursive prefilters along each axis (poles -0.4306 and -0.0431, whole-sample
mirror boundaries) turn the volume into coefficients through which the spline passes exactly;
each output value sums 6 x 6 x 6 coefficients weighted by the quintic B-spline. Positions up to
half a voxel outside the volume are interpolated (mirror), farther ones give 0 (ITK's
convention). Checks: without FSL (tests/test_bspline.py) the spline passes through every
voxel value, reproduces polynomials up to degree 5 exactly, degree 1 is trilinear, and a known
head motion is undone (0.2 % error against 1.2 % trilinear) for both storage orientations; with
real FSL (tests/test_fsl_bspline.py) degree 1 must equal applywarp's trilinear on convertwarp's warps
(the geometry) and degree 3 applywarp's spline (an independent implementation of the same
cubic), for det < 0 and det > 0. The undistorted reference image is interpolated the same way;
the motion reference itself (the mean of FLIRT-resampled volumes, a registration target) and the
Jacobian and field maps (smooth, trilinear) are unchanged.

A dense warp per volume is 3 x float32 per voxel (about 58 MB for a 240 x 240 x 84 grid), so a
300-volume run would leave ~17 GB per run in the work folder. The resampling task therefore
writes `warp_i` uncompressed to a temporary file (FSLOUTPUTTYPE=NIFTI for that call: FSL picks
the format from FSLOUTPUTTYPE, not from the file name) and deletes it after `applywarp`; the
`keep_warps` setting keeps them. What is kept always is enough to rebuild any `warp_i` exactly: the
FLIRT matrices `M_i`, `P_i` (written per volume), `Q`, and `W_k`.

FLIRT always starts from the transform the two headers imply (`-usesqform`): identity for
volumes of one run, the right start for a re-prescribed run or a field-map scan on another grid.

TOPUP: `topup_config: auto` uses FSL's `b02b0_7T.cnf` for 7T data (MagneticFieldStrength >= 6.5
T in the BOLD sidecar), since 2026-12-06. That config works coarse-to-fine (12
levels; knot spacing from 30 mm, smoothing from 14 mm, weak early regularisation) for large and
sharp distortions; on a synthetic 7T-like field (130 Hz, 6.5 voxels, sharp frontal bump) it
performed like the stock config (image NRMSE 0.0168 vs 0.0161, field error 3.1 vs 3.0 Hz, 32 vs
28 s), so the choice rests on its design for real sinus fields, which a smooth phantom cannot
test. Other data get the fastest stock configuration (b02b0_4/_2/_1.cnf) that the grid's
dimensions allow. Any configuration's input is first padded at its high end (edge copy) to a
multiple of the configuration's largest subsampling, and every output is cropped back. Padding
at the high end changes no FSL coordinate (x is padded only for images stored with det < 0,
where FSL's x starts at voxel 0), so TOPUP's matrices and the cropped warps stay valid. TOPUP
runs with up to 8 threads (--nthr) where FSL has them.

## 3. Assumptions and their consequences

1. Motion is estimated between distorted images (as in HCP and fMRIPrep). Exact for
   translations along the readout/slice axes; approximate otherwise.
2. The field is static and moves rigidly with the head. The change of the distortion when the
   head rotates in the scanner's field (motion-by-susceptibility interaction) is corrected by
   `pe_correction` (one affine change per run, section 8; the default since 2026-12-10) or by
   `motion_correction: spm_unwarp` (SPM's model, section 9).
3. The BOLD runs and TOPUP volume *k* share phase-encoding direction (compared in world space,
   so different storage orientations are fine) and distortion per Hz of field in mm
   (effective echo spacing x PE lines x voxel size along PE, within 1 %). Checked; the
   pipeline stops otherwise rather than scaling the warp silently.
4. TOPUP needs its inputs on one grid and of one contrast. Pair scheme: the reverse scan and
   a same-polarity scan on its grid, both spin echo or both gradient echo, echo times within
   max(2 ms, 10 %). Reverse scheme: the reverse scan on the BOLD grid, acquired like the BOLD.
5. Jacobian intensity modulation (default since 2026-12-05; setting
   `jacobian_modulation`): each resampled volume is multiplied voxel-wise by TOPUP's Jacobian
   for volume *k*, moved to the output space with the postmat: `J_out(y) = J_k(BA y)`. That
   is the Jacobian of every volume's combined warp, because the per-volume motion is rigid
   (determinant 1), so one map serves all volumes and no second interpolation is involved.
   With pe_correction the warp gains the run's linear part F (section 8), whose determinant
   (1 + the PE stretch, about 1 %) is applied as a constant factor with the Jacobian.
   It undoes the distortion's signal pile-up/stretch (synthetic validation: NRMSE 0.074 ->
   0.010-0.013). It does not change the motion estimates (FLIRT works on the raw volumes,
   whose pile-up is common to all of them), and for BOLD it is a constant gain per voxel,
   which percent-signal-change analyses divide out; it makes intensities faithful (e.g. for
   aligning the mean EPI to the anatomy).

## 4. FSL conventions used in the code (src/dofmricnap/fslxfm.py)

- Scaled-voxel mm: `x_mm = S v`, `S = diag(dx, dy, dz)` when det(qform/sform) < 0 ("radiological"
  storage, the usual dcm2niix output); when det > 0 FSL flips x: `x_mm = (nx-1-i) dx`.
- FSL warp fields (convertwarp `--relout`, read by bspline.py) live on the reference grid and
  hold, per reference voxel, the displacement in that frame: the source position in the input
  image is `S_in^-1 (S_ref u + d(u))`. For a FLIRT matrix alone it is `S_in^-1 M^-1 S_ref u`.
- A TOPUP `--datain` row is `[px py pz readout]` in that frame: for phase encoding along the
  voxel *i* axis of an image with det > 0 the x-sign flips. `j`/`k` are never flipped.
- Motion parameters are reported about the reference image's centre, in its scaled-voxel frame
  (rotation `R = Rz Ry Rx`, angles in degrees; translations in mm); framewise displacement is
  Power's (50 mm sphere) and Jenkinson's RMS (80 mm sphere) as MCFLIRT reports it.

## 5. BIDS conversion rules (src/dofmricnap/bids.py)

Every DICOM series is converted (dcm2niix, `-b y -ba y -z y`); all outputs are kept under
`sourcedata/dcm2niix/sub-X/ses-Y/`. Series are then classified, in this order:

1. user rules from the YAML config (SeriesNumber overrides; `fmap_hints` regexes that force
   the field-map role; `tasks` regexes for task labels of series that are BOLD by length);
2. EPI (ScanningSequence EP / SequenceName *ep*): scanner products (MoCo, means, t-maps) ->
   not in BIDS; SBRef (description ends `_SBRef`) -> `sbref` of the next series with the same
   description, which must be a BOLD run; phase images -> `part-phase` beside their magnitude
   BOLD (which becomes `part-mag`); at least `min_bold_volumes` (20) volumes -> `bold`;
   shorter -> `fmap` `_epi` with `dir-` from the phase-encoding vector in world space
   (AP/PA/LR/RL/SI/IS). Name hints are off by default: in a vision lab "reverse" is as likely
   a wedge direction as a field map, and length alone separates the scans;
3. non-EPI: localizers/scouts and derived images -> not in BIDS; T1w (MPRAGE), MP2RAGE parts,
   T2w by sequence/description, except B1, T2* and SWI maps; everything else stays in
   sourcedata.

Task labels come from `--task` / `default_task`, from `tasks` rules, or from the series
description with sequence words removed (`cmrr_mbep2d_bold_0p8iso_retinotopy_AP` ->
`retinotopy`; 'task' when nothing is left, as for `Run01_1p8mm_MB2_iPAT3_TR1p5_198`).
An EPI series shorter than half of a series with the same name and phase encoding is an aborted
run (a real session had two false starts of Run01, 24 and 18 of 198 volumes) and
is left out, so the BIDS run numbers follow the real runs. MP2RAGE parts are recognised by
`mp2r` (`t1_mp2r_...`); Siemens' gradient-distortion-uncorrected twins (`..._ND`) get `rec-nd`.
Runs are numbered
per task in SeriesNumber order. Field-map EPIs get `IntendedFor` (all BOLD runs phase-encoded
along their axis) and `B0FieldIdentifier` (`ses<label>pepolarNN`, unique within the subject);
opposite-polarity neighbours on one grid form one group. A lone reverse scan's group also tags
the nearest opposite-polarity BOLD run with its identifier (that run contributes to the
estimate); every BOLD run gets `B0FieldSource` = the nearest group that can be estimated for it.
Nearest in time, as section 10 decides it (acquisition times, else series numbers; of two
equally near runs the one after the scan).
Every decision, including "skipped: localizer", is written to `sub-X_ses-Y_conversion.tsv`
beside `scans.tsv`.

Trailing RF-off noise volumes (acquisitions meant for NORDIC often end with two) are found per run by
intensity: a trailing volume is noise when its 99th intensity percentile is below 0.3 x that of
the brightest volume. They go to `_noRF.nii.gz` (BIDS >= 1.10); the BOLD keeps only signal
volumes. Splitting reads each file once and writes the stored integers with the original scale
factors, so phase images stay bit-identical.

## 6. Why the code is split this way

- Plain-Python core (archive, bids, plan, fslxfm, niftiutil, steps): unit-testable without
  Pydra or FSL (for environments that have neither, or only Python 3.10), and readable on its own.
- Thin Pydra layer (workflows.py): tasks wrap core functions; FSL is called through
  `fslrun.run` with explicit argument lists (each task logs its commands in commands.log).
  Pydra's shell-task templates were not used: their output-name and extension rules are
  subtle and could not be exercised here.
- Pydra's cache key for a python task covers that function's own source only, not the
  functions it calls. The cache folder is therefore named after a hash of the package's code
  and the FSL/Pydra/dcm2niix versions (`<work>/pydra-cache-<hash>`): any change starts a fresh
  cache. Old cache folders can be deleted.
- Publishing into the BIDS root and the derivatives folder happens after a workflow finishes,
  in plain Python: Pydra's cache only tracks its own folder, so writing elsewhere from inside a
  cached task would be skipped on a re-run even after the user deleted the published files.
  The work folder can be deleted after a successful run.
- Modules that run outside Pydra (cli.py, derivatives.py, mrtools.py, matfile.py:
  `cli.OUTSIDE_PYDRA`) are left out of that hash, so changing them never makes the next
  `preprocess` recompute everything.

## 7. The mrTools session (`dofmricnap mrtools`, src/dofmricnap/mrtools.py)

For analyses in mrTools, the derivatives can also be written as an mrTools session folder
for mrInit: the corrected runs in Raw/TSeries, the anatomy in
Anatomy/, the blip-reverse scan in Etc/, and FLIRT's motion as motionComp sidecars.

**What mrTools reads, and from where (checked in its source).** motionComp saves, next to each
corrected time series, `<name>.mat` with `evalstr`, `params`, `transforms` (1 x nFrames cell of
4x4) and `tseriesFileName` (motionComp.m). Nothing ties the file to the MotionComp group:
viewGet 'transforms' and 'params' load `<TSeries folder>/<name>.mat` for any scan of any group
(viewGet.m). The consumers: dispmotioncorrect (Plots menu: the translation column and three
shears, in voxels), scanInfo (lists the numeric and text fields of params), GLM_v2's
applyMotionCompTransform (a menu action applying a group's transforms to another group's scans;
reads params.baseScan, sliceTimeCorrection, sliceTimeString and interpMethod, which it hands to
warpAffine3/interp3, so it must be nearest | linear | cubic | spline), pRFFit (shiftList and
reverseList, for averages only, behind isfield). evalstr is only ever eval'd by hand ("load
X.mat; eval(evalstr)"), so ours is a MATLAB comment.

**The transform.** warpAffine3(vol, M) samples `vol` at `M * [x; y; z; 1]` for every output
voxel, with `[x, y, z]` = 1-based (column, row, slice) from meshgrid: M maps base voxels to
source voxels, x along the array's second index. FLIRT's matrix M_i maps volume i's
scaled-voxel mm to the reference's, x_ref = M_i x_i, with x = S u (S from fslxfm, x flipped when
det > 0). So the reference voxel u_ref sits at u_i = S_vol^-1 M_i^-1 S_ref u_ref in volume i,
and with P: (i, j, k) 0-based -> (j+1, i+1, k+1),

    T_i = P  S_vol^-1  M_i^-1  S_ref  P^-1.

S_vol is the BIDS run's own header (a re-prescribed run on another grid keeps its own S, like
motionComp's scan2scan start), S_ref the reference's; the base is the reference's grid, where
the corrected data are. The transforms are the rigid motion only: the distortion correction is
in the same resampling but is not a matrix. Checks: the tests without FSL compare T_i with the
motion computed from the world geometry alone (1e-9) and resample an intensity ramp the way
warpAffine3 does (exact for trilinear interpolation: right convention 1e-15, a row/column swap
or the inverse 3-9 % of the range); test_fsl_mrtools (real FSL) resamples with the transform
written from a real FLIRT matrix and compares with FSL's own applywarp of that matrix (exact,
whatever FLIRT's precision), and measures FLIRT's estimates against the true motion (0.18-0.32
mm RMS on its phantom, 2026-12-08); validation/mrtools_export_check.m runs mrTools' own
warpAffine3, mrInit, viewGet and scanInfo (32/32 with MATLAB R2025b, 2026-12-08).
On real 7T data, inv(T_dofmricnap) T_mrTools against an mrTools MotionComp group's
transforms (mrPyTools' motionComp port, = MATLAB's to 1e-13) is one constant offset across all
198 frames of six runs (0.06-0.14 mm median scatter; 2.44-2.58 mm offset = the distance between
the two references, measured independently as 2.4 mm); wrong conventions scatter 3-8 times
more.

**params.** The 16 fields of motionComp's params, as in motionComp's own sidecars: baseScan (the
reference run's index in mrInit's order), baseFrame 'mean' (motionComp's closest value; the
exact method is in motionReference), interpMethod = interp3's nearest to the setting (bspline5,
spline, sinc -> spline; trilinear -> linear; nn -> nearest), sliceTimeCorrection 0, crop and
niters [], the rest 0 or 'Raw'; plus dofmricnap's own text fields (version, motionEstimation,
motionReference, distortionCorrection, interpolation, jacobianModulation, preprocessedFile,
flirtMatrices), which scanInfo lists.

**Files mrTools can read.** cbiReadNiftiHeader refuses .nii.gz, and loadTSeries reads through
it, so every image is written uncompressed (~600 MB per 198-volume run at 120x120x52 float32).
mrInit lists Raw/TSeries with MATLAB's dir order (ASCII, no explicit sort) and skips names with
extra dots; it takes the frame period from pixdim[4] and the time unit (fails without one,
divides microseconds by 1e7), so 4-D headers get the TR in seconds; cbiReadNifti scales by
scl_slope whenever it is not 0, so a NaN slope (which FSL and nibabel read as "none") would make
every voxel NaN: non-finite slope/intercept become 0. Copies, never hard links: mrAlign
rewrites an anatomy's header in place, which must not reach the BIDS files.

**Names.** By default a common mrTools convention, the dcm2niix name with the series number
zero-padded (3 digits, more for series >= 1000), from the session's conversion.tsv (fallbacks:
the sidecar's SeriesNumber + SeriesDescription, then the BIDS name); clashes (case-insensitive,
as on macOS) fall back to BIDS names. Name order is then acquisition order, which mrInit uses.

**Safety.** The output folder must be new or empty and may not lie inside the BIDS session, its
sourcedata or its derivatives (paths resolved, so a symbolic link cannot hide it; dofmricnap's
--overwrite deletes those folders). The session is built in a visible `<name>.partial-*`
folder next to it and renamed when complete; errors, Ctrl-C, SIGTERM and SIGHUP remove it; a
leftover from a hard kill is reported at the next export, never deleted. The BIDS run must still
be the one that was preprocessed (series number and volume count vs the plan).

## 8. Per-run phase-encode correction (`pe_correction`, src/dofmricnap/pecorr.py)

Default since 2026-12-10, after a comparison of task reliability on a 7T test session (the
run-to-run reliability of the r2 maps in visual cortex +0.016, fine scale +0.020, the same as
SPM's Unwarp, in 26 of 28 run pairs). `pe_correction: auto` (the default; None in PreprocConfig, resolved in
__post_init__ so that as_dict always holds a boolean): on with motion_correction flirt and a
BOLD reference (mean, middle); off with spm_unwarp (Unwarp models the change itself; true with
spm_unwarp is refused) and with reference_method sbref (the fit compares each run's mean BOLD
with the reference by least squares, which assumes the same contrast; true forces it, with a
plan warning). A run whose phase-encode axis is not along a voxel axis of the reference grid
gets the identity (the plan warns; the run's report says why) rather than stopping the session.
pe_correction is one of the plan's settings (PLAN_KEYS), so the plan's warnings follow it.

Why: on that session the runs' means, after FLIRT + TOPUP, still differed from the reference
by a stretch along PE and two shears of the PE displacement (across x and z), up to ~1 %,
tracking roll and pitch; a full affine removed no more than these three terms.

Model, in the reference's FSL scaled-voxel mm (x: reference, y: the run's motion-corrected
mean): `y = F x = c + t + R(w) (I + e_pe g^T)(x - c)`, c the brain's centre. The fit is
Gauss-Newton on images normalised by their own low-frequency intensity (15 mm, each in its own
head mask: a shared mask does not move with the anatomy and biased the first version) and
smoothed by one voxel, sampled with a cubic B-spline (trilinear sampling biased the fit towards
whole voxels). Three least-squares steps, then Tukey's biweight (scale from the MAD, at least
0.01): a sharp local signal loss pulled plain least squares to errors of 0.4-1.4 % in g, the
robust fit to 0.03-0.3 % (tests/test_pecorr.py).

The rigid part is applied with g. A shear holds a rotation (about half its angle) that FLIRT's
rigid fit of each volume has already taken into M_i; the fit finds the whole shear and the
opposite rotation. Applying the shear alone left 0.69 mm of a 0.89 mm error for a 1 % shear
across x (0.15 of 0.27 mm across z); the whole map leaves 0.01 mm (found in a code review,
2026-12-09).

Applied: `P_i = premat_base F^-1 M_i`; sampling goes `M_i^-1 F (y + W(y))`, so F acts in the
reference's distorted space, where it was estimated. One interpolation; the export composes
`F^-1 M_i` the same way. Refused (identity written, reason in the report) when the median
absolute difference does not drop, a term exceeds 5 %, or the rigid part exceeds 3 mm / 3 deg.
The fit's PE axis is the run's PE axis expressed on the reference grid (a run whose PE axis is
not along one of the reference grid's axes gets the identity; plan.py warns). On the test
session's 16 runs (middle 21 volumes vs the undistorted reference): run 1 (the reference run) g < 0.05 %,
others stretch -0.06 to -1.06 %, shear across x -0.69 to +0.55 %, rigid part < 0.15 mm and
0.17 deg, 2-6 % of the voxels down-weighted, every fit accepted.

## 9. SPM Realign & Unwarp (`motion_correction: spm_unwarp`, src/dofmricnap/spm.py)

One MATLAB call (matlab/dofmricnap_spm_unwarp.m): spm_realign, spm_uw_estimate and spm_uw_apply
as spm_run_realignunwarp calls them, on ONE series: dofmricnap's motion reference first, then
every volume of every run (so that the derivative fields come from the whole range
of head positions, which differ more between runs than within one). Register-to-first, so the
outputs are on the reference's grid in its head position, as in the FLIRT path. Checked against
SPM26's source (26.10.01):

- VDM = the y component of dofmricnap's sdc_warp / dy: both give, for an undistorted voxel,
  where its signal lies along j in the distorted image (`txyz(:,2) + def` in
  spm_uw_apply/get_image_def; FSL's scaled y is never flipped), in voxels, in the space of
  image 1, which is the reference.
- Expansion point: spm_uw_get_image_def adds `sum (p - p0) d` to the static field. With SPM's
  default 'Average', p0 is the session's mean position, so the reference would be unwarped by
  the VDM minus the derivative fields times that mean position. TOPUP measured the field with
  the head at the reference, so after estimation `ds.p0 = 0` (image 1's position); the
  estimation itself keeps 'Average' (its regressors centred).
- SPM's Jacobian modulation is off (SPM26's jm 1 adds the motion-dependent part, and its static
  part comes from a linear spline, half a voxel off): with jacobian_modulation dofmricnap
  multiplies SPM's output by TOPUP's Jacobian, as in the FLIRT path.
- The final matrices are `ds.P(i).mat` after Unwarp's re-estimation of movement (rem 1);
  `M_i = S_ref inv(V) inv(S_src)` with `V = T^-1 inv(mat_src) mat_ref T` (T: 0- to 1-based)
  turns them into FLIRT matrices (checked to 1e-13 for random motions and both determinant
  signs). rp_reference.txt is spm_realign's estimate before that re-estimation.
- spm_realign rewrites the headers of the images it realigns (sform code 2, 'aligned', which
  mrTools does not read): the outputs take the original reference's header.
- spm_uw_apply's mask (default on) zeroes in every volume the voxels some volume of the series
  does not cover; without it SPM needs its mean pass (`mean = ~mask`), whose image is deleted.
- Disk: float32 copies of every run (task folder) plus SPM's smoothed temporaries (estimation;
  MATLAB's temporary folder, emptied by SPM) or its output (writing; task folder): about twice
  the data, checked on both disks before MATLAB starts; the copies and outputs are deleted after
  (also after an error). MATLAB runs in dofmricnap's own environment: the first version set
  TMPDIR to the task's folder, and R2025b, which finds its MathWorks Service Host through
  TMPDIR, crashed at startup on macOS (2026-12-09; WebWindowManagerInitPlugin::setupSessionId;
  MathWorks Answers 2181275).
- Refused: PE not along j; runs not stored like the reference run (spm_uw_apply reshapes every
  output to the first image's matrix); option values SPM would only reject hours later.
- Validation (2026-12-09, tests/test_spm_synthetic.py, MATLAB R2025b + SPM26): with a static field SPM equals
  FLIRT + TOPUP (NRMSE 0.0150 vs 0.0153; motion within 0.07 mm). With a field that changes with
  pitch, SPM follows the geometric change essentially completely (its excess error, 0.037 at
  2.5 deg, equals what an ideal geometric unwarp leaves, 0.039); the rest is the change in
  intensity (the Jacobian of the field change, ~4 % there), which neither path corrects. Applying
  the Jacobian of Unwarp's derivative fields per volume would be the next step if wanted.

## 10. Field groups (`sdc_fields: nearest`, plan._field_groups, workflows.PreprocessFieldGroups)

A session can hold several field-map (blip-reverse) scans, e.g. at the start, in the middle and
at the end. The single field (`sdc_fields: one`, the default) uses the one nearest the reference
run. Because the field changes with head orientation (sections 8 and 9), a field measured near a
run in time and pose can describe it better: `nearest` makes a field group of every usable scan.

Assignment (plan.py; the single-field selection is not made at all). Every field-map scan of the
polarity opposite to the BOLD is a candidate. It is paired (pair scheme) only with a same-polarity
scan of its grid and contrast that belongs to it -- the same B0FieldIdentifier when both have one,
else no BOLD run acquired in between -- and each same-polarity scan serves one pair: a partner from
another part of the session would mix two head positions in one TOPUP (found in review). Otherwise
it is used alone (reverse scheme) if it is on the BOLD grid with the BOLD's contrast. Each run goes
to the scan named by its sidecar's B0FieldSource (a string or a list; matched against the scan's
own identifier; dofmricnap's ingest sets it to the nearest scan), else among the scans whose
IntendedFor lists it when that singles some out, else among all, to the nearest in time: the
middles of the run and of the opposite-polarity scan, from the sidecars' AcquisitionTime (+ half
the scan's duration) when every one has it and the times follow the series numbers, else the
series numbers themselves (which must then be known); a tie goes to the earlier scan. Times
matter: on the first session with three scans a pause came right after the middle scan, so by
series numbers (a tie) its partner would have been the run after the pause, by time the run just
before it. A scan no run is nearest to is not used. The reference run's group is the
session's. Labels are the identifiers, made unique (fmapNN where missing or taken).

The chain for volume i of a run in group g, extending section 2 (A_g, B_g, W_g as A, B, W_k but
for the group's TOPUP, whose first input is the group's reference R_g):

```
D_i -M_i-> D_{R_g} -A_g-> T_k^g -B_g-> . -W_g-> U^g -(B_g A_g)^-1-> U_{R_g} -L_g-> U_r
P_i = B_g A_g F^-1 M_i          (premat; F^-1 from pe_correction, fitted against R_g)
Q_g = L_g (B_g A_g)^-1          (postmat)
```

- R_g: the motion reference procedure applied to the group's run nearest in time to the scan
  (TOPUP pairs the scan with this image and assumes one field in both, so they should share a head
  pose; with series numbers only, a tie goes to the run after the scan, on the guess that a scan
  acquired after a break measures the field of the runs after it).
- M_i: FLIRT of every volume to R_g -- images that carry the same distortion (the HCP reasoning of
  section 2, now within the group).
- L_g: 6-dof FLIRT (`group_link_cost`, normcorr) of the group's undistorted reference to the
  session's undistorted reference, both corrected with their own fields, so the registration sees
  one anatomy rather than two distortions; identity for the session's group.
- The Jacobian applied to the group's runs: TOPUP's Jacobian of volume k moved onto the session
  grid with Q_g (J(y) = J_k(B_g A_g L_g^-1 y), one trilinear resampling), times det F as before.
- The motion table composes L_g M_i, so every run's is relative to the session reference; the
  published FLIRT matrices are M_i (to R_g); the mrTools export composes L_g F^-1 M_i.

Still one combined warp (convertwarp) and one interpolation per volume, on the session reference's
grid and in its head position. The session's group runs the single-field steps (the motion
reference, TOPUP with the group's scan, the link) with an identity link that changes no number, so
when its scan is the one the single field would choose, its runs' outputs equal the single field's
(the single field prefers a pair to a nearer lone blip, so in mixed sessions they can differ). A
session with one scan gives the single field's outputs file for file (tests/test_pydra_smoke.py);
that the session group's runs are unchanged next to other groups is checked with real FSL
(tests/test_fsl_fieldmaps.py). Refused with spm_unwarp (one static field for every run),
with `fmap` (one chosen scan), and with an SBRef reference (each group's reference is a mean of its
own run). Outputs: the session-level files are the session group's; every group's files are
published under fmapid-<label> (as fMRIPrep names fieldmaps; the label is the scan's
B0FieldIdentifier). Inside Pydra, every per-group file an outer workflow returns gets a unique name
(StageGroupFiles): Pydra collects a workflow's outputs into one folder and renames a second file of
the same name "x.nii (1).gz", which nibabel and FSL cannot open (the problem steps.run_stem
solves for runs).

What it does not do: the field still moves rigidly within a group, so a run far from its scan in
pose keeps that part of the change (pe_correction handles its affine part); the receive-field and
intensity changes are not corrected; TOPUP's noise enters each group's field separately, so groups
add between-group differences where the field did not change. Hence the measurement first
(section 11) and a task-based comparison of both settings.

## 11. The field comparison (`dofmricnap fields`, workflows.FieldMaps, fieldcheck.py)

FieldMaps runs the field groups' steps (the same tasks, so the same cache entries, as
PreprocessFieldGroups) and returns every group's TOPUP field (Hz) moved onto the session grid with
Q_g, i.e. into the session reference's head position. With split halves (default), two more
TOPUPs per group, on the even and on the odd field-map volumes among the first 2 x
topup_max_volumes. Reverse scheme: each is paired with the even or odd half of the reference's
aligned volumes (all in the reference's position, so both halves are in the full field's frame).
Pair scheme: TOPUP's frame is its first same-polarity volume, 1 for the odd half, so that half is
first moved into volume 0's frame (FLIRT of volume 1 to volume 0, images with one distortion;
found in review). A half has at most as many field-map volumes as the full estimate and half the
reference's volumes, so it is at least as noisy. fieldcheck.py (outside
Pydra: a change to the report never invalidates TOPUP runs) then compares every pair of groups:

- the difference in displacement along phase encode, (f_b - f_a) x readout x voxel size along PE:
  TOPUP's own conversion with the readout it was given (also when assume_equal_readout supplied
  0.05 s: the displacements are then those the correction applies; found in review);
- a robust fit (least squares, then Tukey's biweight, scale floor 0.01 mm) of a constant -- a
  change of the scanner's frequency, a shift along PE that motion correction absorbs -- and a
  linear gradient in scanner coordinates -- the stretch (component along PE) and shears that
  pe_correction fits per run;
- what is left, the local difference: RMS and 95th percentile of its size in the brain (the
  session's undistorted reference above 20 % of its 99th percentile, eroded one voxel, where every
  map is defined: applywarp writes 0 outside a map, which a rotated group's slab edges reach) and
  its posterior, middle and anterior thirds along scanner y, plus an optional ROI;
- the noise floor: the same measure of each group's split-half difference, n_g; a between-group
  difference that is TOPUP noise only has an RMS of at most sqrt((n_a^2 + n_b^2) / 2) ("TOPUP
  noise");
- the link error: both halves are moved with the same link, so they do not see an error of L_g. A
  rigid link off by an isotropic displacement of RMS size s (LINK_PRECISION_MM, 0.05 mm: FLIRT
  recovered a known motion of a 7T test reference to 0.025-0.065 mm) moves a field d by
  grad(d) . delta, RMS |grad d| s / sqrt(3), summed over the pair's non-session groups ("link
  error"): large only where the field is steep, near the sinuses. Without a real change the local
  RMS would be about sqrt(TOPUP noise^2 + link error^2).

Head poses come from L_g in scanner axes (pitch about x, roll about y, yaw about z; steps.world_pose).
Checked on synthetic maps (tests/test_fieldcheck.py: a known shift, gradient and bump are separated,
the noise floor equals the noise put in) and with real FSL on a session whose field grows a local
bump with pitch (tests/test_fsl_fieldmaps.py).
