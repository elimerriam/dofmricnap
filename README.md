# dofmricnap

A [Pydra 1.0](https://nipype.github.io/pydra/) pipeline for 7T fMRI sessions from XNAT:

```
XNAT .tgz -> dcm2niix (every series) -> BIDS session -> TOPUP + FLIRT -> one resampling per volume
```

1. **Ingest.** It unpacks the archive safely and runs dcm2niix on every DICOM series folder, in parallel. Every series is then classified into a BIDS session (func / fmap / anat), and anything it does not recognise stays in `sourcedata/`. Trailing RF-off noise volumes are found by intensity and split off as `_noRF`. Each decision is listed in `sub-X_ses-Y_conversion.tsv`.
2. **Preprocess.** It builds a motion reference: the mean of up to 50 volumes from the middle of the first run, each aligned to that run's middle volume. TOPUP runs with whatever the session has:
   - **pair scheme**: AP+PA field-map EPIs;
   - **reverse scheme**: only a scan with the polarity opposite to the BOLD, paired with the reference itself.

   For 7T data it uses FSL's `b02b0_7T.cnf`, a configuration for large and sharp distortions.

   FLIRT (6 dof) then estimates every volume's head motion against the reference. Each volume's motion matrix and the TOPUP warp are combined into **one warp** (`convertwarp`), applied with **one interpolation**: by default a 5th-order B-spline, computed by dofmricnap itself (numpy, `src/dofmricnap/bspline.py`), which keeps more of the fine spatial detail than FSL's cubic spline (97 % against 90 % of the power at the finest scales on real data, with the same reliability of the task maps; see `notes/design.md`). `interpolation: spline` (or `trilinear`, `sinc`, `nn`) in a config file uses FSL's `applywarp` instead. The result is then multiplied by TOPUP's Jacobian, which undoes the distortion's signal pile-up (`jacobian_modulation: false` turns this off).
3. **Outputs.** The motion- and distortion-corrected BOLD are on the BOLD's own grid and in the reference's head position, ready for mrAlign/mrTools. The pipeline also writes the motion parameters with framewise displacement, every transformation, and QC images.
4. **mrTools session.** `dofmricnap mrtools` writes the folder mrInit expects: the corrected runs in `Raw/TSeries` (each with a motionComp-style `.mat` holding FLIRT's motion as mrTools transforms), the anatomy in `Anatomy/`, the blip-reverse scan in `Etc/`.

There is no slice-timing correction, anatomical registration or smoothing. `notes/design.md` derives the transform chain and records the design decisions.

## Requirements

- Python 3.11 or newer.
- [FSL](https://fsl.fmrib.ox.ac.uk/) 6.0.6 or newer (for TOPUP's `b02b0_7T.cnf`), set up in your shell (`FSLDIR` set, `$FSLDIR/bin` on the PATH).
- [dcm2niix](https://github.com/rordenlab/dcm2niix), on the PATH or installed with the `dcm2niix` extra below.
- Optional: MATLAB with [SPM](https://www.fil.ion.ucl.ac.uk/spm/) 25 or newer, only for `--motion-correction spm_unwarp`; [mrTools](https://github.com/justingardner/mrTools) to use the exported mrTools sessions.

## Install (once)

```
git clone https://github.com/elimerriam/dofmricnap.git
cd dofmricnap
python3 -m venv .venv
source .venv/bin/activate          # tcsh: source .venv/bin/activate.csh, then rehash
python -m pip install -e '.[test,dcm2niix]'
dofmricnap doctor
```

`doctor` checks Python, Pydra (pinned to 1.0a13: its API still changes between alphas), FSL's tools and TOPUP configurations, and dcm2niix, and shows whether MATLAB and SPM were found. The `dcm2niix` extra installs dcm2niix into the venv; leave it out if you already have one on your PATH. In a new terminal, activate the venv again before using the pipeline.

## Run

Look at the conversion decisions first; this writes nothing into the BIDS folder:

```
dofmricnap ingest ~/Downloads/SESSION.tgz --subject 001 --session 01 --bids-dir ~/data/bids --dry-run
```

Then the whole pipeline:

```
dofmricnap run ~/Downloads/SESSION.tgz --subject 001 --session 01 --bids-dir ~/data/bids
```

- `run` = `ingest` + `preprocess`; both also exist on their own.
- If the BIDS session already exists, `run` uses it as it is. `--overwrite-bids` rebuilds it from the archive, which deletes files you added such as `events.tsv`.
- `--overwrite` replaces existing derivatives.
- `--no-sdc` runs motion correction only.
- A per-run correction of the distortion's change between runs is on by default; `--no-pe-correction` turns it off (see below).
- `--motion-correction spm_unwarp` uses SPM Realign & Unwarp instead of FLIRT (see below).
- `--sdc-fields nearest` uses one TOPUP field per field-map scan, for sessions with several (see below).
- `--worker debug` runs one task at a time (easier debugging); the default runs in parallel on `--n-procs` processes (default: CPUs - 2).
- `--config my.yaml` changes any setting. `config/example.yaml` lists them all with their defaults: task labels, per-series overrides, the motion reference, interpolation, TOPUP configuration, and more.

### Distortion that changes with the head

TOPUP measures the field once, with the head where it was for the reference; when the head turns, the field itself changes and the distortion along the phase-encode axis changes with it. On a 7T test session (16 runs) this left a stretch and two shears along the phase-encode axis between runs that tracked head roll and pitch.

- The per-run phase-encode correction (setting `pe_correction`, on by default since 2026-12-10) fits, for each run, that stretch and those two shears (plus the rigid part FLIRT got wrong because of them) to the mean of 21 volumes in the middle of the run, and puts the result into every volume's single transformation: still one interpolation. The fit is robust to local differences (signal loss near the sinuses) and is not applied when it does not lower the difference to the reference or is implausibly large; `<run>_desc-pecorr.json` says what was found and whether it was applied. One correction per run: changes within a run are not followed. On that session (8 runs compared) it raised the run-to-run reliability of the task's r² maps in visual cortex by 0.016 (fine scale 0.020), as much as SPM's Unwarp, at no extra cost. `--no-pe-correction` (or `pe_correction: false` in the config) turns it off; it is off by itself with `--motion-correction spm_unwarp` and with an SBRef as the motion reference (`reference_method: sbref`: another contrast than the run means it is fitted to; `pe_correction: true` forces it).
- `--motion-correction spm_unwarp` runs SPM's Realign & Unwarp (MATLAB and SPM needed; `dofmricnap doctor` shows what it finds) on all runs as one series, realigned to dofmricnap's motion reference, with TOPUP's field as Unwarp's static field map. Unwarp models how the distortion changes with pitch and roll, volume by volume. The outputs have the same names, grid and head position as the FLIRT path's; SPM's own files go to `spm/`. SPM's mask zeroes, in every volume, the voxels some volume of the session does not cover (`write: {mask: 0}` in `spm_options` turns it off). It needs about twice the uncompressed size of all runs in free disk space while it runs (about 20 GB for 16 runs of 120x120x52x198; half of it in MATLAB's temporary folder while SPM estimates), and took about an hour for such a session.

To compare settings on your own task, preprocess the session into separate folders (`--deriv-dir`) and analyse each.

### Several field-map scans

A session can have a blip-reverse (field-map) scan at the start, in the middle and at the end. By default dofmricnap uses one of them, the one nearest the reference run, for the whole session; with `reference_run` next to the middle scan, every run is at most half a session from the measured field. Two commands use all of them.

**Do the scans measure different fields?**

```
dofmricnap fields --bids-dir ~/data/bids --subject 001 --session 01 --out ~/data/fields_001
```

This runs TOPUP on every scan (paired, as usual, with a reference image made from the run nearest to it), moves each field into the motion reference's head position with a rigid registration between the undistorted references, and compares every pair of fields as displacement along the phase-encode axis. Two parts of a difference are already handled and are removed first: a constant shift (a change of the scanner's frequency, which motion correction absorbs) and a linear stretch and shears along phase encode (which pe_correction fits). What is left, the local difference, is what only a field of its own can correct. It is reported as RMS and 95th percentile for the brain and its posterior, middle and anterior thirds (and an ROI with `--roi mask.nii.gz` on the motion reference's grid), next to two things that would make fields differ without a real change: TOPUP's own noise (each field is estimated twice more from independent halves of the data: two extra TOPUPs per scan; `--no-split-half` skips them) and a small error of the rigid registration between the groups (what 0.05 mm would add, from the fields' gradients; it matters only where the field is steep). `fields_report.txt` says how to read the numbers; `maps/` holds the displacement, difference, local-difference and split-half maps and each group's reference corrected into the session's position, for viewing. Nothing else is written.

**One field per scan.** `--sdc-fields nearest` (setting `sdc_fields: nearest`) makes a field group of every scan of the polarity opposite to the BOLD (with its same-polarity partner if it has one of its own: the same `B0FieldIdentifier`, or acquired next to it). Each run is assigned to the scan named by its sidecar's `B0FieldSource` (dofmricnap's ingest sets it to the nearest scan), else to the scans its `IntendedFor` lists, else to the scan nearest in time (the middles of the scans, from the sidecars' acquisition times, else from their series numbers; a tie goes to the earlier scan). For every group:

- its reference is made like the motion reference: for the reference run's group from the reference run itself, for the others from their run nearest in time to the scan (with series numbers only, on a tie the run after it); TOPUP pairs it with the scan, so the two should share a head position;
- the group's runs are registered to that reference (images that carry the same distortion), corrected with the group's field and its Jacobian, and moved by one rigid link, from the group's undistorted reference to the session's, into the session reference's head position;
- pe_correction fits each run relative to its group's reference.

Every volume still gets one combined warp and one interpolation, and the outputs have the same grid, head position and names. A session with one scan gives the same results as without the option, and the reference run's group is processed as the single field would be when its scan is the one the single field picks. `fields` and `preprocess --sdc-fields nearest` share their TOPUP runs through the cache. It cannot be combined with `spm_unwarp` (one static field for all runs), with the `fmap` setting, or with an SBRef reference. Whether it helps your task is best judged as for the other options: preprocess both ways into separate folders and compare.

The work folder (default `<bids-dir>_work`) holds Pydra's cache. A re-run reuses everything whose inputs did not change; changing dofmricnap's code or the FSL version starts a fresh cache folder. After a successful run the work folder can be deleted: the published files are independent of it.

### An mrTools session

```
dofmricnap mrtools --bids-dir ~/data/bids --subject 001 --session 01 --out ~/data/s001_mrtools
```

This reads the BIDS session and its derivatives (nothing in them changes) and writes a new folder, ready for `mrInit`:

```
Raw/TSeries/006_Run01_....nii      every corrected run, uncompressed (mrTools cannot read .nii.gz)
Raw/TSeries/006_Run01_....mat      its motionComp-style sidecar: evalstr, params, transforms, tseriesFileName
Anatomy/022_t1_mp2r_..._INV1.nii   the BIDS anat images
Anatomy/boldref_undistorted.nii    the motion reference: every run is aligned to it (use it as the inplane in mrAlign)
Etc/003_BlipReverse_....nii        the blip-reverse (field-map EPI) scans
Etc/dofmricnap_export.json         where every file came from
```

- Names follow mrTools sessions made from dcm2niix: the series number with 3 digits plus the series description, so mrInit lists the scans in acquisition order. `--names bids` keeps the BIDS names.
- The sidecars hold FLIRT's per-volume motion in motionComp's convention, so mrTools uses them like its own: the Plots menu's motion-correction plot, scanInfo, and GLM_v2's Apply MotionComp Transforms. `params.baseScan` is the scan holding the motion reference.
- `--etc FILE ...` copies more files into `Etc/`, e.g. the runs' stimfiles (mrInit then offers them for each scan).
- `--out` must be a new (or empty) folder outside the BIDS session and its derivatives. The folder is built as `<out>.partial-*` and renamed at the end, so a failed or interrupted export leaves nothing half-finished. Images are uncompressed, so the session takes about 0.6 GB per 198-volume run at 120x120x52.

Then, in MATLAB, `cd` to the new folder and run `mrInit` as usual.

## Outputs

```
<bids-dir>/sub-001/ses-01/{func,fmap,anat}/...           BIDS session (+ scans.tsv, conversion.tsv)
<bids-dir>/sourcedata/dcm2niix/sub-001/ses-01/...        every dcm2niix output, untouched
<bids-dir>/derivatives/dofmricnap/sub-001/ses-01/
    func/<run>_desc-preproc_bold.nii.gz                  corrected BOLD (+ .json provenance)
    func/<run>_desc-mean_bold.nii.gz                     its temporal mean
    func/<run>_desc-motion_timeseries.tsv                trans/rot, FD (Power), RMS (Jenkinson)
    func/<run>_desc-flirt_xfm/MAT_0000 ...               FLIRT matrices, volume -> reference
                                                         (desc-spm_xfm with spm_unwarp: SPM's)
    func/<run>_desc-pecorr_xfm.mat, _desc-pecorr.json    pe_correction's matrix F^-1 and report
    sub-001_ses-01_desc-distorted_boldref.nii.gz         the motion reference
    sub-001_ses-01_desc-undistorted_boldref.nii.gz       ... after distortion correction (QC)
    sub-001_ses-01_desc-topup_fieldmap.nii.gz            TOPUP's field (Hz) on the reference grid
    sub-001_ses-01_desc-sdc_jacobian.nii.gz              its Jacobian (applied by default)
    xfm/  premat, postmat, the TOPUP warp used, the session's distortion warp
    topup/  TOPUP's inputs, outputs and log
    sub-001_ses-01_desc-plan.json                        every choice the pipeline made
```

With `--sdc-fields nearest` and more than one field-map scan, each field group adds its files under `fmapid-<label>` (the scan's `B0FieldIdentifier`): `*_fmapid-<label>_desc-distorted_boldref.nii.gz` (the group's reference), `..._desc-undistorted_boldref.nii.gz` (corrected into the session reference's position, for QC), `..._desc-topup_fieldmap.nii.gz` and `..._desc-sdc_jacobian.nii.gz` (on the session's grid), `xfm/*_fmapid-<label>_desc-{premat,postmat,link}_xfm.mat` and `..._desc-topupk_warp.nii.gz`, `topup/fmapid-<label>/`, and `*_desc-fieldgroups.json` (each group's scans, runs and head pose). Each run's `desc-preproc_bold.json` names its group (`FieldGroup`); its FLIRT matrices go to the group's reference, and its motion table includes the group's link, so it is relative to the session reference like every run's.

Volume *i*'s single transformation is `convertwarp --premat=P_i --warp1=W --postmat=Q`, with:

- `P_i = premat · MAT_i` (FSL's convention: the motion matrix is applied first), or `premat · F^-1 · MAT_i` with pe_correction (F^-1 = `desc-pecorr_xfm.mat`);
- `Q = postmat`;
- `W = xfm/*_desc-topupk_warp.nii.gz`;
- with field groups, the premat, postmat (which includes the group's link) and warp of the run's group (`xfm/*_fmapid-<label>_desc-...`).

So every output volume can be reproduced from the published files. With the Jacobian modulation (the default), the result is then multiplied by `*_desc-sdc_jacobian.nii.gz` (the run's group's, with field groups; with pe_correction also by det F, the run's constant volume change). With spm_unwarp the outputs are SPM's (its `mats_final.txt` and `unwarp_ds.mat` in `spm/`), multiplied by the same Jacobian.

## Tests

```
python -m pytest -m "not fsl"
```
Unit tests plus Pydra smoke tests that use stand-in FSL tools (seconds). The tests that read the exported mrTools MAT-files back use the MAT reader of [mrPyTools](https://github.com/elimerriam/mrPyTools) and are skipped unless mrPyTools is checked out next to this repository or `MRPYTOOLS_SRC` points to its `src` folder.

```
python -m pytest -m fsl -s
```
Real FSL on synthetic data with known head motion and distortion (minutes). It reports how well motion and distortion are recovered, for both TOPUP schemes, in `validation/out/fsl_synthetic_*.json`.

The mrTools export is also checked with MATLAB and mrTools itself: the first command above writes a small synthetic session to `validation/out/mrtools_check`, and in MATLAB (mrTools on the path, best without mrLoadRet open), from the repository folder

```
cd validation
mrtools_export_check
```

runs mrTools' readers, `warpAffine3` with the exported transforms, and `mrInit`/`viewGet`/`scanInfo` on a temporary copy, and writes `validation/out/mrtools_export_check.txt`.

```
python -m pytest -m spm -s
```
Real MATLAB + SPM Realign & Unwarp on synthetic data (minutes; these tests run only when `-m` names `spm`): TOPUP's field must be applied with the right sign and unit, SPM's matrices must be the true motion, and a field that changes with head pitch must be followed (`validation/out/spm_synthetic.json`, `spm_turning_field.json`). `python -m pytest -m fsl -s` includes the pe_correction check (`validation/out/fsl_pecorr.json`) and the field groups on a session whose field changes with head pitch between two blip-reverse scans: `fields` must find the change above TOPUP's noise, and `--sdc-fields nearest` must correct the runs near the second scan better than one field does (`validation/out/fsl_fieldmaps.json`).

## Limits

- One TOPUP field per session by default, estimated from the reverse-PE scan nearest the reference run; `--sdc-fields nearest` uses one per scan, each moved rigidly with the head of its group's runs.
- All runs must be phase-encoded like the reference run.
- Only the first echo of multi-echo data is processed.
- TOPUP's field moves rigidly with the head; its change with head orientation is corrected by pe_correction (default: one affine change along phase encode per run), by field groups (one measured field per scan) or by spm_unwarp (SPM's model, volume by volume). Local changes near the sinuses between scans and the change in intensity are not corrected.
- TOPUP assumes one field in all its inputs: a field-map scan and the reference image it is paired with should share a head position (with field groups, the run nearest the scan).
- spm_unwarp needs phase encoding along the image's second axis and every run stored like the reference run.

## License

dofmricnap is in the public domain: see [LICENSE](LICENSE).
