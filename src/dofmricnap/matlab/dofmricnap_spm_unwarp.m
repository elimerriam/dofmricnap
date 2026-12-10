function dofmricnap_spm_unwarp(cfgfile)
% dofmricnap_spm_unwarp  SPM Realign & Unwarp for dofmricnap (motion_correction: spm_unwarp).
%
%   dofmricnap_spm_unwarp(cfgfile) reads a JSON config written by dofmricnap (spm.py):
%     spm_dir    SPM folder (SPM12, SPM25/26)
%     reference  the motion reference (3-D .nii): the FIRST image, so with rtm = 0 every
%                volume is registered to it, and every output lies on its grid
%     runs       array of: file (4-D .nii), n (volumes)
%     vdm        voxel displacement map from TOPUP's field ('' without distortion correction),
%                on the reference's grid, in voxels along the second image axis
%     out_dir    where the text outputs go
%     realign    quality, fwhm, sep, rtm, interp, wrap
%     unwarp     basfcn, regorder, lambda, fot, sot, fwhm, rem, noi, expround
%     write      interp, wrap, mask (jm is always 0: dofmricnap applies TOPUP's Jacobian)
%   All runs form ONE series for Unwarp, so its derivative fields come from the whole range
%   of head positions across runs (spm_run_realignunwarp would estimate them per run).
%   This follows spm_run_realignunwarp: spm_realign, spm_uw_estimate, spm_uw_apply.
%   With a VDM, the expansion point is moved to the reference (image 1) after estimation:
%   TOPUP measured the field with the head there, so the reference must be unwarped by the
%   VDM itself (expround only chooses the point the derivative fields are estimated about).
%
%   Writes: u<file> for every input (one resampling: realignment + unwarping + static field),
%   mats_before.txt, mats_realigned.txt and mats_final.txt (each image's voxel-to-world matrix
%   before realignment, after it, and after Unwarp's re-estimation of movement -- the one
%   spm_uw_apply uses; 16 numbers per row, row-major), unwarp_ds.mat (Unwarp's model) and
%   spm_realign's rp_<reference>.txt.

cfg = jsondecode(fileread(cfgfile));
addpath(cfg.spm_dir);
spm('defaults', 'fmri');
spm_get_defaults('cmdline', true);

runs = cfg.runs;
if iscell(runs), runs = [runs{:}]; end
n = 1 + sum([runs.n]);
P = cell(n, 1);
P{1} = [cfg.reference ',1'];
k = 1;
for r = 1:numel(runs)
  for i = 1:runs(r).n
    k = k + 1;
    P{k} = sprintf('%s,%d', runs(r).file, i);
  end
end
P = char(P);
writemats(fullfile(cfg.out_dir, 'mats_before.txt'), spm_vol(P));

% realignment (estimate only): the new orientations go into the images' headers
% (a .mat file beside each 4-D file)
rf = cfg.realign;
eflags = struct('quality', rf.quality, 'fwhm', rf.fwhm, 'sep', rf.sep, 'rtm', rf.rtm, ...
                'interp', rf.interp, 'wrap', reshape(rf.wrap, 1, []), 'PW', '', 'graphics', 0);
spm_realign(P, eflags);
V = spm_vol(P);
writemats(fullfile(cfg.out_dir, 'mats_realigned.txt'), V);

% Unwarp: one series; the static field (VDM) is in the reference's space
uf = cfg.unwarp;
uweflags = struct('order', reshape(uf.basfcn, 1, []), 'regorder', uf.regorder, ...
                  'lambda', uf.lambda, 'fot', reshape(uf.fot, 1, []), ...
                  'sot', sotmat(uf.sot), 'fwhm', uf.fwhm, 'rem', uf.rem, 'noi', uf.noi, ...
                  'exp_round', uf.expround, 'M', V(1).mat);
if isempty(cfg.vdm)
  uweflags.sfP = [];
else
  uweflags.sfP = spm_vol(cfg.vdm);
end
ds = spm_uw_estimate(P, uweflags);
writemats(fullfile(cfg.out_dir, 'mats_final.txt'), ds.P);
if isfield(ds, 'sfP') && ~isempty(ds.sfP)
  % spm_uw_get_image_def: deformation = sfield + sum_i (p_i - p0_i) * d_i; p of image 1 is 0
  ds.p0(:) = 0;
end
save(fullfile(cfg.out_dir, 'unwarp_ds.mat'), 'ds');

% one resampling of every image: realignment + unwarping (+ the static field). spm_uw_apply
% needs its mask/mean pass to set up the voxel grid, so without a mask the mean is computed
% (and deleted by dofmricnap).
wf = cfg.write;
uwrflags = struct('interp', wf.interp, 'wrap', reshape(wf.wrap, 1, []), 'mask', wf.mask, ...
                  'which', 2, 'mean', double(~wf.mask), 'prefix', 'u', 'jm', 0);
spm_uw_apply(ds, uwrflags);
fprintf('(dofmricnap_spm_unwarp) %d images realigned, unwarped and written\n', n);
end

function writemats(fname, V)
fid = fopen(fname, 'w');
for i = 1:numel(V)
  fprintf(fid, '%.15g ', reshape(V(i).mat', 1, 16));
  fprintf(fid, '\n');
end
fclose(fid);
end

function m = sotmat(sot)
% second-order effects as spm_run_realignunwarp builds them: every pair (i <= j)
m = [];
sot = reshape(sot, 1, []);
for i = 1:numel(sot)
  for j = i:numel(sot)
    m(end + 1, :) = [sot(i) sot(j)]; %#ok<AGROW>
  end
end
end
