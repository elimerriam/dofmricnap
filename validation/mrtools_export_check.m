function ok = mrtools_export_check(checkDir)
% mrtools_export_check.m -- checks 'dofmricnap mrtools' with MATLAB and mrTools itself.
%
%   cd ~/proj/dofmricnap/validation
%   mrtools_export_check
%
% Needs mrTools on the MATLAB path and the synthetic session that the Python tests write
% (python -m pytest -m "not fsl" writes validation/out/mrtools_check). On that session:
%   - mrTools' own file listing (mlrImageGetAllFilenames, as mrInit uses it) gives the scans
%     in the order of params.tseriesfiles, so params.baseScan points at the right scan;
%   - each sidecar is found the way viewGet 'transforms'/'params' look for it, loads, and has
%     motionComp's variables with what dispmotioncorrect, scanInfo and GLM_v2's
%     applyMotionCompTransform read; eval(evalstr) does nothing;
%   - cbiReadNifti reads every image (uncompressed, the header's size, finite values) and
%     mrInit's frame period comes out of the header;
%   - warpAffine3(volume, transforms{i}, NaN, 0, 'linear') -- mrTools' own resampling, as in
%     motionComp -- puts each acquired volume on the reference: the data are an intensity
%     ramp, which trilinear interpolation reproduces exactly, so any convention error shows
%     in full; the result must equal the Python emulation (python_warped_runNN.nii);
%   - on a temporary COPY of the session: mrInit (default parameters, no dialogs), then
%     viewGet 'transforms'/'params'/'framePeriod' and scanInfo. Skipped while an mrLoadRet
%     session is open in this MATLAB (global MLR set), so it never touches your sessions.
% Writes validation/out/mrtools_export_check.txt. Writes nothing else outside tempdir.

here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(checkDir)
  checkDir = fullfile(here, 'out', 'mrtools_check');
end
reportFile = fullfile(here, 'out', 'mrtools_export_check.txt');
R = struct('name', {}, 'verdict', {}, 'detail', {});

% mrTools functions this check uses
need = {'cbiReadNifti', 'cbiReadNiftiHeader', 'warpAffine3', 'mlrImageGetAllFilenames', ...
        'mrInit', 'newView', 'viewGet', 'scanInfo', 'deleteView'};
missing = need(cellfun(@(f) ~any(exist(f) == [2 3]), need)); %#ok<EXIST>
R = add(R, 'mrTools on the MATLAB path', isempty(missing), ...
        sprintf('missing: %s', strjoin(missing, ', ')));
if ~isempty(missing) || ~exist(fullfile(checkDir, 'session'), 'dir')
  if ~exist(fullfile(checkDir, 'session'), 'dir')
    R = add(R, 'check data present', false, sprintf(['%s/session does not exist: run ' ...
            'python -m pytest -m "not fsl" in ~/proj/dofmricnap first'], checkDir));
  end
  ok = finish(R, reportFile);
  return
end

tsDir = fullfile(checkDir, 'session', 'Raw', 'TSeries');
names = {};
try
  names = mlrImageGetAllFilenames(tsDir, 'mustNotHaveDotInFilename=1');   % mrInit's listing
  names = names(:)';
  R = add(R, 'mrInit''s listing finds the two scans', numel(names) == 2, strjoin(names, ', '));
catch err
  R = adderr(R, 'mlrImageGetAllFilenames', err);
end
[base, good, detail] = readImage(fullfile(checkDir, 'base.nii'));
R = add(R, 'cbiReadNifti base.nii', good, detail);
range = max(base(:)) - min(base(:));
interpMethods = {'nearest', 'linear', 'cubic', 'spline'};
sliceTimeStrings = {'beginning of TR', 'middle of TR', 'end of TR'};
sidecars = cell(1, numel(names));

for iScan = 1:numel(names)
  name = names{iScan};
  file = fullfile(tsDir, name);
  % --- the sidecar, found as viewGet 'transforms' finds it (viewGet.m, case 'transforms')
  try
    [tSeriesPath, tSeriesName] = fileparts(file);
    s = load(fullfile(tSeriesPath, sprintf('%s.mat', tSeriesName)));
    sidecars{iScan} = s;
    hdr = cbiReadNiftiHeader(file);
    nFrames = hdr.dim(5);
    good = all(isfield(s, {'evalstr', 'params', 'transforms', 'tseriesFileName'})) && ...
           ischar(s.evalstr) && isstruct(s.params) && iscell(s.transforms) && ...
           isequal(size(s.transforms), [1 nFrames]) && strcmp(s.tseriesFileName, name);
    R = add(R, sprintf('%s: sidecar variables', name), good, ...
            sprintf('%d transforms for %d frames', numel(s.transforms), nFrames));
    shapes = cellfun(@(t) isa(t, 'double') && isequal(size(t), [4 4]) && ...
                     isequal(t(4, :), [0 0 0 1]), s.transforms);
    R = add(R, sprintf('%s: transforms are 4x4 doubles', name), all(shapes), ...
            sprintf('%d of %d', sum(shapes), numel(shapes)));
    % what applyMotionCompTransform reads, and the rest of motionComp's params
    p = s.params;
    fields = {'baseFrame', 'baseScan', 'crop', 'descriptions', 'driftCorrection', ...
              'gradIntensityCorrection', 'groupName', 'interpMethod', 'motionCompGroupName', ...
              'niters', 'robust', 'sliceTimeCorrection', 'sliceTimeString', 'targetScans', ...
              'tseriesfiles', 'tSmooth'};
    R = add(R, sprintf('%s: params has motionComp''s fields', name), all(isfield(p, fields)), ...
            strjoin(fields(~isfield(p, fields)), ', '));
    good = isscalar(p.baseScan) && any(p.baseScan == 1:numel(names)) && ...
           any(strcmp(p.interpMethod, interpMethods)) && p.sliceTimeCorrection == 0 && ...
           any(strcmp(p.sliceTimeString, sliceTimeStrings)) && ...
           any(strcmp(p.baseFrame, {'first', 'last', 'mean'})) && ...
           isequal(p.tseriesfiles(:), names(:)) && isequal(p.targetScans, 1:numel(names));
    R = add(R, sprintf('%s: params values (tseriesfiles in mrInit''s order)', name), good, ...
            sprintf('baseScan %g, interpMethod %s, tseriesfiles %s', p.baseScan, ...
            p.interpMethod, strjoin(p.tseriesfiles, ' ')));
    % scanInfo's listing of the params (scanInfo.m: numeric and string fields)
    listed = {};
    f = fieldnames(p);
    for i = 1:numel(f)
      if isnumeric(p.(f{i})), listed{end+1} = [f{i} '=' num2str(p.(f{i}))]; %#ok<AGROW>
      elseif ischar(p.(f{i})), listed{end+1} = [f{i} '=' p.(f{i})]; end %#ok<AGROW>
    end
    R = add(R, sprintf('%s: scanInfo can list the params', name), numel(listed) >= 15, ...
            sprintf('%d fields listed', numel(listed)));
    R = add(R, sprintf('%s: eval(evalstr) does nothing', name), evalIsHarmless(s.evalstr), s.evalstr);
    % mrInit's frame period (mrInit.m: time unit 8 = seconds -> pixdim(5))
    good = bitand(hdr.xyzt_units, hex2dec('38')) == 8 && abs(hdr.pixdim(5) - 1.5) < 1e-6;
    R = add(R, sprintf('%s: frame period for mrInit', name), good, ...
            sprintf('xyzt_units %d, pixdim(5) %g', hdr.xyzt_units, hdr.pixdim(5)));
    % the data (the synthetic correction is perfect: every frame is the reference)
    [d, good, detail] = readImage(file);
    if good
      e = max(max(abs(reshape(d, [], nFrames) - base(:)))) / range;
      good = e < 1e-6;
      detail = sprintf('%s, max |frame - base| / range %.2g', detail, e);
    end
    R = add(R, sprintf('%s: cbiReadNifti reads the time series', name), good, detail);
  catch err
    R = adderr(R, sprintf('%s: sidecar and data', name), err);
  end
end

% --- the base scan holds the reference volume (its transform is the identity)
try
  b = sidecars{1}.params.baseScan;
  dev = cellfun(@(m) max(max(abs(m - eye(4)))), sidecars{b}.transforms);
  R = add(R, 'base scan holds the reference volume (one transform = identity)', ...
          min(dev) < 1e-9, sprintf('scan %d, min |T - I| %.2g', b, min(dev)));
catch err
  R = adderr(R, 'base scan', err);
end

% --- mrTools' warpAffine3 with the transforms puts every volume on the reference
for iScan = 1:numel(names)
  run = sprintf('run%02d', iScan);
  try
    [moved, good1] = readImage(fullfile(checkDir, sprintf('moved_%s.nii', run)));
    [pyw, good2] = readImage(fullfile(checkDir, sprintf('python_warped_%s.nii', run)), true);
    if ~(good1 && good2), error('could not read moved_%s.nii / python_warped_%s.nii', run, run); end
    t = sidecars{iScan}.transforms;
    worst = 0; worstPy = 0; nanDiff = 0; coverage = 1; moving = 0;
    for k = 1:numel(t)
      w = warpAffine3(moved(:, :, :, k), t{k}, NaN, 0, 'linear');
      v = ~isnan(w);
      coverage = min(coverage, mean(v(:)));
      worst = max(worst, max(abs(w(v) - base(v))) / range);
      pk = pyw(:, :, :, k);
      both = v & ~isnan(pk);
      worstPy = max(worstPy, max(abs(w(both) - pk(both))) / range);
      nanDiff = max(nanDiff, mean(xor(v(:), ~isnan(pk(:)))));
      moving = max(moving, max(max(max(abs(moved(:, :, :, k) - base)))) / range);
    end
    R = add(R, sprintf('%s: warpAffine3 undoes the motion', names{iScan}), ...
            worst < 1e-5 && coverage > 0.6 && moving > 1e-3, sprintf( ...
            ['max |warped - reference| / range %.2g (before: up to %.2g); ' ...
             'min coverage %.2f'], worst, moving, coverage));
    R = add(R, sprintf('%s: warpAffine3 = the Python emulation', names{iScan}), ...
            worstPy < 1e-5 && nanDiff < 0.005, sprintf( ...
            'max |MATLAB - Python| / range %.2g; voxels NaN in one only: %.2g %%', ...
            worstPy, 100 * nanDiff));
  catch err
    R = adderr(R, sprintf('%s: warpAffine3', names{iScan}), err);
  end
end

% --- the other images
others = [dir(fullfile(checkDir, 'session', 'Anatomy', '*.nii')); ...
          dir(fullfile(checkDir, 'session', 'Etc', '*.nii'))];
R = add(R, 'Anatomy and Etc images present', numel(others) == 4, strjoin({others.name}, ', '));
for i = 1:numel(others)
  [d, good, detail] = readImage(fullfile(others(i).folder, others(i).name));
  if good && strcmp(others(i).name, 'boldref_undistorted.nii')
    e = max(abs(d(:) - base(:))) / range;
    good = e < 1e-6;
    detail = sprintf('%s, max |image - base| / range %.2g', detail, e);
  end
  R = add(R, sprintf('cbiReadNifti %s', others(i).name), good, detail);
end

% --- mrInit, then viewGet and scanInfo, on a temporary copy of the session
R = mrInitOnACopy(R, fullfile(checkDir, 'session'), names, sidecars);
ok = finish(R, reportFile);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function R = mrInitOnACopy(R, sessionDir, names, sidecars)
global MLR
part = 'mrInit + viewGet + scanInfo on a copy of the session';
if ~isempty(MLR)
  R = add(R, part, true, ['an mrLoadRet session is open in this MATLAB (global MLR is set): ' ...
          'quit mrLoadRet, or use a fresh MATLAB, to include this part'], 'SKIP');
  return
end
copyDir = tempname;
standin = tempname;
back = pwd;
try
  copyfile(sessionDir, copyDir);
  % mrErrorDlg stops in the debugger: make it an error this check can catch and report
  mkdir(standin);
  fid = fopen(fullfile(standin, 'mrErrorDlg.m'), 'w');
  fprintf(fid, ['function mrErrorDlg(varargin)\n' ...
                'error(''mrtools_export_check:mrErrorDlg'', ''%%s'', sprintf(varargin{:}));\n']);
  fclose(fid);
  addpath(standin, '-begin');
  cd(copyDir);
  [sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
  R = add(R, 'mrInit lists the scans in params.tseriesfiles'' order', ...
          isequal(gp.name(:), sidecars{1}.params.tseriesfiles(:)), strjoin(gp.name, ', '));
  mrInit(sp, gp, 'makeReadme=0');
  v = newView;
  for iScan = 1:numel(names)
    t = viewGet(v, 'transforms', iScan, 'Raw');
    p = viewGet(v, 'params', iScan, 'Raw');
    fp = viewGet(v, 'framePeriod', iScan, 'Raw');
    f = viewGet(v, 'tseriesFile', iScan, 'Raw');
    info = scanInfo(iScan, 'Raw');
    good = isequal(t, sidecars{iScan}.transforms) && isequal(p.params, sidecars{iScan}.params) ...
           && abs(fp - 1.5) < 1e-6 && strcmp(f, names{iScan}) && ...
           isfield(info, 'motionReference') && isfield(info, 'interpMethod');
    R = add(R, sprintf('%s: viewGet transforms/params/framePeriod and scanInfo', names{iScan}), ...
            good, sprintf('framePeriod %g, file %s, %d transforms', fp, f, numel(t)));
  end
  deleteView(v);
catch err
  R = adderr(R, part, err);
end
cd(back);
clear global MLR                    % empty when this part started
if exist(standin, 'dir'), rmpath(standin); rmdir(standin, 's'); end
if exist(copyDir, 'dir'), rmdir(copyDir, 's'); end

function [d, good, detail] = readImage(f, allowNaN)
% cbiReadNifti returns [] (no error) for a missing or short file: check the size too
if nargin < 2, allowNaN = false; end
d = []; good = false;
try
  hdr = cbiReadNiftiHeader(f);
  d = cbiReadNifti(f);
  want = reshape(double(hdr.dim(2:1 + hdr.dim(1))), 1, []);
  finite = all(isfinite(d(:))) || (allowNaN && ~any(isinf(d(:))));
  good = ~isempty(d) && isequal(size(d), want) && finite;
  detail = sprintf('size %s (header %s)', mat2str(size(d)), mat2str(want));
catch err
  detail = sprintf('ERROR %s', err.message);
end

function harmless = evalIsHarmless(evalstr)
before = who;
eval(evalstr);
harmless = isequal(sort(who), sort([before; {'before'}]));

function R = add(R, name, pass, detail, verdict)
if nargin < 5
  verdict = 'FAIL';
  if pass, verdict = 'PASS'; end
end
R(end + 1) = struct('name', name, 'verdict', verdict, 'detail', detail);

function R = adderr(R, name, err)
where = '';
if ~isempty(err.stack)
  where = sprintf(' (%s line %d)', err.stack(1).name, err.stack(1).line);
end
R = add(R, name, false, sprintf('ERROR %s: %s%s', err.identifier, err.message, where));

function ok = finish(R, reportFile)
lines = cell(numel(R) + 3, 1);
lines{1} = sprintf('dofmricnap mrtools: MATLAB/mrTools check, %s, MATLAB %s', ...
                   datestr(now, 'yyyy-mm-dd HH:MM:SS'), version);
for i = 1:numel(R)
  lines{i + 1} = sprintf('%s  %s: %s', R(i).verdict, R(i).name, R(i).detail);
end
failed = sum(strcmp({R.verdict}, 'FAIL'));
skipped = sum(strcmp({R.verdict}, 'SKIP'));
ok = failed == 0;
lines{end - 1} = '';
lines{end} = sprintf('%d checks, %d failed, %d skipped', numel(R), failed, skipped);
fprintf('%s\n', lines{:});
if ~exist(fileparts(reportFile), 'dir'), mkdir(fileparts(reportFile)); end
fid = fopen(reportFile, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);
fprintf('(written to %s)\n', reportFile);
