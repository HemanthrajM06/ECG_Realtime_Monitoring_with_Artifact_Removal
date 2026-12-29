%% Step 2 - Does a recording of one activity resemble recordings of other activities? (outlier screening)
% Every recording is reduced to two fingerprints:
%   (a) median-beat template  (R-peak aligned, 0.5-40 Hz, polarity fixed)  -> morphology
%   (b) log power spectrum on a log-frequency grid (50 Hz notched)           -> frequency content
% A recording-by-recording correlation matrix is built for each fingerprint (max over +-40 ms lag
% for the template) and combined. Then, per activity:
%   - mean correlation with the other recordings of the SAME activity -> robust z-score (median/MAD)
%   - mean correlation with each OTHER activity                       -> confusion-style 4x4 table
% A recording is flagged as an outlier when its z-score inside its own activity is below -zThr.
% "Looks more like another activity" is reported but NOT removed by default, because
% normal and walking are expected to overlap (see dropConfusable).
% Saves step2_outliers.mat and step2_outliers.csv next to this script with relative recording paths.
% Steps 3-5 use the 'keep' flag to select recordings for analysis.
% Needs: Signal Processing Toolbox. No Statistics Toolbox needed.
clear; clc; close all;

%% ---- Settings ----
dataDir    = fileparts(mfilename('fullpath'));      % activity folders are beside this script
actNames   = {'normal', 'deep_breathing', 'hand_movement', 'walking'};
forceCh    = {'', 'CH1', '', ''};                  % same as step 1 (empty = automatic)
fsT        = 500;                                  % all recordings are resampled to this (step 1 found 500 and 2000 Hz)
bpBand     = [0.5 40];                             % band used for the beat template
nbSec      = 0.25;  naSec = 0.45;                  % template window before / after the R peak
maxLagSec  = 0.04;                                 % template correlation is the best over +-this lag
lineHz     = 50;                                   % mains notch before the spectrum is taken
nFreq      = 120;  fRange = [0.2 100];             % log-spaced spectrum bins
wTemplate  = 0.5;                                  % weight of template vs spectrum similarity (0..1)
zThr       = 3;                                    % robust z below -zThr = outlier
dropConfusable = false;                            % true: also drop recordings closer to another activity
confMargin = 0.05;                                 % ... by at least this much correlation
minBeats   = 8;

%% 1. Find recordings
R  = listRecordings(dataDir);
nR = numel(R);
if nR == 0, error('No recordings found in %s', dataDir); end
fprintf('Found %d recordings:', nR);
for a = 1:4, fprintf('  %s %d', actNames{a}, sum([R.act] == a)); end
fprintf('\n');

%% 2. Fingerprint every recording
nb = round(nbSec * fsT);  na = round(naSec * fsT);
L  = nb + na + 1;
Tm   = nan(nR, L);                 % unit-norm median beats
Sp   = nan(nR, nFreq);             % log10 spectrum
selfC = nan(nR, 1);                % how well single beats match the recording's own median beat
nBeat = nan(nR, 1);  hr = nan(nR, 1);
act  = zeros(nR, 1);  paths = cell(nR, 1);  ok = false(nR, 1);  why = repmat({''}, nR, 1);
tFeat = nan(nR, 1);
edges = logspace(log10(fRange(1)), log10(fRange(2)), nFreq + 1);

for i = 1:nR
    act(i) = R(i).act;  paths{i} = R(i).path;
    t0 = tic;
    try
        [X, chNames, fs] = loadChannels(fullfile(dataDir, R(i).path));
        x = pickChannel(X, chNames, fs, forceCh{R(i).act});
        if fs ~= fsT, x = resample(x, fsT, fs); end
        x = detrend(x(:));

        rpk = detectR(x, fsT);
        if numel(rpk) < minBeats, error('only %d beats found', numel(rpk)); end
        xb = zpf(x, 'bandpass', 2, bpBand / (fsT/2));
        [Tm(i, :), selfC(i)] = medianBeat(xb, rpk, fsT, nb, na);

        [f, P] = psdFFT(notchF(x, fsT, lineHz), fsT);
        s = nan(1, nFreq);
        for k = 1:nFreq
            m = f >= edges(k) & f < edges(k + 1);
            if any(m), s(k) = mean(P(m)); end
        end
        s = fillmissing(log10(s), 'nearest');
        Sp(i, :) = s;

        nBeat(i) = numel(rpk);
        hr(i)    = 60 * (numel(rpk) - 1) / ((rpk(end) - rpk(1)) / fsT);
        ok(i)    = all(isfinite(Tm(i, :))) && all(isfinite(s));
        if ~ok(i), why{i} = 'non-finite fingerprint'; end
    catch ME
        why{i} = ME.message;
        warning('Skipped %s: %s', R(i).path, ME.message);
    end
    tFeat(i) = toc(t0);
end
fprintf('Fingerprinted %d of %d recordings. Per-recording feature time: median %.0f ms, 95th pct %.0f ms\n', ...
        nnz(ok), nR, 1000 * median(tFeat(ok)), 1000 * pctl(tFeat(ok), 95));

%% 3. Pairwise correlation matrices
v  = find(ok);
n  = numel(v);
av = act(v);
T  = Tm(v, :);
Z  = Sp(v, :);
Z  = (Z - mean(Z, 2)) ./ std(Z, 0, 2);

t1 = tic;
Cs = (Z * Z') / (nFreq - 1);                       % spectral-shape correlation (Pearson)
maxLag = round(maxLagSec * fsT);
Ct = -inf(n);                                      % template correlation: best over small lags
for lag = -maxLag:maxLag
    Ct = max(Ct, T * circshift(T, lag, 2)');
end
Ct = max(Ct, Ct');
C  = wTemplate * Ct + (1 - wTemplate) * Cs;
C(1:n+1:end) = NaN;                                % ignore self-correlation
tPair = toc(t1);
fprintf('Pairwise correlation of %d x %d recordings took %.2f s\n', n, n, tPair);

%% 4. Per-activity statistics and outlier rule
Ct0 = Ct;  Ct0(1:n+1:end) = NaN;                   % drop the diagonal (self = 1) so own-activity means are not inflated
Cs0 = Cs;  Cs0(1:n+1:end) = NaN;
Wn  = nan(n, 4);                                   % mean correlation of recording i with each activity
WnT = nan(n, 4);  WnS = nan(n, 4);
for a = 1:4
    cols = av == a;
    Wn(:, a)  = mean(C(:, cols),   2, 'omitnan');
    WnT(:, a) = mean(Ct0(:, cols), 2, 'omitnan');
    WnS(:, a) = mean(Cs0(:, cols), 2, 'omitnan');
end

own  = nan(n, 1);  zW = nan(n, 1);  zT = nan(n, 1);  zS = nan(n, 1);
for a = 1:4
    s = find(av == a);
    if numel(s) < 5, continue; end
    own(s) = Wn(sub2ind(size(Wn), s, a * ones(size(s))));
    ownT   = WnT(sub2ind(size(WnT), s, a * ones(size(s))));
    ownS   = WnS(sub2ind(size(WnS), s, a * ones(size(s))));
    zW(s) = robustZ(own(s));
    zT(s) = robustZ(ownT);
    zS(s) = robustZ(ownS);
end
other = Wn;
other(sub2ind(size(Wn), (1:n)', av)) = -Inf;
[bestOther, bestAct] = max(other, [], 2);
confusable = bestOther > own + confMargin;

lowSim  = zW < -zThr;
outl    = lowSim | (dropConfusable & confusable);
keepV   = ~outl;

keep = true(nR, 1);  keep(~ok) = false;            % unusable files are not kept either
keep(v) = keepV;
flagWhy = repmat({''}, nR, 1);
for q = 1:n
    i = v(q);
    r = {};
    if lowSim(q), r{end + 1} = 'low similarity inside own activity'; end %#ok<AGROW>
    if confusable(q), r{end + 1} = ['closer to ' actNames{bestAct(q)}]; end %#ok<AGROW>
    flagWhy{i} = strjoin(r, '; ');
end
for i = find(~ok)', flagWhy{i} = ['unusable: ' why{i}]; end

%% 5. Report
fprintf('\nMEAN CORRELATION between activities (rows = recordings of, columns = compared with; subject means)\n');
fprintf('%-15s | %9s %9s %9s %9s | %s\n', '', 'normal', 'deep', 'hand', 'walking', 'n');
M = nan(4);
for a = 1:4
    s = av == a;
    if any(s), M(a, :) = mean(Wn(s, :), 1, 'omitnan'); end
    fprintf('%-15s | %9.3f %9.3f %9.3f %9.3f | %d\n', actNames{a}, M(a, :), nnz(s));
end
fprintf('(diagonal = within-activity similarity; the larger the gap to the off-diagonal, the more separable the activity)\n');

fprintf('\nBREAKDOWN by fingerprint (mean within-activity correlation / mean to the other activities)\n');
fprintf('%-15s | %-17s | %-17s\n', 'activity', 'template', 'spectrum');
for a = 1:4
    s = av == a;
    if ~any(s), continue; end
    wt = mean(WnT(s, a), 'omitnan');  ws = mean(WnS(s, a), 'omitnan');
    oa = setdiff(1:4, a);
    ot = mean(mean(WnT(s, oa), 2, 'omitnan'), 'omitnan');
    os = mean(mean(WnS(s, oa), 2, 'omitnan'), 'omitnan');
    fprintf('%-15s | %6.3f / %-8.3f | %6.3f / %-8.3f\n', actNames{a}, wt, ot, ws, os);
end

fprintf('\nOUTLIER SCREENING (rule: robust z of within-activity similarity < -%g%s)\n', zThr, ...
        tern(dropConfusable, ' OR closer to another activity', ''));
fprintf('%-15s %4s | %8s | %10s | %12s | %s\n', 'activity', 'n', 'removed', 'removed %', 'closer to other', 'median self-consistency of beats');
for a = 1:4
    s = av == a;
    if ~any(s), continue; end
    fprintf('%-15s %4d | %8d | %9.1f%% | %12d | %.2f\n', actNames{a}, nnz(s), nnz(outl(s)), ...
            100 * mean(outl(s)), nnz(confusable(s)), median(selfC(v(s)), 'omitnan'));
end
fprintf('Unusable files (no beats / unreadable): %d\n', nnz(~ok));

fl = find(outl);
if ~isempty(fl)
    fprintf('\nFLAGGED RECORDINGS (most dissimilar first)\n');
    [~, o] = sort(zW(fl));
    fl = fl(o);
    fprintf('%-15s %7s %7s %7s %6s %6s | %s\n', 'activity', 'z', 'zTempl', 'zSpec', 'bpm', 'self', 'file');
    for q = fl'
        i = v(q);
        fprintf('%-15s %7.2f %7.2f %7.2f %6.0f %6.2f | %s\n', actNames{av(q)}, zW(q), zT(q), zS(q), hr(i), selfC(i), paths{i});
    end
end

%% 6. Plots
[~, ord] = sort(av);
cols4 = lines(4);

figure('Name', 'Step 2 - correlation between recordings', 'Color', 'w', 'Position', [40 40 1250 700]);
subplot(2, 3, 1);
Cp = C(ord, ord);  Cp(isnan(Cp)) = 1;
imagesc(Cp, [-0.2 1]); colorbar; axis square; hold on;
b = find(diff(av(ord)) ~= 0) + 0.5;
for k = b(:)', plot([k k], [0.5 n + 0.5], 'w', 'LineWidth', 1.2); plot([0.5 n + 0.5], [k k], 'w', 'LineWidth', 1.2); end
bnd  = [0; find(diff(av(ord)) ~= 0); n];
mids = (bnd(1:end-1) + bnd(2:end)) / 2;
title('Combined correlation (sorted by activity)');
set(gca, 'XTick', mids, 'XTickLabel', actNames(unique(av(ord), 'stable')), 'YTick', mids, ...
    'YTickLabel', actNames(unique(av(ord), 'stable')), 'TickLabelInterpreter', 'none');

subplot(2, 3, 2);
imagesc(M, [min(M(:)) 1]); colorbar; axis square;
for a = 1:4, for c = 1:4, text(c, a, sprintf('%.2f', M(a, c)), 'HorizontalAlignment', 'center', 'Color', 'w', 'FontWeight', 'bold'); end, end
set(gca, 'XTick', 1:4, 'XTickLabel', actNames, 'YTick', 1:4, 'YTickLabel', actNames, 'TickLabelInterpreter', 'none');
title('Mean correlation between activities');

subplot(2, 3, 3); hold on;
rng(0);
for a = 1:4
    s = find(av == a);
    if isempty(s), continue; end
    jx = a + 0.25 * (rand(numel(s), 1) - 0.5);
    plot(jx(~outl(s)), zW(s(~outl(s))), '.', 'Color', cols4(a, :), 'MarkerSize', 10);
    plot(jx(outl(s)),  zW(s(outl(s))),  'rx', 'MarkerSize', 7, 'LineWidth', 1.3);
end
plot([0.5 4.5], [-zThr -zThr], 'k--');
set(gca, 'XTick', 1:4, 'XTickLabel', actNames, 'TickLabelInterpreter', 'none'); xlim([0.5 4.5]); grid on;
ylabel('robust z of within-activity similarity'); title('Outliers per activity (red x = removed)');

tt = (-nb:na) / fsT * 1000;
for a = 1:4
    subplot(2, 4, 4 + a); hold on;
    s = find(av == a);
    for q = s(outl(s))', plot(tt, T(q, :), 'Color', [1 0.6 0.6]); end
    kk = s(~outl(s));
    if ~isempty(kk)
        plot(tt, T(kk, :)', 'Color', [cols4(a, :) 0.15]);
        plot(tt, median(T(kk, :), 1), 'k', 'LineWidth', 2);
    end
    grid on; xlabel('ms from R peak'); title(sprintf('%s beat templates', actNames{a}), 'Interpreter', 'none');
    xlim([tt(1) tt(end)]);
end

%% 7. Save for step 3
keepTbl = table(paths(:), act(:), keep(:), flagWhy(:), 'VariableNames', {'path', 'activity', 'keep', 'reason'});
writetable(keepTbl, fullfile(dataDir, 'step2_outliers.csv'));
zFull = nan(nR, 1);  zFull(v) = zW;
save(fullfile(dataDir, 'step2_outliers.mat'), 'paths', 'act', 'keep', 'flagWhy', 'zFull', 'selfC', 'hr', 'nBeat', ...
     'C', 'v', 'M', 'actNames', 'zThr', 'wTemplate');
fprintf('\nSaved step2_outliers.mat and step2_outliers.csv (%d of %d recordings kept)\n', nnz(keep), nR);

%% ===================== Local functions =====================

function z = robustZ(w)
    s = 1.4826 * median(abs(w - median(w)));
    if ~(s > 1e-9), s = std(w); end
    if ~(s > 1e-9), s = 1; end
    z = (w - median(w)) / s;
end

function s = tern(c, a, b)
    if c, s = a; else, s = b; end
end

function [tm, selfC] = medianBeat(xb, rpk, fs, nb, na)
    % Unit-norm median beat; polarity set so the largest QRS deflection is positive
    r = rpk(rpk - nb >= 1 & rpk + na <= numel(xb));
    if numel(r) < 3, error('too few complete beats'); end
    B = zeros(numel(r), nb + na + 1);
    for j = 1:numel(r)
        seg = xb(r(j) - nb : r(j) + na);
        B(j, :) = seg(:)' - median(seg);
    end
    tm = median(B, 1);
    w  = round(0.06 * fs);
    q  = tm(nb + 1 - w : nb + 1 + w);
    [~, k] = max(abs(q));
    if q(k) < 0, tm = -tm;  B = -B; end
    tm = tm - mean(tm);
    tm = tm / max(norm(tm), eps);
    Bz = B - mean(B, 2);
    c  = (Bz * tm') ./ max(sqrt(sum(Bz .^ 2, 2)), eps);
    selfC = median(c);
end

function R = listRecordings(dataDir)
    d = dir(fullfile(dataDir, '**', '*.txt'));
    R = struct('path', {}, 'act', {});
    keys = {};
    for i = 1:numel(d)
        rel = d(i).folder(numel(dataDir)+2:end);
        act = actFromPath(lower(rel), d(i).name);
        if act == 0, continue; end
        key = sprintf('%d|%s|%d', act, d(i).name, d(i).bytes);
        if any(strcmp(keys, key)), continue; end
        keys{end + 1} = key; %#ok<AGROW>
        relativePath = strrep(fullfile(rel, d(i).name), filesep, '/');
        R(end + 1) = struct('path', relativePath, 'act', act); %#ok<AGROW>
    end
end

function act = actFromPath(relFolder, name)
    act = 0;
    if contains(relFolder, 'deepbreathing')
        act = 2;
    elseif contains(relFolder, 'handmovement')
        act = 3;
    elseif contains(relFolder, 'stationarywalking')
        act = 4;
    elseif contains(relFolder, 'normal')
        act = 1;
    else
        tok = regexp(name, '^(\d+)\.', 'tokens', 'once');
        if ~isempty(tok)
            n = str2double(tok{1});
            if n >= 1 && n <= 4, act = n; end
        end
    end
end

function v = toNum(v)
    if iscell(v) || isstring(v) || iscategorical(v)
        v = str2double(string(v));
    end
    v = double(v);
end

function [X, names, fs] = loadChannels(filename)
    % Finds the time column by name or position (fixes files such as Normal 1.63 that have no 'sec' variable)
    opts = detectImportOptions(filename, 'FileType', 'text');
    opts.DataLines = [10 Inf];
    data = readtable(filename, opts);

    vn   = data.Properties.VariableNames;
    tcol = find(ismember(lower(vn), {'sec', 'time', 't', 'seconds', 's', 'timestamp'}), 1);
    if isempty(tcol), tcol = 1; end
    t = toNum(data.(vn{tcol}));
    t = t(3:end);

    isCh = startsWith(vn, 'CH', 'IgnoreCase', true);
    isCh(tcol) = false;
    names = vn(isCh);
    if isempty(names)
        others = setdiff(1:numel(vn), tcol);
        names  = arrayfun(@(k) sprintf('CH%d', k), 1:numel(others), 'UniformOutput', false);
        cols   = vn(others);
    else
        cols = names;
    end
    X = zeros(numel(t), numel(cols));
    for j = 1:numel(cols)
        c = toNum(data.(cols{j}));
        X(:, j) = c(3:end);
    end
    keepCh = ~all(isnan(X), 1);
    X = X(:, keepCh);
    names = names(keepCh);
    if isempty(names), error('no usable channel columns (variables: %s)', strjoin(vn, ', ')); end
    okr = ~isnan(t) & all(~isnan(X), 2);
    t = t(okr);  X = X(okr, :);
    if numel(t) < 100, error('too few rows (variables: %s)', strjoin(vn, ', ')); end
    fs = round(1 / median(diff(t)));
    if ~(fs >= 100 && fs <= 4000)
        error('time column not recognised, fs=%g (variables: %s)', fs, strjoin(vn, ', '));
    end
    X = X(fs + 1 : end - fs, :);
    if size(X, 1) < 8 * fs, error('recording too short'); end
end

function y = zpf(x, type, order, Wn)
    % zero-phase Butterworth through second-order sections (stable for low cut-offs)
    [z, p, k] = butter(order, Wn, type);
    [sos, g]  = zp2sos(z, p, k);
    y = filtfilt(sos, g, x(:));
end

function y = notchF(x, fs, f0)
    if isempty(f0) || f0 <= 0 || f0 >= fs / 2, y = x(:); return; end
    wo = f0 / (fs / 2);
    [b, a] = ecgNotch(wo, wo / 35);
    y = filtfilt(b, a, x(:));
end

function [x, name] = pickChannel(X, names, fs, force)
    j = [];
    if nargin >= 4 && ~isempty(force), j = find(strcmp(names, force), 1); end
    if isempty(j)
        sc = zeros(1, size(X, 2));
        for k = 1:size(X, 2), sc(k) = peakQuality(X(:, k), fs); end
        [~, j] = max(sc);
    end
    x = X(:, j) - mean(X(:, j));
    name = names{j};
end

function s = peakQuality(x, fs)
    bp = zpf(x(:) - mean(x), 'bandpass', 2, [5 15] / (fs/2));
    d  = [0; diff(bp)] * fs;
    m  = sqrt(movmean(d .^ 2, round(0.15 * fs)));
    pk = findpeaks(m, 'MinPeakDistance', round(0.25 * fs));
    if numel(pk) < 5
        s = 0;
    else
        srt = sort(pk);
        s = srt(ceil(0.9 * numel(srt))) / median(pk);
    end
end

function rpk = detectR(x, fs)
    % Pan-Tompkins style detector (polarity-agnostic)
    bp  = zpf(x, 'bandpass', 2, [5 15] / (fs/2));
    d   = [0; diff(bp)] * fs;
    mwi = sqrt(movmean(d .^ 2, round(0.150 * fs)));
    [pk, loc] = findpeaks(mwi, 'MinPeakDistance', round(0.25 * fs));
    if isempty(pk), rpk = zeros(0, 1); return; end
    srt = sort(pk);
    q90 = srt(max(1, ceil(0.9 * numel(srt))));
    loc = loc(pk >= 0.3 * q90);
    w = round(0.06 * fs);
    rpk = zeros(size(loc));
    for i = 1:numel(loc)
        lo = max(1, loc(i) - w);
        hi = min(numel(bp), loc(i) + w);
        [~, m] = max(abs(bp(lo:hi)));
        rpk(i) = lo + m - 1;
    end
    rpk = unique(rpk);
end

function q = pctl(v, p)
    v = sort(v(~isnan(v)));
    if isempty(v), q = NaN; return; end
    q = v(max(1, ceil(p / 100 * numel(v))));
end

function [f, P] = psdFFT(x, fs)
    x  = x(:);
    N  = numel(x);
    w  = hann(N);
    Xf = fft(x .* w);
    P  = abs(Xf(1:floor(N/2) + 1)) .^ 2 / (fs * sum(w .^ 2));
    P(2:end-1) = 2 * P(2:end-1);
    f  = (0:floor(N/2))' * fs / N;
end
