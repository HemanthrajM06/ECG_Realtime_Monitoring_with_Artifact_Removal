%% Step 3 - R-peak statistics per activity (heart rate / R frequency and R amplitude)
% Run Step 2 to generate the recording list. Requires Signal Processing Toolbox.
clear; clc; close all;
projectDir = fileparts(mfilename('fullpath'));
fsT = 500;  forceCh = {'', 'CH1', '', ''};
S = load(fullfile(projectDir, 'step2_outliers.mat'));
idx = find(S.keep & S.act > 0);  n = numel(idx);
actNames = S.actNames;

% columns: bpm, Rfreq(Hz), median RR(s), RR variability(%), R amp (mV, median beat p2p), R amp variability(%), beats, detect time(ms)
M = nan(n, 8);  A = zeros(n, 1);
for q = 1:n
    i = idx(q);  A(q) = S.act(i);
    try
        [X, nm, fs] = loadChannels(fullfile(projectDir, S.paths{i}));
        x = pickChannel(X, nm, fs, forceCh{A(q)});
        if fs ~= fsT, x = resample(x, fsT, fs); end
        x = detrend(x(:));
        t0 = tic;  rpk = detectR(x, fsT);  td = 1000 * toc(t0);
        xb  = zpf(x, 'bandpass', 2, [0.5 40] / (fsT/2));
        rr  = diff(rpk) / fsT;
        amp = beatAmp(xb, rpk, fsT);
        M(q, :) = [60 / median(rr), 1 / median(rr), median(rr), 100 * 1.4826 * median(abs(rr - median(rr))) / median(rr), ...
                   median(amp), 100 * 1.4826 * median(abs(amp - median(amp))) / median(amp), numel(rpk), td];
    catch ME
        warning('Skipped %s: %s', S.paths{i}, ME.message);
    end
end

f = @(v) sprintf('%.2f (%.2f-%.2f)', median(v, 'omitnan'), pctl(v, 25), pctl(v, 75));
fprintf('\nR-PEAK STATISTICS - median (Q1-Q3) over subjects\n');
fprintf('%-15s %3s | %-18s | %-18s | %-18s | %-18s | %-18s\n', 'activity', 'n', 'heart rate (bpm)', 'R freq (Hz)', 'RR variab. (%)', 'R amp (mV)', 'R amp variab. (%)');
for a = 1:4
    s = A == a & ~isnan(M(:, 1));
    if ~any(s), continue; end
    fprintf('%-15s %3d | %-18s | %-18s | %-18s | %-18s | %-18s\n', actNames{a}, nnz(s), f(M(s, 1)), f(M(s, 2)), f(M(s, 4)), f(M(s, 5)), f(M(s, 6)));
end
fprintf('\nR-peak detection time per recording: median %.0f ms (95th pct %.0f ms)\n', median(M(:, 8), 'omitnan'), pctl(M(:, 8), 95));

% plots: one dot per subject, black bar = median
lab = {'heart rate (bpm)', 'R amplitude (mV)', 'RR variability (%)', 'R amp variability (%)'};
col = [1 5 4 6];  c4 = lines(4);
figure('Name', 'Step 3 - R peaks', 'Color', 'w', 'Position', [60 60 1100 650]);  rng(0);
for k = 1:4
    subplot(2, 2, k); hold on;
    for a = 1:4
        s = A == a & ~isnan(M(:, col(k)));
        plot(a + 0.3 * (rand(nnz(s), 1) - 0.5), M(s, col(k)), '.', 'Color', c4(a, :), 'MarkerSize', 9);
        plot(a + [-0.3 0.3], median(M(s, col(k)), 'omitnan') * [1 1], 'k', 'LineWidth', 2);
    end
    set(gca, 'XTick', 1:4, 'XTickLabel', actNames, 'TickLabelInterpreter', 'none'); grid on; ylabel(lab{k}); xlim([0.5 4.5]);
end
save(fullfile(projectDir, 'step3_rpeaks.mat'), 'idx', 'A', 'M', 'actNames');

%% ---- helpers (same as step 2) ----
function a = beatAmp(xb, rpk, fs)
    nb = round(0.25 * fs);  na = round(0.45 * fs);  w = round(0.06 * fs);
    p = zeros(numel(rpk), 1);
    for j = 1:numel(rpk)
        lo = max(1, rpk(j) - w);  hi = min(numel(xb), rpk(j) + w);
        p(j) = max(xb(lo:hi)) - min(xb(lo:hi));
    end
    a = p;
end
function v = toNum(v)
    if iscell(v) || isstring(v) || iscategorical(v), v = str2double(string(v)); end
    v = double(v);
end
function [X, names, fs] = loadChannels(fn)
    o = detectImportOptions(fn, 'FileType', 'text');  o.DataLines = [10 Inf];
    d = readtable(fn, o);  vn = d.Properties.VariableNames;
    tc = find(ismember(lower(vn), {'sec', 'time', 't', 'seconds', 's', 'timestamp'}), 1);
    if isempty(tc), tc = 1; end
    t = toNum(d.(vn{tc}));  t = t(3:end);
    isCh = startsWith(vn, 'CH', 'IgnoreCase', true);  isCh(tc) = false;
    names = vn(isCh);
    if isempty(names), error('no CH columns'); end
    X = zeros(numel(t), numel(names));
    for j = 1:numel(names), c = toNum(d.(names{j}));  X(:, j) = c(3:end); end
    k = ~all(isnan(X), 1);  X = X(:, k);  names = names(k);
    ok = ~isnan(t) & all(~isnan(X), 2);  t = t(ok);  X = X(ok, :);
    fs = round(1 / median(diff(t)));
    if ~(fs >= 100 && fs <= 4000), error('bad fs %g', fs); end
    X = X(fs + 1 : end - fs, :);
    if size(X, 1) < 8 * fs, error('too short'); end
end
function y = zpf(x, type, order, Wn)
    [z, p, k] = butter(order, Wn, type);  [sos, g] = zp2sos(z, p, k);
    y = filtfilt(sos, g, x(:));
end
function [x, name] = pickChannel(X, names, fs, force)
    j = [];
    if ~isempty(force), j = find(strcmp(names, force), 1); end
    if isempty(j)
        sc = zeros(1, size(X, 2));
        for k = 1:size(X, 2), sc(k) = peakQuality(X(:, k), fs); end
        [~, j] = max(sc);
    end
    x = X(:, j) - mean(X(:, j));  name = names{j};
end
function s = peakQuality(x, fs)
    bp = zpf(x(:) - mean(x), 'bandpass', 2, [5 15] / (fs/2));
    m = sqrt(movmean(([0; diff(bp)] * fs) .^ 2, round(0.15 * fs)));
    pk = findpeaks(m, 'MinPeakDistance', round(0.25 * fs));
    if numel(pk) < 5, s = 0; else, srt = sort(pk); s = srt(ceil(0.9 * numel(srt))) / median(pk); end
end
function rpk = detectR(x, fs)
    bp = zpf(x, 'bandpass', 2, [5 15] / (fs/2));
    mwi = sqrt(movmean(([0; diff(bp)] * fs) .^ 2, round(0.150 * fs)));
    [pk, loc] = findpeaks(mwi, 'MinPeakDistance', round(0.25 * fs));
    if isempty(pk), rpk = zeros(0, 1); return; end
    srt = sort(pk);  loc = loc(pk >= 0.3 * srt(max(1, ceil(0.9 * numel(srt)))));
    w = round(0.06 * fs);  rpk = zeros(size(loc));
    for i = 1:numel(loc)
        lo = max(1, loc(i) - w);  hi = min(numel(bp), loc(i) + w);
        [~, m] = max(abs(bp(lo:hi)));  rpk(i) = lo + m - 1;
    end
    rpk = unique(rpk);
end
function q = pctl(v, p)
    v = sort(v(~isnan(v)));
    if isempty(v), q = NaN; else, q = v(max(1, ceil(p / 100 * numel(v)))); end
end
