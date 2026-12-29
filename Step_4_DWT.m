%% Step 4 - DWT (MODWT) + filters: clean ECG, time plot, spectrogram, out-of-band residue, latency
% Run Step 2 to generate the recording list. Requires Signal Processing and Wavelet Toolboxes.
% Pipeline (fs = 500 Hz, MODWT sym4, 9 levels):
%   A9 (<0.49 Hz)  -> removed  (baseline wander)
%   D1, D2 (62-250 Hz) -> removed;  D3 (31-62 Hz) -> soft threshold (EMG);  D4-D9 kept (ECG band)
%   then a 50 Hz notch. Compared with a conventional 0.5-40 Hz band-pass.
% Out-of-band power is the fraction below 0.5 Hz or above 40 Hz.
% A clean reference would be needed to measure SNR improvement directly.
clear; clc; close all; rng(1);
projectDir = fileparts(mfilename('fullpath'));
fsT = 500;  forceCh = {'', 'CH1', '', ''};
wav = 'sym4';  J = 9;  lineHz = 50;
S = load(fullfile(projectDir, 'step2_outliers.mat'));
idx = find(S.keep & S.act > 0);  n = numel(idx);  actNames = S.actNames;

% per recording: oob% low/high for raw, dwt, conv | amp ratio dwt/conv | beats found % | ms per second of signal
M = nan(n, 9);  A = S.act(idx);
for q = 1:n
    try
        [X, nm, fs] = loadChannels(fullfile(projectDir, S.paths{idx(q)}));
        x = pickChannel(X, nm, fs, forceCh{A(q)});
        if fs ~= fsT, x = resample(x, fsT, fs); end
        x = detrend(x(:));
        t0 = tic;  yD = dwtClean(x, fsT, wav, J, lineHz);  tD = toc(t0);
        yC = zpf(zpf(x, 'high', 2, 0.5 / (fsT/2)), 'low', 4, 40 / (fsT/2));
        rpk = detectR(x, fsT);  r2 = detectR(yD, fsT);
        mt = 100 * mean(arrayfun(@(p) any(abs(r2 - p) <= 0.04 * fsT), rpk));
        M(q, :) = [oob(x, fsT) oob(yD, fsT) oob(yC, fsT) medAmp(yD, rpk, fsT) / medAmp(yC, rpk, fsT) mt 1000 * tD / (numel(x) / fsT)];
    catch ME
        warning('Skipped %s: %s', S.paths{idx(q)}, ME.message);
    end
end
fprintf('\nOUT-OF-BAND POWER, %% of total (<0.5 Hz / >40 Hz), median over subjects\n');
fprintf('%-15s %3s | %-15s | %-15s | %-15s | %s\n', 'activity', 'n', 'raw', 'DWT', 'conventional', 'R amp DWT/conv | beats kept %');
for a = 1:4
    s = A == a & ~isnan(M(:, 1));
    m = median(M(s, :), 1);
    fprintf('%-15s %3d | %5.1f / %-7.1f | %5.1f / %-7.1f | %5.1f / %-7.1f | %.2f | %.0f\n', actNames{a}, nnz(s), m(1:6), m(7), m(8));
end
fprintf('\nLATENCY: DWT cleaning takes median %.1f ms per second of signal (real-time factor %.4f)\n', median(M(:, 9), 'omitnan'), median(M(:, 9), 'omitnan') / 1000);
fprintf('Algorithmic delay: MODWT %s level %d needs about %.1f s of context (non-causal) - see notes\n', wav, J, 7 * 2 ^ J / fsT);

% one random kept recording per activity: time plots + spectrograms
for a = 1:4
    c = find(A == a);  q = c(randi(numel(c)));  i = idx(q);
    [X, nm, fs] = loadChannels(fullfile(projectDir, S.paths{i}));
    x = pickChannel(X, nm, fs, forceCh{a});
    if fs ~= fsT, x = resample(x, fsT, fs); end
    x = detrend(x(:));
    y = {x, dwtClean(x, fsT, wav, J, lineHz), zpf(zpf(x, 'high', 2, 0.5 / (fsT/2)), 'low', 4, 40 / (fsT/2))};
    ttl = {'Raw', 'DWT-cleaned', 'Conventional 0.5-40 Hz'};
    t = (0:numel(x) - 1)' / fsT;
    figure('Name', ['Step 4 - ' actNames{a}], 'Color', 'w', 'Position', [40 40 1300 800]);
    tl = tiledlayout(3, 2, 'TileSpacing', 'compact');  title(tl, [actNames{a} ' - ' S.paths{i}], 'Interpreter', 'none');
    for r = 1:3
        nexttile; plot(t, y{r}, 'Color', [0 0.4 0.7]); grid on; xlim([t(1) t(end)]); ylabel('mV'); title(ttl{r});
        if r == 3, xlabel('Time (s)'); end
        nexttile;
        [s, f, tt] = spectrogram(y{r}, hamming(fsT), round(0.9 * fsT), 1024, fsT);
        imagesc(tt, f, 10 * log10(abs(s) .^ 2 + eps)); axis xy; ylim([0 100]); colorbar; hold on;
        yline(0.5, 'w--'); yline(40, 'w--'); title([ttl{r} ' spectrogram (dB, dashed = 0.5 / 40 Hz)']); ylabel('Hz');
        if r == 3, xlabel('Time (s)'); end
    end
end
save(fullfile(projectDir, 'step4_results.mat'), 'idx', 'A', 'M', 'actNames');

%% ---- functions ----
function y = dwtClean(x, fs, wav, J, lineHz)
    w = modwt(x(:), wav, J);                         % (J+1) x N
    w(J + 1, :) = 0;                                 % baseline
    w(1:2, :) = 0;                                   % > 62 Hz
    sg = median(abs(w(3, :))) / 0.6745;              % noise level from D3 (31-62 Hz)
    th = sg * sqrt(2 * log(numel(x)));
    w(3, :) = sign(w(3, :)) .* max(abs(w(3, :)) - th, 0);
    y = imodwt(w, wav);  y = y(:);
    wo = lineHz / (fs / 2);  [b, a] = ecgNotch(wo, wo / 35);  y = filtfilt(b, a, y);
end
function r = oob(x, fs)                              % % of power below 0.5 Hz and above 40 Hz
    x = x(:) - mean(x);  N = numel(x);  P = abs(fft(x .* hann(N))) .^ 2;
    f = (0:N - 1)' * fs / N;  h = f > 0 & f <= fs / 2;  tot = sum(P(h));
    r = 100 * [sum(P(h & f < 0.5)) sum(P(h & f > 40))] / tot;
end
function a = medAmp(y, rpk, fs)
    w = round(0.06 * fs);  p = zeros(numel(rpk), 1);
    for j = 1:numel(rpk)
        s = y(max(1, rpk(j) - w) : min(numel(y), rpk(j) + w));  p(j) = max(s) - min(s);
    end
    a = median(p);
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
    % zp2sos supplies an SOS matrix and gain, exactly as filtfilt infers.
    previousWarning = warning('off', 'signal:filtfilt:ParseSOS');
    restoreWarning = onCleanup(@() warning(previousWarning));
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
