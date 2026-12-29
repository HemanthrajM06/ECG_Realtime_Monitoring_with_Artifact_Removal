%% Step 1 - Frequency content of every recording, per activity (FFT only)
% For each recording: one-sided power spectrum with fft(), then
%   dominant frequency, f50 / f95 / f99 (frequency below which 50 / 95 / 99 % of the
%   power lies), spectral centroid and the share of power in five bands.
% Also measures the 50 Hz mains line and shows the spectrum before / after a 50 Hz notch.
% Results are summarised per activity and saved in step1_spectra.mat for step 2.
clear; clc; close all;

%% ---- Settings ----
dataDir   = fileparts(mfilename('fullpath'));       % activity folders are beside this script
actNames  = {'normal', 'deep_breathing', 'hand_movement', 'walking'};
forceCh   = {'', 'CH1', '', ''};                   % channel to force per activity (empty = automatic)
fMin      = 0.1;                                   % ignore DC and anything slower than this (Hz)
bands     = [0.1 0.5; 0.5 5; 5 15; 15 40; 40 Inf];
bandNames = {'<0.5 Hz baseline', '0.5-5 Hz P/T, motion', '5-15 Hz QRS', '15-40 Hz upper ECG/EMG', '>40 Hz EMG/noise'};
fGrid     = (0:0.05:250)';                         % common frequency grid for averaging
lineHz    = 50;                                    % mains frequency
notchQ    = 35;                                    % notch sharpness (bandwidth = 50/35 = 1.4 Hz)

%% 1. Find recordings
R  = listRecordings(dataDir);
nR = numel(R);
if nR == 0, error('No recordings found in %s', dataDir); end
fprintf('Found %d recordings:', nR);
for a = 1:4, fprintf('  %s %d', actNames{a}, sum([R.act] == a)); end
fprintf('\n');

%% 2. FFT of each recording (raw, and after a 50 Hz notch)
nB    = size(bands, 1);
act   = zeros(nR, 1);
fsAll = zeros(nR, 1);
paths = cell(nR, 1);
PSDn     = nan(nR, numel(fGrid));       % area-normalised power spectral density (1/Hz)
PSDnotch = nan(nR, numel(fGrid));       % same recording after the 50 Hz notch
% columns: f_peak f50 f95 f99 centroid | 5 band shares | line prominence raw (dB), line share (%), line prominence after notch (dB)
Met   = nan(nR, 5 + nB + 3);

for i = 1:nR
    try
        [X, chNames, fs] = loadChannels(fullfile(dataDir, R(i).path));
        x = pickChannel(X, chNames, fs, forceCh{R(i).act});
        x = detrend(x(:));                          % remove DC and linear trend

        [f, P] = psdFFT(x, fs);                     % raw recording
        df = fs / numel(x);

        keep = f >= fMin;
        fk = f(keep);  Pk = P(keep);
        tot = sum(Pk);
        cum = cumsum(Pk) / tot;

        [~, ip] = max(Pk);
        f50 = fk(find(cum >= 0.50, 1));
        f95 = fk(find(cum >= 0.95, 1));
        f99 = fk(find(cum >= 0.99, 1));
        cen = sum(fk .* Pk) / tot;
        bs  = zeros(1, nB);
        for b = 1:nB
            bs(b) = sum(Pk(fk >= bands(b, 1) & fk < bands(b, 2))) / tot;
        end

        [lineDB, lineSh] = lineStats(f, P, lineHz, fMin);

        % the same recording after a zero-phase 50 Hz notch
        [bn, an] = ecgNotch(lineHz / (fs/2), (lineHz / (fs/2)) / notchQ);
        [~, Pc]  = psdFFT(filtfilt(bn, an, x), fs);
        lineDBc  = lineStats(f, Pc, lineHz, fMin);

        PSDn(i, :)     = interp1(f, P  / (tot * df), fGrid, 'linear', NaN)';
        PSDnotch(i, :) = interp1(f, Pc / (tot * df), fGrid, 'linear', NaN)';
        Met(i, :) = [fk(ip) f50 f95 f99 cen bs lineDB lineSh lineDBc];
        act(i) = R(i).act;  fsAll(i) = fs;  paths{i} = R(i).path;
    catch ME
        warning('Skipped %s: %s', R(i).path, ME.message);
    end
end
valid = act > 0;
fprintf('Analysed %d of %d recordings, sampling rate(s): %s Hz\n', nnz(valid), nR, mat2str(unique(fsAll(valid))'));

%% 3. Summary per activity
fmt = @(v) sprintf('%.2f (%.2f-%.2f)', median(v), pctl(v, 25), pctl(v, 75));
fprintf('\nFREQUENCY RANGE per activity - median (quartile 1 - quartile 3) over subjects, in Hz\n');
fprintf('%-15s %3s | %-19s | %-19s | %-19s | %-19s | %-19s\n', 'activity', 'n', 'dominant freq', 'f50', 'f95', 'f99', 'centroid');
for a = 1:4
    sel = valid & act == a;
    if ~any(sel), continue; end
    fprintf('%-15s %3d | %-19s | %-19s | %-19s | %-19s | %-19s\n', actNames{a}, nnz(sel), ...
            fmt(Met(sel, 1)), fmt(Met(sel, 2)), fmt(Met(sel, 3)), fmt(Met(sel, 4)), fmt(Met(sel, 5)));
end

fprintf('\nSHARE OF POWER per band (median %% over subjects)\n');
fprintf('%-15s', 'activity'); fprintf(' | %-22s', bandNames{:}); fprintf('\n');
bandMed = zeros(4, nB);
for a = 1:4
    sel = valid & act == a;
    if ~any(sel), continue; end
    bandMed(a, :) = 100 * median(Met(sel, 6:5 + nB), 1);
    fprintf('%-15s', actNames{a}); fprintf(' | %20.1f %%', bandMed(a, :)); fprintf('\n');
end

c0 = 5 + nB;
fprintf('\n50 Hz MAINS LINE - median (quartile 1 - quartile 3) over subjects\n');
fprintf('%-15s %3s | %-22s | %-22s | %-20s\n', 'activity', 'n', 'prominence raw (dB)', 'after 50 Hz notch (dB)', 'share of power (%)');
for a = 1:4
    sel = valid & act == a;
    if ~any(sel), continue; end
    fprintf('%-15s %3d | %-22s | %-22s | %-20s\n', actNames{a}, nnz(sel), ...
            fmt(Met(sel, c0 + 1)), fmt(Met(sel, c0 + 3)), fmt(Met(sel, c0 + 2)));
end
fprintf('(prominence = line power vs neighbouring frequencies; about 0 dB means no visible line)\n');

%% 4. Plots
cols = lines(4);
medPSD   = nan(4, numel(fGrid));
medNotch = nan(4, numel(fGrid));
medCum   = nan(4, numel(fGrid));
for a = 1:4
    sel = valid & act == a;
    if ~any(sel), continue; end
    medPSD(a, :)   = median(PSDn(sel, :), 1, 'omitnan');
    medNotch(a, :) = median(PSDnotch(sel, :), 1, 'omitnan');
    Z = PSDn(sel, :);
    Z(isnan(Z)) = 0;
    cm = cumsum(Z .* (fGrid' >= fMin), 2);
    cm = cm ./ cm(:, end);
    medCum(a, :) = median(cm, 1, 'omitnan');
end

figure('Name', 'Step 1 - spectra per activity', 'Color', 'w', 'Position', [60 60 1100 650]);
subplot(2, 2, 1); hold on;
for a = 1:4, plot(fGrid, 10 * log10(medPSD(a, :) + eps), 'Color', cols(a, :), 'LineWidth', 1.4); end
xlim([0 5]); grid on; xlabel('Frequency (Hz)'); ylabel('Relative PSD (dB)');
title('Median spectrum, 0-5 Hz (baseline, breathing, motion)');
legend(actNames, 'Interpreter', 'none', 'Location', 'northeast');

subplot(2, 2, 2); hold on;
for a = 1:4, plot(fGrid, 10 * log10(medPSD(a, :) + eps), 'Color', cols(a, :), 'LineWidth', 1.2); end
xlim([0 100]); grid on; xlabel('Frequency (Hz)'); ylabel('Relative PSD (dB)');
title('Median spectrum, 0-100 Hz');
yl = ylim; plot([0.5 0.5], yl, 'k--'); plot([40 40], yl, 'k--');
text(1, yl(2), ' ECG band 0.5-40 Hz', 'VerticalAlignment', 'top', 'FontSize', 8);

subplot(2, 2, 3); hold on;
for a = 1:4, plot(fGrid, medCum(a, :), 'Color', cols(a, :), 'LineWidth', 1.4); end
xlim([0 60]); ylim([0 1.02]); grid on; xlabel('Frequency (Hz)'); ylabel('Cumulative share of power');
plot([0 60], [0.95 0.95], 'k:'); plot([0 60], [0.99 0.99], 'k:');
title('Cumulative power (dotted: 95 % and 99 %)');

subplot(2, 2, 4);
bar(bandMed, 'stacked'); set(gca, 'XTickLabel', actNames, 'TickLabelInterpreter', 'none');
ylabel('Share of power (%)'); ylim([0 100]); grid on;
legend(bandNames, 'Location', 'eastoutside', 'FontSize', 7);
title('Power per band');

figure('Name', 'Step 1 - 50 Hz line before / after notch', 'Color', 'w', 'Position', [100 100 1000 600]);
for a = 1:4
    subplot(2, 2, a); hold on;
    plot(fGrid, 10 * log10(medPSD(a, :) + eps), 'Color', cols(a, :), 'LineWidth', 1.4);
    plot(fGrid, 10 * log10(medNotch(a, :) + eps), 'k--', 'LineWidth', 1.1);
    xlim([40 60]); grid on; xlabel('Frequency (Hz)'); ylabel('Relative PSD (dB)');
    title(actNames{a}, 'Interpreter', 'none');
    legend('raw', 'after 50 Hz notch', 'Location', 'northeast');
end

%% 5. Save for step 2
save(fullfile(dataDir, 'step1_spectra.mat'), 'fGrid', 'PSDn', 'PSDnotch', 'Met', 'act', 'paths', 'fsAll', 'actNames', 'bandNames');
fprintf('\nSaved step1_spectra.mat\n');

%% ===================== Local functions =====================

function R = listRecordings(dataDir)
    % Activity comes from the folder name (Normal..., DeepBreathing..., ...)
    % or, for loose files, from the number before the first dot (1.3.txt -> 1).
    d = dir(fullfile(dataDir, '**', '*.txt'));
    R = struct('path', {}, 'act', {});
    keys = {};
    for i = 1:numel(d)
        rel = d(i).folder(numel(dataDir)+2:end);
        act = actFromPath(lower(rel), d(i).name);
        if act == 0, continue; end
        key = sprintf('%d|%s|%d', act, d(i).name, d(i).bytes);
        if any(strcmp(keys, key)), continue; end        % same file copied twice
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

function [X, names, fs] = loadChannels(filename)
    opts = detectImportOptions(filename, 'FileType', 'text');
    opts.DataLines = [10 Inf];
    data = readtable(filename, opts);

    vn = data.Properties.VariableNames;
    t  = data.sec(3:end);
    isCh = startsWith(vn, 'CH');
    names = vn(isCh);
    X = zeros(numel(t), numel(names));
    for j = 1:numel(names)
        v = data.(names{j});
        X(:, j) = v(3:end);
    end
    keepCh = ~all(isnan(X), 1);                  % drop empty channels
    X = X(:, keepCh);
    names = names(keepCh);
    ok = ~isnan(t) & all(~isnan(X), 2);
    t = t(ok);  X = X(ok, :);
    fs = round(1 / median(diff(t)));

    X = X(fs + 1 : end - fs, :);                  % trim 1 s at each end (filter edges)
    if size(X, 1) < 8 * fs, error('recording too short'); end
end

function [x, name] = pickChannel(X, names, fs, force)
    % Use the forced channel if given, otherwise the one whose beats stand out most
    j = [];
    if nargin >= 4 && ~isempty(force)
        j = find(strcmp(names, force), 1);
    end
    if isempty(j)
        sc = zeros(1, size(X, 2));
        for k = 1:size(X, 2), sc(k) = peakQuality(X(:, k), fs); end
        [~, j] = max(sc);
    end
    x = X(:, j) - mean(X(:, j));
    name = names{j};
end

function s = peakQuality(x, fs)
    [b, a] = butter(2, [5 15] / (fs/2), 'bandpass');
    bp = filtfilt(b, a, x(:) - mean(x));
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

function q = pctl(v, p)
    v = sort(v(~isnan(v)));
    if isempty(v), q = NaN; return; end
    q = v(max(1, ceil(p / 100 * numel(v))));
end

function [f, P] = psdFFT(x, fs)
    % One-sided power spectral density from a single fft() of the Hann-windowed signal
    x  = x(:);
    N  = numel(x);
    w  = hann(N);
    Xf = fft(x .* w);
    P  = abs(Xf(1:floor(N/2) + 1)) .^ 2 / (fs * sum(w .^ 2));
    P(2:end-1) = 2 * P(2:end-1);
    f  = (0:floor(N/2))' * fs / N;
end

function [dB, sh] = lineStats(f, P, lineHz, fMin)
    % 50 Hz line: prominence over the neighbouring frequencies (dB) and share of total power (%)
    lb = f >= lineHz - 0.5 & f <= lineHz + 0.5;
    sb = (f >= lineHz - 6 & f <= lineHz - 2) | (f >= lineHz + 2 & f <= lineHz + 6);
    dB = 10 * log10(mean(P(lb)) / mean(P(sb)));
    sh = 100 * sum(P(lb)) / sum(P(f >= fMin));
end
