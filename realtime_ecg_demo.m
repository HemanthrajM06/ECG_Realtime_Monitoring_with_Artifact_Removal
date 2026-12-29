projectDir = fileparts(mfilename('fullpath'));
filePath = fullfile(projectDir, 'Normal.ParticipantID', '1.5.txt');
% Set filePath to '' to select a random recording kept by Step 2.
actWanted = 0;            % 0 = any, 1 normal, 2 deep breathing, 3 hand movement, 4 walking
realTime = true;          % true = paced at real speed (0.2 s per chunk); false = as fast as possible
fsT = 500;  hopSec = 0.2;  bufSec = 12;  delaySec = 2;  showSec = 10;
wav = 'sym4';  J = 9;  thrScale = 0.5;  lineHz = 50;  forceCh = {'', 'CH1', '', ''};
% The demo uses half the soft threshold used in Steps 4 and 5.
actNames = {'normal', 'deep_breathing', 'hand_movement', 'walking'};

%% pick and load the recording
act = 0;
if isempty(filePath)
    S = load(fullfile(projectDir, 'step2_outliers.mat'));
    c = find(S.keep & S.act > 0 & (actWanted == 0 | S.act == actWanted));
    i = c(randi(numel(c)));  filePath = fullfile(projectDir, S.paths{i});  act = S.act(i);
end
[X, nm, fs] = loadChannels(filePath);
x = pickChannel(X, nm, fs, tern(act > 0, forceCh{max(act, 1)}, ''));
if fs ~= fsT, x = resample(x, fsT, fs); end
x = detrend(x(:));  N = numel(x);
hopN = round(hopSec * fsT);  bufN = bufSec * fsT;  dN = delaySec * fsT;  showN = showSec * fsT;
o0 = bufN - dN - hopN + 1;                       % first released (non-NaN) sample
if N < bufN + hopN, error('recording shorter than the %g s buffer', bufSec); end
t = (0:N - 1)' / fsT;
yD = nan(N, 1);  yC = nan(N, 1);  ms = [];  rpk = [];  hr = NaN;  oobR = [NaN NaN];  oobD = [NaN NaN];

%% figure
fig = figure('Color', 'w', 'Position', [60 60 1150 780], 'Name', 'Real-time ECG demo');
ax1 = subplot(3, 1, 1);  h1 = plot(NaN, NaN, 'b');  grid on;  ylabel('mV');  title('Raw (newest 10 s)');
ax2 = subplot(3, 1, 2);  hold on;  hC = plot(NaN, NaN, 'Color', [0.8 0.45 0]);  hD = plot(NaN, NaN, 'Color', [0 0.5 0], 'LineWidth', 1);
hR = plot(NaN, NaN, 'rv', 'MarkerFaceColor', 'r');  grid on;  ylabel('mV');  xlabel('Time (s)');
legend([hD hC hR], {'DWT cleaned', 'conventional 0.5-40 Hz', 'R peaks'}, 'Location', 'northwest');
title(sprintf('Cleaned output, released %g s behind the newest sample', delaySec));
ax3 = subplot(3, 3, [7 8]);  hold on;  pR = plot(NaN, NaN, 'b');  pD = plot(NaN, NaN, 'Color', [0 0.5 0], 'LineWidth', 1.2);
grid on;  xlim([0 100]);  xlabel('Frequency (Hz)');  ylabel('dB');  title('Live spectrum (last 5 s)');  legend('raw', 'DWT cleaned');
xline(0.5, 'k--');  xline(40, 'k--');
ax4 = subplot(3, 3, 9);  axis off;
hT = text(0, 1, '', 'VerticalAlignment', 'top', 'FontName', 'Consolas', 'FontSize', 10);
sgtitle(sprintf('%s   (%s)', filePath, tern(act > 0, actNames{max(act, 1)}, 'Selected recording')), 'Interpreter', 'none');

%% stream
for e = bufN : hopN : N
    tic0 = tic;
    yb = dwtClean(x(e - bufN + 1 : e), fsT, wav, J, lineHz, thrScale);                       % DWT on the buffer
    yc = conv40(x(e - bufN + 1 : e), fsT, lineHz);                                            % conventional, same buffer
    o = e - dN;                                                                                % newest released sample
    yD(o - hopN + 1 : o) = yb(bufN - dN - hopN + 1 : bufN - dN);
    yC(o - hopN + 1 : o) = yc(bufN - dN - hopN + 1 : bufN - dN);
    ms(end + 1) = 1000 * toc(tic0); %#ok<AGROW>

    if mod(e - bufN, fsT) == 0 && o - o0 >= 2 * fsT                                            % once per second, after 2 s of output
        a = max(o0, o - 8 * fsT) : o;
        rpk = a(1) - 1 + detectR(yD(a), fsT);
        if numel(rpk) >= 3, hr = 60 / median(diff(rpk) / fsT); end
        w = max(o0, o - 5 * fsT) : o;
        [fr, Pr] = psd5(x(w), fsT);  [~, Pd] = psd5(yD(w), fsT);
        set(pR, 'XData', fr, 'YData', 10 * log10(Pr + eps));  set(pD, 'XData', fr, 'YData', 10 * log10(Pd + eps));
        oobR = oob(x(w), fsT);  oobD = oob(yD(w), fsT);
    end

    r = max(1, e - showN + 1) : e;
    set(h1, 'XData', t(r), 'YData', x(r));  xlim(ax1, [t(r(1)) t(r(1)) + showSec]);
    q = r(r <= o);
    set(hC, 'XData', t(q), 'YData', yC(q));  set(hD, 'XData', t(q), 'YData', yD(q));
    pk = rpk(rpk >= r(1) & rpk <= o);  set(hR, 'XData', t(pk), 'YData', yD(pk));
    xlim(ax2, [t(r(1)) t(r(1)) + showSec]);
    set(hT, 'String', sprintf(['time        %6.1f s\nheart rate  %6.0f bpm\n' ...
        'power <0.5 Hz / >40 Hz\n raw      %4.1f / %4.1f %%\n cleaned  %4.1f / %4.1f %%\n' ...
        'compute     %6.1f ms/chunk\nlatency     %6.2f s (delay + compute)\nreal-time   %s'], ...
        e / fsT, hr, oobR, oobD, ms(end), delaySec + ms(end) / 1000, tern(ms(end) < 1000 * hopSec, 'OK', 'TOO SLOW')));
    drawnow limitrate;
    if realTime, pause(max(0, hopSec - toc(tic0))); end
    if ~ishandle(fig), return; end
end
fprintf('Median compute %.1f ms per %.1f s chunk (95th pct %.1f ms); output delay %.1f s\n', median(ms), hopSec, prctile(ms, 95), delaySec);

%% ---- functions ----
function s = tern(c, a, b)
    if c, s = a; else, s = b; end
end
function y = conv40(x, fs, lineHz)
    y = zpf(zpf(x, 'high', 2, 0.5 / (fs/2)), 'low', 4, 40 / (fs/2));
    wo = lineHz / (fs / 2);  [b, a] = ecgNotch(wo, wo / 35);  y = filtfilt(b, a, y);
end
function y = dwtClean(x, fs, wav, J, lineHz, ts)
    w = modwt(x(:), wav, J);  w(J + 1, :) = 0;  w(1:2, :) = 0;
    th = ts * median(abs(w(3, :))) / 0.6745 * sqrt(2 * log(numel(x)));
    w(3, :) = sign(w(3, :)) .* max(abs(w(3, :)) - th, 0);
    y = imodwt(w, wav);  y = y(:);
    wo = lineHz / (fs / 2);  [b, a] = ecgNotch(wo, wo / 35);  y = filtfilt(b, a, y);
end
function [f, P] = psd5(x, fs)
    [P, f] = pwelch(x(:) - mean(x), hann(round(2 * fs)), [], 1024, fs);
    k = f <= 100;  f = f(k);  P = P(k);
end
function r = oob(x, fs)
    x = x(:) - mean(x);  N = numel(x);  P = abs(fft(x .* hann(N))) .^ 2;
    f = (0:N - 1)' * fs / N;  h = f > 0 & f <= fs / 2;
    r = 100 * [sum(P(h & f < 0.5)) sum(P(h & f > 40))] / sum(P(h));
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
