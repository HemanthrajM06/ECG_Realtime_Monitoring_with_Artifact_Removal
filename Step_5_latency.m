%% Step 5 - Streaming simulation: output delay vs error relative to offline DWT
% Signal arrives in 1 s hops, a 12 s buffer is cleaned each hop, and only samples that are
% 'delay' seconds behind the newest sample are emitted (the buffer edge is unreliable).
% Run Step 2 to generate the recording list. This script computes its own offline reference.
clear; clc; close all; rng(2);
projectDir = fileparts(mfilename('fullpath'));
fsT = 500;  forceCh = {'', 'CH1', '', ''};  wav = 'sym4';  J = 9;  lineHz = 50;
bufSec = 12;  hopSec = 1;  delays = [0.5 1 2 4];  nRec = 6;     % recordings per activity
S = load(fullfile(projectDir, 'step2_outliers.mat'));  actNames = S.actNames;
bufN = bufSec * fsT;  hopN = hopSec * fsT;
E = nan(4, numel(delays));  Tms = nan(4, 1);  Tc = nan(4, 1);
for a = 1:4
    c = find(S.keep & S.act == a);  c = c(randperm(numel(c)));  c = c(1:min(nRec, numel(c)));
    err = nan(numel(c), numel(delays));  tm = nan(numel(c), 1);  tcv = tm;
    for q = 1:numel(c)
        try
            [X, nm, fs] = loadChannels(fullfile(projectDir, S.paths{c(q)}));
            x = pickChannel(X, nm, fs, forceCh{a});
            if fs ~= fsT, x = resample(x, fsT, fs); end
            x = detrend(x(:));  N = numel(x);
            yOff = dwtClean(x, fsT, wav, J, lineHz);
            tt = [];
            for k = 1:numel(delays)
                dN = round(delays(k) * fsT);  ys = nan(N, 1);
                for e = bufN : hopN : N
                    t0 = tic;  yb = dwtClean(x(e - bufN + 1 : e), fsT, wav, J, lineHz);  tt(end + 1) = toc(t0); %#ok<AGROW>
                    o = e - dN;  ys(o - hopN + 1 : o) = yb(bufN - dN - hopN + 1 : bufN - dN);
                end
                v = ~isnan(ys);
                err(q, k) = 20 * log10(rms(ys(v) - yOff(v)) / rms(yOff(v)));
            end
            tm(q) = 1000 * median(tt);
            t0 = tic;  zpf(zpf(x(1:bufN), 'high', 2, 0.5 / (fsT/2)), 'low', 4, 40 / (fsT/2));  tcv(q) = 1000 * toc(t0);
        catch ME
            warning('Skipped %s: %s', S.paths{c(q)}, ME.message);
        end
    end
    E(a, :) = median(err, 1, 'omitnan');  Tms(a) = median(tm, 'omitnan');  Tc(a) = median(tcv, 'omitnan');
end
fprintf('\nSTREAMED vs OFFLINE output error (dB re offline signal; lower = closer), by output delay\n');
fprintf('%-15s |', 'activity'); fprintf(' %5.1f s |', delays); fprintf(' %s\n', 'ms per 1 s hop (DWT, 12 s buffer) | conventional 12 s block ms');
for a = 1:4, fprintf('%-15s |', actNames{a}); fprintf(' %7.1f |', E(a, :)); fprintf(' %.1f | %.1f\n', Tms(a), Tc(a)); end
fprintf('\nEnd-to-end latency = output delay + compute time per hop. Real time needs compute << %d ms (hop).\n', 1000 * hopSec);
figure('Color', 'w'); plot(delays, E', '-o', 'LineWidth', 1.4); grid on; legend(actNames, 'Interpreter', 'none');
xlabel('Output delay (s)'); ylabel('Error vs offline (dB)'); title('Output delay vs offline error');
save(fullfile(projectDir, 'step5_latency.mat'), 'delays', 'E', 'Tms', 'Tc', 'actNames');

function y = dwtClean(x, fs, wav, J, lineHz)
w = modwt(x(:), wav, J);  w(J + 1, :) = 0;  w(1:2, :) = 0;
th = median(abs(w(3, :))) / 0.6745 * sqrt(2 * log(numel(x)));
w(3, :) = sign(w(3, :)) .* max(abs(w(3, :)) - th, 0);
y = imodwt(w, wav);  y = y(:);
wo = lineHz / (fs / 2);  [b, a] = ecgNotch(wo, wo / 35);  y = filtfilt(b, a, y);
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
