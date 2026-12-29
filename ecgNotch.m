function [b, a] = ecgNotch(centerFrequency, bandwidth)
% Design the existing notch filter while silencing its retirement notice.
warningID = 'dsp:designNotchPeakIIR:legacyFunctionRemoval';
previousState = warning('off', warningID);
restoreWarning = onCleanup(@() warning(previousState));
[b, a] = iirnotch(centerFrequency, bandwidth);
end
