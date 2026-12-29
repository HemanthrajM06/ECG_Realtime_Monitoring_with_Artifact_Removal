# ECG artifact reduction and streaming latency in MATLAB

How much unwanted signal can an ECG filter remove while preserving the shape of a heartbeat? This project compares wavelet denoising with a conventional band-pass filter on recordings from four activities: normal, deep breathing, hand movement, and stationary walking. It also measures how closely a streaming filter can reproduce the offline result when it has only a short buffer of recent samples.

## Run the project

The project was tested with MATLAB R2026b, Signal Processing Toolbox, DSP System Toolbox, and Wavelet Toolbox. Keep the scripts and the shared filter helper `ecgNotch.m` together.

### Dataset and setup

The ECG recordings were collected from people performing the four activities listed above. The repository includes the analysis code and summary results. To reproduce those results, place a local copy of the original recordings in these folders beside the MATLAB scripts:

```text
Normal.ParticipantID/             # e.g. 1.5.txt
DeepBreathing.ParticipantID/
Handmovement.ParticipantID/
StationaryWalking.ParticipantID/
```

The scripts expect tab-delimited ECG exports with a time column in seconds and channel columns such as `CH1` and `CH2`. Preserve the original export headers and filenames. For the default demo, only `Normal.ParticipantID/1.5.txt` is required. From the repository root, run `isfile(fullfile('Normal.ParticipantID','1.5.txt'))` in MATLAB to check that the file is in place. If you have a different recording in the same export format, set `filePath` at the top of `realtime_ecg_demo.m` to its location.

### Run the scripts

Open the project folder in MATLAB. For a quick preview, run `realtime_ecg_demo` in the Command Window. By default it replays `Normal.ParticipantID/1.5.txt` and shows the raw signal, filtered traces, detected R peaks, and frequency spectrum.

For the full analysis, run:

```matlab
Step_1_fft_spectrum
Step_2_outliers
Step_3_rpeaks
Step_4_DWT
Step_5_latency
```

Steps 1 and 2 each read the raw recordings. Steps 3–5 each use the selection saved by Step 2 and can then run independently. Each step writes its results beside the scripts.

| Step | Analysis | Saved output |
| --- | --- | --- |
| 1 | Estimate the power spectrum with an FFT, summarize power by frequency band, and measure the 50 Hz mains component. | `step1_spectra.mat` |
| 2 | Compare beat shapes and spectra within each activity. Flag atypical recordings and save a keep flag with each relative file path. | `step2_outliers.mat`, `step2_outliers.csv` |
| 3 | Detect R peaks and summarize heart rate, beat intervals, and beat amplitude by activity. | `step3_rpeaks.mat` |
| 4 | Compare a nine-level maximal overlap discrete wavelet transform (MODWT) and 50 Hz notch against a conventional 0.5–40 Hz band-pass. Inspect waveforms, spectrograms, out-of-band power, and beat amplitude. | `step4_results.mat` |
| 5 | Process 12-second buffers in one-second hops. Compare the emitted samples with the same wavelet filter applied to the entire recording, at output delays of 0.5, 1, 2, and 4 seconds. | `step5_latency.mat` |

## Results from the saved run

Step 2 retained **247 of 260 recordings**. The table shows how much signal power remained below 0.5 Hz, a proxy for baseline drift. Each value is the median across retained recordings for that activity.

| Activity | Raw | Wavelet | Band-pass |
| --- | ---: | ---: | ---: |
| Normal | 43.38% | 0.09% | 0.13% |
| Deep breathing | 61.09% | 0.19% | 0.26% |
| Hand movement | 40.56% | 0.48% | 0.72% |
| Stationary walking | 42.91% | 0.17% | 0.20% |

Both filters brought median low-frequency power below 1% in every activity. The median wavelet-to-band-pass ratio for beat amplitude ranged from 0.91 to 0.94. This amplitude measure is the peak-to-peak voltage in a short window around each detected R peak. Without a clean reference ECG, these measurements describe drift suppression and changes in beat shape; they cannot establish which output is closer to the true ECG.

Waiting longer before releasing samples improved agreement with offline filtering for every activity tested. For normal recordings, median streaming error fell from **−21.3 dB at 0.5 seconds** to **−46.7 dB at 4 seconds**, relative to the offline signal. A more negative value means closer agreement. Step 5 samples up to six retained recordings per activity.

## How the real-time demo works

Before playback, the demo loads the whole recording, trims one second from each end, selects a channel, resamples it to 500 Hz if needed, and removes a linear trend fitted to the entire signal. The plot labeled “Raw” shows this preprocessed signal. Because the trend estimate uses later samples, reproducing this step during live acquisition would require a different detrending method.

Once the first 12-second buffer is full, the demo advances through the recording in 0.2-second steps. At each step it filters the latest buffer and releases samples from two seconds behind its newest edge to reduce edge effects. Its wavelet threshold is half the threshold used in Steps 4 and 5. To replay a random retained recording, run Step 2 and set `filePath = ''` at the top of `realtime_ecg_demo.m`. For playback without real-time pacing, set `realTime = false`.
