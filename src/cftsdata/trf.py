'''
Data acquired with the cfts temporal response function (TRF) paradigms
(`trf` and `trf_freefield`), and the stimulus features the TRFs are fit to.

The paradigm saves, besides the EEG and microphone:

trf_events.tsv
    One row per trial (a BIDS events file, described by trf_events.json):
    `onset` (s, from the first EEG sample), `duration`, `stim_file` (relative
    to the playlist folder unless absolute), `stim_sha256`, `scale_factor`
    (output volts per unit of the sound file, including polarity), `wav_fs`
    and so on.
    In runs that can be paused partway through a trial (`bramhall-trf-run` in
    bramhall-pilot), a trial has a row for each part played, with `stim_onset`
    (s from the start of the sound file), `fade_in` and `fade_out` (duration
    of the linear ramps, s). See `played_part`.
trf_plan.json
    Everything needed to regenerate the run (playlist, settings, stimuli,
    trials).

The sound files are not saved with the data. `StimulusLoader` reads them
from the playlist folder and checks them against the SHA-256 saved for each
trial. See `cftsdata.summarize_trf` for the analysis.
'''
import io
import json
from fractions import Fraction
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from psidata.api import Recording


#: Samples (at the recording's rate) read per block when decimating.
BLOCK = 2 ** 22


class TRF(Recording):
    '''
    A recording made with the cfts TRF paradigms.
    '''

    def read_text(self, name):
        '''
        Contents of a text file saved with the recording (e.g.,
        ``trf_events.tsv``). psidata only exposes CSV tables, so this reads
        the store directly (works for a folder and a zip).
        '''
        with self._store._get_text_stream(name) as stream:
            content = stream.read()
        return content.decode('utf-8') if isinstance(content, bytes) \
            else content

    @property
    def eeg_duration(self):
        return self.eeg.shape[-1] / self.eeg.fs

    @cached_property
    def events(self):
        '''
        Events (one row per trial logged), with `end` (onset plus duration)
        and `complete` (False for a trial that runs past the end of the EEG,
        e.g., when the program stopped early).
        '''
        events = pd.read_csv(io.StringIO(self.read_text('trf_events.tsv')),
                             sep='\t', na_values='n/a')
        events['end'] = events['onset'] + events['duration']
        events['complete'] = events['end'] <= self.eeg_duration
        return events

    @cached_property
    def plan(self):
        return json.loads(self.read_text('trf_plan.json'))

    @cached_property
    def io_config(self):
        return json.loads(self.read_text('io.json'))

    def find_microphone(self):
        '''
        The microphone signal, or None if none was saved. Its name depends on
        the hardware (e.g., `microphone_monitor_monitor`).
        '''
        signals = set(self._store.zarr_names)
        mics = sorted(s for s in signals if 'microphone' in s)
        return getattr(self, mics[0]) if mics else None

    def speaker_calibration(self):
        '''
        Calibration of the active output with a frequency-dependent
        calibration, from io.json.

        Returns
        -------
        calibration : {None, tuple}
            (name of the output, sensitivity in dB SPL for 1 Vrms indexed by
            frequency), or None if there is none.
        '''
        for name, output in self.io_config.get('output', {}).items():
            cal = output.get('calibration') or {}
            if output.get('active') and isinstance(cal, dict) \
                    and 'frequency' in cal:
                return name, pd.Series(cal['sensitivity'],
                                       index=pd.Index(cal['frequency'],
                                                      name='frequency'))
        return None


def played_part(waveform, event):
    '''
    The part of a sound file that was played for `event` (a row of the events
    file), with its ramps. This is the whole file unless the events file has
    `stim_onset`, i.e., the paradigm can pause partway through a trial.
    '''
    if pd.isna(event.get('stim_onset')):
        return waveform
    fs = event['wav_fs']
    lb = int(round(event['stim_onset'] * fs))
    x = waveform[lb:lb + int(round(event['duration'] * fs))].copy()
    n = np.arange(1, len(x) + 1)
    if event['fade_in'] > 0:
        x *= np.minimum(n / (event['fade_in'] * fs), 1)
    if event['fade_out'] > 0:
        x *= np.minimum(n[::-1] / (event['fade_out'] * fs), 1)
    return x


class StimulusLoader:
    '''
    Reads the sound files played (once each), checking each against the
    SHA-256 the paradigm saved for it.

    Parameters
    ----------
    stim_root : {str, Path}
        Folder the sound files in the events file are relative to (the
        playlist's folder).
    '''

    def __init__(self, stim_root):
        self.stim_root = Path(stim_root)
        self._cache = {}

    def __call__(self, event):
        '''
        Samples (full scale 1, mono) of the sound file of `event` (a row of
        the events file) that were played (see `played_part`).
        '''
        import soundfile
        from psiaudio.wav_cache import file_sha256

        key = event['stim_file']
        if key not in self._cache:
            path = Path(key)
            if not path.is_absolute():
                path = self.stim_root / path
            if file_sha256(path) != event['stim_sha256']:
                raise ValueError(f'{path} does not match the file played '
                                 '(SHA-256 differs)')
            waveform, fs = soundfile.read(path, dtype='float64',
                                          always_2d=True)
            if fs != event['wav_fs']:
                raise ValueError(f'{path}: sampling rate {fs} differs from '
                                 f'{event["wav_fs"]} in the events file')
            # Mono (the paradigm plays the first channel)
            self._cache[key] = waveform[:, 0]
        return played_part(self._cache[key], event)


################################################################################
# Stimulus features
################################################################################
def resample(x, fs_in, fs_out):
    r = Fraction(fs_out / fs_in).limit_denominator(1000)
    return signal.resample_poly(x, r.numerator, r.denominator)


def hilbert_envelope(x, block=2 ** 22, pad=2 ** 14):
    '''
    Magnitude of the analytic signal, computed in overlapping blocks so long
    signals (e.g., a whole recording) fit in memory.
    '''
    if len(x) <= block + 2 * pad:
        return np.abs(signal.hilbert(x))
    result = np.empty(len(x))
    for start in range(0, len(x), block):
        lb = max(start - pad, 0)
        ub = min(start + block + pad, len(x))
        env = np.abs(signal.hilbert(x[lb:ub]))
        n = min(block, len(x) - start)
        result[start:start + n] = env[start - lb:start - lb + n]
    return result


def erb_edges(f_low, f_high, n):
    '''
    Edges of `n` bands equally spaced on the ERB-number scale (Glasberg &
    Moore 1990).
    '''
    def erb(f):
        return 21.4 * np.log10(1 + 0.00437 * f)

    def inverse(e):
        return (10 ** (e / 21.4) - 1) / 0.00437

    return inverse(np.linspace(erb(f_low), erb(f_high), n + 1))


def smoothed_envelope(x, fs, settings):
    '''
    Hilbert envelope of `x`, low-passed at `settings['feature_lowpass']` (if
    not None) and resampled to `settings['fs']`.
    '''
    env = hilbert_envelope(x)
    lp = settings['feature_lowpass']
    if lp is not None:
        sos = signal.butter(4, lp, 'lowpass', fs=fs, output='sos')
        env = signal.sosfiltfilt(sos, env)
    return resample(env, fs, settings['fs'])


def compute_features(waveform, fs, settings):
    '''
    Features of a waveform, resampled to the analysis rate.

    Parameters
    ----------
    waveform : array
        Waveform (e.g., one trial's drive voltage) at `fs`.
    fs : float
        Sampling rate of `waveform`.
    settings : dict
        `feature` (see below), `fs` (rate of the features) and, depending on
        the feature, `feature_lowpass`, `n_bands` and `band_range`.

        waveform
            The waveform itself.
        envelope
            Broadband Hilbert envelope.
        spectrogram
            Hilbert envelope of each of `n_bands` ERB-spaced bands spanning
            `band_range` (Hz), named by their center frequency.
        rectified
            Positive and negative half waves (`positive`, `negative`, both
            positive numbers), rectified at `fs` before resampling (which
            filters out what would alias).

    Returns
    -------
    features : dict
        Name -> 1D array.
    '''
    kind = settings['feature']
    if kind == 'waveform':
        return {'waveform': resample(waveform, fs, settings['fs'])}
    if kind == 'envelope':
        return {'envelope': smoothed_envelope(waveform, fs, settings)}
    if kind == 'spectrogram':
        edges = erb_edges(*settings['band_range'], settings['n_bands'])
        if edges[-1] >= fs / 2:
            raise ValueError(f'Top band edge {edges[-1]} Hz is above the '
                             f'Nyquist frequency ({fs / 2} Hz)')
        features = {}
        for lb, ub in zip(edges[:-1], edges[1:]):
            sos = signal.butter(4, (lb, ub), 'bandpass', fs=fs, output='sos')
            band = signal.sosfiltfilt(sos, waveform)
            features[f'{np.sqrt(lb * ub):.0f} Hz'] = \
                smoothed_envelope(band, fs, settings)
        return features
    if kind == 'rectified':
        return {
            'positive': resample(np.clip(waveform, 0, None), fs,
                                 settings['fs']),
            'negative': resample(np.clip(-waveform, 0, None), fs,
                                 settings['fs']),
        }
    raise ValueError(f'Unknown feature {kind}')


def fractional_delay(x, delay, pad=64):
    '''
    Delay `x` by `delay` samples (0 <= delay < 1) with a linear phase shift,
    which is exact for a band-limited signal. Zero-padded so nothing wraps
    around; the result is one sample longer than `x`.
    '''
    from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
    n = next_fast_len(len(x) + pad)
    shifted = irfft(rfft(x, n) * np.exp(-2j * np.pi * rfftfreq(n) * delay), n)
    return shifted[:len(x) + 1]


def onset_position(onset, fs):
    '''
    Index of the first sample at or after `onset` (s) at `fs`, and the delay
    (0 to 1 samples) from that index to the onset.

    Onsets are on the output's sample grid, which is finer than the analysis
    rates (e.g., 100 kHz vs. 10 kHz), so they generally fall between samples.
    Rounding them to the analysis grid would shift trials by up to half a
    sample, by different amounts from trial to trial.
    '''
    position = onset * fs
    i = int(np.floor(position))
    delay = position - i
    # Onsets on the grid (to within floating point error)
    if delay > 1 - 1e-6:
        return i + 1, 0.0
    if delay < 1e-6:
        return i, 0.0
    return i, delay


def place_at_onset(regressor, x, onset, fs):
    '''
    Add `x` (band-limited, at `fs`) to `regressor` (at `fs`, from time 0) at
    `onset` (s), to a fraction of a sample (see `onset_position`).
    '''
    i, delay = onset_position(onset, fs)
    if delay:
        x = fractional_delay(x, delay)
    n = min(len(x), len(regressor) - i)
    if n > 0:
        regressor[i:i + n] += x[:n]


def build_regressors(events, load_stim, n_samples, settings):
    '''
    Continuous regressor for each feature over the whole recording, at the
    analysis rate (zero where nothing played).

    Each trial's sound file (see `StimulusLoader`) is scaled to the drive
    voltage by its `scale_factor` (which includes polarity), and its features
    (see `compute_features`) are placed at its onset, to a fraction of a
    sample (see `place_at_onset`).

    Returns
    -------
    regressors : dict
        Feature name -> array of `n_samples`.
    '''
    fs = settings['fs']
    regressors = {}
    for _, event in events.iterrows():
        waveform = load_stim(event) * event['scale_factor']
        features = compute_features(waveform, event['wav_fs'], settings)
        for name, x in features.items():
            r = regressors.setdefault(name, np.zeros(n_samples))
            place_at_onset(r, x, event['onset'], fs)
    return regressors


################################################################################
# Signals
################################################################################
def decimate_signal(x, q, block=BLOCK):
    '''
    Decimate the first channel of a signal (e.g., the EEG, as saved by psi)
    by an integer factor, reading it in blocks.

    Blocks overlap so the anti-aliasing filter of `resample_poly` sees
    continuous data at the edges (overlap-discard), giving the same result as
    decimating it all at once.
    '''
    n_total = x.shape[-1]
    pad = 100 * q  # resample_poly's filter is 20 * q taps long
    block = max(1, block // q) * q
    result = []
    for start in range(0, n_total, block):
        lb = max(start - pad, 0)
        ub = min(start + block + pad, n_total)
        y = signal.resample_poly(np.asarray(x[0, lb:ub], dtype=float), 1, q)
        # Index (at the new rate) of `start` in y
        i0 = (start - lb) // q
        n = (min(start + block, n_total) - start + q - 1) // q
        result.append(y[i0:i0 + n])
    return np.concatenate(result)


def bandpass(x, fs, band, order=2):
    '''
    Zero-phase Butterworth filter. `band` is (low, high) in Hz; either may be
    None (or high above Nyquist) for a high- or low-pass.
    '''
    lb, ub = band
    if ub is not None and ub >= fs / 2:
        ub = None
    if lb and ub:
        sos = signal.butter(order, (lb, ub), 'bandpass', fs=fs, output='sos')
    elif lb:
        sos = signal.butter(order, lb, 'highpass', fs=fs, output='sos')
    elif ub:
        sos = signal.butter(order, ub, 'lowpass', fs=fs, output='sos')
    else:
        return x
    return signal.sosfiltfilt(sos, x)


def zscore(x):
    return (x - x.mean()) / x.std()
