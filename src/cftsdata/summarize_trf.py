'''
Temporal response functions (TRFs) of data acquired with the cfts TRF
paradigms (`trf` and `trf_freefield`), and checks of the stimulus and the
recording.

Usage::

    summarize-trf <folder or recording> --stim-root <playlist folder>

To redraw the TRF figure of recordings already analyzed from the saved
results, without fitting anything (see `replot`)::

    summarize-trf <folder or recording> --replot

Needs the optional dependencies in the ``trf`` group (``pip install
cftsdata[trf]``: mne, scikit-learn and soundfile).

What it does
------------
1. Reads the events, the plan and the EEG (see `cftsdata.trf.TRF`). Trials
   that run past the end of the EEG (e.g., when the program stopped early)
   are dropped.
2. Loads each sound file from `stim_root` (checked against the SHA-256 the
   paradigm saved), scales it by the trial's `scale_factor` (drive volts,
   including polarity) and builds a regressor that is continuous over the
   whole recording, aligned to the onsets in the events file to a fraction
   of a sample (see `cftsdata.trf.build_regressors`). The onsets are on the
   output's sample grid (e.g., 100 kHz), so they generally fall between the
   samples of an analysis (e.g., 10 kHz); rounding them would shift each
   trial by a different amount (up to half a sample).
3. Decimates the EEG and band-pass filters it (zero-phase) for each
   analysis, and filters the regressors the same way, so that the TRF isn't
   asked to predict content the EEG's filter removed (which it would fit in
   the edge lags).
4. Fits the TRF with ridge regression (`mne.decoding.ReceptiveField` with
   `TimeDelayingRidge`, which builds the lagged covariance by FFT, so it
   copes with hours of data at a high sampling rate). The ridge parameter is
   chosen by cross-validation over contiguous folds of the recording, the
   model is refit on all of it, and the TRF is compared with a null
   distribution of TRFs fit to the EEG circularly shifted against the
   stimulus.
5. With the microphone (if recorded), fits the impulse response of the
   output chain (DAC, amplifier, speaker, sound field including reflections,
   microphone and ADC) as a TRF from the drive voltage to the sound pressure
   at the microphone, and compares its transfer function with the speaker
   calibration the paradigm used. It is only valid over the band the stimuli
   cover (below the sound files' Nyquist frequency). Its onset is the
   acoustic delay.
6. With the microphone, checks each trial against the microphone signal
   predicted from its sound file (drive voltage through the impulse
   response), to flag trials that did not play as logged (see `MIC_CHECK`):
   a lag re the prediction (timing; measured to a fraction of a microsecond,
   so a single sample of the output dropped or repeated shows), a low
   correlation (wrong file or loud extra sound), a window of the trial whose
   level differs from the prediction (dropout or extra sound) or sound in
   the pauses of the speech (e.g., the animal). The level, not the
   correlation, is checked within the trial: windows of high-frequency
   sounds (e.g., fricatives) correlate poorly with the prediction because
   small movements of the animal shift the phase of the reflections, but
   their level is still predicted to within about 1 dB. Also measures the
   level of each trial against the level predicted from the drive voltage,
   with the speaker calibration at 1 kHz only (as the paradigm set the level
   before it weighted the calibration by the spectrum; see
   `calibration_weighting` in the plan's settings, absent from older
   recordings) and with the whole calibration weighted by the trial's
   spectrum (as `psiaudio.stim.PreparedWavFileFactory` now sets it).
7. Checks the EEG of each trial (see `EEG_CHECK`): its RMS, and that of its
   loudest window, in the band of each analysis, against the median over
   trials (movement and muscle artifacts).

Flagged trials are reported (log, the check CSV files, ``TRF checks.*`` and
the summary), not excluded from the fits.

The TRFs are fit to the sound files (scaled to the drive voltage), not to the
microphone: the microphone signal is the sound file through the output
chain's impulse response (which predicts it almost perfectly) plus room and
microphone noise and reverberation, so it adds noise without adding stimulus.
The microphone is used only to check the stimulus.

Analyses (see `ANALYSES`)
-------------------------
envelope
    Broadband envelope (Hilbert magnitude) -> cortical TRF (slow, long
    latency).
spectrogram
    Multivariate TRF (mTRF): envelopes of ERB-spaced frequency bands, fit
    jointly. Compared (held-out r, same folds) with a broadband envelope
    model at the same sampling rate, to test whether the spectral detail
    improves the prediction.
rectified
    Half-wave rectified waveform, positive and negative half waves fit as
    separate models and averaged (Maddox & Lee 2018, eNeuro) -> subcortical
    TRF (ABR-like). Averaging cancels what follows the stimulus waveform's
    polarity (e.g., electrical pickup of the speaker drive).

TRF lags are relative to the electrical onset of the stimulus (the sample
written to the output). The acoustic delay is saved and marked on the plots;
it is not subtracted.

Output (see `cftsdata.loaders.trf` for the files and their loaders)
-------------------------------------------------------------------
``TRF.*``
    Every TRF, one row per analysis, with its cross-validation. With
    ``--mask-null``, the heatmap of the multivariate TRF shows only the
    weights that exceed the null floor of their band (see `null_floor`); the
    rest are gray. The CSV file always has all the weights.
``TRF checks.*``
    The checks of the stimulus and the recording: impulse response and
    transfer function, the per-trial microphone checks and the per-trial EEG
    check (flagged trials circled).
'''
import argparse
import datetime as dt
from functools import partial
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from psidata.manager import add_default_options, process_files

import cftsdata
from .loaders import trf as trf_loaders
from .loaders.trf import SUFFIXES, analysis_suffix
from .trf import (TRF, StimulusLoader, bandpass, build_regressors,
                  decimate_signal, fractional_delay, onset_position, resample,
                  zscore)

log = logging.getLogger(__name__)


EXPECTED_SUFFIXES = [
    SUFFIXES['summary'],
    SUFFIXES['figure'],
    SUFFIXES['checks_figure'],
]


ANALYSES = {
    'envelope': {
        'feature': 'envelope',
        'fs': 1000,
        'eeg_band': (1, 40),
        # Envelope smoothed to this before resampling
        'feature_lowpass': 40,
        'tmin': -0.1,
        'tmax': 0.5,
        'plot_window': (-0.1, 0.5),
        # Relative to the acoustic onset (electrical onset plus the acoustic
        # delay measured with the microphone, if recorded).
        'response_window': (0.0, 0.3),
    },
    'spectrogram': {
        'feature': 'spectrogram',
        'multivariate': True,
        'fs': 100,
        'eeg_band': (1, 40),
        # ERB-spaced bands (Glasberg & Moore 1990) between these frequencies.
        # The upper edge must be below the sound files' Nyquist frequency.
        'n_bands': 16,
        'band_range': (100, 7500),
        'feature_lowpass': 40,
        'tmin': -0.1,
        'tmax': 0.5,
        'plot_window': (-0.1, 0.5),
        'response_window': (0.0, 0.3),
    },
    'rectified': {
        'feature': 'rectified',
        'fs': 10000,
        'eeg_band': (30, 3000),
        'feature_lowpass': None,
        'tmin': -0.01,
        'tmax': 0.03,
        'plot_window': (-0.005, 0.02),
        # Starts at the acoustic onset, so it excludes the electrical
        # artifact of the speaker drive (which leads the sound by the
        # acoustic delay).
        'response_window': (0.0, 0.012),
    },
}

#: Number of contiguous folds for choosing the ridge parameter.
N_FOLDS = 5

#: Ridge parameters, relative to the number of samples (features and EEG are
#: z-scored, so the diagonal of X'X is about the number of samples).
ALPHAS = 10.0 ** np.arange(-6, 3)

#: Circular shifts of the EEG against the stimulus used for the null TRFs.
N_NULL = 20

#: Percentile of the magnitude of the null weights that a weight of the
#: multivariate TRF must exceed to be shown on the heatmap when masking it
#: (see `null_floor`).
NULL_FLOOR_PERCENTILE = 95

#: Rate (Hz) the microphone is decimated to. Must be an integer decimation of
#: the recording rate and above twice the sound files' bandwidth.
MIC_FS = 20000

#: High-pass (Hz) applied to the microphone (room rumble below speech).
MIC_HIGHPASS = 50

#: Impulse response of the output chain (drive voltage -> sound pressure).
IMPULSE_RESPONSE = {
    'feature': 'waveform',
    'fs': MIC_FS,
    'tmin': -0.002,
    'tmax': 0.03,
    # Fit to the first part of the analyzed recording only (it has a high
    # SNR, and fitting at MIC_FS is slow).
    'max_duration': 600,
    # Frequencies where the stimulus power is more than this below its peak
    # are shaded on the transfer function as unreliable.
    'stimulus_floor_db': 40,
    # The acoustic delay is the first lag at which the impulse response
    # reaches this fraction of its peak magnitude.
    'onset_threshold': 0.2,
}

#: Check of each trial against the microphone signal predicted from its
#: sound file (see `check_microphone`).
MIC_CHECK = {
    # Lags (s) searched for the peak cross-correlation with the prediction,
    # and the band (Hz) whose phase gives the lag to a fraction of a sample
    # (see `phase_delay`).
    'max_lag': 0.005,
    'delay_band': (200, 4000),
    # Flag a trial whose lag re the prediction is more than this (s). The
    # lags of trials that played as logged are within about 1 us of each
    # other; a sample of the output dropped or repeated before a trial is
    # 10 us at 100 kHz.
    'lag_tolerance': 5e-6,
    # Flag a trial whose correlation with the prediction is below this.
    'min_r': 0.8,
    # Windows (s) in which the level is compared with the prediction. Only
    # windows within `active_db` of the trial's loudest (predicted) are
    # compared.
    'window': 0.25,
    'active_db': -20,
    # Flag a trial with a window whose level re the prediction differs by
    # more than this (dB) from the median over all trials.
    'max_window_gain_db': 3,
    # Pauses: windows (s) where the prediction is more than `quiet_db` below
    # the trial's loudest. Flag a trial whose loudest pause (residual,
    # microphone minus prediction) is more than `max_quiet_db` above the
    # median over trials of the loudest pause.
    'quiet_window': 0.05,
    'quiet_db': -30,
    'max_quiet_db': 10,
}

#: Check of the EEG of each trial, in the band of each analysis (see
#: `check_eeg`). Levels are re the median over trials of the trial RMS.
EEG_CHECK = {
    # Flag a trial whose RMS is more than this above the median (dB).
    'max_trial_db': 6,
    # Flag a trial with a window (s) whose RMS is more than this above the
    # median (dB), for short artifacts that hardly change the trial's RMS.
    'window': 1.0,
    'max_window_db': 10,
}


################################################################################
# TRF
################################################################################
def fold_reshape(x, n_folds):
    '''
    (n_times[, n_features]) -> (n_times // n_folds, n_folds, n_features):
    contiguous folds as the epochs `mne.decoding.ReceptiveField` expects.
    '''
    n = len(x) // n_folds
    x = x[:n * n_folds]
    if x.ndim == 1:
        x = x[:, np.newaxis]
    return x.reshape(n_folds, n, x.shape[-1]).transpose(1, 0, 2)


def fit_rf(X, y, settings, alpha):
    '''
    Fit a receptive field. `X` is (n_times, n_epochs, n_features), `y` is
    (n_times, n_epochs, 1) and `alpha` is relative to the number of samples.
    '''
    import mne
    from mne.decoding import ReceptiveField
    with mne.utils.use_log_level('WARNING'):
        rf = ReceptiveField(settings['tmin'], settings['tmax'],
                            settings['fs'],
                            estimator=alpha * X.shape[0] * X.shape[1],
                            scoring='corrcoef')
        rf.fit(X, y)
    return rf


def cross_validate(x, y, settings, n_folds=N_FOLDS, alphas=ALPHAS):
    '''
    Correlation of the held-out EEG with its prediction, for each ridge
    parameter and fold (contiguous folds of the recording).
    '''
    import mne
    X = fold_reshape(x, n_folds)
    Y = fold_reshape(y, n_folds)
    scores = []
    for alpha in alphas:
        for k in range(n_folds):
            train = [i for i in range(n_folds) if i != k]
            rf = fit_rf(X[:, train], Y[:, train], settings, alpha)
            with mne.utils.use_log_level('WARNING'):
                r = rf.score(X[:, [k]], Y[:, [k]])
            scores.append({'alpha': alpha, 'fold': k,
                           'r': float(np.ravel(r)[0])})
    return pd.DataFrame(scores)


def fit_trf(x, y, settings, alpha):
    '''
    Univariate TRF, indexed by lag (s).
    '''
    rf = fit_rf(x[:, np.newaxis, np.newaxis], y[:, np.newaxis, np.newaxis],
                settings, alpha)
    lags = pd.Index(rf.delays_ / settings['fs'], name='lag')
    return pd.Series(np.ravel(rf.coef_), index=lags)


def null_shifts(n, n_null=N_NULL, seed=0):
    '''
    Circular shifts (samples) of the EEG against the stimulus for the null
    TRFs: at least 10% of the recording, so the shifted EEG does not overlap
    the response to the same part of the stimulus.
    '''
    rng = np.random.default_rng(seed)
    return rng.integers(int(0.1 * n), int(0.9 * n), n_null)


def null_trfs(x, y, settings, alpha, n_null=N_NULL, seed=0):
    '''
    TRFs fit to the EEG circularly shifted against the stimulus, giving the
    TRF expected by chance. One row per shift (s), one column per lag.
    '''
    shifts = null_shifts(len(y), n_null, seed)
    return pd.DataFrame({s / settings['fs']: fit_trf(x, np.roll(y, s),
                                                     settings, alpha)
                         for s in shifts}).T.rename_axis('shift')


def fit_mtrf(x, y, settings, alpha, names):
    '''
    Multivariate TRF: `x` is (n_times, n_features), fit jointly. Returns a
    DataFrame of weights indexed by lag, one column per feature.
    '''
    rf = fit_rf(x[:, np.newaxis, :], y[:, np.newaxis, np.newaxis], settings,
                alpha)
    lags = pd.Index(rf.delays_ / settings['fs'], name='lag')
    return pd.DataFrame(np.asarray(rf.coef_).reshape(len(names), -1).T,
                        index=lags, columns=names)


def null_mtrfs(x, y, settings, alpha, names, n_null=N_NULL, seed=0):
    '''
    As `null_trfs`, for the multivariate TRF. Indexed by shift and lag, one
    column per feature.
    '''
    shifts = null_shifts(len(y), n_null, seed)
    return pd.concat({s / settings['fs']: fit_mtrf(x, np.roll(y, s), settings,
                                                   alpha, names)
                      for s in shifts}, names=['shift'])


def window_rms(trf, window):
    '''
    RMS of a TRF (Series indexed by lag) or of each null TRF (DataFrame, one
    column per lag) within `window` (s).
    '''
    lag = trf.index if isinstance(trf, pd.Series) else trf.columns
    m = (lag >= window[0]) & (lag <= window[1])
    values = trf.values[..., m] if isinstance(trf, pd.DataFrame) \
        else trf.values[m]
    return np.sqrt(np.mean(values ** 2, axis=-1))


def null_floor(null, percentile=NULL_FLOOR_PERCENTILE):
    '''
    Null floor of each feature of a multivariate TRF: `percentile` of the
    magnitude of its null weights (`null` is indexed by shift and lag, one
    column per feature).

    Pooled over lags as well as shifts, since N_NULL shifts are too few to
    estimate the tail at each lag. It is not corrected for the number of
    weights, so about 100 - `percentile` % of them exceed it by chance.
    '''
    return null.abs().quantile(percentile / 100)


def compare_to_null(rms, null_rms):
    '''
    SNR (dB) and z of the response window's RMS against the null
    distribution. (With N_NULL nulls, an empirical p could be no smaller than
    1 / (N_NULL + 1), so z is reported instead.)
    '''
    snr = 20 * np.log10(rms / np.sqrt(np.mean(null_rms ** 2)))
    z = (rms - null_rms.mean()) / null_rms.std(ddof=1)
    return float(snr), float(z)


################################################################################
# Microphone: impulse response of the output chain and checks of the trials
################################################################################
def load_mic(mic):
    '''
    Microphone decimated to MIC_FS and high-passed, in Pa (V if its
    calibration is not flat).
    '''
    q = int(round(mic.fs / MIC_FS))
    if not np.isclose(mic.fs / q, MIC_FS):
        raise ValueError(f'{MIC_FS} Hz is not an integer decimation of '
                         f'{mic.fs} Hz')
    x = decimate_signal(mic, q)
    x = bandpass(x, MIC_FS, (MIC_HIGHPASS, None))
    cal = mic.get_calibration()
    if hasattr(cal, 'sensitivity') and np.ndim(cal.sensitivity) == 0:
        # Sensitivity is dB SPL for 1 Vrms
        x = x * 20e-6 * 10 ** (cal.sensitivity / 20)
        unit = 'Pa'
    else:
        unit = 'V'
    return x, unit


def fit_impulse_response(events, load_stim, mic_signal, t_start, t_end):
    '''
    Impulse response from the drive voltage to the sound pressure at the
    microphone, as a TRF.

    Returns
    -------
    ir : pd.Series
        Impulse response (Pa per V per sample, i.e., its DFT is the transfer
        function in Pa per V), indexed by lag (s).
    scores : pd.DataFrame
        Cross-validation (held-out r for each ridge parameter and fold).
    stimulus_psd : pd.Series
        Power spectral density (dB re peak) of the drive voltage.
    alpha : float
        Ridge parameter chosen.
    '''
    settings = IMPULSE_RESPONSE
    fs = settings['fs']
    t_end = min(t_end, t_start + settings['max_duration'])
    x_full = build_regressors(events, load_stim, len(mic_signal),
                              settings)['waveform']
    i0, i1 = int(round(t_start * fs)), int(round(t_end * fs))
    x, y = x_full[i0:i1], mic_signal[i0:i1]
    # Fit z-scored (so the ridge parameters are on the same scale as for the
    # EEG), then rescale to Pa per V.
    xz, yz = zscore(x), zscore(y)
    scores = cross_validate(xz, yz, settings)
    mean_r = scores.groupby('alpha')['r'].mean()
    alpha = mean_r.idxmax()
    ir = fit_trf(xz, yz, settings, alpha) * y.std() / x.std()
    f, pxx = signal.welch(x, fs=fs, nperseg=4096)
    stimulus_psd = pd.Series(10 * np.log10(pxx / pxx.max()),
                             index=pd.Index(f, name='frequency'))
    return ir, scores, stimulus_psd, alpha


def ir_onset(ir, threshold):
    '''
    First lag at which the impulse response reaches `threshold` times its
    peak magnitude.
    '''
    a = ir.abs()
    return float(a.index[np.argmax(a.values >= threshold * a.max())])


def transfer_function(ir, fs, n_fft=2 ** 14):
    '''
    Transfer function (dB SPL for 1 Vrms, if the impulse response is in Pa
    per V).
    '''
    h = np.fft.rfft(ir.values, n_fft)
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    return pd.Series(20 * np.log10(np.abs(h) / 20e-6),
                     index=pd.Index(f, name='frequency'))


def calibration_db(calibration, frequency):
    return np.interp(frequency, calibration.index, calibration.values)


def predict_mic(v, ir, n, fs=MIC_FS):
    '''
    Microphone signal predicted from the drive voltage `v` (at `fs`, from the
    trial's onset) through the impulse response `ir`, `n` samples from the
    onset.
    '''
    lag0 = int(round(ir.index[0] * fs))
    full = np.convolve(v, ir.values)
    pred = np.zeros(n)
    # full[j] is at sample j + lag0 re the onset
    segment = full[max(-lag0, 0):max(-lag0, 0) + n]
    pred[max(lag0, 0):max(lag0, 0) + len(segment)] = \
        segment[:n - max(lag0, 0)]
    return pred


def phase_delay(x, reference, fs, band, nperseg=2048):
    '''
    Delay (s) of `x` re `reference` from the slope of the phase of their
    cross-spectrum over `band` (Hz), weighted by coherence.

    Unlike the peak of the cross-correlation, which is broad and lopsided
    for sounds whose power is mostly at low frequencies (so its position,
    interpolated or not, is off by up to a sample), this uses the timing at
    every frequency where the two are coherent. The phase wraps for delays
    of more than half a period at the top of `band`, so `x` should first be
    aligned to the nearest sample (see `check_microphone`).
    '''
    f, pxy = signal.csd(reference, x, fs=fs, nperseg=nperseg)
    _, pxx = signal.welch(reference, fs=fs, nperseg=nperseg)
    _, pyy = signal.welch(x, fs=fs, nperseg=nperseg)
    sel = (f >= band[0]) & (f <= band[1]) & (pxx > 0) & (pyy > 0)
    f, pxy = f[sel], pxy[sel]
    coherence = np.abs(pxy) ** 2 / (pxx[sel] * pyy[sel])
    # Weight each frequency by its signal-to-noise ratio
    weight = coherence / np.clip(1 - coherence, 1e-6, None)
    phase = np.unwrap(np.angle(pxy))
    # phase = -2 pi f delay (a line through the origin)
    slope = np.sum(weight * f * phase) / np.sum(weight * f ** 2)
    return float(-slope / (2 * np.pi))


def check_microphone(mic_signal, unit, events, load_stim, ir, acoustic_delay,
                     calibration):
    '''
    Check each trial against the microphone signal predicted from its sound
    file, and measure its level.

    Parameters
    ----------
    mic_signal : array
        Microphone at MIC_FS (see `load_mic`).
    unit : {'Pa', 'V'}
        Unit of `mic_signal`.
    ir : pd.Series
        Impulse response from the drive voltage to `mic_signal` (see
        `fit_impulse_response`).
    acoustic_delay : float
        The level is measured over the trial's duration from this long after
        its onset (s).
    calibration : {None, pd.Series}
        Speaker calibration (dB SPL for 1 Vrms, indexed by frequency). If
        given, the level is predicted from the drive voltage with the
        calibration at 1 kHz (`level_1khz`) and with the whole calibration
        weighted by the trial's spectrum (`level_calibration`).

    Returns
    -------
    df : pd.DataFrame
        One row per trial: `prediction_r` (correlation with the prediction
        at lag 0), `prediction_lag` (lag of the microphone re the
        prediction, s, to a fraction of a sample),
        `trial_gain_db` and `window_gain_min_db` / `window_gain_max_db`
        (level re the prediction over the trial and in its quietest and
        loudest windows, re the median over trials), `n_pauses`,
        `pause_residual_median` / `pause_residual_max` (level of the residual
        in the pauses, in dB SPL, or dB re 1 V if the microphone is not
        calibrated), the levels and `flagged` / `flag_reason` (see
        `MIC_CHECK`).
    '''
    settings = MIC_CHECK
    fs = MIC_FS
    n_lag = int(round(settings['max_lag'] * fs))
    n_window = int(round(settings['window'] * fs))
    n_quiet = int(round(settings['quiet_window'] * fs))
    n_tail = int(round(ir.index[-1] * fs))
    reference = 20e-6 if unit == 'Pa' else 1
    rows = []
    for _, event in events.iterrows():
        x = load_stim(event)
        wav_fs = event['wav_fs']
        v_wav = x * event['scale_factor']
        v = resample(v_wav, wav_fs, fs)
        # From the sample at or after the onset (see `onset_position`)
        i0, delay = onset_position(event['onset'], fs)
        if delay:
            v = fractional_delay(v, delay)
        n = len(v) + n_tail
        pred = predict_mic(v, ir, n, fs)
        m = mic_signal[i0:i0 + n]
        pred = pred[:len(m)]

        # Lag to the nearest sample from the peak of the cross-correlation
        # (signed, since the polarity is in the prediction), then to a
        # fraction of a sample from the phase (see `phase_delay`).
        lb = max(i0 - n_lag, 0)
        extended = mic_signal[lb:i0 + len(m) + n_lag]
        cc = signal.correlate(extended, pred, 'valid')
        coarse = int(np.argmax(cc)) - (i0 - lb)
        aligned = mic_signal[i0 + coarse:i0 + coarse + len(pred)]
        lag = coarse + fs * phase_delay(aligned, pred[:len(aligned)], fs,
                                        settings['delay_band'])

        n_win = len(m) // n_window
        pw = pred[:n_win * n_window].reshape(n_win, n_window).std(axis=1)
        mw = m[:n_win * n_window].reshape(n_win, n_window).std(axis=1)
        active = pw >= pw.max() * 10 ** (settings['active_db'] / 20)
        window_gain = 20 * np.log10(mw[active] / pw[active])

        # Residual in the pauses (shorter windows, since pauses are short)
        n_win = len(m) // n_quiet
        pq = pred[:n_win * n_quiet].reshape(n_win, n_quiet).std(axis=1)
        rq = (m - pred)[:n_win * n_quiet].reshape(n_win, n_quiet).std(axis=1)
        quiet = pq < pq.max() * 10 ** (settings['quiet_db'] / 20)

        i_delay = int(round(acoustic_delay * fs))
        n_trial = int(round(event['duration'] * fs))
        trial = mic_signal[i0 + i_delay:i0 + i_delay + n_trial]
        rms = np.sqrt(np.mean(trial ** 2))
        row = {
            'trial_index': int(event['trial_index']),
            'onset': event['onset'],
            'prediction_r': np.corrcoef(pred, m)[0, 1],
            'prediction_lag': lag / fs,
            'trial_gain_db': 20 * np.log10(m.std() / pred.std()),
            'window_gain_min_db': window_gain.min(),
            'window_gain_max_db': window_gain.max(),
            'n_pauses': int(quiet.sum()),
            'pause_residual_median': 20 * np.log10(
                np.median(rq[quiet]) / reference) if quiet.any() else np.nan,
            'pause_residual_max': 20 * np.log10(
                rq[quiet].max() / reference) if quiet.any() else np.nan,
            'level_measured': 20 * np.log10(rms / reference),
            'level_requested': event['level'],
        }
        if calibration is not None:
            # Power spectral density of the drive voltage over the trial
            f, psd = signal.welch(v_wav, fs=wav_fs,
                                  nperseg=min(2048, len(v_wav)))
            df = f[1] - f[0]
            row['level_1khz'] = 10 * np.log10(np.sum(psd) * df) + \
                calibration_db(calibration, 1e3)
            row['level_calibration'] = 10 * np.log10(
                np.sum(psd * 10 ** (calibration_db(calibration, f) / 10))
                * df)
        rows.append(row)

    df = pd.DataFrame(rows)
    # Gains re the median over trials, so a level error common to all trials
    # (e.g., the calibration) is not flagged here.
    median_gain = df['trial_gain_db'].median()
    for c in ('trial_gain_db', 'window_gain_min_db', 'window_gain_max_db'):
        df[c] -= median_gain
    if calibration is not None:
        df['measured_minus_1khz'] = df['level_measured'] - df['level_1khz']
        df['measured_minus_calibration'] = \
            df['level_measured'] - df['level_calibration']
    return flag(df, {
        'timing': df['prediction_lag'].abs() > settings['lag_tolerance'],
        'mismatch': df['prediction_r'] < settings['min_r'],
        'dropout': df['window_gain_min_db'] < -settings['max_window_gain_db'],
        'extra sound': df['window_gain_max_db']
        > settings['max_window_gain_db'],
        'noise in pauses': df['pause_residual_max']
        > df['pause_residual_max'].median() + settings['max_quiet_db'],
    })


def flag(df, checks):
    '''
    Add `flag_reason` (names of the `checks`, a dict of name -> boolean
    Series, that failed) and `flagged` to `df`.
    '''
    df = df.copy()
    df['flag_reason'] = [
        ', '.join(name for name, failed in checks.items() if failed.iloc[i])
        for i in range(len(df))
    ]
    df['flagged'] = df['flag_reason'] != ''
    return df


################################################################################
# EEG check
################################################################################
def check_eeg(y, fs, events):
    '''
    RMS of the EEG `y` (filtered, at `fs`, from the start of the recording)
    over each trial and in its loudest window (see `EEG_CHECK`), in dB re
    the median over trials of the trial RMS. Indexed by trial.
    '''
    n_window = int(round(EEG_CHECK['window'] * fs))
    rows = []
    for _, event in events.iterrows():
        x = y[int(round(event['onset'] * fs)):int(round(event['end'] * fs))]
        n = len(x) // n_window
        windows = x[:n * n_window].reshape(n, n_window).std(axis=1) if n \
            else np.array([x.std()])
        rows.append({
            'trial_index': int(event['trial_index']),
            'rms_db': 20 * np.log10(x.std()),
            'max_window_db': 20 * np.log10(windows.max()),
        })
    df = pd.DataFrame(rows).set_index('trial_index')
    return df - df['rms_db'].median()


def flag_eeg(eeg_checks):
    '''
    Combine the EEG checks of each band (a dict of band -> `check_eeg`) and
    flag trials (see `EEG_CHECK`): "noisy <band>" if the trial's RMS is too
    high, "artifact <band>" if only a window's is.
    '''
    df = pd.concat(eeg_checks, axis=1, names=['band', 'measure'])
    reasons = []
    for _, row in df.iterrows():
        r = []
        for band in eeg_checks:
            if row[band, 'rms_db'] > EEG_CHECK['max_trial_db']:
                r.append(f'noisy {band}')
            elif row[band, 'max_window_db'] > EEG_CHECK['max_window_db']:
                r.append(f'artifact {band}')
        reasons.append(', '.join(r))
    df.columns = [f'{b} {m}' for b, m in df.columns]
    df['flag_reason'] = reasons
    df['flagged'] = df['flag_reason'] != ''
    return df.reset_index()


def report_flags(df, name, summary, settings):
    '''
    Log the flagged trials and add them to the summary (as `name`).
    '''
    flagged = df.query('flagged')
    summary.setdefault(name, {})
    summary[name]['settings'] = settings
    summary[name]['n_flagged'] = len(flagged)
    summary[name]['flagged'] = [
        {'trial_index': int(r['trial_index']), 'reason': r['flag_reason']}
        for _, r in flagged.iterrows()
    ]
    if len(flagged):
        log.warning('%s: %d of %d trials flagged (reported, not excluded '
                    'from the fits): %s', name, len(flagged), len(df),
                    '; '.join(f'{r.trial_index} ({r.flag_reason})'
                              for r in flagged.itertuples()))
    else:
        log.info('%s: no trials flagged', name)


################################################################################
# Plots
################################################################################
def plot_cv(ax, models):
    '''
    Cross-validation: held-out r for each ridge parameter. `models` is a list
    of (scores, color, label, best_alpha) (best_alpha None to leave it
    unmarked).
    '''
    for scores, color, label, best in models:
        summary = scores.groupby('alpha')['r'].agg(['mean', 'sem'])
        ax.errorbar(summary.index, summary['mean'], summary['sem'],
                    marker='o', color=color, label=label)
        if best is not None:
            ax.axvline(best, color=color, ls='--', lw=0.75)
    ax.set_xscale('log')
    ax.set_xlabel('Ridge parameter (relative to n samples)')
    ax.set_ylabel('Held-out r (mean ± SEM)')
    ax.set_title('Cross-validation')
    if len(models) > 1:
        ax.legend(fontsize='small')


def plot_lag_markers(ax, acoustic_delay):
    ax.axvline(0, color='0.5', lw=0.5)
    if acoustic_delay is not None:
        ax.axvline(acoustic_delay * 1e3, color='C1', ls='--', lw=0.75,
                   label=f'Acoustic delay {acoustic_delay*1e3:.2f} ms')


def plot_trf(axes, name, trfs, null, scores, best_alpha, settings,
             acoustic_delay, window, result):
    '''
    Univariate TRF on `axes[0]` and cross-validation on `axes[1]`. `trfs` has
    a column per feature and `mean`, the TRF averaged across them.
    '''
    ax = axes[0]
    lag = trfs.index.values * 1e3
    lb, ub = np.percentile(null.values, [2.5, 97.5], axis=0)
    ax.axvspan(*np.array(window) * 1e3, color='C0', alpha=0.08,
               label='Response window')
    ax.fill_between(lag, lb, ub, color='0.8', label='Null (95%)')
    features = [c for c in trfs.columns if c != 'mean']
    if len(features) > 1:
        for c in features:
            ax.plot(lag, trfs[c].values, lw=0.75, alpha=0.6, label=c)
    ax.plot(lag, trfs['mean'].values, 'k', lw=1.5,
            label='TRF (mean)' if len(features) > 1 else 'TRF')
    plot_lag_markers(ax, acoustic_delay)
    ax.axhline(0, color='0.5', lw=0.5)
    ax.set_xlim(*np.array(settings['plot_window']) * 1e3)
    ax.set_xlabel('Lag re electrical onset (ms)')
    ax.set_ylabel('Weight (z per z)')
    ax.set_title(f'{name}: z = {result["z_null"]:.1f} re null')
    ax.legend(fontsize='small')
    plot_cv(axes[1], [(scores, 'k', 'TRF', best_alpha)])


def plot_mtrf(axes, name, trf, null, scores, baseline_scores, settings,
              acoustic_delay, window, result, mask_null=False):
    '''
    Multivariate TRF: weights of each band on `axes[0]`, their mean on
    `axes[1]` and cross-validation (with the univariate baseline) on
    `axes[2]`. `null` is indexed by shift and lag. If `mask_null`, weights
    that do not exceed the band's `null_floor` are gray.
    '''
    lag = trf.index.values * 1e3
    ax = axes[0]
    vmax = np.abs(trf.values).max()
    shown = trf
    title = f'{name}: weights'
    if mask_null:
        # Weights within the null are NaN, so the gray background (as the
        # null in the other plots) shows through. White would look like a
        # weight near 0.
        shown = trf.where(trf.abs().gt(null_floor(null), axis='columns'))
        ax.set_facecolor('0.8')
        title += f' (gray: within {NULL_FLOOR_PERCENTILE}% null)'
    mesh = ax.pcolormesh(lag, np.arange(trf.shape[1]), shown.values.T,
                         cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                         shading='nearest')
    ax.set_yticks(np.arange(trf.shape[1]))
    ax.set_yticklabels(trf.columns, fontsize='x-small')
    ax.set_xlim(*np.array(settings['plot_window']) * 1e3)
    if acoustic_delay is not None:
        ax.axvline(acoustic_delay * 1e3, color='k', ls='--', lw=0.75)
    ax.set_xlabel('Lag re electrical onset (ms)')
    ax.set_ylabel('Band (center)')
    ax.set_title(title)
    # Inset, so the colorbar stays next to the heatmap whatever the widths of
    # the columns (set by the other rows of `plot_trfs`).
    cax = ax.inset_axes([1.02, 0, 0.03, 1])
    ax.figure.colorbar(mesh, cax=cax)

    ax = axes[1]
    null_mean = null.mean(axis=1).unstack('lag')
    lb, ub = np.percentile(null_mean.values, [2.5, 97.5], axis=0)
    ax.axvspan(*np.array(window) * 1e3, color='C0', alpha=0.08,
               label='Response window')
    ax.fill_between(lag, lb, ub, color='0.8', label='Null (95%)')
    ax.plot(lag, trf.mean(axis=1).values, 'k', lw=1.5,
            label='Mean across bands')
    plot_lag_markers(ax, acoustic_delay)
    ax.axhline(0, color='0.5', lw=0.5)
    ax.set_xlim(*np.array(settings['plot_window']) * 1e3)
    ax.set_xlabel('Lag re electrical onset (ms)')
    ax.set_ylabel('Weight (z per z)')
    ax.set_title(f'{name}: mean across bands, z = {result["z_null"]:.1f} '
                 're null')
    ax.legend(fontsize='small')

    baseline = result['baseline']
    plot_cv(axes[2], [
        (scores, 'k', 'mTRF (bands)', result['alpha']),
        (baseline_scores, 'C0', f'{baseline["feature"]} (baseline)',
         baseline['alpha']),
    ])
    d = result['r_minus_baseline']
    axes[2].set_title(f'Cross-validation: mTRF - baseline r '
                      f'{d["mean"]:+.4f}\n(better in {d["n_folds_better"]} '
                      f'of {len(d["per_fold"])} folds)')


def plot_trfs(plots, mask_null=False):
    '''
    All the TRFs in one figure, one row per analysis (`plots` is a list of
    what `run_trf` and `run_mtrf` return). The cross-validation is in the
    last column. `mask_null` is passed to `plot_mtrf`.
    '''
    figure = plt.figure(figsize=(17, 4 * len(plots)), constrained_layout=True)
    grid = figure.add_gridspec(len(plots), 3)
    for row, (kind, kwargs) in enumerate(plots):
        if kind == 'mtrf':
            axes = [figure.add_subplot(grid[row, i]) for i in range(3)]
            plot_mtrf(axes, mask_null=mask_null, **kwargs)
        else:
            axes = [figure.add_subplot(grid[row, 0:2]),
                    figure.add_subplot(grid[row, 2])]
            plot_trf(axes, **kwargs)
    return figure


def plot_flagged(ax, df, column, scale=1, color='k', label=None):
    '''
    Per-trial values, with flagged trials circled.
    '''
    t = df['trial_index']
    flagged = df['flagged']
    ax.plot(t[~flagged], df[column][~flagged] * scale, '.', color=color,
            label=label)
    ax.plot(t[flagged], df[column][flagged] * scale, 'o', mfc='none',
            color='C3')
    ax.set_xlabel('Trial')


def plot_impulse_response(axes, ir, tf, stimulus_psd, calibration,
                          acoustic_delay, unit):
    '''
    Impulse response on `axes[0]`, a zoom on its onset on `axes[1]` and the
    transfer function on `axes[2]`.
    '''
    ax = axes[0]
    ax.plot(ir.index * 1e3, ir.values, 'k', lw=1)
    plot_lag_markers(ax, acoustic_delay)
    ax.set_xlabel('Lag re electrical onset (ms)')
    ax.set_ylabel(f'{unit} per V')
    ax.set_title('Impulse response (drive -> microphone)')
    ax.legend(fontsize='small')

    ax = axes[1]
    ax.plot(ir.index * 1e3, ir.values, 'k', lw=1)
    peak = ir.abs().idxmax()
    ax.set_xlim((peak - 0.002) * 1e3, (peak + 0.004) * 1e3)
    ax.axvline(peak * 1e3, color='C3', ls=':',
               label=f'Peak {peak*1e3:.2f} ms')
    plot_lag_markers(ax, acoustic_delay)
    ax.legend(fontsize='small')
    ax.set_xlabel('Lag re electrical onset (ms)')
    ax.set_title('Zoom on the direct sound')

    ax = axes[2]
    floor = -IMPULSE_RESPONSE['stimulus_floor_db']
    psd = stimulus_psd.reindex(tf.index, method='nearest')
    low = psd < floor
    ax.fill_between(tf.index, 0, 1, where=low.values, color='0.9',
                    transform=ax.get_xaxis_transform(),
                    label=f'Stimulus < {floor} dB re peak')
    ax.plot(tf.index, tf.values, 'k', lw=1, label='Measured')
    if calibration is not None:
        name, cal = calibration
        ax.plot(cal.index, cal.values, 'C0', lw=1,
                label=f'Calibration ({name})')
    ax.set_xscale('log')
    ax.set_xlim(50, MIC_FS / 2)
    valid = tf[~low.values & (tf.index >= 50)]
    if len(valid):
        ax.set_ylim(valid.min() - 20, valid.max() + 10)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('dB SPL for 1 Vrms')
    ax.set_title('Transfer function')
    ax.legend(fontsize='small')


def plot_mic(axes, mic_check):
    '''
    Per-trial microphone checks on `axes[0:5]`: correlation and lag re the
    prediction, level re the prediction, residual in the pauses and level re
    the calibration.
    '''
    settings = MIC_CHECK
    ax = axes[0]
    plot_flagged(ax, mic_check, 'prediction_r')
    ax.axhline(settings['min_r'], color='C3', ls=':')
    ax.set_ylabel('Correlation')
    ax.set_title('Mic vs. prediction: correlation')

    ax = axes[1]
    plot_flagged(ax, mic_check, 'prediction_lag', scale=1e6)
    for sign in (-1, 1):
        ax.axhline(sign * settings['lag_tolerance'] * 1e6, color='C3',
                   ls=':')
    ax.set_ylabel('Lag (µs)')
    ax.set_title('Mic vs. prediction: lag')

    ax = axes[2]
    plot_flagged(ax, mic_check, 'window_gain_min_db', label='Quietest window')
    plot_flagged(ax, mic_check, 'window_gain_max_db', color='0.5',
                 label='Loudest window')
    for sign in (-1, 1):
        ax.axhline(sign * settings['max_window_gain_db'], color='C3', ls=':')
    ax.set_ylabel('dB re median trial')
    ax.set_title('Mic vs. prediction: level')
    ax.legend(fontsize='small')

    ax = axes[3]
    plot_flagged(ax, mic_check, 'pause_residual_max', label='Loudest pause')
    plot_flagged(ax, mic_check, 'pause_residual_median', color='0.5',
                 label='Median pause')
    ax.axhline(mic_check['pause_residual_max'].median()
               + settings['max_quiet_db'], color='C3', ls=':')
    ax.set_ylabel('dB SPL')
    ax.set_title('Mic: residual in pauses (extra sound)')
    ax.legend(fontsize='small')

    ax = axes[4]
    t = mic_check['trial_index']
    if 'measured_minus_1khz' in mic_check:
        ax.plot(t, mic_check['measured_minus_1khz'], '.', color='C3',
                label='re calibration at 1 kHz')
        ax.plot(t, mic_check['measured_minus_calibration'], '.', color='k',
                label='re whole calibration')
        ax.legend(fontsize='small')
        ax.set_ylabel('Measured - predicted (dB)')
    else:
        ax.plot(t, mic_check['level_measured'], 'k.')
        ax.set_ylabel('Measured (dB)')
    ax.axhline(0, color='0.5', lw=0.5)
    ax.set_xlabel('Trial')
    ax.set_title('Mic: level vs. calibration')


def plot_eeg_check(axes, eeg_check, bands):
    '''
    Per-trial EEG RMS, one band per axis.
    '''
    for ax, band in zip(axes, bands):
        plot_flagged(ax, eeg_check, f'{band} rms_db', label='Trial')
        plot_flagged(ax, eeg_check, f'{band} max_window_db', color='0.5',
                     label='Loudest window')
        ax.axhline(EEG_CHECK['max_trial_db'], color='k', ls=':')
        ax.axhline(EEG_CHECK['max_window_db'], color='0.5', ls=':')
        ax.set_title(f'EEG {band}: RMS')
        ax.set_ylabel('dB re median trial')
        ax.legend(fontsize='small')


def plot_checks(impulse_response, mic_check, eeg_check, bands, title=''):
    '''
    The checks of the stimulus and the recording in one figure: impulse
    response and transfer function (first row), microphone (second row and
    start of the third) and EEG (rest of the third row). Without the
    microphone (`impulse_response` and `mic_check` None), only the EEG.
    '''
    def n_flagged(df):
        n = int(df['flagged'].sum())
        return f'{n} of {len(df)} trials flagged' if n else 'none flagged'

    if title:
        title += '\n'
    if mic_check is None:
        figure, axes = plt.subplots(1, len(bands),
                                    figsize=(5 * len(bands), 4),
                                    squeeze=False, constrained_layout=True)
        plot_eeg_check(axes[0], eeg_check, bands)
        figure.suptitle(f'{title}EEG: {n_flagged(eeg_check)} (circled)')
        return figure

    n_cols = max(4, 1 + len(bands))
    figure = plt.figure(figsize=(5 * n_cols, 12), constrained_layout=True)
    grid = figure.add_gridspec(3, n_cols)
    ir_axes = [figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]),
               figure.add_subplot(grid[0, 2:])]
    plot_impulse_response(ir_axes, **impulse_response)
    mic_axes = [figure.add_subplot(grid[1, i]) for i in range(4)] + \
        [figure.add_subplot(grid[2, 0])]
    plot_mic(mic_axes, mic_check)
    eeg_axes = [figure.add_subplot(grid[2, 1 + i]) for i in range(len(bands))]
    plot_eeg_check(eeg_axes, eeg_check, bands)
    figure.suptitle(f'{title}Mic: {n_flagged(mic_check)}. EEG: '
                    f'{n_flagged(eeg_check)}. Flagged trials are circled.')
    return figure


def save_figure(manager, figure, pdf_suffix, png_suffix):
    manager.save_fig(figure, pdf_suffix, add_filename=False)
    figure.savefig(manager.get_proc_filename(png_suffix), dpi=100,
                   bbox_inches='tight')
    plt.close(figure)


def save_trf_figure(manager, plots, mask_null=False):
    '''
    Plot the TRFs (see `plot_trfs`) and save the figure.
    '''
    figure = plot_trfs(plots, mask_null)
    figure.suptitle(manager.get_proc_filename(SUFFIXES['figure']).stem)
    save_figure(manager, figure, SUFFIXES['figure'], SUFFIXES['figure_png'])


def load_trf_plots(manager):
    '''
    What `plot_trfs` needs (as returned by `run_trf` and `run_mtrf`), from
    the files saved by `process_file`.
    '''
    def load(loader, product, name):
        filename = manager.get_proc_filename(analysis_suffix(product, name))
        return loader(filename, name)

    summary = trf_loaders.summary(
        manager.get_proc_filename(SUFFIXES['summary']))
    plots = []
    for name, result in summary['analyses'].items():
        trf = load(trf_loaders.trf, 'trf', name)
        scores = load(trf_loaders.cross_validation, 'cv', name)
        kwargs = dict(name=name, null=load(trf_loaders.null, 'null', name),
                      settings=result['settings'],
                      acoustic_delay=summary.get('acoustic_delay') or None,
                      window=result['response_window'], result=result)
        if result['settings'].get('multivariate', False):
            is_mtrf = scores['model'] == 'mtrf'
            plots.append(('mtrf', dict(trf=trf.drop(columns='mean'),
                                       scores=scores[is_mtrf],
                                       baseline_scores=scores[~is_mtrf],
                                       **kwargs)))
        else:
            plots.append(('trf', dict(trfs=trf, scores=scores,
                                      best_alpha=mean_best_alpha(scores),
                                      **kwargs)))
    return plots


def replot(filename, manager, mask_null=False):
    '''
    Redraw the TRF figure (not the checks figure) of a recording from the
    files saved by `process_file`. Needs neither the sound files nor the
    EEG. Skips recordings that have not been analyzed. `mask_null` is as in
    `process_file`.
    '''
    if not manager.is_processed(SUFFIXES['summary']):
        log.warning('%s has not been analyzed; nothing to replot', filename)
        return
    save_trf_figure(manager, load_trf_plots(manager), mask_null)


################################################################################
# Analysis
################################################################################
def mean_best_alpha(scores):
    '''
    Best ridge parameter of each feature of a univariate TRF, averaged across
    features.
    '''
    return scores.groupby(['feature', 'alpha'])['r'].mean() \
        .groupby('feature').idxmax().str[1].mean()


def run_trf(label, settings, regressors, y, delay, manager, summary):
    '''
    Fit, test against the null and save the univariate TRF of each feature
    in `regressors` (averaged across features as in Maddox & Lee 2018).

    `delay` (the acoustic delay) is added to the response window. Returns
    what `plot_trfs` needs to plot it.
    '''
    trfs, nulls, all_scores = {}, {}, []
    result = summary['analyses'].setdefault(label, {})
    for feature, x in regressors.items():
        x = zscore(x)
        scores = cross_validate(x, y, settings)
        scores.insert(0, 'feature', feature)
        all_scores.append(scores)
        mean_r = scores.groupby('alpha')['r'].mean()
        best_alpha = mean_r.idxmax()
        log.info('%s/%s: alpha %g, held-out r %.4f', label, feature,
                 best_alpha, mean_r.max())
        trfs[feature] = fit_trf(x, y, settings, best_alpha)
        nulls[feature] = null_trfs(x, y, settings, best_alpha)
        result[feature] = {'alpha': float(best_alpha),
                           'r': float(mean_r.max())}

    trf = pd.concat(trfs, axis=1).mean(axis=1)
    null = sum(nulls.values()) / len(nulls)
    scores = pd.concat(all_scores)
    window = tuple(t + delay for t in settings['response_window'])
    snr, z = compare_to_null(window_rms(trf, window), window_rms(null, window))
    result.update({
        'response_window': window,
        'snr_db': snr,
        'z_null': z,
        'n_null': len(null),
        'settings': settings,
    })
    log.info('%s: SNR %.1f dB re null, z = %.1f', label, snr, z)

    out = pd.concat(trfs, axis=1)
    out['mean'] = trf
    manager.save_df(out, analysis_suffix('trf', label))
    manager.save_df(null, analysis_suffix('null', label))
    manager.save_df(scores, analysis_suffix('cv', label), index=False)
    return 'trf', dict(name=label, trfs=out, null=null, scores=scores,
                       best_alpha=mean_best_alpha(scores), settings=settings,
                       acoustic_delay=delay or None, window=window,
                       result=result)


def run_mtrf(label, settings, regressors, y, delay, manager, summary,
             baseline):
    '''
    Fit, test against the null and save the multivariate TRF of the features
    in `regressors`, and compare its prediction with the univariate
    `baseline` (e.g., the broadband envelope) on the same folds. Returns what
    `plot_trfs` needs to plot it.
    '''
    names = list(regressors)
    x = np.column_stack([zscore(regressors[n]) for n in names])
    scores = cross_validate(x, y, settings)
    mean_r = scores.groupby('alpha')['r'].mean()
    best_alpha = mean_r.idxmax()

    (b_name, b_x), = baseline.items()
    baseline_scores = cross_validate(zscore(b_x), y, settings)
    b_mean_r = baseline_scores.groupby('alpha')['r'].mean()
    b_alpha = b_mean_r.idxmax()
    # Paired difference across folds, each model at its own best alpha
    r_fold = scores.query('alpha == @best_alpha').set_index('fold')['r']
    b_fold = baseline_scores.query('alpha == @b_alpha').set_index('fold')['r']
    delta = r_fold - b_fold
    log.info('%s: alpha %g, held-out r %.4f (%s %.4f, difference %.4f, '
             '%d of %d folds better)', label, best_alpha, mean_r.max(),
             b_name, b_mean_r.max(), delta.mean(), (delta > 0).sum(),
             len(delta))

    trf = fit_mtrf(x, y, settings, best_alpha, names)
    null = null_mtrfs(x, y, settings, best_alpha, names)

    window = tuple(t + delay for t in settings['response_window'])
    m = (trf.index >= window[0]) & (trf.index <= window[1])
    rms = np.sqrt(np.mean(trf.values[m] ** 2))
    null_rms = null.groupby('shift').apply(
        lambda df: np.sqrt(np.mean(df.values[m] ** 2))).values
    snr, z = compare_to_null(rms, null_rms)
    log.info('%s: SNR %.1f dB re null, z = %.1f', label, snr, z)

    result = summary['analyses'][label] = {
        'alpha': float(best_alpha),
        'r': float(mean_r.max()),
        'baseline': {'feature': b_name, 'alpha': float(b_alpha),
                     'r': float(b_mean_r.max())},
        'r_minus_baseline': {'mean': float(delta.mean()),
                             'per_fold': delta.tolist(),
                             'n_folds_better': int((delta > 0).sum())},
        'response_window': window,
        'snr_db': snr,
        'z_null': z,
        'n_null': len(null_rms),
        'settings': settings,
    }

    out = trf.copy()
    out['mean'] = trf.mean(axis=1)
    manager.save_df(out, analysis_suffix('trf', label))
    manager.save_df(null, analysis_suffix('null', label))
    scores.insert(0, 'model', 'mtrf')
    baseline_scores.insert(0, 'model', b_name)
    manager.save_df(pd.concat([scores, baseline_scores]),
                    analysis_suffix('cv', label), index=False)
    return 'mtrf', dict(name=label, trf=trf, null=null, scores=scores,
                        baseline_scores=baseline_scores, settings=settings,
                        acoustic_delay=delay or None, window=window,
                        result=result)


def run_microphone(fh, mic, events, load_stim, t_start, t_end, manager,
                   summary):
    '''
    Impulse response of the output chain and checks of each trial with the
    microphone. Returns the acoustic delay, what `plot_checks` needs to plot
    the impulse response and the microphone checks.
    '''
    log.info('Decimating microphone to %d Hz', MIC_FS)
    mic_signal, mic_unit = load_mic(mic)

    log.info('Fitting impulse response of the output chain')
    ir, ir_scores, stim_psd, ir_alpha = fit_impulse_response(
        events, load_stim, mic_signal, t_start, t_end)
    acoustic_delay = ir_onset(ir, IMPULSE_RESPONSE['onset_threshold'])
    summary['acoustic_delay'] = acoustic_delay
    tf = transfer_function(ir, MIC_FS)
    calibration = fh.speaker_calibration()
    manager.save_df(ir.rename('impulse_response'),
                    SUFFIXES['impulse_response'])
    manager.save_df(ir_scores, SUFFIXES['impulse_response_cv'], index=False)
    tf_df = pd.DataFrame({'measured': tf})
    tf_df['stimulus_psd_db_re_peak'] = \
        stim_psd.reindex(tf.index, method='nearest').values
    if calibration is not None:
        tf_df['calibration'] = calibration_db(calibration[1], tf.index)
    manager.save_df(tf_df, SUFFIXES['transfer_function'])
    ir_r = ir_scores.groupby('alpha')['r'].mean()
    summary['impulse_response'] = {
        'unit': f'{mic_unit} per V',
        'onset': acoustic_delay,
        'peak_lag': float(ir.abs().idxmax()),
        'alpha': float(ir_alpha),
        'r': float(ir_r.max()),
        'settings': IMPULSE_RESPONSE,
    }
    if calibration is not None and mic_unit == 'Pa':
        # Difference in the level the stimulus would have, i.e., the
        # difference in gain weighted by the stimulus spectrum.
        p = 10 ** (tf_df['stimulus_psd_db_re_peak'] / 10)
        gain = {k: 10 * np.log10(np.sum(p * 10 ** (tf_df[k] / 10)))
                for k in ('measured', 'calibration')}
        summary['impulse_response']['measured_minus_calibration_db'] = \
            float(gain['measured'] - gain['calibration'])
    log.info('Impulse response: onset %.2f ms, peak %.2f ms, held-out r %.3f',
             acoustic_delay * 1e3, ir.abs().idxmax() * 1e3, ir_r.max())

    log.info('Checking the stimulus with the microphone')
    mic_check = check_microphone(
        mic_signal, mic_unit, events, load_stim, ir, acoustic_delay,
        None if calibration is None else calibration[1])
    manager.save_df(mic_check, SUFFIXES['mic_check'], index=False)
    summary['mic_check'] = {
        k: float(mic_check[k].median())
        for k in ('prediction_r', 'level_measured', 'pause_residual_max',
                  'measured_minus_1khz', 'measured_minus_calibration')
        if k in mic_check
    }
    report_flags(mic_check, 'mic_check', summary, MIC_CHECK)
    impulse_response = dict(ir=ir, tf=tf, stimulus_psd=stim_psd,
                            calibration=calibration,
                            acoustic_delay=acoustic_delay, unit=mic_unit)
    return acoustic_delay, impulse_response, mic_check


def process_file(filename, manager, stim_root, analyses=None, use_mic=True,
                 mask_null=False):
    '''
    Fit the TRFs of a recording and check its stimulus and EEG (see the
    module docstring).

    Parameters
    ----------
    stim_root : {str, Path}
        Folder the sound files in the events file are relative to (the
        playlist's folder).
    analyses : {None, list of str}
        Analyses (keys of `ANALYSES`) to run. If None, all.
    use_mic : bool
        If False, skip everything that uses the microphone (there is then no
        acoustic delay, so the response windows start at the electrical
        onset).
    mask_null : bool
        If True, the heatmap of the multivariate TRF shows only the weights
        that exceed the null floor (see `null_floor`). Affects only the
        figure.
    '''
    if analyses is None:
        analyses = list(ANALYSES)
    with manager.create_cb() as cb:
        fh = TRF(filename)
        eeg = fh.eeg
        events = fh.events
        complete = events.query('complete')
        log.info('%d trials, %d dropped (past the end of the EEG, %.1f s)',
                 len(events), (~events['complete']).sum(), fh.eeg_duration)
        load_stim = StimulusLoader(stim_root)

        summary = {
            'filename': str(filename),
            'stim_root': str(stim_root),
            'creation_time': dt.datetime.now().isoformat(),
            'version': {'cftsdata': cftsdata.__version__},
            'eeg_duration': fh.eeg_duration,
            'n_trials_logged': len(events),
            'n_trials_planned': len(fh.plan['trials']),
            'n_trials_analyzed': len(complete),
            'stimulus_duration_analyzed': float(complete['duration'].sum()),
            'settings': {'n_folds': N_FOLDS, 'alphas': ALPHAS,
                         'n_null': N_NULL},
            'analyses': {},
        }

        # Window of the recording analyzed: first onset to end of the last
        # complete trial (excludes the lead-in and any partial trial).
        t_start = complete['onset'].min()
        t_end = complete['end'].max()

        acoustic_delay, impulse_response, mic_check = None, None, None
        mic = fh.find_microphone() if use_mic else None
        if mic is not None:
            acoustic_delay, impulse_response, mic_check = run_microphone(
                fh, mic, complete, load_stim, t_start, t_end, manager,
                summary)
        cb(0.2)

        # Decimate once to the highest analysis rate, then further as needed.
        rates = sorted({ANALYSES[a]['fs'] for a in analyses}, reverse=True)
        q = int(round(eeg.fs / rates[0]))
        if not np.isclose(eeg.fs / q, rates[0]):
            raise ValueError(f'{rates[0]} Hz is not an integer decimation of '
                             f'{eeg.fs} Hz')
        log.info('Decimating EEG to %d Hz', rates[0])
        decimated = {rates[0]: decimate_signal(eeg, q)}
        for fs in rates[1:]:
            decimated[fs] = signal.resample_poly(
                decimated[rates[0]], 1, int(round(rates[0] / fs)))

        eeg_checks = {}
        trf_plots = []
        for i, name in enumerate(analyses):
            settings = ANALYSES[name]
            fs = settings['fs']
            log.info('Analysis %s at %d Hz', name, fs)
            y_full = bandpass(decimated[fs], fs, settings['eeg_band'])
            band = '{}-{} Hz'.format(*settings['eeg_band'])
            if band not in eeg_checks:
                eeg_checks[band] = check_eeg(y_full, fs, complete)
            i0, i1 = int(round(t_start * fs)), int(round(t_end * fs))
            y = zscore(y_full[i0:i1])

            def prepare(regressors):
                # Filtered as the EEG is, then cropped. Content the EEG's
                # filter removed (e.g., below 1 Hz) can't be predicted, and
                # left in the regressor the fit puts it in the edge lags.
                return {k: bandpass(v, fs, settings['eeg_band'])[i0:i1]
                        for k, v in regressors.items()}

            regressors = prepare(build_regressors(complete, load_stim,
                                                  len(y_full), settings))
            if settings.get('multivariate', False):
                # Univariate baseline for the multivariate TRF
                baseline_settings = {**settings, 'feature': 'envelope'}
                baseline = prepare(build_regressors(complete, load_stim,
                                                    len(y_full),
                                                    baseline_settings))
                trf_plots.append(run_mtrf(name, settings, regressors, y,
                                          acoustic_delay or 0, manager,
                                          summary, baseline))
            else:
                trf_plots.append(run_trf(name, settings, regressors, y,
                                         acoustic_delay or 0, manager,
                                         summary))
            cb(0.2 + 0.8 * (i + 1) / len(analyses))

        eeg_check = flag_eeg(eeg_checks)
        manager.save_df(eeg_check, SUFFIXES['eeg_check'], index=False)
        report_flags(eeg_check, 'eeg_check', summary, EEG_CHECK)

        save_trf_figure(manager, trf_plots, mask_null)
        title = manager.get_proc_filename(SUFFIXES['checks_figure']).stem
        save_figure(manager,
                    plot_checks(impulse_response, mic_check, eeg_check,
                                list(eeg_checks), title),
                    SUFFIXES['checks_figure'], SUFFIXES['checks_figure_png'])

        # Saved last, so a run that fails partway is processed again.
        manager.save_dict(summary, SUFFIXES['summary'])


def main():
    parser = argparse.ArgumentParser('Summarize TRF files in folder')
    add_default_options(parser)
    parser.add_argument('--stim-root',
                        help='Folder the sound files in the events file are '
                        'relative to (the playlist folder). Required unless '
                        'replotting or clearing.')
    parser.add_argument('--replot', action='store_true',
                        help='Only redraw the TRF figure of recordings '
                        'already analyzed, from the saved results')
    parser.add_argument('--mask-null', action='store_true',
                        help='Show only the weights that exceed the null '
                        'floor on the heatmap of the multivariate TRF')
    parser.add_argument('--analysis', action='append', choices=list(ANALYSES),
                        help='Analysis to run (repeat for several; default: '
                        'all)')
    parser.add_argument('--no-mic', action='store_true',
                        help='Skip everything that uses the microphone')
    args = vars(parser.parse_args())
    stim_root = args.pop('stim_root')
    analyses = args.pop('analysis')
    no_mic = args.pop('no_mic')
    mask_null = args.pop('mask_null')
    if args.pop('replot'):
        if args['mode'] == 'clear' or analyses or no_mic:
            parser.error('--replot cannot be used with --mode clear, '
                         '--analysis or --no-mic')
        fn = partial(replot, mask_null=mask_null)
        # The figure generally exists already
        args['mode'] = 'reprocess'
    else:
        if stim_root is None and args['mode'] != 'clear':
            parser.error('--stim-root is required')
        fn = partial(process_file, stim_root=stim_root, analyses=analyses,
                     use_mic=not no_mic, mask_null=mask_null)
    process_files(glob_pattern='**/*trf*', fn=fn,
                  expected_suffixes=EXPECTED_SUFFIXES, **args)
