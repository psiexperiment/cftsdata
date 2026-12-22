'''
Tests of the TRF analysis (`cftsdata.trf`, `cftsdata.summarize_trf` and
`cftsdata.loaders.trf`), on synthetic data.
'''
import json

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import signal

pytest.importorskip('mne')
soundfile = pytest.importorskip('soundfile')
zarr = pytest.importorskip('zarr')

from psiaudio.wav_cache import file_sha256
from psidata.manager import ClassicDatasetManager, PsiDataJsonEncoder

from cftsdata import loaders, summarize_trf as st
from cftsdata import trf


################################################################################
# Features and signals
################################################################################
def test_erb_edges():
    edges = trf.erb_edges(100, 7500, 16)
    assert len(edges) == 17
    assert edges[0] == pytest.approx(100)
    assert edges[-1] == pytest.approx(7500)
    assert np.all(np.diff(edges) > 0)
    # Wider bands at higher frequencies
    assert np.all(np.diff(np.diff(edges)) > 0)


def test_rectified_features_sum_to_waveform():
    fs = 16000
    x = np.random.default_rng(0).normal(size=fs)
    f = trf.compute_features(x, fs, {'feature': 'rectified', 'fs': fs})
    assert set(f) == {'positive', 'negative'}
    assert_allclose(f['positive'] - f['negative'], x, atol=1e-10)
    assert f['positive'].min() >= 0 and f['negative'].min() >= 0


def test_envelope_feature_recovers_modulation():
    fs = 16000
    t = np.arange(2 * fs) / fs
    modulation = 1 + 0.5 * np.sin(2 * np.pi * 4 * t)
    x = modulation * np.sin(2 * np.pi * 1000 * t)
    settings = {'feature': 'envelope', 'fs': 1000, 'feature_lowpass': 40}
    env = trf.compute_features(x, fs, settings)['envelope']
    expected = trf.resample(modulation, fs, 1000)
    # Away from the edges
    assert_allclose(env[200:-200], expected[200:-200], atol=0.01)


def test_spectrogram_features():
    fs = 16000
    t = np.arange(fs) / fs
    settings = {'feature': 'spectrogram', 'fs': 100, 'feature_lowpass': 40,
                'n_bands': 8, 'band_range': (100, 7500)}
    f = trf.compute_features(np.sin(2 * np.pi * 1000 * t), fs, settings)
    assert len(f) == 8
    assert all(len(v) == 100 for v in f.values())
    # The tone is in the band whose edges span 1 kHz
    edges = trf.erb_edges(100, 7500, 8)
    i = np.searchsorted(edges, 1000) - 1
    power = {k: np.mean(v[20:-20] ** 2) for k, v in f.items()}
    assert max(power, key=power.get) == list(f)[i]
    with pytest.raises(ValueError, match='Nyquist'):
        trf.compute_features(np.zeros(8000), 8000, settings)


def test_build_regressors_places_trials_at_onsets():
    events = pd.DataFrame({
        'onset': [0.5, 2.0], 'scale_factor': [2.0, -1.0],
        'wav_fs': [1000.0, 1000.0], 'stim_file': ['a', 'b'],
    })
    stimuli = {'a': np.ones(100), 'b': np.ones(50)}
    regressors = trf.build_regressors(
        events, lambda e: stimuli[e['stim_file']], 3000,
        {'feature': 'waveform', 'fs': 1000})
    x = regressors['waveform']
    assert_allclose(x[500:600], 2, atol=1e-6)
    assert_allclose(x[2000:2050], -1, atol=1e-6)
    assert_allclose(x[:500], 0, atol=1e-6)


def gaussian_pulse(t, center, width):
    return np.exp(-((t - center) / width) ** 2)


def test_fractional_delay():
    fs = 1000
    t = np.arange(200) / fs
    x = gaussian_pulse(t, 0.05, 0.005)  # Band-limited (well below Nyquist)
    for delay in (0, 0.25, 0.5, 0.9):
        y = trf.fractional_delay(x, delay)
        assert len(y) == len(x) + 1
        expected = gaussian_pulse(np.arange(201) / fs, 0.05 + delay / fs,
                                  0.005)
        assert_allclose(y, expected, atol=1e-6)


def test_onset_position():
    assert trf.onset_position(1.5, 1000) == (1500, 0)
    # Floating point error around a sample
    assert trf.onset_position(1.9999999995925464, 1000) == (2000, 0)
    i, delay = trf.onset_position(172.04007, 20000)
    assert i == 3440801
    assert delay == pytest.approx(0.4)


def test_build_regressors_places_trials_between_samples():
    # Onsets on a 100 kHz grid fall between samples at 1 kHz. Each trial
    # must be placed at its exact onset, not rounded to the analysis grid.
    fs = 1000
    events = pd.DataFrame({
        'onset': [0.10003, 0.30071], 'scale_factor': [1.0, 1.0],
        'wav_fs': [16000.0, 16000.0], 'stim_file': ['a', 'a'],
    })
    t = np.arange(1600) / 16000
    pulse = gaussian_pulse(t, 0.05, 0.005)
    x = trf.build_regressors(events, lambda e: pulse, 1000,
                             {'feature': 'waveform', 'fs': fs})['waveform']
    t_out = np.arange(1000) / fs
    expected = sum(gaussian_pulse(t_out, onset + 0.05, 0.005)
                   for onset in events['onset'])
    # (to within the ripple of the resampling filter)
    assert_allclose(x, expected, atol=2e-3)


def test_decimate_signal_matches_whole():
    x = np.random.default_rng(1).normal(size=(1, 50000))
    expected = signal.resample_poly(x[0], 1, 10)
    result = trf.decimate_signal(x, 10, block=3000)
    assert len(result) == len(expected)
    assert_allclose(result, expected, atol=1e-10)


def test_hilbert_envelope_in_blocks_matches_whole():
    fs = 1000
    t = np.arange(60 * fs) / fs
    x = (1 + 0.5 * np.sin(2 * np.pi * 0.5 * t)) * np.sin(2 * np.pi * 50 * t)
    whole = np.abs(signal.hilbert(x))
    blocks = trf.hilbert_envelope(x, block=5000, pad=2000)
    assert_allclose(blocks[1000:-1000], whole[1000:-1000], atol=1e-3)


################################################################################
# TRF fitting
################################################################################
def kernel_data(n=60000, fs=1000, delay=20, seed=0, n_features=1):
    '''
    White-noise features; the EEG is the second (or only) feature through a
    Gaussian kernel peaking `delay` samples after the stimulus, plus noise.
    '''
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, n_features))
    kernel = np.exp(-((np.arange(60) - delay) / 4) ** 2)
    driven = x[:, min(1, n_features - 1)]
    y = np.convolve(driven, kernel)[:n] + rng.normal(size=n)
    settings = {'fs': fs, 'tmin': -0.01, 'tmax': 0.08}
    return (np.column_stack([trf.zscore(c) for c in x.T]), trf.zscore(y),
            settings)


def test_fold_reshape():
    x = np.arange(10)
    folds = st.fold_reshape(x, 3)
    assert folds.shape == (3, 3, 1)
    # Contiguous folds
    assert_allclose(folds[:, 0, 0], [0, 1, 2])
    assert_allclose(folds[:, 2, 0], [6, 7, 8])
    assert st.fold_reshape(np.zeros((10, 4)), 2).shape == (5, 2, 4)


def test_fit_trf_recovers_kernel():
    x, y, settings = kernel_data()
    kernel = st.fit_trf(x[:, 0], y, settings, 1e-3)
    assert kernel.index.name == 'lag'
    assert kernel.idxmax() == pytest.approx(0.020)


def test_fit_mtrf_recovers_kernel_on_its_feature():
    x, y, settings = kernel_data(n_features=3)
    kernel = st.fit_mtrf(x, y, settings, 1e-3, ['a', 'b', 'c'])
    assert list(kernel.columns) == ['a', 'b', 'c']
    assert kernel['b'].idxmax() == pytest.approx(0.020)
    peak = kernel.abs().max()
    assert peak['b'] > 20 * max(peak['a'], peak['c'])


def test_cross_validate():
    x, y, settings = kernel_data()
    scores = st.cross_validate(x[:, 0], y, settings, n_folds=3,
                               alphas=[1e-3, 1e3])
    assert len(scores) == 6
    mean_r = scores.groupby('alpha')['r'].mean()
    assert mean_r[1e-3] > 0.5
    # Over-regularized
    assert mean_r[1e3] < mean_r[1e-3]


def test_null_is_below_trf():
    x, y, settings = kernel_data()
    kernel = st.fit_trf(x[:, 0], y, settings, 1e-3)
    null = st.null_trfs(x[:, 0], y, settings, 1e-3, n_null=5)
    assert null.shape == (5, len(kernel))
    window = (0, 0.05)
    snr, z = st.compare_to_null(st.window_rms(kernel, window),
                                st.window_rms(null, window))
    assert snr > 10 and z > 10


def test_null_floor():
    # 2 shifts x 50 lags, with magnitudes 1 to 100 (10 times that in band b)
    # and alternating signs
    index = pd.MultiIndex.from_product([[1.0, 2.0], np.arange(50) / 100],
                                       names=['shift', 'lag'])
    w = np.arange(1, 101) * np.resize([1, -1], 100)
    null = pd.DataFrame({'a': w, 'b': 10 * w}, index=index)
    floor = st.null_floor(null, 95)
    assert floor['a'] == pytest.approx(95.05)
    assert floor['b'] == pytest.approx(950.5)


@pytest.mark.parametrize('mask_null', [False, True])
def test_plot_mtrf_mask_null(mask_null):
    lags = pd.Index(np.arange(-10, 51) / 100, name='lag')
    names = ['100 Hz', '200 Hz']
    rng = np.random.default_rng(0)
    null = pd.concat({float(s): pd.DataFrame(
        rng.uniform(-1, 1, (len(lags), 2)) * [1, 10], lags, names)
        for s in range(5)}, names=['shift'])
    trf_ = pd.DataFrame(0.5, lags, names)
    # Exceeds the floor of the first band but not that of the second
    trf_.iloc[20] = 5
    # Negative weights are shown too
    trf_.iloc[30] = [-5, -20]

    scores = pd.DataFrame({'alpha': [1.0, 1.0], 'fold': [0, 1],
                           'r': [0.1, 0.2]})
    result = {'z_null': 1.0, 'alpha': 1.0,
              'baseline': {'feature': 'envelope', 'alpha': 1.0},
              'r_minus_baseline': {'mean': 0.0, 'per_fold': [0, 0],
                                   'n_folds_better': 0}}
    figure, axes = st.plt.subplots(1, 3)
    st.plot_mtrf(axes, 'spectrogram', trf_, null, scores, scores,
                 st.ANALYSES['spectrogram'], None, (0, 0.3), result,
                 mask_null=mask_null)
    shown = np.ma.filled(axes[0].collections[0].get_array(), np.nan)
    shown = shown.reshape(2, len(lags))
    st.plt.close(figure)

    expected = np.full((2, len(lags)), np.nan if mask_null else 0.5)
    expected[1, 20] = np.nan if mask_null else 5
    expected[0, 20] = 5
    expected[:, 30] = [-5, -20]
    assert_allclose(shown, expected)


################################################################################
# Microphone
################################################################################
def test_ir_onset_and_transfer_function():
    fs = 20000
    lags = np.arange(-40, 600) / fs
    ir = pd.Series(np.zeros(len(lags)), index=lags)
    ir.iloc[40 + 36] = 2.0  # 1.8 ms
    ir.iloc[40 + 38] = -0.5
    assert st.ir_onset(ir, 0.2) == pytest.approx(0.0018)
    # A pure delay (one nonzero sample) has a flat transfer function
    ir_delay = pd.Series(np.zeros(len(lags)), index=lags)
    ir_delay.iloc[50] = 20e-6 * 10
    tf = st.transfer_function(ir_delay, fs)
    assert_allclose(tf.values, 20, atol=1e-9)


@pytest.mark.parametrize('lag0', [-40, 0, 10])
def test_predict_mic_aligns_with_onset(lag0):
    fs = 20000
    v = np.random.default_rng(0).normal(size=1000)
    lags = (lag0 + np.arange(200)) / fs
    h = np.zeros(200)
    h[36 - lag0] = 1  # 36 samples after the onset
    pred = st.predict_mic(v, pd.Series(h, index=lags), 1100, fs)
    assert_allclose(pred[36:1036], v)
    assert_allclose(pred[:36], 0)


@pytest.mark.parametrize('delay', [-0.6, 0, 0.3, 1.7])
def test_phase_delay(delay):
    # Mostly low-frequency noise (like speech), for which the peak of the
    # cross-correlation is broad
    fs = 20000
    rng = np.random.default_rng(0)
    sos = signal.butter(2, 500, 'lowpass', fs=fs, output='sos')
    x = signal.sosfilt(sos, rng.normal(size=fs)) + \
        0.05 * rng.normal(size=fs)
    whole, fraction = int(np.floor(delay)), delay - np.floor(delay)
    y = trf.fractional_delay(x, fraction)[:len(x)]
    y = np.roll(y, whole)
    measured = st.phase_delay(y[100:-100], x[100:-100], fs, (200, 4000))
    assert measured * fs == pytest.approx(delay, abs=0.01)


def synthetic_trials(n_trials=6, wav_fs=16000, duration=2.0, seed=0):
    '''
    Speech-like trials (noise bursts with pauses), back to back.
    '''
    rng = np.random.default_rng(seed)
    n = int(duration * wav_fs)
    stimuli, rows = {}, []
    for i in range(n_trials):
        x = rng.normal(size=n)
        gate = np.repeat(rng.random(n // 1600 + 1) > 0.3, 1600)[:n]
        gate[:1600] = True
        stimuli[f's{i}.wav'] = x * gate * 0.1
        rows.append({'onset': 0.5 + i * duration, 'duration': duration,
                     'stim_file': f's{i}.wav', 'scale_factor': 1.0,
                     'wav_fs': float(wav_fs), 'trial_index': i,
                     'level': 80, 'polarity': 1})
    events = pd.DataFrame(rows)
    events['end'] = events['onset'] + events['duration']
    return events, stimuli


def test_check_microphone_flags():
    fs = st.MIC_FS
    events, stimuli = synthetic_trials()
    load = lambda e: stimuli[e['stim_file']]
    lags = np.arange(-40, 200) / fs
    h = np.zeros(len(lags))
    h[40 + 36] = 1.0
    h[40 + 50] = 0.3
    ir = pd.Series(h, index=lags)

    n = int((events['end'].max() + 1) * fs)
    mic = np.random.default_rng(1).normal(scale=1e-4, size=n)
    for _, e in events.iterrows():
        v = trf.resample(load(e) * e['scale_factor'], e['wav_fs'], fs)
        pred = st.predict_mic(v, ir, len(v) + 200, fs)
        i0 = int(round(e['onset'] * fs))
        if e['trial_index'] == 1:
            # Dropout: half a second missing
            pred[int(0.5 * fs):int(1.0 * fs)] = 0
        if e['trial_index'] == 3:
            # Played 3 samples late
            pred = np.r_[np.zeros(3), pred[:-3]]
        mic[i0:i0 + len(pred)] += pred
    # Trial 4: loud extra sound in its pauses
    i0 = int(round(events.loc[4, 'onset'] * fs))
    mic[i0:i0 + 2 * fs] += np.random.default_rng(2).normal(scale=0.03,
                                                           size=2 * fs)

    df = st.check_microphone(mic, 'Pa', events, load, ir, 0.0018, None)
    reasons = df.set_index('trial_index')['flag_reason']
    assert 'dropout' in reasons[1]
    assert 'timing' in reasons[3]
    assert df.set_index('trial_index').loc[3, 'prediction_lag'] * fs == \
        pytest.approx(3, abs=0.2)
    assert 'noise in pauses' in reasons[4]
    for i in (0, 2, 5):
        assert reasons[i] == ''


def test_check_microphone_onsets_between_samples():
    # As recorded: each trial starts on a whole sample of the 100 kHz
    # output, wherever that falls on the 20 kHz grid of the analysis, and the
    # microphone hears it 1.8 ms later. The lag must be 0 for every trial
    # (not the onset rounded to 20 kHz, which is up to 2 samples off at
    # 100 kHz).
    fs_out = 100000
    fs = st.MIC_FS
    events, stimuli = synthetic_trials(n_trials=5, duration=1.0)
    # Onsets at each position re the 20 kHz grid (0 to 4 samples at 100 kHz)
    events['onset'] = 0.5 + np.arange(5) * 1.0 + np.arange(5) / fs_out
    events['end'] = events['onset'] + events['duration']
    load = lambda e: stimuli[e['stim_file']]

    n_out = int((events['end'].max() + 0.5) * fs_out)
    drive = np.zeros(n_out)
    for _, e in events.iterrows():
        x = trf.resample(load(e), e['wav_fs'], fs_out)
        i = int(round(e['onset'] * fs_out))
        drive[i:i + len(x)] += x
    mic_out = np.r_[np.zeros(180), drive][:n_out]   # 1.8 ms
    mic = signal.resample_poly(mic_out, 1, fs_out // fs)
    mic += np.random.default_rng(0).normal(scale=1e-5, size=len(mic))

    lags = np.arange(-40, 200) / fs
    h = np.zeros(len(lags))
    h[40 + 36] = 1.0
    df = st.check_microphone(mic, 'Pa', events, load, pd.Series(h, lags),
                             0.0018, None)
    assert_allclose(df['prediction_lag'] * fs_out, 0, atol=0.1)
    # (The two resampling paths differ near the sound files' Nyquist.)
    assert (df['prediction_r'] > 0.95).all()
    assert not df['flagged'].any()


def test_check_eeg_flags():
    fs = 1000
    y = np.random.default_rng(0).normal(size=fs * 100)
    # Short artifact in trial 3: raises its 1 s window by about 12 dB (over
    # max_window_db) but the trial's RMS by only about 4 dB (under
    # max_trial_db), so it is an artifact rather than a noisy trial.
    y[30 * fs:30 * fs + 200] *= 9
    y[50 * fs:60 * fs] *= 3          # noisy trial 5
    events = pd.DataFrame({'trial_index': range(10),
                           'onset': np.arange(10) * 10.0})
    events['end'] = events['onset'] + 10
    checks = {'1-40 Hz': st.check_eeg(y, fs, events)}
    df = st.flag_eeg(checks)
    reasons = df.set_index('trial_index')['flag_reason']
    assert reasons[5] == 'noisy 1-40 Hz'
    assert reasons[3] == 'artifact 1-40 Hz'
    assert (reasons.drop([3, 5]) == '').all()


################################################################################
# Whole analysis
################################################################################
def write_signal(path, x, fs, calibration=None):
    attributes = {'fs': fs}
    if calibration is not None:
        attributes['source'] = {'calibration': calibration}
    array = zarr.create_array(store=str(path), shape=(1, len(x)),
                              chunks=(1, 2 ** 16), dtype='f8',
                              attributes=attributes)
    array[:] = x[np.newaxis]


@pytest.fixture
def recording(tmp_path):
    '''
    A synthetic recording: the EEG follows the stimulus envelope with a
    50 ms delay, and the microphone hears the drive through an impulse
    response 1.8 ms long (calibrated in Pa).
    '''
    fs = 20000
    events, stimuli = synthetic_trials(n_trials=12, duration=2.5)
    stim_root = tmp_path / 'stimuli'
    stim_root.mkdir()
    for name, x in stimuli.items():
        soundfile.write(stim_root / name, x, 16000, subtype='FLOAT')
    events['stim_sha256'] = [file_sha256(stim_root / f)
                             for f in events['stim_file']]

    n = int((events['end'].max() + 0.5) * fs)
    load = trf.StimulusLoader(stim_root)
    drive = trf.build_regressors(events, load, n,
                                 {'feature': 'waveform', 'fs': fs})['waveform']
    env = trf.compute_features(drive, fs, {'feature': 'envelope', 'fs': fs,
                                           'feature_lowpass': 40})['envelope']
    rng = np.random.default_rng(3)
    eeg = np.r_[np.zeros(1000), env][:n] * 10 + rng.normal(scale=0.5, size=n)
    # 100 dB SPL for 1 Vrms, as the speaker calibration in io.json says
    h = np.zeros(200)
    h[36] = 20e-6 * 10 ** (100 / 20)
    mic_pa = np.convolve(drive, h)[:n] + rng.normal(scale=1e-4, size=n)
    sensitivity = 100  # Microphone: dB SPL for 1 Vrms
    mic_v = mic_pa / (20e-6 * 10 ** (sensitivity / 20))

    path = tmp_path / '20260101-000000 test trf_freefield'
    path.mkdir()
    write_signal(path / 'eeg.zarr', eeg, fs)
    write_signal(path / 'microphone_monitor_monitor.zarr', mic_v, fs,
                 {'__type__': 'FlatCalibration', 'sensitivity': sensitivity,
                  'fixed_gain': 0, 'reference': 'SPL'})
    events.drop(columns='end').to_csv(path / 'trf_events.tsv', sep='\t',
                                      index=False)
    (path / 'trf_plan.json').write_text(json.dumps(
        {'trials': events['trial_index'].tolist()}))
    (path / 'io.json').write_text(json.dumps({'output': {'speaker': {
        'active': True,
        'calibration': {'frequency': [0, 50000], 'sensitivity': [100, 100]},
    }}}))
    return path, stim_root


def assert_plots_equal(actual, expected):
    '''
    Compare what `plot_trfs` is given, ignoring what saving to CSV and JSON
    changes (tuples to lists, names and types of the labels, last digit).
    '''
    assert [kind for kind, _ in actual] == [kind for kind, _ in expected]
    for (_, a), (_, b) in zip(actual, expected):
        assert set(a) == set(b)
        for key in b:
            if isinstance(b[key], pd.DataFrame):
                pd.testing.assert_frame_equal(
                    a[key].reset_index(drop=key.endswith('scores')),
                    b[key].reset_index(drop=key.endswith('scores')),
                    check_names=False, check_column_type=False)
            elif key in ('settings', 'result'):
                as_json = json.dumps(b[key], cls=PsiDataJsonEncoder)
                assert a[key] == json.loads(as_json)
            elif b[key] is None:
                assert a[key] is None
            elif key == 'name':
                assert a[key] == b[key]
            else:
                assert_allclose(a[key], b[key])


def test_process_file(recording, monkeypatch):
    path, stim_root = recording
    manager = ClassicDatasetManager(path, cb=None)
    plotted = []
    plot_trfs = st.plot_trfs
    monkeypatch.setattr(st, 'plot_trfs',
                        lambda p, *a: (plotted.append(p),
                                       plot_trfs(p, *a))[1])
    st.process_file(path, manager, stim_root,
                    analyses=['envelope', 'spectrogram'])

    summary = loaders.trf.summary(path / 'TRF summary.json')
    assert summary['n_trials_analyzed'] == 12
    # The drive reaches the microphone 36 samples (1.8 ms) later
    assert summary['acoustic_delay'] == pytest.approx(0.0018)
    assert summary['impulse_response']['r'] > 0.99
    # Calibration and measured gain agree (both 100 dB SPL for 1 Vrms)
    assert summary['impulse_response']['measured_minus_calibration_db'] == \
        pytest.approx(0, abs=0.5)
    assert summary['mic_check']['n_flagged'] == 0
    assert summary['eeg_check']['n_flagged'] == 0

    envelope = loaders.trf.trf(path / 'TRF envelope.csv', 'envelope')
    # The EEG follows the envelope by 50 ms
    assert envelope['mean'].idxmax() == pytest.approx(0.05, abs=0.005)
    # No weight piled up in the edge lags (as when the regressor kept the
    # slow content the EEG's band-pass removed)
    assert envelope['mean'].loc[:0].abs().max() < 0.2 * envelope['mean'].max()
    assert summary['analyses']['envelope']['z_null'] > 5
    assert 'r_minus_baseline' in summary['analyses']['spectrogram']

    null = loaders.trf.null(path / 'TRF envelope null.csv', 'envelope')
    assert null.shape == (st.N_NULL, len(envelope))
    mtrf_null = loaders.trf.null(path / 'TRF spectrogram null.csv',
                                 'spectrogram')
    assert mtrf_null.index.names == ['shift', 'lag']
    cv = loaders.trf.cross_validation(path / 'TRF spectrogram '
                                      'cross-validation.csv', 'spectrogram')
    assert set(cv['model']) == {'mtrf', 'envelope'}
    assert len(loaders.trf.mic_check(path / 'TRF mic check.csv')) == 12
    assert len(loaders.trf.eeg_check(path / 'TRF EEG check.csv')) == 12
    ir = loaders.trf.impulse_response(path / 'TRF impulse response.csv')
    assert ir.idxmax() == pytest.approx(0.0018)
    assert 'calibration' in loaders.trf.transfer_function(
        path / 'TRF transfer function.csv')
    for suffix in st.EXPECTED_SUFFIXES:
        assert (path / suffix).exists()
    assert (path / 'TRF.png').exists() and (path / 'TRF checks.png').exists()

    # The figure can be redrawn from the saved files
    (path / 'TRF.pdf').unlink()
    (path / 'TRF.png').unlink()
    st.replot(path, manager, mask_null=True)
    assert (path / 'TRF.pdf').exists() and (path / 'TRF.png').exists()
    from_fit, from_files = plotted
    assert_plots_equal(from_files, from_fit)


def test_replot_skips_recording_not_analyzed(tmp_path):
    st.replot(tmp_path, ClassicDatasetManager(tmp_path, cb=None))
    assert not (tmp_path / 'TRF.pdf').exists()


def test_process_file_without_mic(recording):
    path, stim_root = recording
    manager = ClassicDatasetManager(path, cb=None)
    st.process_file(path, manager, stim_root, analyses=['envelope'],
                    use_mic=False)
    summary = loaders.trf.summary(path / 'TRF summary.json')
    assert 'acoustic_delay' not in summary
    assert 'mic_check' not in summary
    assert (path / 'TRF checks.pdf').exists()


def test_stimulus_loader_paused_trial(recording):
    path, stim_root = recording
    event = trf.TRF(path).events.iloc[0].copy()
    load = trf.StimulusLoader(stim_root)
    whole = load(event)
    fs = event['wav_fs']

    event['stim_onset'], event['duration'] = 0.5, 1.0
    event['fade_in'], event['fade_out'] = 0.05, 0
    part = load(event)
    lb, n, n_fade = int(0.5 * fs), int(fs), int(0.05 * fs)
    assert len(part) == n
    assert_allclose(part[n_fade:], whole[lb + n_fade:lb + n])
    ramp = np.arange(1, n_fade + 1) / n_fade
    assert_allclose(part[:n_fade], whole[lb:lb + n_fade] * ramp)

    event['fade_in'], event['fade_out'] = 0, 0.05
    part = load(event)
    assert_allclose(part[:-n_fade], whole[lb:lb + n - n_fade])
    assert_allclose(part[-n_fade:], whole[lb + n - n_fade:lb + n] * ramp[::-1])

    # The cached copy of the file is not changed
    event['stim_onset'] = np.nan
    assert_allclose(load(event), whole)


def test_stimulus_loader_checks_sha256(recording):
    path, stim_root = recording
    events = trf.TRF(path).events
    event = events.iloc[0].copy()
    event['stim_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='SHA-256'):
        trf.StimulusLoader(stim_root)(event)
