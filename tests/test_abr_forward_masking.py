'''
Tests of the forward-masking ABR analysis (`cftsdata.abr_forward_masking`,
`cftsdata.summarize_abr_forward_masking` and
`cftsdata.loaders.abr_forward_masking`), on synthetic data.
'''
import json
import logging

import numpy as np
import pandas as pd
import pytest

zarr = pytest.importorskip('zarr')

from psidata.manager import ClassicDatasetManager

from cftsdata import abr_forward_masking
from cftsdata import summarize_abr_forward_masking as s
from cftsdata.abr import choose_downsample, cut_segments
from cftsdata.loaders import abr_forward_masking as L
from cftsdata.loaders.abr_forward_masking import SUFFIXES


FS = 25000
RATE = 20
MASKER_DURATION = 20e-3
PROBE_DURATION = 5e-3
GAPS = [2e-3, 8e-3]
MASKER_LEVELS = [60, 80]
PROBE_LEVEL = 60
AVERAGES = 8
#: Trials acquired per condition (more than averaged, so a rejected trial is
#: replaced).
N_TRIALS = 10
#: Latency of the synthetic probe response re. probe onset.
LATENCY = 3e-3
RESPONSE = 1e-6
REJECT_THRESHOLD = 1e-4


def amplitude(masker_level, gap):
    '''
    Synthetic probe response amplitude: smaller after louder maskers and
    shorter gaps.
    '''
    if np.isneginf(masker_level):
        return RESPONSE
    return RESPONSE * (1 - masker_level / 100 * np.exp(-gap / 5e-3))


def conditions():
    for masker_level in MASKER_LEVELS:
        for gap in GAPS:
            yield masker_level, gap
    yield -np.inf, 0.0


def write_signal(path, x, fs):
    array = zarr.create_array(store=str(path), shape=(1, len(x)),
                              chunks=(1, 2 ** 16), dtype='f8',
                              attributes={'fs': fs})
    array[:] = x[np.newaxis]


@pytest.fixture
def recording(tmp_path):
    '''
    Forward-masking trials at `RATE`, alternating polarity. The EEG holds a
    Gaussian response `LATENCY` after each probe onset, plus a stimulus
    artifact during the probe that flips with polarity. One trial of the
    first condition has a large artifact during the masker (so it is rejected
    on the whole trial, as during acquisition).
    '''
    rows = []
    t0 = 0.1
    for masker_level, gap in conditions():
        for i in range(N_TRIALS):
            rows.append({
                't0': t0,
                'target_masker_duration': MASKER_DURATION,
                'target_masker_rise_time': 0.5e-3,
                'target_masker_tone_frequency': 4000.0,
                'target_masker_tone_level': masker_level,
                'target_masker_tone_polarity': 1 if i % 2 == 0 else -1,
                'target_forward_masking_gap': gap,
                'target_probe_duration': PROBE_DURATION,
                'target_probe_rise_time': 0.5e-3,
                'target_probe_tone_frequency': 8000.0,
                'target_probe_tone_level': PROBE_LEVEL,
                'target_probe_tone_polarity': 1 if i % 2 == 0 else -1,
                'averages': AVERAGES,
                'rate': RATE,
                'reject_threshold': REJECT_THRESHOLD,
                'reject_mode': 'absolute value',
                'digital_filter': False,
            })
            t0 += 1 / RATE
    md = pd.DataFrame(rows)

    n = int(7 * FS)
    rng = np.random.default_rng(0)
    eeg = rng.normal(scale=1e-9, size=n)
    t = np.arange(n) / FS
    for j, r in enumerate(md.itertuples()):
        onset = r.t0 + r.target_masker_duration + r.target_forward_masking_gap
        a = amplitude(r.target_masker_tone_level,
                      r.target_forward_masking_gap)
        lb, ub = int(onset * FS) - 100, int(onset * FS) + 500
        tt = t[lb:ub] - onset
        eeg[lb:ub] += a * np.exp(-0.5 * ((tt - LATENCY) / 0.3e-3) ** 2)
        artifact = (tt >= 0) & (tt < PROBE_DURATION)
        eeg[lb:ub][artifact] += r.target_probe_tone_polarity * 5e-6 * \
            np.sin(2 * np.pi * 1000 * tt[artifact])
        if j == 0:
            # During the masker, well before the probe window.
            eeg[int((r.t0 + 5e-3) * FS)] += 1e-3

    path = tmp_path / '20261201-120000 test abr_forward_masking'
    path.mkdir()
    write_signal(path / 'eeg.zarr', eeg, FS)
    md.to_csv(path / 'erp_metadata.csv', index=False)
    (path / 'io.json').write_text(json.dumps({'output': {'target': {
        'name': 'target', 'fs': FS}}}))
    return path


def test_erp_metadata_renamed(recording):
    fh = abr_forward_masking.load(recording)
    md = fh.erp_metadata
    for name in ['gap', 'masker_level', 'masker_frequency', 'masker_duration',
                 'probe_level', 'probe_duration', 'polarity']:
        assert name in md
    # The masker and probe polarity flip together: a single column.
    assert 'masker_polarity' not in md
    assert 'probe_polarity' not in md
    assert set(md['polarity']) == {-1, 1}
    assert fh.get_setting('masker_duration') == MASKER_DURATION


def test_load_rejects_other_paradigms(recording, tmp_path):
    other = tmp_path / '20261201-120000 test abr_io'
    recording.rename(other)
    with pytest.raises(ValueError):
        abr_forward_masking.load(other)


def test_probe_onsets_as_played(recording):
    fh = abr_forward_masking.load(recording)
    onsets = fh.probe_onsets
    expected = fh.erp_metadata.eval('masker_duration + gap').values
    np.testing.assert_allclose(onsets.values, expected)
    assert fh.get_trial_duration(10e-3) == pytest.approx(
        MASKER_DURATION + max(GAPS) + 10e-3)


def test_cut_probes_aligns_response(recording):
    fh = abr_forward_masking.load(recording)
    probes = fh.get_probes(offset=-1e-3, duration=10e-3,
                           reject_threshold=None, averages=None)
    assert probes.columns[0] == pytest.approx(-1e-3)
    # Every response peaks `LATENCY` after probe onset, whatever the gap.
    mean = s.average_epochs(probes)
    for _, row in mean.iterrows():
        assert row.idxmax() == pytest.approx(LATENCY, abs=1 / FS)


def test_choose_downsample_multiple_times():
    # 500, 550 and 700 samples are all even, but 525 is not.
    assert choose_downsample(25000, [20e-3, 22e-3, 28e-3], 12.5e3) == 2
    assert choose_downsample(25000, [20e-3, 21e-3], 12.5e3) == 1
    # A scalar still works (the ABR adaptation burst period).
    assert choose_downsample(25000, 20e-3, 12.5e3) == 2


def test_cut_segments_per_epoch_onsets():
    fs = 1000
    epochs = pd.DataFrame(np.arange(20.0)[np.newaxis].repeat(2, axis=0),
                          columns=np.arange(20) / fs)
    epochs.attrs['fs'] = fs
    segments, t = cut_segments(epochs, [[2e-3], [5e-3]], 0, 3e-3)
    np.testing.assert_array_equal(segments[:, 0], [[2, 3, 4], [5, 6, 7]])
    np.testing.assert_allclose(t, [0, 1e-3, 2e-3])
    with pytest.raises(ValueError):
        cut_segments(epochs, [[2e-3], [18e-3]], 0, 3e-3)


def test_cut_segments_warns_on_fractional_shift(caplog):
    fs = 1000
    epochs = pd.DataFrame(np.zeros((1, 20)), columns=np.arange(20) / fs)
    epochs.attrs['fs'] = fs
    with caplog.at_level(logging.WARNING):
        cut_segments(epochs, [2.5e-3], 0, 3e-3)
    assert 'shifted' in caplog.text


def test_process_file(recording):
    manager = ClassicDatasetManager(recording, cb=None)
    s.process_file(recording, manager, filter_settings=None, eeg_duration=0.1)

    for suffix in s.expected_suffixes:
        assert (recording / suffix).exists(), suffix

    settings = L.processing_settings(
        recording / SUFFIXES['processing_settings'])
    # The probe onsets (500, 550 and 700 samples) allow decimating by 2.
    assert settings['downsample'] == 2
    experiment = L.settings(recording / SUFFIXES['settings'])
    assert experiment['masker_frequency'] == 4000
    assert experiment['probe_frequency'] == 8000

    trials = L.trials(recording / SUFFIXES['trials'])
    assert trials.index.names == ['masker_level', 'probe_level', 'gap']
    assert len(trials) == len(list(conditions()))
    assert (trials['epoch_n'] == AVERAGES).all()
    # The trial with an artifact during the masker is rejected (reject on the
    # whole trial) and only that one.
    first = (MASKER_LEVELS[0], PROBE_LEVEL, GAPS[0])
    assert trials.loc[first, 'epoch_reject_ratio'] == pytest.approx(
        1 / N_TRIALS)
    assert trials['epoch_reject_ratio'].drop(first).eq(0).all()

    waveforms = L.waveforms(recording / SUFFIXES['waveforms'])
    assert waveforms.index.names == ['masker_level', 'probe_level', 'gap']
    # Probe alone round-trips as -inf.
    alone = L.waveforms(recording / SUFFIXES['waveforms'],
                        masker_level=-np.inf)
    assert len(alone) == 1
    for (masker_level, _, gap), row in waveforms.iterrows():
        # The stimulus artifact cancels across polarities, leaving the
        # response (re. its baseline just before the probe).
        peak = row.loc[LATENCY - 1e-4:LATENCY + 1e-4].max()
        baseline = row.loc[:-0.5e-3].mean()
        assert peak - baseline == pytest.approx(amplitude(masker_level, gap),
                                                rel=0.05)

    trial = L.trial_waveforms(recording / SUFFIXES['trial_waveforms'],
                              masker_level=MASKER_LEVELS[-1], gap=GAPS[-1])
    # Time re. masker onset: the response is `LATENCY` after probe onset.
    peak_time = trial.iloc[0].loc[MASKER_DURATION:].idxmax()
    assert peak_time == pytest.approx(MASKER_DURATION + GAPS[-1] + LATENCY,
                                      abs=2 / FS)


def test_process_file_saved_filter(recording):
    # The default (saved) filter settings, with the probe-alone condition
    # dropped from the file.
    md = pd.read_csv(recording / 'erp_metadata.csv')
    md = md.loc[np.isfinite(md['target_masker_tone_level'])]
    md['digital_filter'] = True
    md.to_csv(recording / 'erp_metadata.csv', index=False)
    manager = ClassicDatasetManager(recording, cb=None)
    s.process_file(recording, manager, eeg_duration=0.1)
    waveforms = L.waveforms(recording / SUFFIXES['waveforms'])
    assert not np.isneginf(waveforms.index.get_level_values('masker_level')) \
        .any()
    assert (recording / 'ABR forward masking waveforms.pdf').exists()
