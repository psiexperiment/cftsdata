'''
Loaders for the data products written by `cftsdata.summarize_mlr_llr`
'''
import json
from pathlib import Path

import pandas as pd

from ._util import ensure_suffix


SUFFIXES = {
    'abr_waveforms': 'ABR average waveforms.csv',
    'mlr_waveforms': 'MLR average waveforms.csv',
    'llr_waveforms': 'LLR average waveforms.csv',
    'abr_noise_power': 'ABR noise power.csv',
    'mlr_noise_power': 'MLR noise power.csv',
    'llr_noise_power': 'LLR noise power.csv',
    'abr_segment_waveforms': 'ABR segment average waveforms.csv',
    'mlr_segment_waveforms': 'MLR segment average waveforms.csv',
    'llr_segment_waveforms': 'LLR segment average waveforms.csv',
    'abr_segment_noise_power': 'ABR segment noise power.csv',
    'mlr_segment_noise_power': 'MLR segment noise power.csv',
    'llr_segment_noise_power': 'LLR segment noise power.csv',
    'trial_peaks': 'trial peaks.csv',
    'stimulus_waveforms': 'stimulus waveforms.csv',
    'stimulus_spl': 'stimulus SPL.csv',
    'processing_settings': 'MLR LLR processing settings.json',
    'stimulus_processing_settings': 'stimulus processing settings.json',
}


def waveforms(filename):
    '''
    Load any of the average waveform files saved by
    `cftsdata.summarize_mlr_llr.process_file`

    The ABR, MLR and LLR files share a layout, so this reads whichever one it
    is given. Use `abr_waveforms`, `mlr_waveforms` or `llr_waveforms` to name
    the band instead, which also lets you pass the dataset folder rather than
    the file.

    `load_epochs` averages across polarity before saving, leaving one row per
    frequency and level and float-time columns. As in
    `cftsdata.loaders.abr.waveforms`, the `epoch_n` and `epoch_reject_ratio`
    index levels are dropped; use `epoch_info` to load them.
    '''
    df = _read_waveforms(filename)
    return df.droplevel([n for n in EPOCH_INFO if n in df.index.names])


# Saved in the index of the average waveform files. Files processed before
# these were added have only frequency and level.
EPOCH_INFO = ['epoch_n', 'epoch_reject_ratio']


def _read_waveforms(filename):
    df = pd.read_csv(filename)
    index = [c for c in ['frequency', 'level'] + EPOCH_INFO if c in df]
    df = df.set_index(index)
    df.columns = df.columns.astype(float)
    return df


def epoch_info(filename):
    '''
    Load the number of epochs averaged and the fraction rejected

    These are the same in the ABR, MLR and LLR average waveform files, so any
    of them can be passed. Given the dataset folder, the ABR file is read.

    Returns
    -------
    df : pd.DataFrame
        `epoch_n` and `epoch_reject_ratio`, indexed by frequency and level.
        Empty columns if the dataset was processed before these were saved.
    '''
    filename = Path(filename)
    waveform_suffixes = [SUFFIXES[f'{b}_waveforms'] for b in ('abr', 'mlr', 'llr')]
    if not any(filename.name.endswith(s) for s in waveform_suffixes):
        filename = filename / f'{filename.stem} {SUFFIXES["abr_waveforms"]}'
    index = _read_waveforms(filename).index.to_frame(index=False)
    return index.reindex(columns=['frequency', 'level'] + EPOCH_INFO) \
        .set_index(['frequency', 'level'])


@ensure_suffix(SUFFIXES['abr_waveforms'])
def abr_waveforms(filename):
    '''
    Load the average ABR waveforms recorded during an MLR/LLR experiment

    Returns
    -------
    df : pd.DataFrame
        Waveforms indexed by frequency and level, one column per timepoint.
        Pass through `cftsdata.util.to_long` for long format.
    '''
    return waveforms(filename)


@ensure_suffix(SUFFIXES['mlr_waveforms'])
def mlr_waveforms(filename):
    '''
    Load the average MLR waveforms

    See `abr_waveforms` for the return value.
    '''
    return waveforms(filename)


@ensure_suffix(SUFFIXES['llr_waveforms'])
def llr_waveforms(filename):
    '''
    Load the average LLR waveforms

    See `abr_waveforms` for the return value.
    '''
    return waveforms(filename)


def noise_power(filename):
    '''
    Load any of the noise power files saved by
    `cftsdata.summarize_mlr_llr.process_file`

    Use `abr_noise_power`, `mlr_noise_power` or `llr_noise_power` to name the
    band instead, which also lets you pass the dataset folder rather than the
    file.

    The noise power is the squared standard error of the mean (SEM², V²) of
    the matching average waveform at each time point (see
    `cftsdata.summarize_mlr_llr.noise_power`). It has the same index and time
    points as the average waveforms, with `epoch_n` and `epoch_reject_ratio`
    dropped. The response power in a window with the noise removed is:

        power = (average.loc[:, lb:ub] ** 2).mean(axis=1)
        excess = power - noise.loc[:, lb:ub].mean(axis=1)

    `excess` is zero on average when there is no response and can be negative
    for a single session. Average it across sessions in linear units and take
    any square root or dB at the end.
    '''
    df = _read_waveforms(filename)
    return df.droplevel([n for n in EPOCH_INFO if n in df.index.names])


@ensure_suffix(SUFFIXES['abr_noise_power'])
def abr_noise_power(filename):
    '''
    Load the noise power of the average ABR waveforms

    See `noise_power`.
    '''
    return noise_power(filename)


@ensure_suffix(SUFFIXES['mlr_noise_power'])
def mlr_noise_power(filename):
    '''
    Load the noise power of the average MLR waveforms

    See `noise_power`.
    '''
    return noise_power(filename)


@ensure_suffix(SUFFIXES['llr_noise_power'])
def llr_noise_power(filename):
    '''
    Load the noise power of the average LLR waveforms

    See `noise_power`.
    '''
    return noise_power(filename)


# Saved in the index of the segment files, after frequency, level and segment.
SEGMENT_INFO = ['epoch_n', 't0_start', 't0_end']


def _read_segments(filename):
    df = pd.read_csv(filename)
    df = df.set_index(['frequency', 'level', 'segment'] + SEGMENT_INFO)
    df.columns = df.columns.astype(float)
    return df


def segments(filename):
    '''
    Load any of the segment average waveform or noise power files saved by
    `cftsdata.summarize_mlr_llr.process_file`

    The trials of each frequency and level are split into consecutive
    segments in time (numbered from 0, see
    `cftsdata.summarize_mlr_llr.assign_segments`), and each segment is
    averaged on its own. Use these to compare the start and end of a session,
    e.g., to separate adaptation or a change in arousal within a session from
    a change between sessions. Use the `{band}_segment_waveforms` and
    `{band}_segment_noise_power` loaders to name the band instead.

    Excess power is measured per segment as for the whole session (see
    `noise_power`). The segments have fewer trials, so their noise power is
    higher. `epoch_n`, `t0_start` and `t0_end` are dropped; use
    `segment_info` to load them.
    '''
    return _read_segments(filename).droplevel(SEGMENT_INFO)


def segment_info(filename):
    '''
    Load the number of trials and the onset of the first and last trial
    (s re. the start of the recording) in each segment

    These are the same in all segment files, so any of them can be passed.
    Given the dataset folder, the ABR segment average waveforms are read.

    Returns
    -------
    df : pd.DataFrame
        `epoch_n`, `t0_start` and `t0_end`, indexed by frequency, level and
        segment.
    '''
    filename = Path(filename)
    if not filename.name.endswith('.csv'):
        filename = filename / f'{filename.stem} {SUFFIXES["abr_segment_waveforms"]}'
    return _read_segments(filename).index.to_frame(index=False) \
        .set_index(['frequency', 'level', 'segment'])


@ensure_suffix(SUFFIXES['abr_segment_waveforms'])
def abr_segment_waveforms(filename):
    '''
    Load the ABR average waveforms of each segment. See `segments`.
    '''
    return segments(filename)


@ensure_suffix(SUFFIXES['mlr_segment_waveforms'])
def mlr_segment_waveforms(filename):
    '''
    Load the MLR average waveforms of each segment. See `segments`.
    '''
    return segments(filename)


@ensure_suffix(SUFFIXES['llr_segment_waveforms'])
def llr_segment_waveforms(filename):
    '''
    Load the LLR average waveforms of each segment. See `segments`.
    '''
    return segments(filename)


@ensure_suffix(SUFFIXES['abr_segment_noise_power'])
def abr_segment_noise_power(filename):
    '''
    Load the noise power of the ABR average of each segment. See `segments`.
    '''
    return segments(filename)


@ensure_suffix(SUFFIXES['mlr_segment_noise_power'])
def mlr_segment_noise_power(filename):
    '''
    Load the noise power of the MLR average of each segment. See `segments`.
    '''
    return segments(filename)


@ensure_suffix(SUFFIXES['llr_segment_noise_power'])
def llr_segment_noise_power(filename):
    '''
    Load the noise power of the LLR average of each segment. See `segments`.
    '''
    return segments(filename)


@ensure_suffix(SUFFIXES['trial_peaks'])
def trial_peaks(filename):
    '''
    Load the peak absolute value of every trial in each band

    Saved by `cftsdata.summarize_mlr_llr.process_file`, from the filtered
    trials over the full epoch, for all trials (none are rejected by the
    summary). The ABR-band peak is what artifact reject tests, so the fraction
    of trials with `ABR peak` over a threshold estimates how active the animal
    was (muscle and movement artifacts). Use one threshold for all sessions
    to compare them; the threshold used during acquisition is
    `acquisition_reject_threshold` in `processing_settings`.

    Returns
    -------
    df : pd.DataFrame
        Indexed by frequency, level, polarity, t0 (s re. the start of the
        recording) and segment (see `segments`), in time order, with one
        `{band} peak` column (V) per band.
    '''
    df = pd.read_csv(filename)
    index = [c for c in ['frequency', 'level', 'polarity', 't0', 'segment'] if c in df]
    return df.set_index(index)


@ensure_suffix(SUFFIXES['stimulus_waveforms'])
def stimulus_waveforms(filename):
    '''
    Load the average stimulus waveforms recorded by the monitor microphone

    Saved by `cftsdata.summarize_mlr_llr.process_file_spl`.

    Returns
    -------
    df : pd.DataFrame
        Waveforms (V) indexed by frequency, level and polarity, one column per
        timepoint (s).
    '''
    df = pd.read_csv(filename, index_col=['frequency', 'level', 'polarity'])
    df.columns = df.columns.astype(float)
    return df


@ensure_suffix(SUFFIXES['stimulus_spl'])
def stimulus_spl(filename):
    '''
    Load the stimulus spectrum measured by the monitor microphone

    Saved by `cftsdata.summarize_mlr_llr.process_file_spl`. The spectrum is
    the power average of the rarefaction and condensation spectra.

    Returns
    -------
    df : pd.DataFrame
        Level (dB SPL) indexed by frequency and level, one column per
        spectral frequency (Hz).
    '''
    df = pd.read_csv(filename, index_col=['frequency', 'level'])
    df.columns = df.columns.astype(float)
    return df


@ensure_suffix(SUFFIXES['processing_settings'])
def processing_settings(filename):
    '''
    Load the settings used by `cftsdata.summarize_mlr_llr.process_file`

    Returns
    -------
    settings : dict
    '''
    return json.loads(filename.read_text())


@ensure_suffix(SUFFIXES['stimulus_processing_settings'])
def stimulus_processing_settings(filename):
    '''
    Load the settings used by `cftsdata.summarize_mlr_llr.process_file_spl`

    Returns
    -------
    settings : dict
    '''
    return json.loads(filename.read_text())
