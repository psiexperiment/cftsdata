'''
Summarize forward-masking ABR data

Each trial is a masker tone burst, a silent gap and a probe tone burst. The
trials are extracted and filtered as a whole, artifacts are rejected on the
whole trial (as they are during acquisition) and the response to the probe is
then cut out of each trial starting at probe onset. Each step is a separate
function so that they can be used on their own, e.g.:

.. code-block:: python

    from cftsdata import abr_forward_masking
    from cftsdata import summarize_abr_forward_masking as s

    fh = abr_forward_masking.load(filename)
    trials = s.get_trials(fh)
    threshold = fh.get_setting('reject_threshold')
    mode = fh.get_setting_default('reject_mode', 'absolute value')
    trials, valid = s.reject_epochs(trials, threshold, mode)
    probes = fh.cut_probes(trials)
    probe_mean = s.average_epochs(probes)
    s.plot_probe_waveforms(probe_mean)

'''
import logging
log = logging.getLogger(__name__)

import argparse
import datetime as dt
from pathlib import Path

from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from psiaudio.plot import waterfall_plot

from psidata.manager import add_default_options, process_files

from . import abr_forward_masking
from .abr import choose_downsample, freq_to_label
from .loaders.abr_forward_masking import CONDITIONS, SUFFIXES
from .summarize_abr import (_get_epochs, average_epochs, eeg_spectrum,
                            limit_epochs, plot_eeg_spectrum, reject_epochs,
                            trial_info)


#: Index levels of the epochs. `polarity` is the probe's (the masker flips
#: with it).
COLUMNS = CONDITIONS + ['polarity']


expected_suffixes = [
    SUFFIXES['waveforms'],
    SUFFIXES['trial_waveforms'],
    SUFFIXES['trials'],
    SUFFIXES['processing_settings'],
    SUFFIXES['settings'],
    SUFFIXES['eeg_spectrum'],
    SUFFIXES['eeg_rms'],
    'ABR forward masking waveforms.pdf',
    'ABR forward masking trial.pdf',
    'ABR forward masking eeg spectrum.pdf',
]


################################################################################
# Analysis
################################################################################
def get_trials(fh, offset=-1e-3, probe_duration=10e-3,
               filter_settings='saved', downsample=None, cb=None):
    '''
    Extract every trial, without rejecting artifacts

    Parameters
    ----------
    fh : ABRForwardMaskingFile
        Dataset to analyze.
    offset : float
        Start of the trial epoch, in seconds, re. masker onset (and of each
        probe response cut from it, re. probe onset).
    probe_duration : float
        The trial epochs are long enough to cut out probe responses of this
        duration.
    filter_settings : {None, 'saved', dict}
        See `cftsdata.summarize_abr.process_file`.
    downsample : {None, int}
        Decimation factor. See `cftsdata.abr.choose_downsample` for choosing
        one that keeps the probe onsets on whole samples.
    '''
    duration = fh.get_trial_duration(probe_duration)
    return _get_epochs(fh, offset, duration, filter_settings,
                       downsample=downsample, cb=cb, columns=COLUMNS)


def is_probe_alone(df):
    '''
    True for each row of `df` that is a probe-alone condition (masker silent)
    '''
    return np.isneginf(df.index.get_level_values('masker_level'))


def _panels(waveforms):
    '''
    Group the waveforms into one panel per masker level and probe level

    Returns a list of ((masker level, probe level), masked, alone), where
    `masked` holds the masked waveforms (one per gap) and `alone` the
    probe-alone waveform at that probe level (either may be None). Without
    masked conditions, there is one panel per probe level.
    '''
    alone_mask = is_probe_alone(waveforms)
    masked = waveforms.loc[~alone_mask]
    alone = waveforms.loc[alone_mask]

    def get_alone(probe_level):
        a = alone.loc[alone.index.get_level_values('probe_level') ==
                      probe_level]
        return a if len(a) else None

    if len(masked) == 0:
        return [((-np.inf, pl), None, get_alone(pl))
                for pl in alone.index.unique('probe_level')]
    return [(key, data, get_alone(key[1]))
            for key, data in masked.groupby(['masker_level', 'probe_level'])]


def _panel_title(key):
    masker_level, probe_level = key
    if np.isneginf(masker_level):
        return f'Probe alone, {probe_level:.0f} dB SPL'
    return f'Masker {masker_level:.0f} dB SPL, probe {probe_level:.0f} dB SPL'


def _gap_label(gap):
    return f'{gap * 1e3:g} ms'


def stimulus_title(settings):
    '''
    Masker and probe frequency, from the experiment settings (`fh.erp_metadata`
    or the saved experiment settings)
    '''
    masker = freq_to_label(settings['masker_frequency'], 'k')
    probe = freq_to_label(settings['probe_frequency'], 'k')
    return f'Masker {masker}, probe {probe}'


################################################################################
# Plotting
################################################################################
def plot_probe_waveforms(probe_mean, title=None):
    '''
    Waterfall plot of the average response to the probe

    One panel per masker level and probe level, with the gaps stacked (the
    shortest at the top) and the probe alone, if present, at the bottom.

    Parameters
    ----------
    probe_mean : pd.DataFrame
        Average probe responses as returned by `average_epochs`.
    title : {None, str}
        Figure title.
    '''
    panels = _panels(probe_mean)
    n_rows = max(len(m) if m is not None else 0 for _, m, _ in panels) + 1
    figure, axes = plt.subplots(1, len(panels),
                                figsize=(6*len(panels), 2 + 0.4*n_rows),
                                squeeze=False)
    for ax, (key, masked, alone) in zip(axes[0], panels):
        rows, labels = [], []
        # waterfall_plot draws the last row at the top.
        if alone is not None:
            rows.append(alone.iloc[0].values)
            labels.append('alone')
        if masked is not None:
            masked = masked.sort_index(level='gap', ascending=False)
            for gap, row in zip(masked.index.get_level_values('gap'),
                                masked.values):
                rows.append(row)
                labels.append(_gap_label(gap))
        data = pd.DataFrame(rows, columns=probe_mean.columns,
                            index=pd.Index(labels, name='gap'))
        waterfall_plot(ax, data, 'gap', x_transform=lambda x: x*1e3,
                       plotkw={'lw': 0.75})
        ax.set_title(_panel_title(key))
        ax.set_xlabel('Time re. probe onset (msec)')
    if title is not None:
        figure.suptitle(title)
    return figure


def plot_trial_waveforms(trial_mean, masker_duration, title=None,
                         cmap='viridis'):
    '''
    Average waveform of the whole trial, with the gaps overlaid

    One panel per masker level and probe level. Each gap is colored by its
    duration, with its probe onset marked. The probe alone, if present, is
    drawn as a dashed black line. The masker is shaded.

    Parameters
    ----------
    trial_mean : pd.DataFrame
        Average trial waveforms as returned by `average_epochs`, one column
        per timepoint (in seconds re. masker onset).
    masker_duration : float
        Duration of the masker, in seconds.
    title : {None, str}
        Figure title.
    cmap : str
        Name of a sequential matplotlib colormap.
    '''
    panels = _panels(trial_mean)
    gaps = trial_mean.loc[~is_probe_alone(trial_mean)] \
        .index.get_level_values('gap')
    norm = Normalize(gaps.min() * 1e3, gaps.max() * 1e3) if len(gaps) else None
    cmap = colormaps[cmap]
    t = trial_mean.columns.values * 1e3
    figure, axes = plt.subplots(len(panels), 1, figsize=(12, 3*len(panels)),
                                squeeze=False, constrained_layout=True)
    for ax, (key, masked, alone) in zip(axes[:, 0], panels):
        ax.axvspan(0, masker_duration * 1e3, color='0.9', zorder=-2)
        if alone is not None:
            ax.plot(t, alone.iloc[0].values, 'k--', lw=0.75)
        if masked is not None:
            for gap, row in zip(masked.index.get_level_values('gap'),
                                masked.values):
                color = cmap(norm(gap * 1e3))
                ax.plot(t, row, lw=0.75, color=color)
                ax.axvline((masker_duration + gap) * 1e3, color=color,
                           lw=0.5, ls=':', zorder=-1)
        ax.set_title(_panel_title(key))
        ax.set_xlabel('Time re. masker onset (msec)')
        ax.set_ylabel('Amplitude (V)')
        ax.grid(False)
    if norm is not None:
        figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes[:, 0],
                        label='Gap (msec)')
    if title is not None:
        figure.suptitle(title)
    return figure


################################################################################
# Summary
################################################################################
def process_file(filename, manager, offset=-1e-3, duration=10e-3,
                 filter_settings='saved', n_epochs='saved', target_fs=12.5e3,
                 latency_correction=0, gain_correction=1, eeg_duration=2.5):
    '''
    Extract forward-masking ABR probe responses, average and save result to
    CSV files

    Parameters
    ----------
    filename : path
        Path to forward-masking ABR experiment.
    manager : instance of DatasetManager
        DatasetManager for handling data storage and review.
    offset : sec
        The start of each probe response, in seconds, re. probe onset (and of
        each trial, re. masker onset). Negative values can be used to extract
        a baseline (which, for short gaps, includes the end of the masker).
    duration : sec
        The duration of each probe response, in seconds.
    filter_settings : {None, 'saved', dict}
        If None, no additional filtering is done. If 'saved', uses the digital
        filter settings that were saved in the file. If a dictionary, must
        contain 'lb' (the lower bound of the passband in Hz), 'ub' (the upper
        bound of the passband in Hz) and 'order'. The whole trial is filtered
        before the probe response is cut out.
    n_epochs : {None, 'saved', int}
        If None, all trials will be used. If 'saved', use the number of
        averages defined at acquisition time. If integer, will limit the
        number of trials per condition to this number.
    target_fs : float
        Lowest acceptable sampling rate after decimation. The decimation
        factor is chosen so that the probe onsets stay on whole samples (see
        `cftsdata.abr.choose_downsample`).
    latency_correction : float
        Correction, in seconds, to apply to timing of ABR. This allows us to
        retroactively correct for any ADC or DAC delays that were present in
        the acquisition system.
    gain_correction : float
        Correction to apply to the scaling of the waveform.
    eeg_duration : float
        Duration, in minutes, of EEG to analyze for RMS and PSD (useful for
        validating settings on amplifier).
    '''
    settings = locals()
    filename = Path(filename)
    settings.pop('manager')
    settings['filename'] = str(settings['filename'])
    settings['creation_time'] = dt.datetime.now().isoformat()

    fh = abr_forward_masking.load(filename)
    if len(fh.erp_metadata) == 0:
        raise IOError('No data in file')

    md = fh.erp_metadata.iloc[:1].to_dict('records')[0]
    for column in COLUMNS + ['masker_polarity', 't0']:
        md.pop(column, None)
    masker_duration = fh.get_setting('masker_duration')
    title = stimulus_title(md)

    onsets = np.unique(fh.probe_onsets.values)
    downsample = choose_downsample(fh.eeg.fs, onsets, target_fs)
    settings['downsample'] = downsample
    settings['actual_fs'] = fh.eeg.fs / downsample
    settings['probe_onsets'] = onsets.tolist()

    if n_epochs == 'saved':
        n_epochs = fh.get_setting('averages')

    with manager.create_cb() as cb:
        def cb_rescale(frac):
            nonlocal cb
            cb(frac * 0.5)

        trials = get_trials(fh, offset + latency_correction, duration,
                            filter_settings, downsample=downsample,
                            cb=cb_rescale)
        if gain_correction != 1:
            trials = trials * gain_correction
        if latency_correction != 0:
            trials.columns = trials.columns - latency_correction

        reject_threshold = fh.get_setting('reject_threshold', reconcile='last')
        reject_mode = fh.get_setting_default('reject_mode', 'absolute value')
        trials, valid = reject_epochs(trials, reject_threshold, reject_mode)
        if n_epochs is not None:
            trials = limit_epochs(trials, n_epochs, COLUMNS)
        info = trial_info(trials, valid, CONDITIONS)
        cb(0.6)

        probes = fh.cut_probes(trials, offset, duration)
        probe_mean = average_epochs(probes)
        trial_mean = average_epochs(trials)
        cb(0.7)

        manager.save_dict(settings, SUFFIXES['processing_settings'])
        manager.save_dict(md, SUFFIXES['settings'])
        manager.save_df(probe_mean, SUFFIXES['waveforms'])
        manager.save_df(trial_mean, SUFFIXES['trial_waveforms'])
        manager.save_df(info, SUFFIXES['trials'])

        manager.save_fig(plot_probe_waveforms(probe_mean, title),
                         'ABR forward masking waveforms.pdf')
        manager.save_fig(plot_trial_waveforms(trial_mean, masker_duration,
                                              title),
                         'ABR forward masking trial.pdf')
        cb(0.85)

        eeg_psd, eeg_rms = eeg_spectrum(fh, eeg_duration)
        manager.save_fig(plot_eeg_spectrum(eeg_psd),
                         'ABR forward masking eeg spectrum.pdf')
        manager.save_df(eeg_psd, SUFFIXES['eeg_spectrum'])
        manager.save_dict(eeg_rms, SUFFIXES['eeg_rms'])

        cb(1.0)
        plt.close('all')

    return True


def main():
    parser = argparse.ArgumentParser('Summarize forward-masking ABR files in '
                                     'folder')
    add_default_options(parser)
    args = vars(parser.parse_args())
    process_files(glob_pattern='**/*abr_forward_masking*', fn=process_file,
                  expected_suffixes=expected_suffixes, **args)
