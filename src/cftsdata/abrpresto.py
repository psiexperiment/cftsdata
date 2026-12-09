import logging
log = logging.getLogger(__name__)

import warnings

import argparse
import datetime as dt
from functools import partial
from math import ceil

import pandas as pd

from ABRpresto._version import __version__ as ABRpresto_version
from ABRpresto import XCsub
from psidata.manager import add_default_options, process_files

import cftsdata
from . import abr


COLUMNS = ['frequency', 'level', 'polarity']


expected_suffixes = [
    'ABRpresto diagnostics.pdf',
    'ABRpresto threshold.json',
    'ABRpresto threshold.csv',
    'ABRpresto settings.json',
]


XCsubargs = {
    'seed': 0,
    'pst_range': [0.0005, 0.006],
    'N_shuffles': 500,
    'avmode': 'median',
    'peak_lag_threshold': 0.5,
    'XC0m_threshold': 0.3,
    'XC0m_sigbounds': 'increasing, midpoint within one step of x range',  # sets bounds to make slope positive,
    # and midpoint within [min(level) - step, max(level) + step] step is usually 5 dB
    'XC0m_plbounds': 'increasing',  # sets bounds to make slope positive
    'second_filter': 'pre-average',
    'calc_XC0m_only': True,
    'save_data_resamples': False  # use this to save intermediate data (from each resample)
}


# Epoch extracted for ABRpresto (s re. the electrical stimulus onset), before any delay.
EPOCH_OFFSET = -1e-3
EPOCH_DURATION = 10e-3


def get_settings(filename, delay=None):
    '''
    ABRpresto settings and epoch window for a dataset, with the analysis window and the end
    of the epoch shifted later by the acoustic delay

    Parameters
    ----------
    filename : path
        Dataset. Used to choose the delay if `delay` is None (see
        `cftsdata.abr.acoustic_delay`).
    delay : float or None
        Acoustic delay (s) to use instead.

    Returns
    -------
    xcsub_args : dict
        Keyword arguments for `XCsub.estimate_threshold`.
    epoch : dict
        `offset` and `duration` (s) for `get_epochs_filtered`.
    '''
    if delay is None:
        delay = abr.acoustic_delay(filename)
    lb, ub = XCsubargs['pst_range']
    xcsub_args = {**XCsubargs, 'pst_range': [lb + delay, ub + delay]}
    epoch = {'offset': EPOCH_OFFSET, 'duration': EPOCH_DURATION + delay}
    return xcsub_args, epoch


def process_file(filename, manager, target_fs=12.5e3, delay=None, base_filename=''):
    '''
    Extract ABR epochs, filter and save result to CSV files

    Parameters
    ----------
    filename : path
        Path to ABR experiment. If it's a set of ABR experiments, epochs across
        all experiments will be combined for the analysis.
    manager : instance of DatasetManager
        DatasetManager for handling data storage and review.
    target_fs : float
        TODO
    delay : float or None
        Acoustic delay (s) re. the in-ear coupler. If None, chosen from the paradigm (see
        `cftsdata.abr.acoustic_delay`). The ABRpresto analysis window and the end of the epoch are
        shifted later by this much.
    '''
    settings = locals()
    settings.pop('manager')
    settings.pop('filename')
    settings['creation_time'] = dt.datetime.now().isoformat()
    settings['versions'] = {
        'cftsdata': cftsdata.__version__,
        'ABRpresto': ABRpresto_version,
    }
    xcsub_args, epoch = get_settings(filename, delay)
    settings['delay'] = xcsub_args['pst_range'][0] - XCsubargs['pst_range'][0]
    settings['pst_range'] = xcsub_args['pst_range']
    settings['epoch'] = epoch

    with manager.create_cb():
        fh = abr.load(filename)
        downsample = int(ceil(fh.eeg.fs / target_fs))
        settings['downsample'] = downsample
        settings['actual_fs'] = fh.eeg.fs / downsample
        epochs = fh.get_epochs_filtered(downsample=downsample,
                                        columns=['frequency', 'level', 'polarity'],
                                        reject_threshold='saved-last', **epoch)

        result = {}
        figures = []
        for freq, freq_df in epochs.groupby('frequency'):
            r, fig = XCsub.estimate_threshold(freq_df, **xcsub_args)
            result[freq] = r
            fig.suptitle(abr.freq_to_label(freq))
            figures.append(fig)

        th_table = pd.Series({k: v['threshold'] for k, v in result.items()}, name='threshold')
        th_table.index.name = 'frequency'

        manager.save_df(th_table.reset_index(), 'ABRpresto threshold.csv', index=False)
        manager.save_dict(result, 'ABRpresto threshold.json')
        manager.save_dict(settings, 'ABRpresto settings.json')
        manager.save_figs(figures, 'ABRpresto diagnostics.pdf')


def main():
    parser = argparse.ArgumentParser('Threshold ABR data using ABRpresto')
    add_default_options(parser)
    args = vars(parser.parse_args())

    fn = partial(process_file)
    process_files(glob_pattern='**/*abr_io*', fn=fn, expected_suffixes=expected_suffixes, **args)
