'''
Loaders for the data products written by `cftsdata.summarize_abr_forward_masking`

Probe-alone conditions have a masker level of -inf (and a gap of 0).
'''
import pandas as pd

from . import abr_adaptation as _adaptation
from ._util import ensure_suffix, read_waveforms, rewrap, select_levels


SUFFIXES = {
    'waveforms': 'ABR forward masking average waveforms.csv',
    'trial_waveforms': 'ABR forward masking trial waveforms.csv',
    'trials': 'ABR forward masking trials.csv',
    'processing_settings': 'ABR forward masking processing settings.json',
    'settings': 'ABR forward masking experiment settings.json',
    'eeg_spectrum': 'ABR forward masking eeg spectrum.csv',
    'eeg_rms': 'ABR forward masking eeg rms.json',
}

#: Index levels of the waveforms and trials (one row per condition).
CONDITIONS = ['masker_level', 'probe_level', 'gap']


@ensure_suffix(SUFFIXES['waveforms'])
def waveforms(filename, masker_level=None, probe_level=None, gap=None):
    '''
    Load the average response to the probe

    Parameters
    ----------
    filename : {str, pathlib.Path}
        Dataset folder or the average waveforms file itself.
    masker_level : {None, float}
        If provided, return only this masker level (-inf for probe alone).
    probe_level : {None, float}
        If provided, return only this probe level.
    gap : {None, float}
        If provided, return only this gap (in seconds).

    Returns
    -------
    df : pd.DataFrame
        Waveforms indexed by masker level, probe level and gap, one column per
        timepoint (in seconds re. probe onset). Pass through
        `cftsdata.util.to_long` for long format.
    '''
    df = read_waveforms(filename, list(range(len(CONDITIONS))))
    return select_levels(df, masker_level=masker_level,
                         probe_level=probe_level, gap=gap)


@ensure_suffix(SUFFIXES['trial_waveforms'])
def trial_waveforms(filename, masker_level=None, probe_level=None, gap=None):
    '''
    Load the average waveform of the whole trial (masker, gap and probe)

    Returns
    -------
    df : pd.DataFrame
        Waveforms indexed by masker level, probe level and gap, one column per
        timepoint (in seconds re. masker onset).
    '''
    df = read_waveforms(filename, list(range(len(CONDITIONS))))
    return select_levels(df, masker_level=masker_level,
                         probe_level=probe_level, gap=gap)


@ensure_suffix(SUFFIXES['trials'])
def trials(filename):
    '''
    Load the number of trials averaged and the fraction rejected

    Returns
    -------
    df : pd.DataFrame
        Indexed by masker level, probe level and gap with columns `epoch_n`
        (number of trials averaged) and `epoch_reject_ratio` (fraction of
        trials rejected as artifacts).
    '''
    return pd.read_csv(filename, index_col=list(range(len(CONDITIONS))))


settings = rewrap(_adaptation.settings, SUFFIXES['settings'])
processing_settings = rewrap(_adaptation.processing_settings,
                             SUFFIXES['processing_settings'])
eeg_spectrum = rewrap(_adaptation.eeg_spectrum, SUFFIXES['eeg_spectrum'])
eeg_rms = rewrap(_adaptation.eeg_rms, SUFFIXES['eeg_rms'])
