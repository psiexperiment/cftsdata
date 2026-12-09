'''
Loaders for the data products written by `cftsdata.summarize_trf`
'''
import json
from pathlib import Path

import pandas as pd

from ._util import ensure_suffix


SUFFIXES = {
    'summary': 'TRF summary.json',
    'figure': 'TRF.pdf',
    'figure_png': 'TRF.png',
    'checks_figure': 'TRF checks.pdf',
    'checks_figure_png': 'TRF checks.png',
    'mic_check': 'TRF mic check.csv',
    'eeg_check': 'TRF EEG check.csv',
    'impulse_response': 'TRF impulse response.csv',
    'impulse_response_cv': 'TRF impulse response cross-validation.csv',
    'transfer_function': 'TRF transfer function.csv',
    # One of each per analysis (e.g., envelope); see `analysis_suffix`.
    'trf': 'TRF {analysis}.csv',
    'null': 'TRF {analysis} null.csv',
    'cv': 'TRF {analysis} cross-validation.csv',
}


def analysis_suffix(product, analysis):
    '''
    Suffix of a per-analysis data product (`trf`, `null` or `cv`), e.g.,
    ``analysis_suffix('trf', 'envelope')`` is ``'TRF envelope.csv'``.
    '''
    return SUFFIXES[product].format(analysis=analysis)


@ensure_suffix(SUFFIXES['summary'])
def summary(filename):
    '''
    Summary of the analysis: settings, results of each analysis (ridge
    parameter, held-out r, z re the null), the impulse response and the
    trials flagged by the checks.
    '''
    return json.loads(Path(filename).read_text())


def _per_analysis(product, filename, analysis):
    filename = Path(filename)
    suffix = analysis_suffix(product, analysis)
    if not filename.name.endswith(suffix):
        filename = filename / f'{filename.stem} {suffix}'
    return filename


def trf(filename, analysis):
    '''
    TRF of one analysis: weights indexed by lag (s), one column per feature
    (e.g., the bands of the spectrogram mTRF) and `mean` (their average).

    Parameters
    ----------
    filename : {str, Path}
        Dataset folder or the file itself.
    analysis : str
        Name of the analysis (e.g., 'envelope', 'spectrogram', 'rectified').
    '''
    return pd.read_csv(_per_analysis('trf', filename, analysis),
                       index_col='lag')


def null(filename, analysis):
    '''
    TRFs fit to the EEG circularly shifted against the stimulus. For a
    univariate TRF (averaged across its features), one row per shift and one
    column per lag; for a multivariate TRF, indexed by shift and lag with one
    column per feature.
    '''
    filename = _per_analysis('null', filename, analysis)
    df = pd.read_csv(filename)
    if 'lag' in df.columns:
        return df.set_index(['shift', 'lag'])
    df = df.set_index('shift')
    df.columns = df.columns.astype(float)
    df.columns.name = 'lag'
    return df


def cross_validation(filename, analysis):
    '''
    Held-out r for each ridge parameter (`alpha`) and fold, with `feature`
    (univariate) or `model` (multivariate: the mTRF and its baseline).
    '''
    return pd.read_csv(_per_analysis('cv', filename, analysis))


@ensure_suffix(SUFFIXES['mic_check'])
def mic_check(filename):
    '''
    Microphone checks, one row per trial (see
    `cftsdata.summarize_trf.check_microphone`).
    '''
    return pd.read_csv(filename)


@ensure_suffix(SUFFIXES['eeg_check'])
def eeg_check(filename):
    '''
    EEG checks, one row per trial (see `cftsdata.summarize_trf.check_eeg`).
    '''
    return pd.read_csv(filename)


@ensure_suffix(SUFFIXES['impulse_response'])
def impulse_response(filename):
    '''
    Impulse response from the drive voltage to the microphone (Pa per V per
    sample), indexed by lag (s).
    '''
    return pd.read_csv(filename, index_col='lag')['impulse_response']


@ensure_suffix(SUFFIXES['transfer_function'])
def transfer_function(filename):
    '''
    Transfer function (dB SPL for 1 Vrms) measured (`measured`) and from the
    speaker calibration (`calibration`), with the stimulus spectrum
    (`stimulus_psd_db_re_peak`), indexed by frequency.
    '''
    return pd.read_csv(filename, index_col='frequency')
