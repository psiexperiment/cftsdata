'''
Plumbing shared by the loaders in this package.

Exposed as `cftsdata.loaders.ensure_suffix` for decorating ad-hoc loaders.
'''
from functools import wraps
from pathlib import Path

import pandas as pd


def ensure_suffix(default_suffix):
    '''
    Allow a loader to be called with either the dataset folder or the file

    The summarize scripts save each data product to the dataset folder as
    `{dataset stem} {suffix}`, so given the folder we can map straight to the
    expected filename.

    The wrapped function gains a `suffix` keyword that overrides the default.
    This is needed where the same data product is saved under more than one
    name (e.g., the Verhulst EFR analysis appends ` linear`). The default is
    also exposed as the `suffix` attribute of the wrapped function.
    '''
    def decorator(f):
        @wraps(f)
        def wrapper(filename, *args, suffix=None, **kwargs):
            if suffix is None:
                suffix = default_suffix
            filename = Path(filename)
            if not filename.name.endswith(suffix):
                filename = filename / f'{filename.stem} {suffix}'
            return f(filename, *args, **kwargs)
        wrapper.suffix = default_suffix
        return wrapper
    return decorator


def rewrap(loader, default_suffix):
    '''
    Reuse another module's loader for a file saved under a different suffix

    Many summaries save the same kind of file (e.g., the experiment settings or
    the EEG spectrum) under their own name. This applies `ensure_suffix` with
    `default_suffix` to the undecorated function behind `loader`.
    '''
    return ensure_suffix(default_suffix)(loader.__wrapped__)


def read_waveforms(filename, index_col):
    '''
    Read waveforms saved one row per condition, one column per timepoint
    '''
    df = pd.read_csv(filename, index_col=index_col)
    df.columns = df.columns.astype('float')
    df.columns.name = 'time'
    return df


def select_levels(df, **levels):
    '''
    Select the rows matching each index level given (None selects all)
    '''
    for name, value in levels.items():
        if value is not None:
            df = df.xs(value, level=name, drop_level=False)
    return df
