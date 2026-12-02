#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S15: learned weighting of the flow matching loss.

(a) Average weighting against the pseudo time for the resolutions 12,
24, 48, and 96 km. (b) Pseudo time against the sampling step for a
uniform schedule, the learned variance at 12 km, and the prediction
scheduler. Reads ``figS15_weighting.csv``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Internal modules
from _style import bold, parse_args, read_tidy, save_figure, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_weighting', 'main']

COLORS = ['#31485A', '#336285', '#9BBFDA', '#96D1FF']
STYLES = ['-', ':', '-.', '--']
RESOLUTIONS = ['12 km', '24 km', '48 km', '96 km']


def _line(df: pd.DataFrame, panel: str, series: str) -> pd.DataFrame:
    r'''
    Select one line of a panel.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy data of the figure.
    panel, series : str
        Panel letter and series name.

    Returns
    -------
    pd.DataFrame
        Rows of the line with numeric ``x`` and ``y``.
    '''
    sub = df[(df['panel'] == panel) & (df['series'] == series)]
    return sub.assign(x=pd.to_numeric(sub['x']))


def plot_weighting(df: pd.DataFrame) -> plt.Figure:
    r'''
    Draw the weighting figure.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy data of ``figS15_weighting.csv``.

    Returns
    -------
    plt.Figure
        The weighting figure.

    Examples
    --------
    >>> fig = plot_weighting(read_tidy(Path('figS15.csv')))
    ... # doctest: +SKIP
    '''
    fig, ax = plt.subplots(
        ncols=2, figsize=(7, 2), gridspec_kw={'wspace': 0.2}
    )
    ax[0].grid()
    for i, res in enumerate(RESOLUTIONS):
        line = _line(df, 'a', res)
        ax[0].plot(
            line['x'], line['y'], ls=STYLES[i], color=COLORS[i], label=res
        )
    ax[0].set_xlim(0, 1)
    ax[0].set_ylabel(r'Avg weighting $1/\overline{\mathbf{s}^2}$')
    ax[0].set_xlabel('Pseudo time')
    ax[0].legend(ncols=2, loc='upper right', bbox_to_anchor=(1, 1))
    ax[0].text(
        x=0., y=1.02, s=bold('a'), ha='left', va='bottom',
        transform=ax[0].transAxes
    )

    ax[1].grid()
    uniform = _line(df, 'b', 'Uniform')
    ax[1].plot(uniform['x'], uniform['y'], c='black', label='Uniform')
    learned = _line(df, 'b', 'mean_s2_12km')
    ax[1].plot(
        learned['x'], learned['y'], c=COLORS[0],
        label=r'$\overline{\mathbf{s}^2}$, 12 km'
    )
    sched = _line(df, 'b', 'Prediction_scheduler')
    ax[1].plot(
        sched['x'], sched['y'], c='firebrick', ls='--',
        label='Prediction scheduler'
    )
    ax[1].set_xlim(0, 20)
    ax[1].set_ylim(0, 1)
    ax[1].set_xticks(np.linspace(0, 20, 5))
    ax[1].set_xticks(np.linspace(0, 20, 21), minor=True)
    ax[1].legend(loc='upper center', bbox_to_anchor=(0.27, 1))
    ax[1].set_xlabel('Sampling step')
    ax[1].set_ylabel('Pseudo time')
    ax[1].text(
        x=0., y=1.02, s=bold('b'), ha='left', va='bottom',
        transform=ax[1].transAxes
    )
    return fig


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Read the figure data and store the figure.

    Parameters
    ----------
    argv : list of str, optional, default = None
        Command-line arguments; defaults to ``sys.argv``.
    '''
    args = parse_args(__doc__.splitlines()[0], argv)
    logging.basicConfig(level=logging.INFO)
    set_style(False if args.no_tex else None)
    df = read_tidy(Path(args.data_dir) / 'figS15_weighting.csv')
    save_figure(plot_weighting(df), args.out, args.dpi)


if __name__ == '__main__':
    main()
