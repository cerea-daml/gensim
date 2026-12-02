#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S2: RMSE improvement of GenSIM over the deterministic model.

Scorecard for the Arctic and the regions 1-5 (rows), the seasons
(columns), the variables (cell rows) and the lead times 12 h to 10 d
(cell columns). Reads ``figS02_scorecard_a.csv``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional, Sequence

# External modules
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib as mpl
import matplotlib.cm as mpl_cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Internal modules
from _style import parse_args, save_figure, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_scorecard', 'main']

SEASONS = ['Total', 'JFM', 'AMJ', 'JAS', 'OND']
VARIABLES = ['nRMSE', 'SIT', 'SIC', 'SID', 'SIU', 'SIV', 'SNT']
SINGLE_COLUMN = 3.4645669291
LEAD_TIMES = np.arange(12, 241, 12)


def _region_label(region: str) -> str:
    r'''
    Format the row label of a region.

    Parameters
    ----------
    region : str
        Region name in the data, ``Arctic`` or a number.

    Returns
    -------
    str
        Label as printed in the figure.
    '''
    return region if region == 'Arctic' else f'({region})'


def _scorecard_values(
    df: pd.DataFrame,
    region: str,
    season: str,
) -> np.ndarray:
    r'''
    Extract the improvement matrix of one scorecard panel.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy scorecard data.
    region, season : str
        Selected region and season.

    Returns
    -------
    np.ndarray
        Improvement in percent with shape (variables, lead times).
    '''
    sub = df[(df['region'].astype(str) == region)
             & (df['season'] == season)]
    table = sub.pivot(
        index='variable', columns='lead_time_h',
        values='rmse_improvement_percent'
    )
    return table.loc[VARIABLES, LEAD_TIMES].values


def plot_scorecard(
    df: pd.DataFrame,
    regions: Sequence[str],
    height: float = 4.,
) -> plt.Figure:
    r'''
    Draw a scorecard figure.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy scorecard data.
    regions : sequence of str
        Regions drawn as rows, in order.
    height : float, optional, default = 4.
        Figure height in inches.

    Returns
    -------
    plt.Figure
        The scorecard figure.

    Examples
    --------
    >>> fig = plot_scorecard(df, ['Arctic', '1'])  # doctest: +SKIP
    '''
    cmap = plt.get_cmap('cmo.balance_r')
    norm = plt.Normalize(-50, 50)
    n_rows = len(regions)
    fig, ax = plt.subplots(
        ncols=5, nrows=n_rows, dpi=300,
        figsize=(SINGLE_COLUMN, height),
        gridspec_kw={'wspace': 0.3}, squeeze=False,
    )
    for axi in ax.flatten():
        for side in axi.spines:
            axi.spines[side].set_visible(False)
        axi.set_yticks([])
        axi.set_xticks([])
        axi.set_xlim(-1, 19)
        axi.set_ylim(6.5, -0.5)
    for i, region in enumerate(regions):
        ax[i, 0].set_yticks(np.arange(7), VARIABLES, size=6)
        ax[i, 0].set_ylabel(_region_label(region), fontsize=8)
    for j, season in enumerate(SEASONS):
        ax[0, j].set_xticks([0, 18.5], ['12h', '10d'], size=6)
        ax[0, j].xaxis.tick_top()
        ax[0, j].set_title(season, fontsize=8)
    for i, region in enumerate(regions):
        for j, season in enumerate(SEASONS):
            values = _scorecard_values(df, region, season)
            ax[i, j].bar(
                np.tile(np.arange(20), 7), height=0.8, width=1,
                bottom=np.repeat(np.arange(7), 20) - 0.4,
                color=cmap(norm(values.flatten()))
            )
    sm = mpl_cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.92, 0.3, 0.015, 0.4])
    cbar = fig.colorbar(sm, cax, extend='both')
    cbar.set_ticks([-50, -25, 0., 25, 50])
    cbar.set_ticklabels(['-50', '-25', '0', '25', '50'])
    percent = r'\%' if mpl.rcParams['text.usetex'] else '%'
    cbar.set_label(f'RMSE improvement ({percent})')
    fig.align_ylabels(list(ax[:, 0]))
    fig.subplots_adjust(hspace=0.1, wspace=0.2)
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
    df = pd.read_csv(
        Path(args.data_dir) / 'figS02_scorecard_a.csv',
        dtype={'region': str}
    )
    fig = plot_scorecard(
        df, ['Arctic', '1', '2', '3', '4', '5']
    )
    save_figure(fig, args.out, args.dpi)


if __name__ == '__main__':
    main()
