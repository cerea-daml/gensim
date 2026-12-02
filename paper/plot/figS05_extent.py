#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S5: sea-ice extent and its 20-year trends.

(a) April and September extent 1995-2024, (b) mean seasonal cycle
2015-2018, (c, d) 20-year trend of OSISAF and GenSIM per month, and
(e) September trend of all products. Reads ``figS05_extent.csv``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import matplotlib.dates as mpl_d
import matplotlib.gridspec as mpl_gs
import matplotlib.patches as mpl_p
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Internal modules
from _style import PRODUCT_STYLES, bold, parse_args, read_tidy
from _style import save_figure, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_extent', 'main']

PRODUCTS = ['OSISAF', 'NSIDC', 'PIOMAS', 'neXtSIM', 'GenSIM']
MONTH_LETTERS = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']
TREND_LABEL = r'Trend ($\times10^6$ km$^{2}$ 10yr$^{-1}$)'


def _hide_frame(ax: plt.Axes) -> None:
    r'''
    Make an axis invisible apart from its artists.

    Parameters
    ----------
    ax : plt.Axes
        Axis to clean.
    '''
    ax.set_facecolor('none')
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    for side in ('left', 'right', 'bottom'):
        ax.spines[side].set_visible(False)


def _trend_matrix(df: pd.DataFrame, panel: str) -> np.ndarray:
    r'''
    Assemble the (month, year) trend matrix of a heat-map panel.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy extent data.
    panel : str
        Panel letter, ``c`` or ``d``.

    Returns
    -------
    np.ndarray
        Trend in 1e6 km2 per 10 yr with shape (12, 10).
    '''
    rows = []
    for m in range(12):
        sub = df[(df['panel'] == panel)
                 & (df['series'].str.endswith(f'{m + 1:02d}'))]
        sub = sub.assign(x=pd.to_numeric(sub['x']))
        rows.append(sub.sort_values('x')['y'].values)
    return np.stack(rows)


def _plot_series(
    ax: plt.Axes,
    df: pd.DataFrame,
    panel: str,
    xconv: str,
) -> dict:
    r'''
    Plot all product lines of a panel.

    Parameters
    ----------
    ax : plt.Axes
        Axis to draw on.
    df : pd.DataFrame
        Tidy extent data.
    panel : str
        Panel letter.
    xconv : str
        ``date`` (April/September lines), ``month`` or ``index``.

    Returns
    -------
    dict
        Line handles keyed by product, for the legend.
    '''
    handles = {}
    for product in PRODUCTS:
        sub = df[(df['panel'] == panel) & (df['series'] == product)]
        if xconv == 'date':
            time = pd.to_datetime(sub['x'])
            for month in (4, 9):
                curr = sub[time.dt.month == month]
                ax.plot(
                    pd.to_datetime(curr['x']), curr['y'],
                    **PRODUCT_STYLES[product]
                )
            continue
        sub = sub.assign(x=pd.to_numeric(sub['x'])).sort_values('x')
        handles[product], = ax.plot(
            np.arange(len(sub)), sub['y'].values,
            label=product, **PRODUCT_STYLES[product]
        )
    return handles


def plot_extent(df: pd.DataFrame) -> plt.Figure:
    r'''
    Draw the extent figure.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy data of ``figS05_extent.csv``.

    Returns
    -------
    plt.Figure
        The extent figure.

    Examples
    --------
    >>> fig = plot_extent(read_tidy(Path('figS05_extent.csv')))
    ... # doctest: +SKIP
    '''
    fig = plt.figure(figsize=(5, 4))
    gs = mpl_gs.GridSpec(
        nrows=1, ncols=2, left=0.1, right=0.945, bottom=0.65, wspace=0.1,
        width_ratios=[0.6, 0.4]
    )
    ax_series = fig.add_subplot(gs[0])
    ax_series.axvline(
        pd.to_datetime('2007-01-01'), c='black', lw=0.5, ls='-', zorder=9
    )
    ax_series.arrow(
        x=mpl_d.date2num(pd.Timestamp('2007-02-01')), y=14, dx=360 * 6.5,
        dy=0, width=.002, head_width=0.2, head_length=60, ec='black',
        fc='black'
    )
    ax_series.text(
        pd.Timestamp('2007-03-01'), 12, 'Regime shift', ha='left',
        va='bottom'
    )
    ax_series.add_artist(mpl_p.Ellipse(
        (mpl_d.date2num(pd.Timestamp('2012-09-30')), 3.7), 360., 1.3,
        ec='black', fc='none', lw=0.5, zorder=9
    ))
    ax_series.text(
        pd.Timestamp('2012-09-30'), 0., 'Observed\nminimum', ha='center',
        va='bottom'
    )
    _plot_series(ax_series, df, 'a', 'date')
    ax_series.set_xlim(
        pd.to_datetime('1995-01-01'), pd.to_datetime('2024-12-31')
    )
    ax_series.set_xticks(pd.date_range('1995-01-01', '2025-01-01', freq='5YS'))
    ax_series.xaxis.set_major_formatter(mpl_d.DateFormatter('%Y'))
    ax_series.set_ylim(0, 15)
    bbox = ax_series.get_position()
    fig.text(
        x=bbox.x0 - 0.05, y=(bbox.y0 + bbox.y1) / 2,
        s=r'Sea-ice extent ($\times 10^6$ km$^{2}$)', rotation=90,
        ha='right', va='center'
    )
    ax_series.text(
        x=0.0, y=1.02, s=bold('a') + ' April and September extent',
        ha='left', va='bottom', transform=ax_series.transAxes
    )

    ax_cycle = fig.add_subplot(gs[1])
    handles = _plot_series(ax_cycle, df, 'b', 'month')
    ax_cycle.set_ylim(0, 15)
    ax_cycle.set_yticklabels([])
    ax_cycle.set_xlim(0., 11.)
    ax_cycle.set_xticks(np.arange(12), [m[0] for m in _month_names()])
    ax_cycle.text(
        x=0.0, y=1.02, s=bold('b') + ' Extent cycle (2015--2018)',
        ha='left', va='bottom', transform=ax_cycle.transAxes
    )
    ax_legend = fig.add_axes([0.1, 0.555, 0.85, 0.1])
    _hide_frame(ax_legend)
    ax_legend.legend(
        [handles[p] for p in PRODUCTS], PRODUCTS, ncols=6, loc=10,
        bbox_to_anchor=(0.495, 0.15), columnspacing=1
    )

    gs = mpl_gs.GridSpec(
        nrows=6, ncols=2, left=0.1, right=0.945, top=0.5, bottom=0.1,
        wspace=0.3, hspace=2, width_ratios=[0.6, 0.4]
    )
    ax_osisaf = fig.add_subplot(gs[:3, 0])
    ax_gensim = fig.add_subplot(gs[3:, 0])
    ax_sept = fig.add_subplot(gs[:4, 1])
    for ax, panel, name in ((ax_osisaf, 'c', 'OSISAF'),
                            (ax_gensim, 'd', 'GenSIM')):
        cf_trend = ax.pcolormesh(
            _trend_matrix(df, panel), cmap='RdBu', vmin=-1.5, vmax=1.5
        )
        ax.set_ylim(12, 0)
        ax.set_yticks(np.arange(12) + 0.5, MONTH_LETTERS, fontsize=6)
        ax.text(
            x=0.0, y=1.02, s=bold(panel) + f' Trend {name}', ha='left',
            va='bottom', transform=ax.transAxes
        )
    ax_osisaf.set_xticks([])
    ax_gensim.set_xticks(np.arange(1, 10, 2) + 0.5, np.arange(1, 10, 2) + 2015)
    bbox_0 = ax_osisaf.get_position()
    bbox_1 = ax_gensim.get_position()
    fig.text(
        x=bbox_0.x0 - 0.05, y=(bbox_0.y0 + bbox_1.y1) / 2,
        s='20-year trend', rotation=90, ha='right', va='center'
    )
    bbox = gs[5, 1].get_position(fig)
    cax = fig.add_axes([bbox.x0, bbox.y1 + 0.015, bbox.x1 - bbox.x0, 0.01])
    cbar = fig.colorbar(cf_trend, cax, orientation='horizontal', extend='both')
    cbar.set_label(TREND_LABEL, labelpad=2)

    ax_sept.axhline(0, c='black', ls='-', lw=0.2)
    _plot_series(ax_sept, df, 'e', 'index')
    ax_sept.text(
        x=0.0, y=1.02, s=bold('e') + ' September trend', ha='left',
        va='bottom', transform=ax_sept.transAxes
    )
    ax_sept.set_ylim(-2, 0)
    ax_sept.set_xlim(-0.2, 9.2)
    ax_sept.set_ylabel(TREND_LABEL)
    ax_sept.set_xticks(np.arange(1, 10, 2), np.arange(1, 10, 2) + 2015)
    return fig


def _month_names() -> List[str]:
    r'''
    Return the English month names.

    Returns
    -------
    list of str
        January to December.
    '''
    import calendar
    return [calendar.month_name[m] for m in range(1, 13)]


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
    df = read_tidy(Path(args.data_dir) / 'figS05_extent.csv')
    save_figure(plot_extent(df), args.out, args.dpi)


if __name__ == '__main__':
    main()
