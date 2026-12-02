#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S6: average sea-ice thickness and total sea-ice area.

(a, c) April and September series 1995-2024 and (b, d) mean seasonal
cycle 2015-2018 of the average thickness (top) and the area (bottom).
Reads ``figS06_area_thickness.csv``.
'''

# System modules
import calendar
import logging
from pathlib import Path
from typing import Dict, List, Optional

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
__all__ = ['plot_area_thickness', 'main']

THICKNESS = ['CS2/SMOS', 'IceSAT2', 'PIOMAS', 'neXtSIM', 'GenSIM']
AREA = ['OSISAF', 'NSIDC', 'PIOMAS', 'neXtSIM', 'GenSIM']
LEGEND_LABELS = [
    'CS2/SMOS/OSISAF', 'IceSAT2/NSIDC', 'PIOMAS', 'neXtSIM', 'GenSIM'
]


def _plot_pair(
    gs: mpl_gs.GridSpec,
    fig: plt.Figure,
    df: pd.DataFrame,
    panels: str,
    names: List[str],
    ylim: float,
) -> Dict[str, plt.Axes]:
    r'''
    Draw the time series and the seasonal cycle of one quantity.

    Parameters
    ----------
    gs : mpl_gs.GridSpec
        Grid with the two axes.
    fig : plt.Figure
        Figure to draw on.
    df : pd.DataFrame
        Tidy data.
    panels : str
        Two panel letters (series, cycle).
    names : list of str
        Series names in drawing order.
    ylim : float
        Upper y limit.

    Returns
    -------
    dict
        The axes (``series``, ``cycle``) and the cycle line handles.
    '''
    ax_series = fig.add_subplot(gs[0])
    ax_cycle = fig.add_subplot(gs[1])
    handles = []
    for name in names:
        sub = df[(df['panel'] == panels[0]) & (df['series'] == name)]
        time = pd.to_datetime(sub['x'])
        for month in (4, 9):
            curr = sub[time.dt.month == month]
            ax_series.plot(
                pd.to_datetime(curr['x']), curr['y'],
                **PRODUCT_STYLES[name]
            )
        cyc = df[(df['panel'] == panels[1]) & (df['series'] == name)]
        cyc = cyc.assign(x=pd.to_numeric(cyc['x'])).sort_values('x')
        handle, = ax_cycle.plot(
            np.arange(len(cyc)), cyc['y'].values, **PRODUCT_STYLES[name]
        )
        handles.append(handle)
    ax_series.set_xlim(
        pd.to_datetime('1995-01-01'), pd.to_datetime('2024-12-31')
    )
    ax_series.set_xticks(
        pd.date_range('1995-01-01', '2025-01-01', freq='5YS')
    )
    ax_series.xaxis.set_major_formatter(mpl_d.DateFormatter('%Y'))
    ax_series.set_ylim(0, ylim)
    ax_series.axvline(
        pd.to_datetime('2007-01-01'), c='black', lw=0.5, ls='-', zorder=9
    )
    ax_cycle.set_ylim(0, ylim)
    ax_cycle.set_yticklabels([])
    ax_cycle.set_xlim(0., 11.)
    ax_cycle.set_xticks(
        np.arange(12), [calendar.month_name[m][:1] for m in range(1, 13)]
    )
    return {'series': ax_series, 'cycle': ax_cycle, 'handles': handles}


def _annotate_minimum(
    ax: plt.Axes,
    y_ellipse: float,
    height: float,
) -> None:
    r'''
    Mark the observed September minimum.

    Parameters
    ----------
    ax : plt.Axes
        Time-series axis.
    y_ellipse : float
        Centre of the ellipse.
    height : float
        Height of the ellipse in data units.
    '''
    ax.add_artist(mpl_p.Ellipse(
        (mpl_d.date2num(pd.Timestamp('2012-09-30')), y_ellipse), 360.,
        height, ec='black', fc='none', lw=0.5, zorder=9
    ))


def plot_area_thickness(df: pd.DataFrame) -> plt.Figure:
    r'''
    Draw the thickness and area figure.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy data of ``figS06_area_thickness.csv``.

    Returns
    -------
    plt.Figure
        The thickness and area figure.

    Examples
    --------
    >>> fig = plot_area_thickness(read_tidy(Path('f.csv')))
    ... # doctest: +SKIP
    '''
    fig = plt.figure(figsize=(5, 4))
    gs = mpl_gs.GridSpec(
        nrows=1, ncols=2, left=0.1, right=0.945, bottom=0.55, wspace=0.1,
        width_ratios=[0.6, 0.4]
    )
    thick = _plot_pair(gs, fig, df, 'ab', THICKNESS, 2.8)
    ax = thick['series']
    ax.arrow(
        x=mpl_d.date2num(pd.Timestamp('2007-02-01')), y=2.7, dx=360 * 6.5,
        dy=0, width=.002, head_width=0.05, head_length=60, ec='black',
        fc='black'
    )
    ax.text(
        pd.Timestamp('2007-03-01'), 2.4, 'Regime shift', ha='left',
        va='bottom'
    )
    _annotate_minimum(ax, 1.1, 0.4)
    ax.text(
        pd.Timestamp('2012-09-30'), 0.4, 'Observed\nminimum', ha='center',
        va='bottom'
    )
    ax.set_ylabel('Average thickness (m)')
    ax.text(
        x=0.0, y=1.02, s=bold('a') + ' Thickness for April and September',
        ha='left', va='bottom', transform=ax.transAxes
    )
    thick['cycle'].text(
        x=0.0, y=1.02, s=bold('b') + ' Thickness cycle (2015--2018)',
        ha='left', va='bottom', transform=thick['cycle'].transAxes
    )
    ax_legend = fig.add_axes([0.1, 0.555, 0.85, 0.1])
    ax_legend.set_facecolor('none')
    ax_legend.xaxis.set_visible(False)
    ax_legend.yaxis.set_visible(False)
    for side in ('left', 'right', 'bottom'):
        ax_legend.spines[side].set_visible(False)
    ax_legend.legend(
        thick['handles'], LEGEND_LABELS, ncols=6, loc=10,
        bbox_to_anchor=(0.495, -0.9), columnspacing=0.5
    )

    gs = mpl_gs.GridSpec(
        nrows=1, ncols=2, left=0.1, right=0.945, top=0.4, bottom=0.1,
        wspace=0.1, width_ratios=[0.6, 0.4]
    )
    area = _plot_pair(gs, fig, df, 'cd', AREA, 11)
    ax = area['series']
    ax.arrow(
        x=mpl_d.date2num(pd.Timestamp('2007-02-01')), y=14, dx=360 * 6.5,
        dy=0, width=.002, head_width=0.5, head_length=60, ec='black',
        fc='black'
    )
    _annotate_minimum(ax, 2.8, 1.5)
    ax.text(
        pd.Timestamp('2012-09-30'), 0.2, 'Observed\nminimum', ha='center',
        va='bottom'
    )
    ax.set_ylabel(r'Area ($\times 10^6$ km$^2$)')
    ax.text(
        x=0.0, y=1.02, s=bold('c') + ' Area for April and September',
        ha='left', va='bottom', transform=ax.transAxes
    )
    area['cycle'].text(
        x=0.0, y=1.02, s=bold('d') + ' Area cycle (2015--2018)',
        ha='left', va='bottom', transform=area['cycle'].transAxes
    )
    fig.align_ylabels([thick['series'], area['series']])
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
    df = read_tidy(Path(args.data_dir) / 'figS06_area_thickness.csv')
    save_figure(plot_area_thickness(df), args.out, args.dpi)


if __name__ == '__main__':
    main()
