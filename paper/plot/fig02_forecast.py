#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 2: short-term forecast qualities of GenSIM.'''

# System modules
import logging
from typing import Optional, Sequence

# External modules
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib as mpl
import matplotlib.cm as mpl_cm
import matplotlib.dates as mpl_dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Internal modules
from _style import bold, parse_args, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_fig02', 'main']

VARS = ['sit', 'sic', 'sid', 'siu', 'siv', 'snt']
LABELS = ['SIT', 'SIC', 'SID', 'SIU', 'SIV', 'SNT']
C_NEXTSIM = '#00A9B3'
C_DET = '#5D3A9B'
C_MEAN = '#E65007'
C_MEMB = '#E62A07'
C_PERSIST = '0.5'


def cell_matrix(df: pd.DataFrame, panel: str) -> np.ndarray:
    r'''
    Arrange the cells of one panel as (variable, lead time) matrix.

    Parameters
    ----------
    df : pandas.DataFrame
        Tidy figure data.
    panel : str
        Panel letter, 'a' or 'b'.

    Returns
    -------
    numpy.ndarray
        Array with shape (6, 20).

    Examples
    --------
    >>> cell_matrix(df, 'a').shape  # doctest: +SKIP
    (6, 20)
    '''
    sub = df[(df.panel == panel) & (df.kind == 'cell')]
    sub = sub.assign(x=sub.x.astype(float))
    return np.stack([
        sub[sub.series == v].sort_values('x').y.to_numpy() for v in VARS
    ])


def line(df: pd.DataFrame, panel: str, series: str) -> pd.DataFrame:
    r'''
    Select one line of a panel, sorted by x.

    Parameters
    ----------
    df : pandas.DataFrame
        Tidy figure data.
    panel : str
        Panel letter.
    series : str
        Series name.

    Returns
    -------
    pandas.DataFrame
        Rows of the line with numeric (or datetime) x and y.

    Examples
    --------
    >>> line(df, 'c', 'neXtSIM')  # doctest: +SKIP
    '''
    sub = df[(df.panel == panel) & (df.series == series)].copy()
    if panel == 'e':
        sub['x'] = pd.to_datetime(sub['x'])
    else:
        sub['x'] = sub['x'].astype(float)
    return sub.sort_values('x')


def plot_fig02(df: pd.DataFrame) -> plt.Figure:
    r'''
    Draw Figure 2.

    Parameters
    ----------
    df : pandas.DataFrame
        Contents of ``fig02_forecast.csv``.

    Returns
    -------
    matplotlib.figure.Figure
        The finished figure.

    Examples
    --------
    >>> fig = plot_fig02(pd.read_csv('fig02_forecast.csv'))  # doctest: +SKIP
    '''
    fig = plt.figure(figsize=(6.85, 5.8), dpi=150)
    ax_lead = fig.add_axes([0.07, 0.69, 0.40, 0.27])

    # Panels a and b
    cmap_rmse = plt.get_cmap('viridis')
    norm_rmse = plt.Normalize(0, 30)
    rmse = cell_matrix(df, 'a')
    col = cmap_rmse(norm_rmse(rmse)).reshape(-1, 4)
    ax_lead.bar(
        np.arange(20)[None, :].repeat(6, axis=0).flatten(),
        height=0.8, width=1,
        bottom=np.arange(6)[:, None].repeat(20, axis=1).flatten(),
        color=col,
    )
    cmap_spread = plt.get_cmap('cmo.turbid_r')
    norm_spread = plt.Normalize(np.log2(0.7), 0)
    spread = cell_matrix(df, 'b')
    col = cmap_spread(norm_spread(np.log2(spread))).reshape(-1, 4)
    ax_lead.bar(
        np.arange(20)[None, :].repeat(6, axis=0).flatten(),
        height=0.8, width=1,
        bottom=np.arange(6)[:, None].repeat(20, axis=1).flatten() + 8,
        color=col,
    )
    ax_lead.set_ylim(14, 0)
    ax_lead.set_yticks(list(np.arange(6) + 0.4) + list(np.arange(6) + 8.4))
    ax_lead.set_yticklabels(LABELS * 2)
    ax_lead.text(
        -0.17, 0.77, 'RMSE', rotation=90, ha='right', va='center',
        transform=ax_lead.transAxes,
    )
    ax_lead.text(
        -0.17, 0.23, 'Spread', rotation=90, ha='right', va='center',
        transform=ax_lead.transAxes,
    )
    ax_lead.set_xticks([0] + list(range(3, 20, 4)))
    ax_lead.set_xticklabels(['12'] + list(np.arange(4, 21, 4) * 12))
    ax_lead.set_xlabel('Lead time (hours)', labelpad=2)
    ax_lead.set_xlim(-0.6, 19.5)
    ax_lead.spines.left.set_visible(False)
    ax_lead.text(
        0, 1.01, bold('a') + ' Improvement of GenSIM mean to deterministic',
        ha='left', va='bottom', transform=ax_lead.transAxes, zorder=99,
    )
    ax_lead.text(
        0, 0.48, bold('b') + ' Spread-skill ratio of GenSIM',
        ha='left', va='center', transform=ax_lead.transAxes, zorder=99,
    )

    cax = fig.add_axes([0.07, 0.605, 0.40, 0.012])
    sm = mpl_cm.ScalarMappable(norm=norm_rmse, cmap=cmap_rmse)
    cbar = fig.colorbar(sm, cax, orientation='horizontal', extend='both')
    cbar.set_label(
        r'RMSE improvement (\%)' if mpl.rcParams['text.usetex']
        else 'RMSE improvement (%)', labelpad=2,
    )
    cax = fig.add_axes([0.07, 0.505, 0.40, 0.012])
    sm = mpl_cm.ScalarMappable(norm=norm_spread, cmap=cmap_spread)
    cbar = fig.colorbar(sm, cax, orientation='horizontal', extend='both')
    cbar.set_ticks(np.log2([0.7, 0.8, 0.9, 1.]))
    cbar.set_ticklabels(['0.7', '0.8', '0.9', '1.0'])
    cbar.set_label('Spread-skill ratio', labelpad=2)

    # Panels c and d: spectra
    spec_axes = [
        ('c', [0.60, 0.735, 0.37, 0.225], (3E-3 * 144 * 0.4, 1E2 * 144),
         r'Power spectral density (m$^{2}$ km$^{2}$)', 'Thickness PSD'),
        ('d', [0.60, 0.46, 0.37, 0.225], (2E-5 * 144, 144.),
         r'Power spectral density (m$^{2}$ s$^{-2}$ km$^{2}$)',
         r'$u$-drift PSD'),
    ]
    for panel, rect, ylim, ylabel, name in spec_axes:
        ax = fig.add_axes(rect)
        ax.grid()
        styles = [
            ('neXtSIM', C_NEXTSIM, 1.4, '-', 2),
            ('Deterministic', C_DET, 0.9, '-.', 3),
            ('GenSIM_ensemble_mean', C_MEAN, 1.6, '-', 4),
            ('GenSIM_member', C_MEMB, 0.5, (0, (3, 2)), 5),
        ]
        for series, color, lw, ls, zorder in styles:
            sub = line(df, panel, series)
            ax.loglog(sub.x, sub.y, c=color, lw=lw, ls=ls, zorder=zorder)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks([400, 200, 100, 50, 25])
        if panel == 'c':
            ax.set_xticklabels([])
        else:
            ax.set_xticklabels(['400', '200', '100', '50', '25'])
            ax.set_xlabel('Wavelength (km)', labelpad=2)
        ax.set_xticks([], minor=True)
        ax.set_xlim(500, 23)
        ax.set_ylim(*ylim)
        ax.text(
            -0.19, 0.5, ylabel, rotation=90, ha='right', va='center',
            transform=ax.transAxes,
        )
        ax.text(
            0, 1.01, bold(panel) + f' {name}, 10-day lead time',
            ha='left', va='bottom', transform=ax.transAxes, zorder=99,
        )

    # Panel e: extent accuracy
    ax_acc = fig.add_axes([0.07, 0.07, 0.90, 0.21])
    ax_acc.grid()
    styles = [
        ('Persistence', C_PERSIST, ':', 0.9),
        ('Deterministic', C_DET, '-.', 0.9),
        ('GenSIM_member_median', C_MEMB, '--', 0.9),
        ('GenSIM_mean', C_MEAN, '-', 1.3),
    ]
    for series, color, ls, lw in styles:
        sub = line(df, 'e', series)
        ax_acc.plot(
            sub.x + pd.Timedelta('10d'), sub.y, c=color, ls=ls, lw=lw,
        )
    ax_acc.set_xlabel('Time')
    ax_acc.text(
        -0.075, 0.5, 'Extent accuracy', rotation=90,
        ha='right', va='center', transform=ax_acc.transAxes,
    )
    ax_acc.set_ylim(0.9, 1.)
    ax_acc.set_xlim(pd.Timestamp('2016-01-01'), pd.Timestamp('2018-12-31'))
    ax_acc.set_xticks(pd.date_range('2016-01-01', '2019-01-01', freq='1YS'))
    ax_acc.xaxis.set_major_formatter(mpl_dates.DateFormatter('%Y'))
    ax_acc.set_xticks(
        pd.date_range('2016-01-01', '2019-01-01', freq='1MS'), minor=True,
    )
    ax_acc.text(
        0, 1.01, bold('e') + ' Extent accuracy, 10-day lead time',
        ha='left', va='bottom', transform=ax_acc.transAxes, zorder=99,
    )

    # Legend
    ax_leg = fig.add_axes([0.2, 0.335, 0.6, 0.04])
    ax_leg.set_facecolor('none')
    ax_leg.set_xticks([])
    ax_leg.set_yticks([])
    for side in ['left', 'right', 'bottom']:
        ax_leg.spines[side].set_visible(False)
    handles = [
        Line2D([0], [0], label='neXtSIM', color=C_NEXTSIM, lw=1.4),
        Line2D([0], [0], label='Persistence', color=C_PERSIST, ls=':',
               lw=0.9),
        Line2D([0], [0], label='Deterministic', color=C_DET, ls='-.',
               lw=0.9),
        Line2D([0], [0], label='GenSIM member', color=C_MEMB, ls='--',
               lw=0.9),
        Line2D([0], [0], label='GenSIM mean', color=C_MEAN, lw=1.3),
    ]
    ax_leg.legend(handles=handles, ncol=5, loc=10, bbox_to_anchor=[0.5, 0.5])
    return fig


def main(argv: Optional[Sequence[str]] = None) -> None:
    r'''
    Command-line entry point.

    Parameters
    ----------
    argv : sequence of str, optional, default = None
        Command-line arguments; defaults to ``sys.argv``.

    Returns
    -------
    None

    Examples
    --------
    >>> main(['--out', 'fig02.pdf'])  # doctest: +SKIP
    '''
    args = parse_args('Plot Figure 2 (short-term forecasts).', argv)
    set_style(False if args.no_tex else None)
    df = pd.read_csv(args.data_dir / 'fig02_forecast.csv')
    fig = plot_fig02(df)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight')


if __name__ == '__main__':
    main()
