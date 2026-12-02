#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S9: Eulerian spatial scaling in winter 2017-2018.

(a) Moments of the total deformation rate against the spatial scale
with fitted power laws and (b) scaling exponents beta(q) with the range
of the slopes between consecutive scales as error bars, for neXtSIM,
GenSIM, and the deterministic model. Reads
``figS09_eulerian_scaling.csv``.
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
__all__ = ['plot_scaling', 'main']

STYLES = {
    'neXtSIM': dict(c='black', ls='-', lw=0.75),
    'GenSIM': dict(c='#E65007', ls='-', lw=0.75),
    'Deterministic': dict(c='#81B3D5', ls='--', lw=0.75),
}
MARKERS = {1: 'o', 2: '+', 3: '*'}
OFFSETS = {'neXtSIM': -0.06, 'GenSIM': 0., 'Deterministic': 0.06}


def _plot_moments(ax: plt.Axes, df: pd.DataFrame) -> None:
    r'''
    Plot the moments with their fitted power laws.

    Parameters
    ----------
    ax : plt.Axes
        Axis of panel a.
    df : pd.DataFrame
        Tidy data of the figure.
    '''
    panel = df[df['panel'] == 'a']
    for model, style in STYLES.items():
        for q, marker in MARKERS.items():
            mom = panel[panel['series'] == f'{model}_q{q}_moment']
            line = panel[panel['series'] == f'{model}_q{q}_powerlaw']
            ax.plot(line['x'], line['y'], zorder=2, **style)
            ax.scatter(
                mom['x'], mom['y'], color=style['c'], marker=marker, s=14,
                lw=0.6, zorder=3
            )
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(10, 1000)
    ax.set_xlabel('Spatial scale (km)')
    ax.set_ylabel(
        r'$\langle\dot{\epsilon}^{q}_{\mathrm{tot}}\rangle$'
        r' (day$^{-q}$)'
    )
    ax.grid(ls='dotted', lw=0.5)
    for q in MARKERS:
        last = panel[panel['series'] == f'neXtSIM_q{q}_moment']
        last = last.sort_values('x')
        ax.text(
            850, last['y'].iloc[-1], f'q={q}', ha='left', va='center'
        )
    ax.text(
        0.02, 0.98, bold('a'), ha='left', va='top', transform=ax.transAxes
    )


def _plot_beta(ax: plt.Axes, df: pd.DataFrame) -> None:
    r'''
    Plot the scaling exponents with pairwise-slope error bars.

    Parameters
    ----------
    ax : plt.Axes
        Axis of panel b.
    df : pd.DataFrame
        Tidy data of the figure.
    '''
    panel = df[df['panel'] == 'b']
    for model, style in STYLES.items():
        fit = panel[(panel['series'] == model)
                    & (panel['kind'] == 'errorbar')].sort_values('x')
        curv = panel[panel['series'] == f'{model}_curvature_a']['y'].item()
        err = np.abs(np.stack((fit['y'] - fit['y_lo'],
                               fit['y_hi'] - fit['y'])))
        ax.errorbar(
            fit['x'] + OFFSETS[model], fit['y'], yerr=err, capsize=2,
            label=f'{model} ($a$={curv:.3f})', **style
        )
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel('Moment q')
    ax.set_ylabel(r'Structure function $\beta(q)$')
    ax.grid(ls='dotted', lw=0.5)
    ax.legend(loc='upper left', bbox_to_anchor=(0.08, 1.0))
    ax.text(
        0.02, 0.98, bold('b'), ha='left', va='top', transform=ax.transAxes
    )


def plot_scaling(df: pd.DataFrame) -> plt.Figure:
    r'''
    Draw the Eulerian scaling figure.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy data of ``figS09_eulerian_scaling.csv``.

    Returns
    -------
    plt.Figure
        The scaling figure.

    Examples
    --------
    >>> fig = plot_scaling(read_tidy(Path('figS09.csv')))
    ... # doctest: +SKIP
    '''
    fig, ax = plt.subplots(nrows=2, figsize=(3.2, 4.2), dpi=600)
    fig.subplots_adjust(hspace=0.45)
    _plot_moments(ax[0], df)
    _plot_beta(ax[1], df)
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
    df = read_tidy(Path(args.data_dir) / 'figS09_eulerian_scaling.csv')
    df['x'] = pd.to_numeric(df['x'])
    save_figure(plot_scaling(df), args.out, args.dpi)


if __name__ == '__main__':
    main()
