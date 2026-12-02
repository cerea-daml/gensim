#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 7: permutation feature importance of the GenSIM network.

Note
----
The scores of the published figure were not stored. The figure data are
recomputed with ``compute/fig07_importance_gpu.py``; they agree with the
published figure to within 0.012 (mean absolute difference 0.001).
'''

# System modules
import logging
from typing import Optional, Sequence

# External modules
import matplotlib.cm as mpl_cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Internal modules
from _style import parse_args, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_fig07', 'main']

GROUPS = [
    ('states_initial', 'States\nInitial'),
    ('states_tendency', 'States\nTendency'),
    ('forcing_initial', 'Forcing\nInitial'),
    ('forcing_target', 'Forcing\nTarget'),
    ('forcing_degree_days', 'Forcing\nDeg Days'),
    ('forcing_all', 'Forcing\nAll'),
]
VARS = ['SIT', 'SIC', 'SID', 'SIU', 'SIV', 'SNT']


def plot_fig07(df: pd.DataFrame) -> plt.Figure:
    r'''
    Draw Figure 7.

    Parameters
    ----------
    df : pandas.DataFrame
        Contents of ``fig07_importance.csv``.

    Returns
    -------
    matplotlib.figure.Figure
        The finished figure.

    Examples
    --------
    >>> fig = plot_fig07(pd.read_csv('fig07_importance.csv'))
    ...  # doctest: +SKIP
    '''
    cmap = plt.get_cmap('Reds')
    norm = plt.Normalize(0, 1)
    fig, ax = plt.subplots(
        ncols=6, nrows=6, figsize=(3.4645669291, 1), dpi=300,
        gridspec_kw={'wspace': 0.3, 'hspace': 0.05},
    )
    for axi in ax.flatten():
        for side in ['left', 'right', 'bottom', 'top']:
            axi.spines[side].set_visible(False)
        axi.set_yticks([])
        axi.set_xticks([])
        axi.set_xlim(-0.5, 19.5)
        axi.set_ylim(0.5, -0.5)
    for i in range(6):
        ax[5, i].set_xticks([0, 19], ['0', '0.95'], size=6)
        ax[5, i].xaxis.tick_bottom()
    for v, name in enumerate(VARS):
        ax[v, 0].text(
            -0.1, 0.2, name, fontsize=8, ha='right', va='center',
            transform=ax[v, 0].transAxes,
        )
    for i, (group, title) in enumerate(GROUPS):
        ax[0, i].set_title(title, fontsize=8, va='center')
        for v, name in enumerate(VARS):
            sub = df[(df.panel == group) & (df.series == name)]
            score = sub.sort_values('x').y.to_numpy()
            ax[v, i].bar(
                np.arange(20), height=0.8, width=1, bottom=0,
                color=cmap(norm(score)).reshape(-1, 4),
            )
    sm = mpl_cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.95, 0.1, 0.01, 0.7])
    cbar = fig.colorbar(sm, cax)
    cbar.set_label('Normalised\nImportance')
    fig.supxlabel('Pseudo time', y=-0.2)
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
    >>> main(['--out', 'fig07.pdf'])  # doctest: +SKIP
    '''
    args = parse_args('Plot Figure 7 (permutation importance).', argv)
    set_style(False if args.no_tex else None)
    df = pd.read_csv(args.data_dir / 'fig07_importance.csv')
    df['x'] = df['x'].astype(float)
    fig = plot_fig07(df)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight')


if __name__ == '__main__':
    main()
