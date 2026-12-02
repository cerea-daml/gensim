#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S14: emergent relationships of air-sea-ice interaction.

Top: conditional means of (a) the winter thickness change as function of
the thickness, (b) the summer concentration change as function of the
thickness, and (c) the summer melt as function of the drift speed, for
neXtSIM, GenSIM, and the deterministic baseline. Bottom: standard
deviations in the same bins. Reads ``figS14_emergent.csv``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import matplotlib.pyplot as plt
import pandas as pd

# Internal modules
from _style import DOUBLE_COLUMN, bold, parse_args, read_tidy
from _style import save_figure, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_emergent', 'main']

STYLES = {
    'neXtSIM': dict(c='#00A9B3', ls='-'),
    'GenSIM': dict(c='#E65007', ls='-'),
    'Deterministic': dict(c='#5D3A9B', ls='-.'),
}
# panel -> (x label, mean label, std label, title)
PANELS = {
    'a': ('SIT (m)', r'Mean dSIT/dt (m day$^{-1}$)',
          r'Std. dev. (m day$^{-1}$)', ' Winter (Nov-Apr)'),
    'b': ('SIT (m)', r'Mean dSIC/dt (day$^{-1}$)',
          r'Std. dev. (day$^{-1}$)', ' Summer (Jun-Aug)'),
    'c': (r'Drift speed (m s$^{-1}$)', r'Mean Melt (m day$^{-1}$)',
          r'Std. dev. (m day$^{-1}$)', ' Summer (Jun-Aug)'),
}


def plot_emergent(df: pd.DataFrame) -> plt.Figure:
    r'''
    Draw the conditional means and standard deviations.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy data of ``figS14_emergent.csv``.

    Returns
    -------
    plt.Figure
        The figure of the emergent relationships.

    Examples
    --------
    >>> fig = plot_emergent(read_tidy(Path('figS14_emergent.csv')))
    ... # doctest: +SKIP
    '''
    fig, axes = plt.subplots(
        2, 3, figsize=(DOUBLE_COLUMN, 4.3), constrained_layout=True,
        sharex='col', height_ratios=[1.4, 1]
    )
    for k, (panel, (xlab, mlab, slab, title)) in enumerate(PANELS.items()):
        ax_mean, ax_std = axes[0, k], axes[1, k]
        for model, style in STYLES.items():
            for ax, kind in ((ax_mean, 'mean'), (ax_std, 'std')):
                sel = df[(df['panel'] == panel) & (df['series'] == model)
                         & (df['kind'] == kind)]
                ax.plot(sel['x'], sel['y'], lw=1.2, label=model, **style)
        ax_mean.axhline(0, color='0.6', lw=0.5)
        ax_mean.set_ylabel(mlab)
        ax_mean.text(
            x=0.0, y=1.02, s=bold(panel) + title, ha='left', va='bottom',
            transform=ax_mean.transAxes
        )
        ax_std.set_xlabel(xlab)
        ax_std.set_ylabel(slab)
        ax_std.set_ylim(bottom=0)
        ax_mean.set_xlim(left=0)
        for ax in (ax_mean, ax_std):
            ax.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='outside lower center', ncol=3, frameon=False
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
    df = read_tidy(Path(args.data_dir) / 'figS14_emergent.csv')
    save_figure(plot_emergent(df), args.out, args.dpi)


if __name__ == '__main__':
    main()
