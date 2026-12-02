#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S17: training and validation losses.

(a) GenSIM, censored Gaussian NLL; (b) deterministic baseline, Gaussian
NLL; (c) validation MSE of the deterministic baseline. Training loss
(running mean over 10 000 iterations) on the left axis, validation loss
on the right axis of a and b. Dotted line: validation minimum; dashed
line: selected 150 000-iteration checkpoint. Reads
``figS17_loss_curves.csv``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# Internal modules
from _style import bold, parse_args, read_tidy, save_figure, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_loss_curves', 'main']

C_GEN = '#E65007'
C_DET = '#5D3A9B'


def _line(df: pd.DataFrame, panel: str, series: str) -> pd.DataFrame:
    r'''
    Select one line of a panel, sorted by iteration.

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
    return sub.assign(x=pd.to_numeric(sub['x'])).sort_values('x')


def _title(ax: plt.Axes, letter: str, text: str) -> None:
    r'''
    Write the bold panel letter and the title above an axis.

    Parameters
    ----------
    ax : plt.Axes
        Axis to label.
    letter, text : str
        Panel letter and title.
    '''
    ax.text(
        0., 1.02, bold(letter) + ' ' + text, ha='left', va='bottom',
        transform=ax.transAxes
    )


def plot_loss_curves(df: pd.DataFrame) -> plt.Figure:
    r'''
    Draw the loss curves.

    Parameters
    ----------
    df : pd.DataFrame
        Tidy data of ``figS17_loss_curves.csv``.

    Returns
    -------
    plt.Figure
        The loss figure.

    Examples
    --------
    >>> fig = plot_loss_curves(read_tidy(Path('figS17.csv')))
    ... # doctest: +SKIP
    '''
    fig, axes = plt.subplots(
        1, 3, figsize=(7.0866, 2.3), constrained_layout=True
    )
    layout = [
        ('a', 'GenSIM', C_GEN, 'GenSIM, censored NLL'),
        ('b', 'Deterministic', C_DET, 'Deterministic, Gaussian NLL'),
    ]
    twins = {}
    for ax, (panel, name, color, title) in zip(axes[:2], layout):
        train = _line(df, panel, f'{name}_training_running_mean')
        ax.plot(train['x'] / 1e3, train['y'], color=color, alpha=0.45)
        ax.set_ylabel('Training loss')
        ax.set_xlabel('Iteration (thousands)')
        twin = ax.twinx()
        val = _line(df, panel, f'{name}_validation')
        twin.plot(val['x'] / 1e3, val['y'], color=color)
        twin.set_ylabel('Validation loss')
        twin.spines['right'].set_visible(True)
        twins[panel] = twin
        _title(ax, panel, title)
    twins['a'].set_ylim(0.355, 0.45)
    twins['b'].set_ylim(1.0, 1.04)
    twins['a'].set_xlim(0, 1000)
    axes[0].set_xlim(0, 1000)

    val = _line(df, 'c', 'Deterministic_validation')
    axes[2].plot(val['x'] / 1e3, val['y'], color=C_DET)
    axes[2].set_ylabel('Validation MSE')
    axes[2].set_xlabel('Iteration (thousands)')
    axes[2].set_ylim(0.18, 0.20)
    _title(axes[2], 'c', 'Deterministic, MSE')

    for ax, panel in ((axes[1], 'b'), (axes[2], 'c')):
        marks = df[(df['panel'] == panel) & (df['kind'] == 'legend_value')]
        for series, style, lw in (
                ('validation_minimum', ':', 0.8),
                ('checkpoint_150k', '--', 0.8)):
            x = float(marks[marks['series'] == series]['x'].iloc[0])
            ax.axvline(x / 1e3, color='0.3', ls=style, lw=lw)
    mark_min = df[(df['panel'] == 'b') & (df['series'] == 'validation_minimum')]
    k_min = float(mark_min['x'].iloc[0]) / 1e3
    handles = [
        Line2D([], [], color='0.5', alpha=0.45,
               label='Training loss, running mean (left axis, a-b)'),
        Line2D([], [], color='0.3',
               label='Validation (right axis, a-b)'),
        Line2D([], [], color='0.3', ls=':', lw=0.8,
               label=f'Validation minimum ({k_min:.0f}k)'),
        Line2D([], [], color='0.3', ls='--', lw=0.8,
               label='Step-150k checkpoint'),
    ]
    fig.legend(handles=handles, loc='outside lower center', ncol=2,
               frameon=False)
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
    df = read_tidy(Path(args.data_dir) / 'figS17_loss_curves.csv')
    save_figure(plot_loss_curves(df), args.out, args.dpi)


if __name__ == '__main__':
    main()
