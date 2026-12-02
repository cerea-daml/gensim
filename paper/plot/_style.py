#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Shared plotting style and helpers for the GenSIM paper figures.'''

# System modules
import argparse
import logging
import shutil
from pathlib import Path
from typing import Optional, Sequence

# External modules
import matplotlib as mpl

main_logger = logging.getLogger(__name__)
__all__ = [
    'set_style', 'bold', 'parse_args', 'DEFAULT_DATA_DIR',
    'strip_map_axis', 'save_figure', 'PRODUCT_STYLES', 'read_tidy',
]

DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parents[2] / 'data' / 'figure_data'
)

#: Width of a double-column figure in inches (Nature style).
DOUBLE_COLUMN = 7.0866141732


def set_style(usetex: Optional[bool] = None) -> bool:
    r'''
    Set the matplotlib rcParams used for all paper figures.

    The settings reproduce the ``paper`` and ``nature_double`` styles of
    the original notebooks: sans-serif font at 7 pt, thin axes, dotted
    grid, no top/right spines, and (if available) LaTeX text rendering.

    Parameters
    ----------
    usetex : bool, optional, default = None
        Use LaTeX for text. If None, LaTeX is used if it is installed.

    Returns
    -------
    bool
        Whether LaTeX text rendering is active.

    Examples
    --------
    >>> usetex = set_style(False)
    '''
    if usetex is None:
        usetex = shutil.which('latex') is not None
    mpl.rcParams.update({
        'lines.linewidth': 1.0,
        'lines.markersize': 3,
        'lines.solid_capstyle': 'round',
        'lines.dash_capstyle': 'round',
        'font.family': 'sans-serif',
        'font.sans-serif': [
            'DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif',
        ],
        'font.size': 7,
        'axes.labelsize': 7,
        'legend.fontsize': 7,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'axes.titlesize': 12,
        'mathtext.fontset': 'dejavusans',
        'mathtext.default': 'regular',
        'text.usetex': bool(usetex),
        'text.latex.preamble': (
            r'\usepackage{amsmath} \usepackage{amssymb} '
            r'\usepackage{sfmath}'
        ),
        'axes.linewidth': 0.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'axes.formatter.limits': (-3, 4),
        'xtick.major.width': 0.5,
        'ytick.major.width': 0.5,
        'xtick.color': 'k',
        'ytick.color': 'k',
        'legend.numpoints': 1,
        'legend.framealpha': 1,
        'legend.fancybox': False,
        'figure.facecolor': 'white',
        'figure.dpi': 150,
        'figure.figsize': (DOUBLE_COLUMN, 4.38),
        'grid.color': '0.5',
        'grid.linestyle': 'dotted',
        'grid.linewidth': 0.5,
        'grid.alpha': 0.5,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.01,
        'savefig.transparent': False,
    })
    return bool(usetex)


def bold(text: str) -> str:
    r'''
    Format a (panel letter) string as bold for the active text backend.

    Parameters
    ----------
    text : str
        Text to be set in bold face.

    Returns
    -------
    str
        LaTeX ``\textbf`` string if LaTeX is active, else mathtext bold.

    Examples
    --------
    >>> bold('a')  # doctest: +SKIP
    '\\textbf{a}'
    '''
    if mpl.rcParams['text.usetex']:
        return r'\textbf{' + text + '}'
    return r'$\mathbf{' + text.replace(' ', r'\ ') + '}$'


def parse_args(
    description: str,
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    r'''
    Parse the command line shared by all figure scripts.

    Parameters
    ----------
    description : str
        Description shown in the help message.
    argv : sequence of str, optional, default = None
        Arguments to parse; defaults to ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        Namespace with ``data_dir`` (Path), ``out`` (Path), ``dpi``
        (int), and ``no_tex`` (bool).

    Examples
    --------
    >>> args = parse_args('demo', ['--out', 'a.pdf'])
    >>> args.out.name
    'a.pdf'
    '''
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        '--data_dir', type=Path, default=DEFAULT_DATA_DIR,
        help='Directory with the published figure-data files.',
    )
    parser.add_argument(
        '--out', type=Path, required=True,
        help='Output file (.pdf or .png).',
    )
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument(
        '--no_tex', action='store_true',
        help='Do not use LaTeX for text rendering.',
    )
    return parser.parse_args(argv)


def strip_map_axis(
    ax: 'mpl.axes.Axes',
    extent: Sequence[float],
    land_zorder: Optional[int] = 1,
) -> None:
    r'''
    Remove ticks and spines of a polar map axis and add the land mask.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Cartopy axis in north polar stereographic projection.
    extent : sequence of float
        Map extent (x0, x1, y0, y1) in metres.
    land_zorder : int, optional, default = 1
        Drawing order of the land; None draws no land.

    Examples
    --------
    >>> strip_map_axis(ax, [-1.5e6, 1.5e6, -8e5, 2.2e6])  # doctest: +SKIP
    '''
    import cartopy
    import cartopy.crs as ccrs
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    ax.set_yticks([])
    for side in ('left', 'right', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.set_extent(list(extent), ccrs.NorthPolarStereo())
    if land_zorder is not None:
        ax.add_feature(
            cartopy.feature.LAND, fc='xkcd:putty', zorder=land_zorder,
            rasterized=True,
        )


def save_figure(fig: 'mpl.figure.Figure', out: Path, dpi: int) -> None:
    r'''
    Save a figure, creating the parent directory if necessary.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to store.
    out : pathlib.Path
        Output file; the suffix selects the format.
    dpi : int
        Resolution for raster formats and rasterised elements.

    Examples
    --------
    >>> save_figure(fig, Path('fig.png'), 300)  # doctest: +SKIP
    '''
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    main_logger.info('Stored %s', out)


#: Line styles of the reference products and models (colour, style, width)
PRODUCT_STYLES = {
    'OSISAF': dict(c='black', ls='-', lw=0.5),
    'NSIDC': dict(c='#666666', ls='--', lw=0.5),
    'PIOMAS': dict(c='#0072B2', ls='-', lw=0.75),
    'neXtSIM': dict(c='#00A9B3', ls='--', lw=0.5),
    'GenSIM': dict(c='#E65007', ls='-', lw=0.75),
    'CS2/SMOS': dict(c='black', ls='-', lw=0.5),
    'IceSAT2': dict(c='#666666', ls='--', lw=0.5),
}


def read_tidy(path: Path) -> 'pd.DataFrame':
    r'''
    Read a tidy figure-data CSV file.

    Parameters
    ----------
    path : pathlib.Path
        CSV file with the columns panel, series, kind, x, y, ...

    Returns
    -------
    pandas.DataFrame
        Data with string ``panel`` and ``series`` columns.

    Examples
    --------
    >>> df = read_tidy(Path('figS05_extent.csv'))  # doctest: +SKIP
    '''
    import pandas as pd
    return pd.read_csv(path, dtype={'panel': str, 'series': str})
