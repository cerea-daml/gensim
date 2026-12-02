#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 3: physical consistency of the 30-year GenSIM simulation.'''

# System modules
import logging
from copy import copy
from typing import Optional, Sequence

# External modules
import cartopy
import cartopy.crs as ccrs
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib.colors as mpl_c
import matplotlib.patches as mpl_p
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colorbar import Colorbar

# Internal modules
from _style import bold, parse_args, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_fig03', 'main']


def sic_transform(x: np.ndarray) -> np.ndarray:
    r'''
    Stretch the concentration towards one (as in the figure).

    Parameters
    ----------
    x : numpy.ndarray
        Sea-ice concentration.

    Returns
    -------
    numpy.ndarray
        Transformed concentration.

    Examples
    --------
    >>> float(sic_transform(0.0))
    1.0
    '''
    return np.power(10_000, x)


def add_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    mappable: object,
    label: str,
    extend: str,
) -> Colorbar:
    r'''
    Add a thin horizontal colour bar below a map axis.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure of the axis.
    ax : matplotlib.axes.Axes
        Map axis below which the colour bar is placed.
    mappable : object
        Mappable (for example from ``pcolormesh``).
    label : str
        Colour bar label.
    extend : str
        Extension of the colour bar.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        The colour bar.

    Examples
    --------
    >>> add_colorbar(fig, ax, mesh, 'Rate', 'both')  # doctest: +SKIP
    '''
    bbox = ax.get_position()
    cax = fig.add_axes(
        [bbox.x0 + 0.02, bbox.y0 - 0.02, bbox.x1 - bbox.x0 - 0.04, 0.01]
    )
    cbar = fig.colorbar(
        mappable, cax, orientation='horizontal', extend=extend,
    )
    cbar.set_label(label, labelpad=8)
    cax.xaxis.get_label().set_verticalalignment('baseline')
    return cbar


def plot_fig03(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw Figure 3.

    Parameters
    ----------
    ds : xarray.Dataset
        Contents of ``fig03_consistency.nc``.

    Returns
    -------
    matplotlib.figure.Figure
        The finished figure.

    Examples
    --------
    >>> fig = plot_fig03(xr.open_dataset('fig03_consistency.nc'))
    ...  # doctest: +SKIP
    '''
    fig, ax = plt.subplots(
        ncols=3, nrows=2, figsize=(3.65, 2.5),
        subplot_kw={'projection': ccrs.NorthPolarStereo()},
        gridspec_kw={'hspace': 0.15, 'wspace': 0.}, dpi=300,
    )
    for axi in ax.flatten():
        axi.xaxis.set_visible(False)
        axi.yaxis.set_visible(False)
        axi.set_yticks([])
        axi.set_extent(
            [-1_500_000, 1_500_000, -800_000, 2_200_000],
            ccrs.NorthPolarStereo(),
        )
        axi.add_feature(
            cartopy.feature.LAND, fc='xkcd:putty', zorder=1,
            rasterized=True,
        )
        for side in ['left', 'right', 'bottom']:
            axi.spines[side].set_visible(False)
    times = ds.indexes['time']
    for i in range(2):
        ax[i, 0].set_ylabel(
            '{0:%Y-%m-%d %H:%M}'.format(times[i]), labelpad=1, fontsize=6,
        )

    xc = ds['x_coord'].values
    yc = ds['y_coord'].values
    sic_norm = dict(vmin=sic_transform(0.9), vmax=sic_transform(1.))
    letters = [['a', 'b', 'c'], ['d', 'e', 'f']]
    titles = ['Concentration', 'Divergence', 'Thickness change']
    mesh = {}
    for i in range(2):
        mesh['sic'] = ax[i, 0].pcolormesh(
            xc, yc, sic_transform(ds['sic'].values[i]),
            cmap='cmo.dense_r', rasterized=True, **sic_norm,
        )
        # cell quantities: drop the NaN padding of the last row/column
        mesh['div'] = ax[i, 1].pcolormesh(
            xc, yc, ds['divergence'].values[i, :-1, :-1],
            cmap='RdBu', rasterized=True,
            norm=mpl_c.SymLogNorm(0.05, 1., vmin=-3, vmax=3),
        )
        mesh['thick'] = ax[i, 2].pcolormesh(
            xc, yc, ds['sit_change'].values[i],
            cmap='cmo.balance', vmin=-0.25, vmax=0.25, rasterized=True,
        )
        for j in range(3):
            ax[i, j].text(
                0., 1.01, bold(letters[i][j]) + ' ' + titles[j],
                ha='left', va='bottom', transform=ax[i, j].transAxes,
            )

    cbar = add_colorbar(
        fig, ax[1, 0], mesh['sic'], 'Concentration (1)', 'min',
    )
    cbar.set_ticks(sic_transform(np.array([0.9, 0.95, 1])),
                   labels=['0.9', '0.95', '1'])
    cbar = add_colorbar(
        fig, ax[1, 1], mesh['div'], r'Rate (day$^{-1}$)', 'both',
    )
    cbar.set_ticks([-1, 0, 1], labels=['-1', '0', '1'])
    cbar.set_ticks([], minor=True)
    cbar = add_colorbar(
        fig, ax[1, 2], mesh['thick'], 'Change (m/12 h)', 'both',
    )
    cbar.set_ticks([], minor=True)

    # Boxes marking features I-III
    boxes = [
        ((-650_000, 1_190_000), 700_000, 200_000, -33,
         (-400_000, 1_330_000), 'I'),
        ((-650_000, 1_000_000), 700_000, 200_000, -40,
         (-350_000, 370_000), 'II'),
        ((740_000, 290_000), 700_000, 200_000, 75,
         (900_000, 280_000), 'I'),
        ((540_000, 760_000), 1_000_000, 300_000, 18,
         (540_000, 1_100_000), 'III'),
    ]
    for xy, width, height, angle, txy, name in boxes:
        rect = mpl_p.Rectangle(
            xy=xy, width=width, height=height, angle=angle, ec='black',
            fc='none', lw=0.5,
        )
        for axi in ax.flatten():
            axi.add_patch(copy(rect))
            axi.text(*txy, s=name, fontsize=6, ha='center', va='bottom')

    arrow = mpl_p.ConnectionPatch(
        (-0.07, 0.08), (-0.07, 0.92),
        coordsA=ax[0, 0].transAxes, coordsB=ax[1, 0].transAxes,
        color='black', arrowstyle='-|>', mutation_scale=3,
        connectionstyle='arc3,rad=0.5', linewidth=0.75,
    )
    fig.patches.append(arrow)
    arrow_bbox = fig.transFigure.inverted().transform(
        arrow.get_tightbbox()
    )
    fig.text(
        arrow_bbox[0, 0], (arrow_bbox[0, 1] + arrow_bbox[1, 1]) / 2,
        '+12 h', rotation=90, ha='right', va='center', fontsize=6,
        transform=fig.transFigure,
    )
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
    >>> main(['--out', 'fig03.pdf'])  # doctest: +SKIP
    '''
    args = parse_args('Plot Figure 3 (physical consistency).', argv)
    set_style(False if args.no_tex else None)
    ds = xr.open_dataset(args.data_dir / 'fig03_consistency.nc').load()
    fig = plot_fig03(ds)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight')


if __name__ == '__main__':
    main()
