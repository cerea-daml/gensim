#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 6: ocean-like patterns in the long-term GenSIM simulation.'''

# System modules
import logging
from typing import Optional, Sequence

# External modules
import cartopy
import cartopy.crs as ccrs
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib.colors as mpl_c
import matplotlib.gridspec as mpl_gs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colorbar import Colorbar

# Internal modules
from _style import bold, parse_args, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_fig06', 'main']

FREEZING_C = -1.8


def side_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    mappable: object,
    extend: str,
    left: bool,
) -> Colorbar:
    r'''
    Add a slim vertical colour bar left or right of a map axis.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure of the axis.
    ax : matplotlib.axes.Axes
        Map axis next to which the colour bar is drawn.
    mappable : object
        Mappable that defines the colours.
    extend : str
        Extension of the colour bar.
    left : bool
        Place the colour bar (and its ticks) left of the axis if True.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        The colour bar.

    Examples
    --------
    >>> side_colorbar(fig, ax, mesh, 'both', True)  # doctest: +SKIP
    '''
    bbox = ax.get_position()
    x0 = bbox.x0 - 0.015 if left else bbox.x1 + 0.0075
    cax = fig.add_axes(
        [x0, bbox.y0 + 0.015, 0.0075, bbox.y1 - bbox.y0 - 0.03]
    )
    cbar = fig.colorbar(mappable, cax, orientation='vertical', extend=extend)
    if left:
        cax.yaxis.set_ticks_position('left')
        cax.yaxis.set_label_position('left')
    return cbar


def plot_fig06(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw Figure 6.

    Parameters
    ----------
    ds : xarray.Dataset
        Contents of ``fig06_ocean.nc``.

    Returns
    -------
    matplotlib.figure.Figure
        The finished figure.

    Examples
    --------
    >>> fig = plot_fig06(xr.open_dataset('fig06_ocean.nc'))
    ...  # doctest: +SKIP
    '''
    fig = plt.figure(figsize=(7, 4), dpi=300)
    gs = mpl_gs.GridSpec(
        nrows=2, ncols=4, hspace=0.04, wspace=0.02, bottom=0.1, left=0.1,
    )
    proj = ccrs.NorthPolarStereo()
    ax_th = [fig.add_subplot(gs[0, i], projection=proj) for i in range(4)]
    ax_dy = [fig.add_subplot(gs[1, i], projection=proj) for i in range(4)]
    for axi in ax_dy + ax_th:
        axi.set_yticks([])
        for side in ['left', 'right', 'bottom']:
            axi.spines[side].set_visible(False)
        axi.set_extent(
            [-3_500_000, 2_000_000, -3_000_000, 2_500_000], proj,
        )
        axi.add_feature(cartopy.feature.LAND, fc='xkcd:putty', zorder=98)

    xc = ds['x_coord'].values
    yc = ds['y_coord'].values
    t2m = ds['era5_t2m_mean'].values

    # Panels a-c: volume change
    items = [
        ('gensim_volume_change', 'a', 'GenSIM'),
        ('nextsim_volume_change', 'b', 'neXtSIM'),
        ('bottom_volume_change', 'c', 'Bottom growth-melt'),
    ]
    for axi, (key, letter, title) in zip(ax_th, items):
        axi.set_facecolor(cmocean.cm.balance(0.5))
        mesh_vol = axi.pcolormesh(
            xc, yc, ds[key].values, cmap='cmo.balance',
            norm=mpl_c.CenteredNorm(halfrange=5), rasterized=True,
        )
        axi.text(
            0., 1.01, bold(letter) + ' ' + title, ha='left', va='bottom',
            transform=axi.transAxes,
        )

    # Panel d: temperature
    ax_th[3].set_facecolor(plt.get_cmap('RdBu')(0.5))
    mesh_t2m = ax_th[3].pcolormesh(
        xc, yc, t2m, cmap='RdBu', vmin=-20 + FREEZING_C,
        vmax=20 + FREEZING_C, rasterized=True,
    )
    for axi in ax_th:
        axi.contour(
            xc, yc, t2m, levels=[FREEZING_C], linewidths=0.5,
            colors='black', negative_linestyles='solid',
        )
    ax_th[3].text(
        0., 1.01, bold('d') + ' Mean ERA5 temperature', ha='left',
        va='bottom', transform=ax_th[3].transAxes,
    )
    side_colorbar(fig, ax_th[0], mesh_vol, 'both', True)
    ax_th[0].text(
        -0.28, 0.5, r'$\Delta$Volume (10$^{-3}$ km$^{3}$ day$^{-1}$)',
        ha='right', va='center', transform=ax_th[0].transAxes, rotation=90,
    )
    cbar = side_colorbar(fig, ax_th[3], mesh_t2m, 'both', False)
    cbar.set_ticks([-20, -10, 0, 10])
    ax_th[3].text(
        1.32, 0.5, r'2-m temperature ($^{\circ}$C)', ha='left',
        va='center', transform=ax_th[3].transAxes, rotation=90,
    )
    cbar.ax.hlines(FREEZING_C, *cbar.ax.get_xlim(), colors='black', lw=0.5)

    # Panels e-h: speed and streamlines
    items = [
        ('gensim', 'e', 'GenSIM velocity', 'cmo.amp', 0.5),
        ('nextsim', 'f', 'neXtSIM velocity', 'cmo.amp', 0.5),
        ('ocean', 'g', 'Ocean surface velocity', 'cmo.amp', 0.5),
        ('atm', 'h', 'Wind velocity', 'cmo.tempo', 20),
    ]
    for axi, (key, letter, title, cmap, vmax) in zip(ax_dy, items):
        # masked (ice-free) cells stay white (NaN, as in the revised figure)
        mesh_speed = axi.pcolormesh(
            xc, yc, ds[f'{key}_speed'].values, cmap=cmap, vmin=0,
            vmax=vmax, rasterized=True,
        )
        speed = np.sqrt(ds[f'{key}_u'].values**2 + ds[f'{key}_v'].values**2)
        axi.streamplot(
            xc, yc, ds[f'{key}_u'].values / speed,
            ds[f'{key}_v'].values / speed, color='#00000080',
            linewidth=0.3, arrowsize=0.3, density=3,
        )
        axi.text(
            0., 1.01, bold(letter) + ' ' + title, ha='left', va='bottom',
            transform=axi.transAxes,
        )
        if key == 'gensim':
            mesh_ice = mesh_speed
        elif key == 'atm':
            mesh_wind = mesh_speed
    side_colorbar(fig, ax_dy[0], mesh_ice, 'max', True)
    ax_dy[0].text(
        -0.28, 0.5, r'Speed (m s$^{-1}$)', ha='right', va='center',
        transform=ax_dy[0].transAxes, rotation=90,
    )
    side_colorbar(fig, ax_dy[3], mesh_wind, 'max', False)
    ax_dy[3].text(
        1.32, 0.5, r'Wind speed (m s$^{-1}$)', ha='left', va='center',
        transform=ax_dy[3].transAxes, rotation=90,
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
    >>> main(['--out', 'fig06.pdf'])  # doctest: +SKIP
    '''
    args = parse_args('Plot Figure 6 (ocean-like patterns).', argv)
    set_style(False if args.no_tex else None)
    ds = xr.open_dataset(args.data_dir / 'fig06_ocean.nc').load()
    fig = plot_fig06(ds)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight')


if __name__ == '__main__':
    main()
