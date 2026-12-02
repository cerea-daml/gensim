#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S11: individual deformation events, neXtSIM versus GenSIM.

(a-c) Total deformation rate of neXtSIM (top) and GenSIM (bottom) in
three boxes of about 500 km; the 95th percentile and the share of cells
above 0.1 per day are given below each panel. (d) Location of the boxes
on the sea-ice concentration of 2018-01-15. Reads
``figS11_zoom_events.nc``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import cartopy
import cartopy.crs as ccrs
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib.colors as mpl_c
import matplotlib.gridspec as mpl_gs
import matplotlib.patches as mpl_p
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
from _style import bold, parse_args, save_figure, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_events', 'main']

EXTENT = [-2_100_000, 2_100_000, -1_950_000, 2_400_000]
MODELS = {'nextsim': 'neXtSIM', 'gensim': 'GenSIM'}


def plot_events(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw the zoomed deformation events.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS11_zoom_events.nc``.

    Returns
    -------
    plt.Figure
        The figure with the three events and the box locations.

    Examples
    --------
    >>> fig = plot_events(xr.open_dataset('figS11.nc'))  # doctest: +SKIP
    '''
    norm = mpl_c.SymLogNorm(
        linthresh=0.1, linscale=0.8, vmin=0., vmax=1., clip=True
    )
    n_event = ds.sizes['event']
    fig = plt.figure(figsize=(7.0866, 4.1), dpi=600)
    gs = mpl_gs.GridSpec(
        2, n_event + 1, figure=fig, wspace=0.04, hspace=0.32, left=0.01,
        right=0.99, top=0.94, bottom=0.2, width_ratios=(1, 1, 1, 1.15)
    )
    for e in range(n_event):
        x_box = ds['x_coord_box'].values[e]
        y_box = ds['y_coord_box'].values[e]
        for i, (name, label) in enumerate(MODELS.items()):
            ax = fig.add_subplot(gs[i, e])
            mesh = ax.pcolormesh(
                x_box, y_box, ds[f'total_deformation_{name}'].values[e],
                cmap='cmo.amp', norm=norm, shading='flat', rasterized=True
            )
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            share = 100 * ds[f'share_above_0p1_{name}'].values[e]
            ax.set_xlabel(
                f'{label}: p95 {ds[f"p95_{name}"].values[e]:.2f} '
                r'day$^{-1}$;' + f'\n{share:.0f} % of cells '
                r'$>$ 0.1 day$^{-1}$', fontsize=6, labelpad=2
            )
            # 100 km scale bar at the lower right of the box
            x_lo, x_hi = ax.get_xlim()
            y_lo, y_hi = ax.get_ylim()
            x_bar = x_hi - 0.06 * (x_hi - x_lo) - 1e5
            y_bar = y_lo + 0.06 * (y_hi - y_lo)
            ax.plot([x_bar, x_bar + 1e5], [y_bar, y_bar], c='k', lw=1.5,
                    solid_capstyle='butt')
            ax.text(
                x_bar + 0.5e5, y_bar + 0.02 * (y_hi - y_lo), '100 km',
                ha='center', va='bottom', fontsize=5.5,
                bbox=dict(fc='w', alpha=0.6, ec='none', pad=0.5)
            )
            if i == 0:
                time = pd.Timestamp(ds['event_time'].values[e])
                ax.text(
                    0., 1.02, bold('abc'[e]) + f' {time:%Y-%m-%d %H:%M} UTC',
                    ha='left', va='bottom', transform=ax.transAxes
                )
    cax = fig.add_axes([0.2, 0.055, 0.4, 0.014])
    cbar = fig.colorbar(mesh, cax, orientation='horizontal', extend='max')
    cbar.set_label(r'Total deformation (day$^{-1}$)', labelpad=1)
    cbar.set_ticks([0, 0.1, 1])
    cbar.set_ticklabels(['0', '0.1', '1'])
    # location map with the three boxes
    ax_map = fig.add_subplot(gs[:, n_event], projection=ccrs.NorthPolarStereo())
    ax_map.set_extent(EXTENT, ccrs.NorthPolarStereo())
    ax_map.add_feature(cartopy.feature.LAND, fc='xkcd:putty')
    mesh = ax_map.pcolormesh(
        ds['x_coord'], ds['y_coord'], ds['sic_nextsim_20180115'],
        cmap='cmo.ice', vmin=0, vmax=1.2, rasterized=True
    )
    cbar = fig.colorbar(
        mesh, ax=ax_map, orientation='horizontal', shrink=0.8, pad=0.04,
        aspect=25, extend='max'
    )
    cbar.set_label('SIC (neXtSIM)', labelpad=1)
    cbar.set_ticks([0, 0.5, 1])
    for e in range(n_event):
        corners = np.stack(
            [ds['box_x'].values[e], ds['box_y'].values[e]], axis=1
        )
        ax_map.add_patch(mpl_p.Polygon(
            corners, closed=True, fill=False, ec='r', lw=1.0, zorder=100
        ))
        ax_map.text(
            ds['box_centre_x'].values[e] + 1.4e5,
            ds['box_centre_y'].values[e] + 1.4e5, 'abc'[e], color='r',
            fontsize=8, fontweight='bold', ha='center', va='center',
            zorder=101,
            path_effects=[pe.withStroke(linewidth=1.5, foreground='w')]
        )
    ax_map.text(
        0., 1.02, bold('d') + ' Box locations (SIC, 2018-01-15)', ha='left',
        va='bottom', transform=ax_map.transAxes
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
    ds = xr.open_dataset(
        Path(args.data_dir) / 'figS11_zoom_events.nc'
    ).load()
    save_figure(plot_events(ds), args.out, args.dpi)


if __name__ == '__main__':
    main()
