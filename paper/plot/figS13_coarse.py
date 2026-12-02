#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S13: GenSIM at a coarser resolution.

(a) Monthly volume 2015-2025 of PIOMAS and GenSIM at 12 and 96 km.
(b-d) Divergence rate on 2024-02-13 03:00 for GenSIM at 12 km, the
12 km drift coarse-grained to 96 km, and GenSIM at 96 km. Reads
``figS13_coarse.nc``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import cartopy.crs as ccrs
import matplotlib.colors as mpl_c
import matplotlib.gridspec as mpl_gs
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

# Internal modules
from _style import bold, parse_args, save_figure, set_style
from _style import strip_map_axis

main_logger = logging.getLogger(__name__)
__all__ = ['plot_coarse', 'main']

EXTENT = [-3_000_000, 2_000_000, -2_500_000, 2_500_000]
# (variable, x coordinate, y coordinate, title)
MAPS = [
    ('divergence_12km', 'x_coord', 'y_coord', ' GenSIM 12 km'),
    ('divergence_12km_to_96km', 'x_coord_lr', 'y_coord_lr',
     r' GenSIM 12 km $\rightarrow$ 96 km'),
    ('divergence_96km', 'x_coord_lr', 'y_coord_lr', ' GenSIM 96 km'),
]


def plot_coarse(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw the coarse-resolution figure.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS13_coarse.nc``.

    Returns
    -------
    plt.Figure
        The coarse-resolution figure.

    Examples
    --------
    >>> fig = plot_coarse(xr.open_dataset('figS13_coarse.nc'))
    ... # doctest: +SKIP
    '''
    fig = plt.figure(figsize=(5, 4), dpi=300)
    gs = mpl_gs.GridSpec(
        nrows=1, ncols=1, left=0.1, right=0.945, bottom=0.65, wspace=0.1
    )
    ax_series = fig.add_subplot(gs[:])
    time = pd.to_datetime(ds['time_volume'].values)
    ax_series.plot(
        time, ds['volume_piomas'], c='#0072B2', label='PIOMAS', lw=0.5,
        ls='-'
    )
    ax_series.plot(
        time, ds['volume_high_res'], label='GenSIM (12 km)', c='#E65007',
        lw=0.5, ls='--'
    )
    ax_series.plot(
        time, ds['volume_low_res'], label='GenSIM  (96 km)', c='#915335',
        lw=0.75, ls=':'
    )
    ax_series.legend(
        ncols=3, columnspacing=1, loc=1, bbox_to_anchor=(1., 1.1)
    )
    ax_series.set_xlim(pd.Timestamp('2015-01-01'), pd.Timestamp('2025-01-01'))
    ax_series.text(
        x=0.0, y=1.02, s=bold('a') + ' Monthly averaged volume', ha='left',
        va='bottom', transform=ax_series.transAxes
    )
    ax_series.set_ylim(0, 17)
    ax_series.text(
        -0.23 / 3 + 0.005, 0.5, s=r'Volume ($\times 10^3$ km$^3$)',
        ha='right', va='center', transform=ax_series.transAxes,
        rotation=90
    )

    gs = mpl_gs.GridSpec(
        nrows=1, ncols=3, left=0.1, right=0.945, top=0.6, wspace=0.1
    )
    ax_maps = [
        fig.add_subplot(sub, projection=ccrs.NorthPolarStereo())
        for sub in gs
    ]
    for k, (ax, (name, xname, yname, title)) in enumerate(
            zip(ax_maps, MAPS)):
        strip_map_axis(ax, EXTENT, land_zorder=98)
        ax.text(
            x=0.0, y=1.02, s=bold('bcd'[k]) + title, ha='left',
            va='bottom', transform=ax.transAxes
        )
        # cell values are stored at the lower-left node
        cf_div = ax.pcolormesh(
            ds[xname], ds[yname], ds[name].values[:-1, :-1], cmap='RdBu',
            shading='flat', rasterized=True,
            norm=mpl_c.SymLogNorm(0.05, 1., vmin=-3, vmax=3)
        )
    bbox = ax_maps[0].get_position()
    cax = fig.add_axes([
        bbox.x0 - 0.015, bbox.y0 + 0.02, 0.005, bbox.y1 - bbox.y0 - 0.04
    ])
    cbar = fig.colorbar(cf_div, cax, orientation='vertical', extend='both')
    ax_maps[0].text(
        -0.23, 0.5, s=r'Rate $\dot{\epsilon}_{\mathrm{div}}$ (day$^{-1}$)',
        ha='right', va='center', transform=ax_maps[0].transAxes,
        rotation=90
    )
    cbar.set_ticks([-1, 0, 1], labels=['-1', '0', '1'])
    cbar.set_ticks([], minor=True)
    cax.yaxis.set_ticks_position('left')
    cax.yaxis.set_label_position('left')
    fig.text(
        x=0.5, y=1.12,
        s=bold('Divergence rate on 2024-02-13 03:00'),
        ha='center', va='bottom', transform=ax_maps[1].transAxes
    )
    fig.align_ylabels([ax_series, cax])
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
    ds = xr.open_dataset(Path(args.data_dir) / 'figS13_coarse.nc')
    save_figure(plot_coarse(ds), args.out, args.dpi)


if __name__ == '__main__':
    main()
