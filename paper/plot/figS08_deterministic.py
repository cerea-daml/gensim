#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S8: GenSIM versus the deterministic model.

(a) Monthly sea-ice volume in April and September of the 30-year
simulations, with neXtSIM (1995-2018) and PIOMAS (1995-2023) for
reference. (b, c) Total deformation rate on 2024-02-13 03:00 with
cells below a concentration of 0.15 masked. Reads
``figS08_deterministic.nc``.
'''

# System modules
import logging
import re
from pathlib import Path
from typing import List, Optional

# External modules
import cartopy.crs as ccrs
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib.colors as mpl_c
import matplotlib.dates as mpl_d
import matplotlib.gridspec as mpl_gs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
from _style import bold, parse_args, save_figure, set_style
from _style import strip_map_axis

main_logger = logging.getLogger(__name__)
__all__ = ['plot_deterministic', 'main']

EXTENT = [-1_500_000, 1_500_000, -800_000, 2_200_000]
COLORS = {
    'gensim': '#E65007', 'deterministic': '#5D3A9B', 'nextsim': '#00A9B3',
    'piomas': '#0072B2'
}
LABELS = {
    'gensim': 'GenSIM', 'deterministic': 'Deterministic',
    'nextsim': 'neXtSIM', 'piomas': 'PIOMAS'
}
LINESTYLES = {
    'gensim': '-', 'deterministic': '-.', 'nextsim': '-', 'piomas': '-'
}
SNAPSHOT = '2024-02-13 03:00'


def _snapshot_time(ds: xr.Dataset) -> str:
    r'''
    Read the snapshot time from the variable description.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS08_deterministic.nc``.

    Returns
    -------
    str
        Time as ``YYYY-MM-DD HH:MM``, the default if none is found.
    '''
    text = ds['total_deformation_gensim'].attrs.get('long_name', '')
    found = re.search(r'\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}', text)
    return found.group(0).replace('T', ' ') if found else SNAPSHOT


def _plot_volume(ax: plt.Axes, ds: xr.Dataset) -> None:
    r'''
    Plot the April and September volume series.

    Parameters
    ----------
    ax : plt.Axes
        Axis to draw on.
    ds : xr.Dataset
        Contents of ``figS08_deterministic.nc``.
    '''
    time = pd.DatetimeIndex(ds['time_volume'].values)
    for month in (4, 9):
        sel = time.month == month
        for name in ('piomas', 'nextsim', 'deterministic', 'gensim'):
            values = ds[f'volume_{name}'].values[sel]
            valid = ~np.isnan(values)
            ax.plot(
                time[sel][valid], values[valid],
                c=COLORS[name], lw=0.8, ls=LINESTYLES[name],
                label=LABELS[name] if month == 4 else None
            )
    ax.text(
        pd.Timestamp('1995-07-01'), 31.5, 'April', ha='left', va='top',
        fontsize=6
    )
    ax.text(
        pd.Timestamp('2024-10-01'), 7.0, 'September', ha='right',
        va='bottom', fontsize=6
    )
    ax.set_xlim(pd.Timestamp('1995-01-01'), pd.Timestamp('2024-12-31'))
    ax.set_xticks(pd.date_range('1995-01-01', '2025-01-01', freq='5YS'))
    ax.xaxis.set_major_formatter(mpl_d.DateFormatter('%Y'))
    ax.set_ylabel(r'Volume ($\times 10^3$ km$^3$)')
    ax.set_ylim(0, 32)
    ax.set_yticks([0., 5., 10, 15, 20, 25, 30])
    ax.legend(
        loc='center', bbox_to_anchor=(0.62, 0.40), ncols=2, columnspacing=1.2
    )
    ax.text(
        x=0.0, y=1.02, s=bold('a') + ' Avg. volume for April and September',
        ha='left', va='bottom', transform=ax.transAxes
    )


def plot_deterministic(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw the comparison of GenSIM with the deterministic model.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS08_deterministic.nc``.

    Returns
    -------
    plt.Figure
        The comparison figure.

    Examples
    --------
    >>> fig = plot_deterministic(xr.open_dataset('figS08.nc'))
    ... # doctest: +SKIP
    '''
    norm = mpl_c.SymLogNorm(
        linthresh=0.1, linscale=0.8, vmin=0., vmax=1., clip=True
    )
    fig = plt.figure(figsize=(7, 2.4), dpi=600)
    gs = mpl_gs.GridSpec(
        nrows=1, ncols=4, width_ratios=(1.25, 0.08, 0.7, 0.7), wspace=0.04,
        left=0.07, right=0.93
    )
    _plot_volume(fig.add_subplot(gs[0]), ds)
    ax_maps = [
        fig.add_subplot(gs[i], projection=ccrs.NorthPolarStereo())
        for i in (2, 3)
    ]
    for k, (ax, name) in enumerate(
            zip(ax_maps, ('gensim', 'deterministic'))):
        strip_map_axis(ax, EXTENT, land_zorder=98)
        # cell values are stored at the lower-left node
        cf_deform = ax.pcolormesh(
            ds['x_coord'], ds['y_coord'],
            ds[f'total_deformation_{name}'].values[:-1, :-1],
            cmap='cmo.amp', norm=norm, shading='flat', rasterized=True
        )
        ax.text(
            x=0., y=1.02, s=bold('bc'[k]) + f' {LABELS[name]}', ha='left',
            va='bottom', transform=ax.transAxes
        )
    box_0, bbox = ax_maps[0].get_position(), ax_maps[1].get_position()
    fig.text(
        0.5 * (box_0.x0 + bbox.x1), box_0.y1 + 0.09,
        f'{_snapshot_time(ds)} UTC', ha='center', va='bottom'
    )
    cax = fig.add_axes(
        [bbox.x1 + 0.01, bbox.y0 + 0.03, 0.007, bbox.height - 0.06]
    )
    cbar = fig.colorbar(cf_deform, cax, orientation='vertical', extend='max')
    cbar.set_label(r'Total deformation (day$^{-1}$)')
    cbar.set_ticks([0., 0.1, 1.])
    cbar.set_ticklabels(['0', '0.1', '1'])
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
    ds = xr.open_dataset(Path(args.data_dir) / 'figS08_deterministic.nc')
    save_figure(plot_deterministic(ds), args.out, args.dpi)


if __name__ == '__main__':
    main()
