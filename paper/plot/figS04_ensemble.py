#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S4: ensemble evolution of the divergence rate.

Divergence rate of two GenSIM ensemble members (rows) at lead times
12-48 h (columns) of the forecast initialised on 2018-02-19 03:00.
Reads ``figS04_ensemble.nc``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import cartopy.crs as ccrs
import matplotlib.colors as mpl_c
import matplotlib.pyplot as plt
import xarray as xr

# Internal modules
from _style import bold, parse_args, save_figure, set_style
from _style import strip_map_axis

main_logger = logging.getLogger(__name__)
__all__ = ['plot_ensemble', 'main']

EXTENT = [-1_500_000, 1_500_000, -800_000, 2_200_000]


def plot_ensemble(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw the divergence of two ensemble members at four lead times.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS04_ensemble.nc``.

    Returns
    -------
    plt.Figure
        The ensemble figure.

    Examples
    --------
    >>> fig = plot_ensemble(xr.open_dataset('figS04_ensemble.nc'))
    ... # doctest: +SKIP
    '''
    n_lead = ds.sizes['lead_time']
    n_member = ds.sizes['member']
    fig, ax = plt.subplots(
        ncols=n_lead, nrows=n_member, figsize=(n_lead * 1.25, 2.5),
        subplot_kw={'projection': ccrs.NorthPolarStereo()},
        gridspec_kw={'hspace': 0.15, 'wspace': 0.}, dpi=300,
    )
    for axi in ax.flatten():
        strip_map_axis(axi, EXTENT)
    for m in range(n_member):
        ax[m, 0].set_ylabel(
            f'Member {int(ds["member"][m]):d}', labelpad=1, fontsize=8
        )
    # cell values are stored at the lower-left node, last row/col is NaN
    for m in range(n_member):
        for k in range(n_lead):
            cf_div = ax[m, k].pcolormesh(
                ds['x_coord'], ds['y_coord'],
                ds['divergence'].isel(member=m, lead_time=k).values[
                    :-1, :-1],
                cmap='RdBu', shading='flat',
                norm=mpl_c.SymLogNorm(0.05, 1., vmin=-3, vmax=3),
                rasterized=True
            )
            ax[m, k].text(
                x=0., y=1.04, s=bold(chr(97 + m * n_lead + k)),
                ha='left', va='baseline', transform=ax[m, k].transAxes
            )
    for k in range(n_lead):
        ax[0, k].set_title(
            f'+{float(ds["lead_time"][k]):.0f} hours', pad=4, fontsize=8
        )
    bbox_up = ax[0, -1].get_position()
    bbox_down = ax[-1, -1].get_position()
    cax = fig.add_axes([
        bbox_up.x1 + 0.01, bbox_down.y0 + 0.04, 0.01,
        bbox_up.y1 - bbox_down.y0 - 0.08
    ])
    cbar = fig.colorbar(cf_div, cax, extend='both')
    cbar.set_label(r'Divergence (day$^{-1}$)', fontsize=8)
    cbar.set_ticks(
        [-1, -0.1, 0, 0.1, 1], labels=['-1', '-0.1', '0', '0.1', '1']
    )
    cbar.set_ticks([], minor=True)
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
    ds = xr.open_dataset(Path(args.data_dir) / 'figS04_ensemble.nc')
    save_figure(plot_ensemble(ds), args.out, args.dpi)


if __name__ == '__main__':
    main()
