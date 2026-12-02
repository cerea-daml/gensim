#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S7: diagnosed sea-ice age in 2003 and 2018.

Sea-ice age at the last time step of 2003 (top) and 2018 (bottom) for
GenSIM, neXtSIM, and the NSIDC age product. Black lines mark an age of
one year. Reads ``figS07_ice_age.nc``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import cartopy.crs as ccrs
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib.colors as mpl_c
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# Internal modules
from _style import bold, parse_args, save_figure, set_style
from _style import strip_map_axis

main_logger = logging.getLogger(__name__)
__all__ = ['plot_ice_age', 'main']

EXTENT = [-3_000_000, 2_000_000, -2_500_000, 2_500_000]
LAEA = ccrs.LambertAzimuthalEqualArea(central_latitude=90)


def _norm() -> mpl_c.BoundaryNorm:
    r'''
    Create the discrete age normalisation (0-3 years, open above).

    Returns
    -------
    mpl_c.BoundaryNorm
        Normalisation with one colour per year.
    '''
    cmap = plt.get_cmap('cmo.deep')
    return mpl_c.BoundaryNorm(
        np.linspace(0.0, 3, 4), ncolors=cmap.N, extend='max'
    )


def _plot_model(
    ax: plt.Axes,
    ds: xr.Dataset,
    name: str,
) -> plt.cm.ScalarMappable:
    r'''
    Plot the age of a model on the 512 x 512 grid with its 1-year contour.

    Parameters
    ----------
    ax : plt.Axes
        Cartopy axis.
    ds : xr.Dataset
        Figure data.
    name : str
        Variable name, e.g. ``gensim_age_2003``.

    Returns
    -------
    plt.cm.ScalarMappable
        The mesh for the colorbar.
    '''
    age = ds[name].values
    mesh = ax.pcolormesh(
        ds['x_coord'], ds['y_coord'], age, cmap='cmo.deep', norm=_norm(),
        shading='nearest', rasterized=True
    )
    ax.contour(
        ds['x_coord'], ds['y_coord'], age, levels=[1], colors=['black'],
        linewidths=0.5
    )
    return mesh


def _plot_nsidc(ax: plt.Axes, ds: xr.Dataset, year: str) -> None:
    r'''
    Plot the NSIDC age product with the contour of its smoothed field.

    Parameters
    ----------
    ax : plt.Axes
        Cartopy axis.
    ds : xr.Dataset
        Figure data.
    year : str
        Year label of the variables, ``2003`` or ``2018``.
    '''
    # Project the lat/lon of the product grid onto the map projection
    xyz = ccrs.NorthPolarStereo().transform_points(
        ccrs.PlateCarree(), ds[f'nsidc_longitude_{year}'].values,
        ds[f'nsidc_latitude_{year}'].values
    )
    ax.pcolormesh(
        xyz[..., 0], xyz[..., 1], ds[f'nsidc_age_{year}'].values,
        cmap='cmo.deep', norm=_norm(), shading='nearest', rasterized=True
    )
    ax.contour(
        ds[f'nsidc_smoothed_x_{year}'], ds[f'nsidc_smoothed_y_{year}'],
        ds[f'nsidc_age_smoothed_{year}'].values, levels=[1],
        colors=['black'], linewidths=0.5, zorder=99, transform=LAEA
    )


def plot_ice_age(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw the sea-ice age figure.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS07_ice_age.nc``.

    Returns
    -------
    plt.Figure
        The sea-ice age figure.

    Examples
    --------
    >>> fig = plot_ice_age(xr.open_dataset('figS07_ice_age.nc'))
    ... # doctest: +SKIP
    '''
    fig, ax = plt.subplots(
        ncols=3, nrows=2, figsize=(5, 3.5),
        subplot_kw={'projection': ccrs.NorthPolarStereo()},
        gridspec_kw={'hspace': 0.1, 'wspace': 0.05}, dpi=600
    )
    for axi in ax.flatten():
        axi.set_facecolor('white')
        strip_map_axis(axi, EXTENT, land_zorder=2)
    letters = iter('abcdef')
    for i, year in enumerate(('2003', '2018')):
        mesh = _plot_model(ax[i, 0], ds, f'gensim_age_{year}')
        _plot_model(ax[i, 1], ds, f'nextsim_age_{year}')
        _plot_nsidc(ax[i, 2], ds, year)
        ax[i, 0].set_ylabel(year, labelpad=2)
        for j, title in enumerate(('GenSIM', 'neXtSIM', 'NSIDC age')):
            ax[i, j].text(
                x=0., y=1.0, s=bold(next(letters)) + f' {title}',
                ha='left', va='bottom', transform=ax[i, j].transAxes
            )
    bbox = ax[1, 2].get_position()
    cax = fig.add_axes([bbox.x1 + 0.01, 0.3, 0.01, 0.4])
    cbar = fig.colorbar(mesh, cax, orientation='vertical', extend='max')
    cbar.set_label('Sea-ice age (years)', labelpad=8)
    cax.axhline(y=1, c='black', lw=1)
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
    ds = xr.open_dataset(Path(args.data_dir) / 'figS07_ice_age.nc')
    save_figure(plot_ice_age(ds), args.out, args.dpi)


if __name__ == '__main__':
    main()
