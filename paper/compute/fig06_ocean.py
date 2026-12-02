#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 6: long-term mean drift, ocean currents, winds and volume budget.

Intermediate written to ``--out-dir``:

``fig_06_long_term_ocean.nc``
    Four-year (2015-2018) mean fields on the 512 x 512 grid:
    ``{gensim,nextsim,ocean,atm}_{u,v,speed}`` (m/s; ice drift of GenSIM
    and neXtSIM where sic > 0.15, OPA surface current, ERA5 10 m wind),
    ``gensim_change`` and ``nextsim_change`` (residual volume change per
    12 h step, i.e. d(volume) minus the advective divergence of the
    volume, m3 per step), ``bottom_change`` (neXtSIM thermodynamic volume
    change, ``vice_melt - (mlt_top + newice + snow2ice)`` times sic times
    cell area, halved per 12 h step) and ``mean_temp`` (ERA5 surface
    temperature ``tus``).

Inputs: GenSIM simulation, neXtSIM-F Moorings (``--nextsim-dir``), the
OPA surface current forcing of neXtSIM (``--opa-dir``, files
``OPA-neXtSIM_CREG025-ILBOXE140_6h_grid{U,V}-2D_YYYYMM-YYYYMM.nc``),
and the ERA5 forcing stored in the validation and test zarr stores of
``--test-zarr``'s directory.

Source notebook: ``notebooks/paper/estimate_ocean.ipynb``. Does not need
xesmf. Runtime: one month takes 30 s, so about 30 minutes (extrapolated)
for the full four years, which read about 60 GB of Moorings; memory
10-30 GB. ``--smoke`` uses January 2016.

Examples
--------
python paper/compute/fig06_ocean.py --smoke
'''

# System modules
import argparse
import logging
from itertools import product
from pathlib import Path
from typing import List, Optional

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
import _climate as clim
from _utils import load_aux, unmask_dataarray
from paths import DEFAULTS, add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main', 'get_dynamics', 'open_opa']

THRESHOLD = 0.15
STEP = 43200.  # s, 12 h


def open_opa(
        opa_dir: Path, time_index: pd.DatetimeIndex, kind: str, var: str
) -> xr.DataArray:
    r'''
    Open the OPA surface current of neXtSIM on the model window.

    Parameters
    ----------
    opa_dir : Path
        Directory with the OPA forcing files.
    time_index : pd.DatetimeIndex
        Times of interest, all months of the years are opened.
    kind : str
        ``'U'`` or ``'V'`` (file grid).
    var : str
        Variable name, ``'sozocrtx'`` or ``'somecrty'``.

    Returns
    -------
    xr.DataArray
        Current (m/s) with dims (time, y, x), cropped to the model window.
    '''
    files = [
        Path(opa_dir) / ('OPA-neXtSIM_CREG025-ILBOXE140_6h_grid'
                         f'{kind}-2D_{y:d}{m:02d}-{y:d}{m:02d}.nc')
        for y, m in product(time_index.year.unique(),
                            time_index.month.unique())
    ]
    files = [str(f) for f in files if f.exists()]
    arr = xr.open_mfdataset(files)[var].rename(time_counter='time')
    arr = arr.isel(y=slice(91, None), x=slice(8, -8), drop=True)
    return arr.drop_vars(['nav_lat', 'nav_lon', 'time_centered'],
                         errors='ignore')


def get_dynamics(
        siu: xr.DataArray, siv: xr.DataArray, vol: xr.DataArray,
        ds_aux: xr.Dataset
) -> xr.DataArray:
    r'''
    Advective volume tendency from upwind-free centred fluxes.

    Parameters
    ----------
    siu, siv : xr.DataArray
        Drift components (m/s) with dims (time, y, x).
    vol : xr.DataArray
        Ice volume per cell (m3).
    ds_aux : xr.Dataset
        Auxiliary dataset with ``x_coord`` and ``y_coord``.

    Returns
    -------
    xr.DataArray
        Volume tendency in m3/s.
    '''
    def flux(vel: xr.DataArray, dim: str, sign: int) -> xr.DataArray:
        sh = {dim: sign}
        return (0.5 * (vel.shift(**sh) + vel)
                * 0.5 * (vol.shift(**sh) + vol)).fillna(0.)

    flux_east, flux_west = flux(siu, 'x', -1), flux(siu, 'x', 1)
    flux_south, flux_north = flux(siv, 'y', -1), flux(siv, 'y', 1)
    d_x = (ds_aux['x_coord'].shift(x=-1) - ds_aux['x_coord'].shift(x=1)) / 2
    d_y = (ds_aux['y_coord'].shift(y=-1) - ds_aux['y_coord'].shift(y=1)) / 2
    return -(flux_east - flux_west) / d_x - (flux_south - flux_north) / d_y


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(
        description='Fig. 6: ocean-like patterns and volume budget.')
    add_path_args(parser, 'sim_dir', 'nextsim_dir', 'test_zarr',
                  'aux_path', 'out_dir')
    parser.add_argument(
        '--opa-dir', type=Path,
        default=DEFAULTS['obs_dir'].parent / 'opa_forcing',
        help='OPA surface current forcing. Default: %(default)s')
    parser.add_argument('--start', default='2015-01-01',
                        help='First day of the mean.')
    parser.add_argument('--end', default='2018-12-31',
                        help='Last day of the mean.')
    parser.add_argument('--smoke', action='store_true',
                        help='Only January 2016.')
    parser.add_argument('--suffix', default='',
                        help='Suffix of the output name (for tests).')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args(argv)
    clim.setup_logging(args.verbose)
    if args.smoke:
        args.start, args.end = '2016-01-01', '2016-01-31'
    time_index = pd.date_range(
        f'{args.start} 03:00', f'{args.end} 15:00', freq='12h')
    t_slice = slice(time_index[0], time_index[-1])

    ds_aux = load_aux(args.aux_path)
    cell_area = ds_aux['cell_area']
    gensim = clim.open_gensim(args.sim_dir, ['sit', 'sic', 'siu', 'siv'])
    gensim = gensim.sel(time=time_index)
    gensim['speed'] = np.sqrt(gensim['siu'] ** 2 + gensim['siv'] ** 2)

    nextsim = clim.open_nextsim_moorings(
        args.nextsim_dir, time_index, drop_variables=['sea_ice_drift'])
    nextsim = nextsim.sel(time=time_index)
    nextsim['speed'] = np.sqrt(nextsim['siu'] ** 2 + nextsim['siv'] ** 2)

    ocean_u = open_opa(args.opa_dir, time_index, 'U', 'sozocrtx')
    ocean_v = open_opa(args.opa_dir, time_index, 'V', 'somecrty')
    ocean = xr.Dataset({'uos': ocean_u, 'vos': ocean_v})
    ocean = ocean.sel(time=time_index.intersection(ocean['time'].values))
    ocean['speed'] = np.sqrt(ocean['uos'] ** 2 + ocean['vos'] ** 2)

    era5 = clim.open_nextsim_cube(
        clim.train_dir_from(args.test_zarr), ['tus', 'uas', 'vas'],
        step=1, splits=('validation', 'test'))
    era5 = era5.sel(time=time_index)
    era5 = era5.assign(wind_speed=np.sqrt(era5['uas'] ** 2
                                          + era5['vas'] ** 2))

    main_logger.info('Estimating mean dynamics.')
    mask_gensim = gensim['sic'] > THRESHOLD
    mask_nextsim = nextsim['sic'] > THRESHOLD
    gensim_dyn = gensim[['siu', 'siv', 'speed']].where(
        mask_gensim).mean('time').compute()
    gensim_dyn = unmask_dataarray(gensim_dyn, ds_aux)
    nextsim_dyn = nextsim[['siu', 'siv', 'speed']].where(
        mask_nextsim).mean('time').compute()
    ocean_dyn = ocean.mean('time').compute()
    era5_dyn = era5[['uas', 'vas', 'wind_speed']].mean('time').compute()
    era5_dyn = unmask_dataarray(era5_dyn, ds_aux)

    main_logger.info('Estimating volume budgets.')
    nextsim_vol = nextsim['sit'] * nextsim['sic'] * cell_area
    nextsim_dyn_vol = get_dynamics(
        nextsim['siu'], nextsim['siv'], nextsim_vol, ds_aux) * STEP
    nextsim_delta = nextsim_vol.shift(time=-1) - nextsim_vol
    nextsim_res = (nextsim_delta - nextsim_dyn_vol).mean('time').compute()

    bottom = nextsim['vice_melt'] - (
        nextsim['mlt_top'] + nextsim['newice'] + nextsim['snow2ice'])
    bottom = bottom * nextsim['sic'] * cell_area
    bottom = bottom.sel(time=t_slice).mean('time').compute() / 2

    gensim_vol = unmask_dataarray(
        gensim['sit'] * gensim['sic'], ds_aux) * cell_area
    gensim_u = unmask_dataarray(gensim['siu'], ds_aux)
    gensim_v = unmask_dataarray(gensim['siv'], ds_aux)
    gensim_dyn_vol = get_dynamics(
        gensim_u, gensim_v, gensim_vol, ds_aux) * STEP
    gensim_delta = gensim_vol.shift(time=-1) - gensim_vol
    gensim_res = (gensim_delta - gensim_dyn_vol).sel(
        time=t_slice).mean('time').compute()
    mean_temp = unmask_dataarray(
        era5['tus'].mean('time').compute(), ds_aux)

    results = xr.Dataset({
        'gensim_u': gensim_dyn['siu'], 'gensim_v': gensim_dyn['siv'],
        'gensim_speed': gensim_dyn['speed'],
        'nextsim_u': nextsim_dyn['siu'], 'nextsim_v': nextsim_dyn['siv'],
        'nextsim_speed': nextsim_dyn['speed'],
        'ocean_u': ocean_dyn['uos'], 'ocean_v': ocean_dyn['vos'],
        'ocean_speed': ocean_dyn['speed'],
        'atm_u': era5_dyn['uas'], 'atm_v': era5_dyn['vas'],
        'atm_speed': era5_dyn['wind_speed'],
        'gensim_change': gensim_res, 'nextsim_change': nextsim_res,
        'bottom_change': bottom, 'mean_temp': mean_temp,
    })
    path = result_path(
        args.out_dir, f'fig_06_long_term_ocean{args.suffix}.nc')
    results.to_netcdf(path, mode='w')
    main_logger.info('Wrote %s', path)


if __name__ == '__main__':
    main()
