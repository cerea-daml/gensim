#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S13a: sea-ice volume of the 12 km and 96 km GenSIM simulations.

Intermediate written to ``--out-dir``:

``fig_app_volume_coarse.csv``
    Monthly volume (m km2, i.e. thickness in m times area in km2; divide
    by 1e6 for 1e3 km3) on the EASE-Grid 100 km mesh, columns ``piomas``,
    ``high_res`` (GenSIM 12 km, ``gensim_sim_extend.zarr``) and
    ``low_res`` (GenSIM 96 km, ``gensim_sim_extend_96km.zarr``), index
    ``time`` at month end. The common mask is the intersection of the
    EASE ocean mask, the PIOMAS domain and the model domains of both
    resolutions, concentration threshold 0.15.

Source notebook: ``notebooks/paper/estimate_volume_coarse.ipynb``. The
scaling part of Fig. S13 (``fig_04_coarse_scaling.nc``) is computed by
another script. Requires xesmf (an
environment with xesmf). Runtime: about 20 minutes; ``--smoke`` uses six months.

Examples
--------
python paper/compute/figS13_coarse.py --smoke
'''

# System modules
import argparse
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
import _climate as clim
from _utils import load_aux, unmask_dataarray
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main', 'build_ease_100km_grid', 'coarse_aux']

CELL_AREA = 100. ** 2  # km2


def build_ease_100km_grid() -> xr.Dataset:
    r'''
    EASE-Grid 2.0 north (EPSG:6931) mesh with 100 km cells.

    Returns
    -------
    xr.Dataset
        Dataset with ``latitude``, ``longitude`` and projected
        coordinates.
    '''
    import cartopy.crs as ccrs
    import pyproj
    ease_proj = ccrs.Projection(pyproj.CRS('EPSG:6931'))
    borders = np.arange(-4_000_000, 3_100_000.0, 100_000.0)
    centers = (borders[:-1] + borders[1:]) / 2
    ease_x, ease_y = np.meshgrid(centers, centers, indexing='xy')
    lat_lon = ccrs.PlateCarree().transform_points(ease_proj, ease_x, ease_y)
    return xr.Dataset({
        'x_coord': (('y', 'x'), ease_x), 'y_coord': (('y', 'x'), ease_y),
        'latitude': (('y', 'x'), lat_lon[..., 1]),
        'longitude': (('y', 'x'), lat_lon[..., 0]),
    }, coords={'y': centers, 'x': centers})


def coarse_aux(ds_aux: xr.Dataset) -> xr.Dataset:
    r'''
    Auxiliary dataset of the 96 km model (8 x 8 coarsening).

    Parameters
    ----------
    ds_aux : xr.Dataset
        Auxiliary dataset of the 12 km grid.

    Returns
    -------
    xr.Dataset
        Coarse-grid x/y coordinates, mask, latitude and longitude.
    '''
    import cartopy.crs as ccrs
    aux_lr = xr.Dataset({
        'x_coord': ds_aux['x_coord'].coarsen(x=8, y=8).mean(),
        'y_coord': ds_aux['y_coord'].coarsen(x=8, y=8).mean(),
        'mask': ds_aux['mask'].coarsen(x=8, y=8).min(),
    })
    lat_lon = ccrs.PlateCarree().transform_points(
        ccrs.NorthPolarStereo(), aux_lr['x_coord'].values,
        aux_lr['y_coord'].values)
    return aux_lr.assign({
        'latitude': (('y', 'x'), lat_lon[..., 1]),
        'longitude': (('y', 'x'), lat_lon[..., 0]),
    })


def _volume(
        data: xr.Dataset, regridder, mask: np.ndarray, years: List[int],
        start: Optional[str], end: Optional[str]
) -> pd.Series:
    r'''
    Year-wise monthly volume of a model on the 100 km mesh.

    Parameters
    ----------
    data : xr.Dataset
        Unmasked data with ``sit`` and ``sic``.
    regridder : xesmf.Regridder
        Model to EASE-100 km regridder.
    mask : np.ndarray
        Boolean valid mask on the target grid.
    years : List[int]
        Years to process.
    start, end : str, optional
        Period limits.

    Returns
    -------
    pd.Series
        Volume per month.
    '''
    parts = []
    for year in years:
        sub = clim.sel_period(
            data.sel(time=slice(f'{year}-01-01', f'{year}-12-31')),
            start, end)
        if sub.sizes['time'] == 0:
            continue
        main_logger.info('Volume of year %d', year)
        interp = regridder(sub.chunk({'time': 1, 'y': -1, 'x': -1}))
        vol = interp['sit'] * interp['sic']
        vol = vol.resample(time='1ME').mean('time')
        conc = interp['sic'].resample(time='1ME').mean('time')
        vol = vol.where(conc > clim.THRESHOLD).where(mask) * CELL_AREA
        vol = vol.sum(['y', 'x']).compute()
        vol = vol.where(vol > 0, drop=True)
        parts.append(vol.to_series())
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(
        description='Fig. S13a: 12 km vs 96 km volume.')
    add_path_args(parser, 'sim_dir', 'obs_dir', 'aux_path', 'out_dir')
    parser.add_argument(
        '--ease-mask', type=Path, default=None,
        help='oceanmask_nh_ease_125.nc. '
             'Default: <obs-dir>/oceanmask_nh_ease_125.nc')
    clim.add_period_args(parser)
    args = parser.parse_args(argv)
    clim.setup_logging(args.verbose)
    if args.smoke and args.start is None:
        args.start, args.end = '2018-11-01', '2019-04-30'
    start, end = args.start, args.end
    first = pd.Timestamp(start).year if start else 2015
    last = pd.Timestamp(end).year if end else 2024
    years = list(range(max(first, 2015), last + 1))

    ds_aux = load_aux(args.aux_path)
    aux_lr = coarse_aux(ds_aux)
    aux_ease = build_ease_100km_grid()
    reg_hr = clim.build_regridder(
        ds_aux.assign(mask=ds_aux['mask'].astype(bool)), aux_ease)
    reg_lr = clim.build_regridder(
        aux_lr.assign(mask=aux_lr['mask'].astype(bool)), aux_ease)

    ds_piomas = clim.open_piomas(args.obs_dir)
    reg_piomas = clim.build_regridder(ds_piomas[['lon', 'lat']], aux_ease)
    ease_path = args.ease_mask or args.obs_dir / clim.EASE_OCEANMASK
    ds_ease = xr.open_dataset(ease_path).rename(
        {'xc': 'xc_ease', 'yc': 'yc_ease'})
    reg_ease = clim.build_regridder(ds_ease, aux_ease)

    ease_mask = (ds_ease['oceanmask'] == 1).any('time')
    ease_mask = reg_ease(ease_mask.astype(float).values) > 0.999
    piomas_mask = reg_piomas(
        (ds_piomas['thickness'][0] < 100.).astype(float).values) > 0.999
    hr_mask = reg_hr(ds_aux['mask'].values) > 0.999
    lr_mask = reg_lr(aux_lr['mask'].values) > 0.999
    ice_mask = ease_mask * piomas_mask * hr_mask * lr_mask

    out = {}
    piomas = clim.sel_period(ds_piomas, start, end)
    if piomas.sizes['time'] > 0:
        interp = reg_piomas(piomas)
        vol = interp['thickness'] * interp['area']
        vol = vol.where(interp['area'] > clim.THRESHOLD).where(ice_mask)
        vol = vol * CELL_AREA
        vol = vol.sum(['y', 'x']).compute()
        out['piomas'] = vol.where(vol > 0, drop=True).to_series()

    hr = clim.open_gensim(args.sim_dir, ['sic', 'sit'], extended_only=True)
    out['high_res'] = _volume(
        unmask_dataarray(hr, ds_aux), reg_hr, ice_mask, years, start, end)
    lr = clim.open_gensim(
        args.sim_dir, ['sic', 'sit'], extended_only=True,
        name='gensim_sim_extend_96km.zarr')
    out['low_res'] = _volume(
        unmask_dataarray(lr, aux_lr), reg_lr, ice_mask, years, start, end)

    df = pd.DataFrame(out)
    df.index.name = 'time'
    path = result_path(
        args.out_dir, f'fig_app_volume_coarse{args.suffix}.csv')
    df.to_csv(path)
    main_logger.info('Wrote %s', path)


if __name__ == '__main__':
    main()
