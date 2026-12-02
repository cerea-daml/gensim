#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 5a-c: monthly sea-ice volume series and thickness-change fields.

Intermediates written to ``--out-dir``:

``fig_03_volume_series.csv``
    Monthly Arctic sea-ice volume (km3), columns ``piomas``, ``nextsim``,
    ``gensim``, ``smos`` (CS2SMOS), ``icesat`` (ICESat-2), index ``time``
    at month end. All products are regridded to the 25 km EASE grid of
    CS2SMOS and restricted to the common climatological mask, volume =
    sum(thickness * concentration * 625 km2), concentration < 0.15 set
    to zero, monthly means of thickness and concentration are taken
    before the product (models). OSI SAF SSMIS concentration is used for
    CS2SMOS.
``fig_03_fields.nc``
    Gridded fields of Fig. 5b,c (GenSIM and PIOMAS thickness change 2020-24
    minus 2000-04 in Jan-Apr, mean winter thickness 2015-18) and of the
    snapshot of 2024-12-25 03:00 (sic, shear, divergence, delta sit).
``volume_mask.nc``
    Combined 25 km mask (only if it does not exist, see ``--volume-mask``).

Source notebook: ``notebooks/paper/estimate_volume.ipynb``. The
intermediate ``fig_03_volume_series.csv`` was re-estimated for the
revision (``revision_analyses/b4_volume_mask.py`` reproduces the series
to numerical precision), the logic is unchanged.

Requires xesmf (use an environment with xesmf).
Runtime and memory: the six-month smoke series takes 3 minutes and the
fields (one-year windows) 1 minute; extrapolated about 1 hour for the
full 1995-2024 series (about 2 GB per simulated year) and 10 minutes for
the fields. ``--smoke`` restricts the series to six months and the field
windows to one year each.

Examples
--------
python paper/compute/fig05_volume.py --start 2018-11 --end 2019-04
'''

# System modules
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
import _climate as clim
from _utils import load_aux, unmask_dataarray
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main', 'estimate_deform', 'monthly_volume']

PLOT_TIME = '2024-12-25 03:00'
CHANGE_YEARS = (2000, 2020)  # five-year windows, Jan-Apr
MEAN_YEARS = (2015, 2018)  # inclusive winter window of the mean fields


def monthly_volume(
        thick: xr.DataArray, conc: xr.DataArray, mask: xr.DataArray,
        resample: bool = True, fill: Optional[float] = 0.,
        clip_max: bool = True
) -> xr.DataArray:
    r'''
    Total volume of thickness and concentration on the EASE grid.

    Parameters
    ----------
    thick : xr.DataArray
        Thickness in m with dims (time, yc, xc).
    conc : xr.DataArray
        Concentration (0-1) with the same dims.
    mask : xr.DataArray
        Boolean valid mask (yc, xc).
    resample : bool, optional, default = True
        Take monthly means of thickness and concentration first.
    fill : float, optional, default = 0.
        Value of thickness and concentration below the concentration
        threshold. None sets them to NaN (skipped by the monthly mean).
    clip_max : bool, optional, default = True
        Clip the concentration to a maximum of one.

    Returns
    -------
    xr.DataArray
        Volume in km3 per time step.
    '''
    sic_mask = conc > clim.THRESHOLD
    thick = thick.clip(min=0)
    conc = conc.clip(min=0, max=1 if clip_max else None)
    if fill is None:
        thick, conc = thick.where(sic_mask), conc.where(sic_mask)
    else:
        thick = thick.where(sic_mask, fill)
        conc = conc.where(sic_mask, fill)
    thick, conc = thick.where(mask), conc.where(mask)
    if resample:
        thick = thick.resample(time='1ME').mean('time')
        conc = conc.resample(time='1ME').mean('time')
    vol = thick / 1E3 * conc * clim.CELL_AREA
    return vol.sum(['yc', 'xc'])


def _model_series(
        data: xr.Dataset, regridder, mask: xr.DataArray, years: List[int],
        start: Optional[str], end: Optional[str]
) -> pd.Series:
    r'''
    Year-wise monthly volume of a model on the model grid.

    Parameters
    ----------
    data : xr.Dataset
        Unmasked model data with ``sit`` and ``sic``.
    regridder : xesmf.Regridder
        Model to EASE regridder.
    mask : xr.DataArray
        Valid mask.
    years : List[int]
        Years to process.
    start, end : str, optional
        Period limits.

    Returns
    -------
    pd.Series
        Monthly volume (km3), empty if the model has no data.
    '''
    parts = []
    for year in years:
        sub = clim.sel_period(
            data.sel(time=slice(f'{year}-01-01', f'{year}-12-31')),
            start, end
        )
        if sub.sizes['time'] == 0:
            continue
        main_logger.info('Volume of year %d (%d steps)', year,
                         sub.sizes['time'])
        interp = regridder(sub.chunk({'time': 1, 'y': -1, 'x': -1}))
        vol = monthly_volume(interp['sit'], interp['sic'], mask)
        parts.append(vol.compute().to_series())
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts)


def estimate_series(
        args: argparse.Namespace, ds_aux: xr.Dataset, mask: xr.DataArray
) -> pd.DataFrame:
    r'''
    Estimate the monthly volume of all products.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    ds_aux : xr.Dataset
        Auxiliary dataset.
    mask : xr.DataArray
        Combined valid mask.

    Returns
    -------
    pd.DataFrame
        Volume series with one column per product.
    '''
    ds_cs2smos = clim.open_cs2smos(args.obs_dir)
    trg = ds_cs2smos[['lon', 'lat', 'xc', 'yc']]
    if 'time' in trg['lon'].dims:
        trg = trg.isel(time=0, drop=True)
    start, end = args.start, args.end
    out: Dict[str, pd.Series] = {}

    ds_piomas = clim.open_piomas(args.obs_dir)
    reg = clim.build_regridder(ds_piomas, trg)
    piomas = clim.sel_period(ds_piomas, start, end)
    if piomas.sizes['time'] > 0:
        interp = reg(piomas)
        vol = monthly_volume(
            interp['thickness'], interp['area'], mask, resample=False
        ).compute()
        out['piomas'] = vol.where(vol > 0.).dropna('time').to_series()

    reg_model = clim.build_regridder(
        ds_aux.assign(mask=ds_aux['mask'].astype(bool)), trg
    )
    first = pd.Timestamp(start).year if start else 1995
    last = pd.Timestamp(end).year if end else 2024
    nextsim = clim.open_nextsim_cube(
        clim.train_dir_from(args.test_zarr), ['sit', 'sic']
    )
    nextsim = unmask_dataarray(nextsim, ds_aux)
    out['nextsim'] = _model_series(
        nextsim, reg_model, mask, list(range(first, last + 1)), start, end
    )
    gensim = clim.open_gensim(args.sim_dir, ['sit', 'sic'])
    gensim = unmask_dataarray(gensim, ds_aux)
    out['gensim'] = _model_series(
        gensim, reg_model, mask, list(range(first, last + 1)), start, end
    )

    ds_ssmis = clim.sel_period(clim.open_osisaf_ssmis(args.obs_dir),
                               start, end)
    sub = clim.sel_period(ds_cs2smos, start, end)
    if sub.sizes['time'] > 0 and ds_ssmis.sizes['time'] > 0:
        conc = ds_ssmis['ice_conc'] / 100
        thick = sub['analysis_sea_ice_thickness']
        thick, conc = xr.align(thick, conc, join='inner')
        vol = monthly_volume(thick, conc, mask, fill=None).resample(
            time='1ME').mean('time')
        out['smos'] = vol.compute().to_series()

    ds_icesat = clim.open_icesat(args.obs_dir, start, end)
    if ds_icesat is not None:
        aux = clim.icesat_aux(ds_icesat)
        reg_ice = clim.build_regridder(aux, trg)
        interp = reg_ice(ds_icesat[['ice_thickness_int', 'sea_ice_conc']])
        vol = monthly_volume(
            interp['ice_thickness_int'], interp['sea_ice_conc'], mask,
            resample=False, fill=None, clip_max=False
        )
        out['icesat'] = vol.resample(time='1ME').mean('time').compute(
        ).to_series()
    df = pd.DataFrame(out)
    df.index.name = 'time'
    return df[[c for c in
               ('piomas', 'nextsim', 'gensim', 'smos', 'icesat')
               if c in df.columns]]


def estimate_deform(
        siu: xr.DataArray, siv: xr.DataArray, x_coord: xr.DataArray,
        y_coord: xr.DataArray
) -> xr.Dataset:
    r'''
    Deformation rates by contour integration around mesh cells.

    Parameters
    ----------
    siu, siv : xr.DataArray
        Drift components at the four corners (dimension ``abcd``).
    x_coord, y_coord : xr.DataArray
        Corner coordinates (m) with dimension ``abcd``.

    Returns
    -------
    xr.Dataset
        Variables ``area``, ``divergence``, ``shear``, ``total``.
    '''
    def roll(arr: xr.DataArray) -> xr.DataArray:
        return arr.roll(abcd=-1)

    def contour(vel: xr.DataArray, comp: xr.DataArray) -> xr.DataArray:
        return (0.5 * (roll(vel) + vel) * (roll(comp) - comp)).sum(
            'abcd', skipna=False)

    area = 0.5 * (x_coord * roll(y_coord) - roll(x_coord) * y_coord)
    area = area.sum('abcd', skipna=False)
    du_x = contour(siu, y_coord) / area
    du_y = -contour(siu, x_coord) / area
    dv_x = contour(siv, y_coord) / area
    dv_y = -contour(siv, x_coord) / area
    div = du_x + dv_y
    shear = ((du_x - dv_y) ** 2 + (du_y + dv_x) ** 2) ** 0.5
    total = (div ** 2 + shear ** 2) ** 0.5
    return xr.Dataset({
        'area': area, 'divergence': div, 'shear': shear, 'total': total
    })


def _winter_mean(
        data: xr.DataArray, first: int, last: int
) -> xr.DataArray:
    r'''
    Mean over January-April of the years ``first`` to ``last``.

    Parameters
    ----------
    data : xr.DataArray
        Data with a ``time`` dimension.
    first, last : int
        First and last year (inclusive).

    Returns
    -------
    xr.DataArray
        Computed temporal mean.
    '''
    sub = data.sel(time=slice(f'{first}-01-01', f'{last}-04-30'))
    sub = sub.isel(time=sub.indexes['time'].month < 5)
    return sub.mean('time').compute()


def estimate_fields(
        args: argparse.Namespace, ds_aux: xr.Dataset
) -> xr.Dataset:
    r'''
    Estimate the gridded fields of Fig. 5b,c.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments, ``--smoke`` reduces the windows to one year.
    ds_aux : xr.Dataset
        Auxiliary dataset.

    Returns
    -------
    xr.Dataset
        Fields as stored in ``fig_03_fields.nc``.
    '''
    span = 0 if args.smoke else 4
    ds_piomas = clim.open_piomas(args.obs_dir)
    ds_nextsim = clim.open_nextsim_cube(
        clim.train_dir_from(args.test_zarr), ['sit']
    )
    ds_nextsim = unmask_dataarray(ds_nextsim, ds_aux)
    gensim = clim.open_gensim(args.sim_dir, ['sit', 'sic', 'siu', 'siv'])
    gensim = unmask_dataarray(gensim, ds_aux)

    idx_mesh = np.stack(np.meshgrid(
        np.arange(512), np.arange(512), indexing='xy'), axis=0)
    idx_rect = np.stack((
        idx_mesh[:, :-1, :-1], idx_mesh[:, :-1, 1:],
        idx_mesh[:, 1:, 1:], idx_mesh[:, 1:, :-1],
    ), axis=-1).reshape(2, 511, 511, 4)
    idx_rect = xr.Dataset({
        'x': (('yc', 'xc', 'abcd'), idx_rect[0]),
        'y': (('yc', 'xc', 'abcd'), idx_rect[1]),
    })
    snap = gensim.sel(time=PLOT_TIME)
    corner = dict(y=idx_rect['y'], x=idx_rect['x'])
    deform = estimate_deform(
        snap['siu'].isel(**corner), snap['siv'].isel(**corner),
        ds_aux['x_coord'].isel(**corner), ds_aux['y_coord'].isel(**corner)
    )
    delta_sit = (gensim['sit'].shift(time=-1) - gensim['sit']).sel(
        time=PLOT_TIME)
    main_logger.info('Estimating thickness changes.')
    out: Dict[str, xr.DataArray] = {
        'gensim_plot_sic': snap['sic'].compute(),
        'gensim_plot_shear': deform['shear'].compute(),
        'gensim_plot_div': deform['divergence'].compute(),
        'gensim_plot_delta_sit': delta_sit.compute(),
    }
    old, new = CHANGE_YEARS
    gensim_change = (_winter_mean(gensim['sit'], new, new + span)
                     - _winter_mean(gensim['sit'], old, old + span))
    piomas_change = (_winter_mean(ds_piomas['thickness'], new, new + span)
                     - _winter_mean(ds_piomas['thickness'], old,
                                    old + span))
    first, last = MEAN_YEARS
    last = first if args.smoke else last
    out['gensim_change_thick'] = gensim_change
    out['piomas_change_thick'] = piomas_change
    out['gensim_mean_thick'] = _winter_mean(gensim['sit'], first, last)
    out['nextsim_mean_thick'] = _winter_mean(
        ds_nextsim['sit'], first, last)
    return xr.Dataset(out)


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(
        description='Fig. 5: volume series and fields.')
    add_path_args(parser, 'sim_dir', 'obs_dir', 'test_zarr', 'aux_path',
                  'out_dir')
    parser.add_argument('--part', choices=['series', 'fields', 'all'],
                        default='all', help='Part to compute.')
    clim.add_period_args(parser)
    clim.add_mask_args(parser)
    args = parser.parse_args(argv)
    clim.setup_logging(args.verbose)
    if args.smoke and args.start is None:
        args.start, args.end = '2018-11-01', '2019-04-30'
    ds_aux = load_aux(args.aux_path)
    if args.part in ('series', 'all'):
        mask = clim.resolve_mask(args, ds_aux)
        df = estimate_series(args, ds_aux, mask)
        path = result_path(
            args.out_dir, f'fig_03_volume_series{args.suffix}.csv')
        df.to_csv(path)
        main_logger.info('Wrote %s', path)
    if args.part in ('fields', 'all'):
        fields = estimate_fields(args, ds_aux)
        path = result_path(
            args.out_dir, f'fig_03_fields{args.suffix}.nc')
        fields.to_netcdf(path, mode='w')
        main_logger.info('Wrote %s', path)


if __name__ == '__main__':
    main()
