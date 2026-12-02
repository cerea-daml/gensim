#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S6: mean sea-ice thickness and area, April/September series.

Intermediate written to ``--out-dir``:

``fig_app_area_thickness.csv``
    Monthly (index ``time`` at month end) mean thickness over ice-covered
    cells (``<prod>_mean_thickness``, m) and total ice area
    (``<prod>_area``, km2) for ``piomas``, ``nextsim``, ``gensim``,
    ``smos`` (CS2SMOS) and ``icesat`` (ICESat-2); plus ``osisaf_area``
    and ``nsidc_area`` (sum of the monthly concentration, in OSI SAF
    percent units for OSI SAF, times 625 km2). All on the 25 km EASE grid
    inside the combined volume mask, concentration threshold 0.15.

Legacy columns of the archived file (``*_extent``, ``gensim_ensemble``,
``icesat_Lambert_Azimuthal_Grid``) stem from an earlier notebook version
and are not used by the figure; they are not reproduced.

Source notebook: ``notebooks/paper/estimate_extent_area_thickness.ipynb``.
Requires xesmf (an environment with xesmf). Runtime: about
one hour for the full period; ``--smoke`` uses six months.

Examples
--------
python paper/compute/figS06_area_thickness.py --smoke
'''

# System modules
import argparse
import logging
from typing import List, Optional

# External modules
import pandas as pd
import xarray as xr

# Internal modules
import _climate as clim
from _utils import load_aux, unmask_dataarray
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main', 'estimate_combined']


def estimate_combined(
        thickness: xr.DataArray, conc: xr.DataArray, mask: xr.DataArray,
        resample: bool = False
) -> pd.DataFrame:
    r'''
    Mean thickness over ice-covered cells and total ice area.

    Parameters
    ----------
    thickness : xr.DataArray
        Thickness (m) with dims (time, yc, xc).
    conc : xr.DataArray
        Concentration (0-1).
    mask : xr.DataArray
        Boolean valid mask.
    resample : bool, optional, default = False
        Take monthly means of thickness and concentration first.

    Returns
    -------
    pd.DataFrame
        Columns ``mean_thickness`` and ``area`` for the times with
        positive values only.
    '''
    conc_mask = conc > clim.THRESHOLD
    thick = thickness.clip(min=0).where(conc_mask).where(mask)
    area = conc.clip(min=0, max=1).where(conc_mask, 0).where(mask)
    if resample:
        thick = thick.resample(time='1ME').mean('time')
        area = area.resample(time='1ME').mean('time')
    thick = thick.mean(['yc', 'xc']).compute()
    area = area.sum(['yc', 'xc']).compute() * clim.CELL_AREA
    comb = xr.Dataset({'mean_thickness': thick, 'area': area})
    comb = comb.reset_coords(drop=True)
    comb = comb.where(comb > 0.).dropna('time')
    return comb.to_pandas()


def _model_combined(
        data: xr.Dataset, regridder, mask: xr.DataArray, years: List[int],
        start: Optional[str], end: Optional[str]
) -> pd.DataFrame:
    r'''
    Year-wise mean thickness and area of a model.

    Parameters
    ----------
    data : xr.Dataset
        Unmasked data with ``sit`` and ``sic``.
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
    pd.DataFrame
        Mean thickness and area.
    '''
    parts = []
    for year in years:
        sub = clim.sel_period(
            data.sel(time=slice(f'{year}-01-01', f'{year}-12-31')),
            start, end)
        if sub.sizes['time'] == 0:
            continue
        main_logger.info('Area and thickness of year %d', year)
        interp = regridder(sub.chunk({'time': 1, 'y': -1, 'x': -1}))
        parts.append(estimate_combined(
            interp['sit'], interp['sic'], mask, resample=True))
    return pd.concat(parts) if parts else pd.DataFrame()


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(
        description='Fig. S6: area and thickness.')
    add_path_args(parser, 'sim_dir', 'obs_dir', 'test_zarr', 'aux_path',
                  'out_dir')
    clim.add_period_args(parser)
    clim.add_mask_args(parser)
    args = parser.parse_args(argv)
    clim.setup_logging(args.verbose)
    if args.smoke and args.start is None:
        args.start, args.end = '2018-11-01', '2019-04-30'
    start, end = args.start, args.end
    first = pd.Timestamp(start).year if start else 1995
    last = pd.Timestamp(end).year if end else 2024
    years = list(range(first, last + 1))
    ds_aux = load_aux(args.aux_path)
    mask = clim.resolve_mask(args, ds_aux)
    ds_cs2smos = clim.open_cs2smos(args.obs_dir)
    trg = ds_cs2smos[['lon', 'lat', 'xc', 'yc']]
    if 'time' in trg['lon'].dims:
        trg = trg.isel(time=0, drop=True)
    frames = {}

    ds_piomas = clim.open_piomas(args.obs_dir)
    piomas = clim.sel_period(ds_piomas, start, end)
    if piomas.sizes['time'] > 0:
        interp = clim.build_regridder(ds_piomas, trg)(piomas)
        frames['piomas'] = estimate_combined(
            interp['thickness'], interp['area'], mask)

    reg_model = clim.build_regridder(
        ds_aux.assign(mask=ds_aux['mask'].astype(bool)), trg)
    nextsim = clim.open_nextsim_cube(
        clim.train_dir_from(args.test_zarr), ['sit', 'sic'])
    frames['nextsim'] = _model_combined(
        unmask_dataarray(nextsim, ds_aux), reg_model, mask, years,
        start, end)
    gensim = clim.open_gensim(args.sim_dir, ['sit', 'sic'])
    frames['gensim'] = _model_combined(
        unmask_dataarray(gensim, ds_aux), reg_model, mask, years,
        start, end)

    smos = clim.sel_period(ds_cs2smos, start, end)
    if smos.sizes['time'] > 0:
        frames['smos'] = estimate_combined(
            smos['analysis_sea_ice_thickness'],
            smos['sea_ice_concentration'] / 100, mask, resample=True)

    ds_icesat = clim.open_icesat(args.obs_dir, start, end)
    if ds_icesat is not None:
        aux = clim.icesat_aux(ds_icesat)
        interp = clim.build_regridder(aux, trg)(
            ds_icesat[['ice_thickness_int', 'sea_ice_conc']])
        frames['icesat'] = estimate_combined(
            interp['ice_thickness_int'], interp['sea_ice_conc'], mask)

    df = pd.concat(
        [f.add_prefix(f'{k}_') for k, f in frames.items()], axis=1)

    ds_osisaf = clim.open_osisaf_extent(args.obs_dir)
    conc = clim.sel_period(ds_osisaf['ice_conc'], start, end)
    df['osisaf_area'] = (
        conc.where(mask).sum(['xc', 'yc']) * clim.CELL_AREA).to_series()
    ds_nsidc = clim.sel_period(
        clim.open_nsidc(args.obs_dir, max(first, 1994), min(last, 2024)),
        start, end)
    if ds_nsidc.sizes['time'] > 0:
        reg = clim.build_regridder(clim.nsidc_aux(ds_nsidc), ds_osisaf)
        nsidc = reg(ds_nsidc)
        nsidc = nsidc.assign_coords(time=nsidc.indexes['time'].to_period(
            'M').to_timestamp('M'))
        df['nsidc_area'] = (
            nsidc.where(mask) * clim.CELL_AREA).sum(
            ['yc', 'xc']).compute().to_series()
    df.index.name = 'time'
    path = result_path(
        args.out_dir, f'fig_app_area_thickness{args.suffix}.csv')
    df.to_csv(path)
    main_logger.info('Wrote %s', path)


if __name__ == '__main__':
    main()
