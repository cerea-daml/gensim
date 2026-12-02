#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S5 (and Fig. 5e): monthly Arctic sea-ice extent.

Intermediate written to ``--out-dir``:

``fig_app_extent.csv``
    Monthly sea-ice extent (km2, index ``time`` at month end) of
    ``osisaf``, ``nsidc``, ``piomas``, ``nextsim`` and ``gensim``. The
    extent is the area of the 25 km EASE-grid cells inside the combined
    volume mask with a (monthly mean) concentration above 0.15. OSI SAF
    and NSIDC CDR are monthly products; PIOMAS is regridded; the models'
    concentration is regridded and averaged per month before applying
    the threshold.

Source notebook: ``notebooks/paper/estimate_ice_extent.ipynb``. Uses
``volume_mask.nc`` (see ``fig05_volume.py``, built if it is missing).
Requires xesmf (an environment with xesmf). Runtime: about
30 minutes for the full period; ``--smoke`` uses six months.

Examples
--------
python paper/compute/figS05_extent.py --smoke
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
__all__ = ['main', 'extent_from_conc']


def extent_from_conc(
        conc: xr.DataArray, mask: xr.DataArray, monthly: bool = False
) -> xr.DataArray:
    r'''
    Total area of cells with a concentration above the threshold.

    Parameters
    ----------
    conc : xr.DataArray
        Concentration (0-1) with dims (time, yc, xc).
    mask : xr.DataArray
        Boolean valid mask.
    monthly : bool, optional, default = False
        Take the monthly mean of the concentration first.

    Returns
    -------
    xr.DataArray
        Extent in km2 per time step.
    '''
    conc = conc.where(mask)
    if monthly:
        conc = conc.resample(time='1ME').mean('time')
    area = (conc > clim.THRESHOLD).astype(float) * clim.CELL_AREA
    return area.sum(['yc', 'xc'])


def _model_extent(
        data: xr.DataArray, regridder, mask: xr.DataArray,
        years: List[int], start: Optional[str], end: Optional[str]
) -> pd.Series:
    r'''
    Year-wise monthly extent of a model.

    Parameters
    ----------
    data : xr.DataArray
        Unmasked concentration (time, y, x).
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
        Extent in km2.
    '''
    parts = []
    for year in years:
        sub = clim.sel_period(
            data.sel(time=slice(f'{year}-01-01', f'{year}-12-31')),
            start, end)
        if sub.sizes['time'] == 0:
            continue
        main_logger.info('Extent of year %d', year)
        interp = regridder(sub.chunk({'time': 1, 'y': -1, 'x': -1}))
        parts.append(extent_from_conc(
            interp, mask, monthly=True).compute().to_series())
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(description='Fig. S5: extent.')
    add_path_args(parser, 'sim_dir', 'obs_dir', 'test_zarr', 'aux_path',
                  'out_dir')
    clim.add_period_args(parser)
    clim.add_mask_args(parser)
    args = parser.parse_args(argv)
    clim.setup_logging(args.verbose)
    if args.smoke and args.start is None:
        args.start, args.end = '2018-11-01', '2019-04-30'
    start, end = args.start, args.end
    ds_aux = load_aux(args.aux_path)
    mask = clim.resolve_mask(args, ds_aux)
    ds_osisaf = clim.open_osisaf_extent(args.obs_dir)
    out = {}

    osisaf = clim.sel_period(ds_osisaf['ice_conc'], start, end) / 100
    out['osisaf'] = extent_from_conc(osisaf, mask).compute().to_series()

    first = pd.Timestamp(start).year if start else 1994
    last = pd.Timestamp(end).year if end else 2024
    ds_nsidc = clim.open_nsidc(args.obs_dir, max(first, 1994),
                               min(last, 2024))
    ds_nsidc = clim.sel_period(ds_nsidc, start, end)
    if ds_nsidc.sizes['time'] > 0:
        reg = clim.build_regridder(clim.nsidc_aux(ds_nsidc), ds_osisaf)
        nsidc = reg(ds_nsidc)
        nsidc = nsidc.assign_coords(time=nsidc.indexes['time'].to_period(
            'M').to_timestamp('M'))
        out['nsidc'] = extent_from_conc(nsidc, mask).compute().to_series()

    ds_piomas = clim.open_piomas(args.obs_dir)
    piomas = clim.sel_period(ds_piomas, start, end)
    if piomas.sizes['time'] > 0:
        reg = clim.build_regridder(ds_piomas, ds_osisaf)
        out['piomas'] = extent_from_conc(
            reg(piomas)['area'], mask).compute().to_series()

    reg_model = clim.build_regridder(
        ds_aux.assign(mask=ds_aux['mask'].astype(bool)), ds_osisaf)
    years = list(range(max(first, 1995), last + 1))
    nextsim = clim.open_nextsim_cube(
        clim.train_dir_from(args.test_zarr), ['sic'])['sic']
    out['nextsim'] = _model_extent(
        unmask_dataarray(nextsim, ds_aux), reg_model, mask, years,
        start, end)
    gensim = clim.open_gensim(args.sim_dir, ['sic'])['sic']
    out['gensim'] = _model_extent(
        unmask_dataarray(gensim, ds_aux), reg_model, mask, years,
        start, end)

    df = pd.DataFrame(out)
    df.index.name = 'time'
    path = result_path(args.out_dir, f'fig_app_extent{args.suffix}.csv')
    df.to_csv(path)
    main_logger.info('Wrote %s', path)


if __name__ == '__main__':
    main()
