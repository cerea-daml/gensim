#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Short-term forecast qualities of GenSIM (Figure 2).

Figure : Fig. 2 (MSE, spread-skill, power spectra, sea-ice cover accuracy
    of the 10-day forecasts in the test period).
Writes : ``fig_02_results.nc`` (variables mse_*, ens_var_gensim, acc_*,
    spectrum_*, reliab_gensim).
Source : ``notebooks/paper/estimate_short_term.ipynb``.
Inputs : ``<pred_dir>/gensim_patch_2_test_degree_days_tuned.zarr``,
    ``<pred_dir>/deterministic_test_degree_days.zarr``,
    ``<test_zarr>`` (neXtSIM truth), ``<aux_path>``.
Cost   : full run reads about 100 GB of forecasts with dask, a few
    hours and about 50 GB RAM. Use ``--max-steps`` for smoke tests.
'''

# System modules
import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

# External modules
import numpy as np
import scipy.stats as stats
import xarray as xr

# Internal modules
from _utils import load_aux, unmask_dataarray
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['estimate_spectrum', 'compute_short_term', 'main']

VARS = ['sit', 'sic', 'sid', 'siu', 'siv', 'snt']
GENSIM_NAME = 'gensim_patch_2_test_degree_days_tuned.zarr'
DET_NAME = 'deterministic_test_degree_days.zarr'
SPECTRUM_SLICES = (slice(315, 443), slice(180, 308))
NORM = 1 / 128 / 128
_YC, _XC = np.ogrid[np.s_[-64:64], np.s_[-64:64]]
RADIUS = np.sqrt(_YC ** 2 + _XC ** 2).round()
R_RANGE = np.arange(65)


def estimate_spectrum(field: np.ndarray) -> np.ndarray:
    r'''
    Radially averaged power spectrum of a 128 x 128 field.

    Parameters
    ----------
    field : np.ndarray
        Field with shape (128, 128).

    Returns
    -------
    np.ndarray
        Power spectral density in 64 radial bins.

    Examples
    --------
    >>> estimate_spectrum(np.zeros((128, 128))).shape
    (64,)
    '''
    psd = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2 * NORM
    return stats.binned_statistic(
        RADIUS.flatten(), psd.flatten(), bins=R_RANGE - 0.5
    ).statistic


def _spectrum(data: xr.DataArray, ds_aux: xr.Dataset) -> xr.DataArray:
    r'''
    Geometric mean over init_time of the spectra of the last lead time.

    Parameters
    ----------
    data : xr.DataArray
        Masked data with the dimensions init_time and grid.
    ds_aux : xr.Dataset
        Auxiliary dataset to restore the 2D grid.

    Returns
    -------
    xr.DataArray
        Spectrum with the new dimension ``freqs``.
    '''
    sub = unmask_dataarray(data.isel(lead_time=-1), ds_aux)
    sub = sub.isel(y=SPECTRUM_SLICES[0], x=SPECTRUM_SLICES[1])
    spec = xr.apply_ufunc(
        estimate_spectrum, sub, input_core_dims=[['y', 'x']],
        output_core_dims=[['freqs']], vectorize=True, dask='parallelized',
        output_dtypes=[np.float32],
        dask_gufunc_kwargs=dict(output_sizes={'freqs': 64})
    ).compute()
    return np.exp(np.log(spec).mean(['init_time']))


def compute_short_term(
        args: argparse.Namespace
) -> xr.Dataset:
    r'''
    Estimate all quantities of Figure 2.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with paths and ``max_steps``.

    Returns
    -------
    xr.Dataset
        Results dataset as stored in ``fig_02_results.nc``.
    '''
    ds_aux = load_aux(args.aux_path)
    regions = ds_aux['regions'].stack(grid=('y', 'x'))[
        ds_aux['mask'].stack(grid=('y', 'x')).values.astype(bool)
    ]
    ds_test = xr.open_zarr(args.test_zarr)['datacube']
    gen = xr.open_zarr(Path(args.pred_dir) / GENSIM_NAME)
    gen = gen.sortby('init_time')[VARS].to_array('var_names')
    det = xr.open_zarr(Path(args.pred_dir) / DET_NAME)
    det = det.sortby('init_time')[VARS].to_array('var_names')
    if args.max_steps:
        gen = gen.isel(init_time=slice(0, args.max_steps))
    det = det.sel(init_time=gen.init_time.values).squeeze('ensemble')
    truth = ds_test.sel(
        time=gen['init_time'] + gen['lead_time'], var_names=VARS
    )
    persist = ds_test.sel(time=gen['init_time'])
    ice_mask = truth.sel(var_names='sic') > 0.15

    # Sea-ice cover accuracy and reliability at 10 days
    true_cov = truth.sel(var_names='sic', lead_time='10d') > 0.15
    gen_member = gen.sel(var_names='sic', lead_time='10d') > 0.15
    gen_mean = gen.sel(var_names='sic', lead_time='10d').mean(
        'ensemble') > 0.15
    det_cov = det.sel(var_names='sic', lead_time='10d') > 0.15
    per_cov = persist.sel(var_names='sic') > 0.15
    acc = {
        'acc_gensim_mean': (gen_mean == true_cov).mean('grid'),
        'acc_gensim_member': (gen_member == true_cov).mean('grid'),
        'acc_det': (det_cov == true_cov).mean('grid'),
        'acc_persist': (per_cov == true_cov).mean('grid'),
    }
    acc = {k: v.compute() for k, v in acc.items()}
    n_cov = gen_member.sum('ensemble')
    reliab = xr.concat(
        [true_cov.where(n_cov == n).mean() for n in range(0, 17)],
        dim='ens_rank'
    ).compute()

    # Errors, ensemble variance
    sq_gen = (gen.mean('ensemble') - truth) ** 2
    sq_gen = sq_gen.assign_coords(regions=regions)
    sq_det = ((det - truth) ** 2).assign_coords(regions=regions)
    mse_gen_reg = sq_gen.where(ice_mask).sel(lead_time='10d')
    mse_gen_reg = mse_gen_reg.groupby('regions').mean('grid').compute()
    mse_det_reg = sq_det.where(ice_mask).sel(lead_time='10d')
    mse_det_reg = mse_det_reg.groupby('regions').mean('grid').compute()
    mse_gen = sq_gen.where(ice_mask).mean(['grid', 'init_time']).compute()
    mse_det = sq_det.where(ice_mask).mean(['grid', 'init_time']).compute()
    var = gen.where(ice_mask).var('ensemble')
    var = 17 / 16 * var.mean(['init_time', 'grid']).compute()

    results = xr.Dataset({
        'mse_det_regions': mse_det_reg.mean(['init_time']),
        'mse_gensim_mean_regions': mse_gen_reg.mean(['init_time']),
        'mse_gensim_mean': mse_gen,
        'mse_det': mse_det,
        'ens_var_gensim': var,
        'acc_gensim_mean': acc['acc_gensim_mean'],
        'acc_gensim_member': acc['acc_gensim_member'],
        'acc_det': acc['acc_det'],
        'acc_persist': acc['acc_persist'],
        'spectrum_det': _spectrum(det, ds_aux),
        'spectrum_nextsim': _spectrum(truth, ds_aux),
        'spectrum_gensim_member': _spectrum(gen, ds_aux),
        'spectrum_gensim_mean': _spectrum(gen.mean('ensemble'), ds_aux),
        'reliab_gensim': reliab,
    })
    return results


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_path_args(
        parser, 'pred_dir', 'test_zarr', 'aux_path', 'out_dir'
    )
    parser.add_argument(
        '--max-steps', type=int, default=0,
        help='Only use the first N initial times (0: all, for smoke '
             'tests).'
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    results = compute_short_term(args)
    out = result_path(args.out_dir, 'fig_02_results.nc')
    results.to_netcdf(out)
    main_logger.info('Wrote %s', out)


if __name__ == '__main__':
    main(sys.argv[1:])
