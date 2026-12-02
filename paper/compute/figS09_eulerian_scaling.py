#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S9: Eulerian multifractal scaling of sea-ice deformation.

``--period 2024`` (default, used by Fig. S9): scaling following Finn et
al. (2024, JAMES, Fig. 10) for winter 2017-2018 in the central-Arctic
square of Fig. S1 for neXtSIM, GenSIM and the deterministic model.
Deformation at the grid scale (contour integral and 2024 finite
differences), block-averaged over c x c cells, c = 1, ..., 64, raw
moments q = 1, 2, 3 and beta(q) by least squares in log-log space.
Writes ``fig_app_eulerian2024_moments.csv`` and
``fig_app_eulerian2024_fits.csv``.

``--period winters``: contour-integral deformation on non-overlapping
n x n boxes (n = 1, ..., 32), winters 2017-2018 (incl. neXtSIM) and
2023-2024, moments and quadratic fit beta(q) = a q^2 + b q. Writes
``fig_app_eulerian_moments.csv`` and ``fig_app_eulerian_fits.csv``.

``--period both`` runs both.

Sources: ``notebooks/paper/estimate_eulerian_scaling_2024.py`` and
``estimate_eulerian_scaling.py``.

Runtime: ~1 h per variant (~240 12-hourly fields per model and
winter, one field at a time, < 5 GB memory).

Usage: ``python paper/compute/figS09_eulerian_scaling.py --smoke``
'''

# System modules
import argparse
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import pandas as pd
import xarray as xr

# Internal modules
import _eulerian as eul
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main', 'run_2024', 'run_winters']

TIME_RANGE_2024 = ('2017-12-01 03:00', '2018-03-31 15:00')
WINTERS = {
    '2017-2018': ('2017-12-01', '2018-03-31'),
    '2023-2024': ('2023-12-01', '2024-03-31'),
}


def _crop(iterator):
    r'''
    Crop drift fields to the Fig. S1 square.
    '''
    for siu, siv in iterator:
        yield siu[eul.REGION_SLICES], siv[eul.REGION_SLICES]


def run_2024(
        sources: dict, ds_aux: xr.Dataset, times: pd.DatetimeIndex,
        out_dir: Path,
) -> None:
    r'''
    Estimate and store the 2024-style scaling for all models.

    Parameters
    ----------
    sources : dict
        Maps ``nextsim``, ``gensim``, ``deterministic`` to their data.
    ds_aux : xr.Dataset
        Auxiliary dataset.
    times : pd.DatetimeIndex
        Fields to process.
    out_dir : Path
        Output directory.
    '''
    x_coord = ds_aux['x_coord'].values[eul.REGION_SLICES]
    y_coord = ds_aux['y_coord'].values[eul.REGION_SLICES]
    scales = eul.COARSENING * eul.BASE_DX / 1E3
    rows_mom, rows_fit = [], []
    for name in ('nextsim', 'gensim', 'deterministic'):
        main_logger.info('Processing %s', name)
        it = _crop(eul.iter_drift(sources[name], ds_aux, times))
        moments = eul.estimate_moments_2024(it, x_coord, y_coord, len(times))
        for method, mom in moments.items():
            for k, c in enumerate(eul.COARSENING):
                rows_mom.append({
                    'model': name, 'method': method, 'c': c,
                    'L_km': scales[k],
                    **{f'q{int(q)}': mom[k, j]
                       for j, q in enumerate(eul.MOMENTS_2024)}
                })
            fit = eul.fit_beta(scales, mom)
            for j, q in enumerate(eul.MOMENTS_2024):
                rows_fit.append({
                    'model': name, 'method': method, 'q': int(q),
                    'beta': fit['beta'][j], 'beta_min': fit['beta_min'][j],
                    'beta_max': fit['beta_max'][j],
                    'log_mean': fit['log_mean'][j],
                    'a': fit['a'], 'b': fit['b'],
                })
    pd.DataFrame(rows_mom).to_csv(
        result_path(out_dir, 'fig_app_eulerian2024_moments.csv'),
        index=False
    )
    df_fit = pd.DataFrame(rows_fit)
    df_fit.to_csv(
        result_path(out_dir, 'fig_app_eulerian2024_fits.csv'), index=False
    )
    print(df_fit.round(3).to_string())


def run_winters(
        sources: dict, ds_aux: xr.Dataset, out_dir: Path,
        smoke: bool = False,
) -> None:
    r'''
    Estimate and store the box-scaling moments and fits per winter.

    Parameters
    ----------
    sources : dict
        Maps ``nextsim``, ``gensim``, ``deterministic`` to their data.
    ds_aux : xr.Dataset
        Auxiliary dataset.
    out_dir : Path
        Output directory.
    smoke : bool, optional, default = False
        Only use the first four fields of each winter.
    '''
    region = eul.build_region(ds_aux)
    all_moments, fits = [], []
    for winter, (start, end) in WINTERS.items():
        times = pd.date_range(
            f'{start} 03:00', f'{end} 15:00', freq='12h'
        )
        if smoke:
            times = times[:4]
        names = ['gensim', 'deterministic']
        if winter == '2017-2018':
            names.append('nextsim')
        for name in names:
            main_logger.info('Processing %s %s', name, winter)
            it = eul.iter_drift(sources[name], ds_aux, times)
            moments = eul.estimate_moments(it, ds_aux, region, len(times))
            all_moments.append(
                moments.assign(model=name, winter=winter).reset_index()
            )
            fits.append({
                'model': name, 'winter': winter,
                **eul.fit_structure_function(moments)
            })
    pd.concat(all_moments).to_csv(
        result_path(out_dir, 'fig_app_eulerian_moments.csv'), index=False
    )
    df_fits = pd.DataFrame(fits)
    df_fits.to_csv(
        result_path(out_dir, 'fig_app_eulerian_fits.csv'), index=False
    )
    print(df_fits.round(3).to_string())


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Estimate and store the Eulerian scaling moments and fits.

    Parameters
    ----------
    argv : List[str], optional
        Command line arguments, defaults to ``sys.argv[1:]``.

    Examples
    --------
    >>> main(['--smoke', '--out-dir', '/tmp/out'])  # doctest: +SKIP
    '''
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_path_args(parser, 'sim_dir', 'test_zarr', 'aux_path', 'out_dir')
    parser.add_argument(
        '--det-path', type=Path, default=None,
        help='Deterministic zarr. Default: <sim-dir>/'
             'deterministic_paperenv.zarr'
    )
    parser.add_argument('--period', choices=['2024', 'winters', 'both'],
                        default='2024', help='Which variant to compute.')
    parser.add_argument('--start', default=None,
                        help='Start of the 2024 variant (12-hourly).')
    parser.add_argument('--end', default=None,
                        help='End of the 2024 variant (12-hourly).')
    parser.add_argument('--smoke', action='store_true',
                        help='Only four fields per model.')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    det_path = args.det_path or args.sim_dir / 'deterministic_paperenv.zarr'

    ds_aux = xr.open_dataset(args.aux_path)
    sources = {
        'nextsim': eul.open_nextsim(args.test_zarr),
        'gensim': eul.open_gensim(args.sim_dir),
        'deterministic': eul.open_deterministic(det_path),
    }
    if args.period in ('2024', 'both'):
        times = pd.date_range(
            args.start or TIME_RANGE_2024[0],
            args.end or TIME_RANGE_2024[1], freq='12h'
        )
        if args.smoke:
            times = times[:4]
        run_2024(sources, ds_aux, times, args.out_dir)
    if args.period in ('winters', 'both'):
        run_winters(sources, ds_aux, args.out_dir, args.smoke)


if __name__ == '__main__':
    main()
