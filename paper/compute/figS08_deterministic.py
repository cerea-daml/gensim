#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S8: GenSIM versus deterministic model (volume, deformation).

Computes on the native model mesh, for the 30-year GenSIM simulation and
the 30-year deterministic simulation (paper-environment rerun):

* the monthly sea-ice volume, and
* the deformation rates for the Fig. 3 snapshot (2024-02-13 03:00 UTC).

Intermediates written to ``--out-dir``:

* ``fig_app_deterministic_volume.csv`` (monthly volume, km^3)
* ``fig_app_deterministic_deform.nc`` (snapshot deformation, 1/day)

Source: ``notebooks/paper/estimate_deterministic_comparison.py``
(revision_analyses version).

Runtime: a few minutes, ~10 GB memory (one year of both simulations is
loaded at a time). Needs ``--sim-dir`` (gensim_sim*.zarr),
``--det-path`` and ``--aux-path``.

Usage: ``python paper/compute/figS08_deterministic.py [--smoke]``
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
__all__ = ['main']


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Compute and store the snapshot deformation and volume series.

    Parameters
    ----------
    argv : List[str], optional
        Command line arguments, defaults to ``sys.argv[1:]``.

    Examples
    --------
    >>> main(['--smoke', '--out-dir', '/tmp/out'])  # doctest: +SKIP
    '''
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
    )
    add_path_args(parser, 'sim_dir', 'aux_path', 'out_dir')
    parser.add_argument(
        '--det-path', type=Path, default=None,
        help='Deterministic zarr. Default: <sim-dir>/'
             'deterministic_paperenv.zarr'
    )
    parser.add_argument('--start', default=None,
                        help='First date of the volume series.')
    parser.add_argument('--end', default=None,
                        help='Last date of the volume series.')
    parser.add_argument('--smoke', action='store_true',
                        help='Only 1995-01 to 1995-03 for the volume.')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.smoke:
        args.start, args.end = '1995-01-01', '1995-03-31'
    det_path = args.det_path or args.sim_dir / 'deterministic_paperenv.zarr'

    ds_aux = xr.open_dataset(args.aux_path)
    ds_aux_stacked = ds_aux.stack(grid=['y', 'x'])
    ds_aux_stacked = ds_aux_stacked.isel(
        grid=ds_aux_stacked['mask'].astype(bool).values
    )
    cell_area = xr.DataArray(
        ds_aux_stacked['cell_area'].values, dims='grid'
    )
    models = {
        'gensim': eul.open_gensim(args.sim_dir),
        'deterministic': eul.open_deterministic(det_path),
    }

    snapshots = [eul.estimate_snapshot(ds, ds_aux) for ds in models.values()]
    deform = xr.concat(
        snapshots, dim=pd.Index(list(models.keys()), name='model')
    )
    deform.attrs['time'] = str(eul.SNAPSHOT)
    deform.to_netcdf(
        result_path(args.out_dir, 'fig_app_deterministic_deform.nc')
    )
    main_logger.info('Stored snapshot deformation')

    volume = pd.DataFrame({
        name: eul.estimate_volume(ds, cell_area, args.start, args.end)
        for name, ds in models.items()
    })
    volume.index.name = 'time'
    volume.to_csv(
        result_path(args.out_dir, 'fig_app_deterministic_volume.csv')
    )
    main_logger.info('Stored volume series')


if __name__ == '__main__':
    main()
