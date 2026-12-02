#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S8: monthly neXtSIM sea-ice volume on the native mesh.

The revised Fig. S8a adds neXtSIM (1995-2018). The volume uses exactly
the estimator of the GenSIM and deterministic curves
(``_eulerian.estimate_volume``: concentration above 0.15, monthly means
of thickness and concentration, times the cell area) on the neXtSIM
training data (train, validation and test zarr).

Intermediate written to ``--out-dir``:

* ``volume_nextsim_native.csv`` (monthly volume, km^3)

Source: ``notebooks/paper/revision_analyses/est_volume_nextsim.py``.

Runtime: a few minutes. Usage:
``python paper/compute/figS08_nextsim_volume.py [--smoke]``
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
    Compute and store the monthly neXtSIM volume series.

    Parameters
    ----------
    argv : List[str], optional
        Command line arguments, defaults to ``sys.argv[1:]``.

    Examples
    --------
    >>> main(['--smoke', '--out-dir', '/tmp/out'])  # doctest: +SKIP
    '''
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_path_args(parser, 'test_zarr', 'aux_path', 'out_dir')
    parser.add_argument('--smoke', action='store_true',
                        help='Only 1995-01 to 1995-03.')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    train_dir: Path = args.test_zarr.parent
    start, end = ('1995-01-01', '1995-03-31') if args.smoke else (None, None)

    ds_aux = xr.open_dataset(args.aux_path).stack(grid=['y', 'x'])
    ds_aux = ds_aux.isel(grid=ds_aux['mask'].astype(bool).values)
    cell_area = xr.DataArray(ds_aux['cell_area'].values, dims='grid')
    parts = []
    for split in ('train', 'validation', 'test'):
        cube = xr.open_zarr(train_dir / f'{split}.zarr')['datacube']
        ds = xr.Dataset({
            var: cube.sel(var_names=var).reset_coords(drop=True)
            for var in ('sit', 'sic')
        })
        if start is not None and split != 'train':
            continue
        parts.append(eul.estimate_volume(ds, cell_area, start, end))
    volume = pd.concat(parts).rename('nextsim')
    volume.index.name = 'time'
    volume.to_csv(result_path(args.out_dir, 'volume_nextsim_native.csv'))
    main_logger.info('Stored neXtSIM volume series')


if __name__ == '__main__':
    main()
