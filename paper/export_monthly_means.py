#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Export monthly means of the 30-year GenSIM and deterministic runs.

Writes ``gensim.nc`` and ``deterministic.nc`` on the 512x512 CREG025
sub-grid (NaN over land) and packs them into ``monthly_means.tar.gz``
for the Zenodo deposit. GenSIM comes from ``gensim_sim.zarr`` until 2014
and from ``gensim_sim_extend.zarr`` from 2015 on, as in the paper
notebooks.
'''

# System modules
import argparse
import logging
import os
import tarfile
from pathlib import Path
from typing import Tuple

# External modules
import numpy as np
import pandas as pd
import xarray as xr
from distributed import Client, LocalCluster

main_logger = logging.getLogger(__name__)
__all__ = ['main']

REPO = Path(__file__).resolve().parents[1]
# Same data layout as compute/paths.py (GENSIM_PAPER_DATA, see README)
DATA = Path(os.environ.get('GENSIM_PAPER_DATA', REPO / 'paper/data'))
SIM_DIR = DATA / 'simulations'
DET_PATH = SIM_DIR / 'deterministic_paperenv.zarr'
AUX_PATH = REPO / 'data' / 'auxiliary' / 'ds_auxiliary.nc'
VARS = ['sic', 'sid', 'sit', 'siu', 'siv', 'snt']
TIME_UNITS = 'days since 1995-01-01'

VAR_ATTRS = {
    'sic': {'standard_name': 'sea_ice_area_fraction',
            'long_name': 'sea-ice concentration', 'units': '1'},
    'sid': {'long_name': 'sea-ice damage', 'units': '1'},
    'sit': {'standard_name': 'sea_ice_thickness',
            'long_name': 'sea-ice thickness', 'units': 'm',
            'comment': 'Same definition as variable sit of the neXtSIM '
                       'CREG025 output used for training. Sea-ice volume '
                       'is sit * sic * cell_area, as in the article.'},
    'siu': {'long_name': 'sea-ice velocity along the model grid x '
                         'direction', 'units': 'm s-1'},
    'siv': {'long_name': 'sea-ice velocity along the model grid y '
                         'direction', 'units': 'm s-1'},
    'snt': {'long_name': 'snow thickness on sea ice', 'units': 'm'},
}
GLOBAL_ATTRS = {
    'gensim': {
        'title': 'GenSIM 30-year forced simulation, monthly means',
        'source': 'GenSIM generative sea-ice model, single realisation '
                  'forced by ERA5',
    },
    'deterministic': {
        'title': 'Deterministic baseline 30-year forced simulation, '
                 'monthly means',
        'source': 'Deterministic baseline of GenSIM, forced by ERA5',
    },
}
COMMON_ATTRS = {
    'Conventions': 'CF-1.8',
    'grid': '512x512 subset of the curvilinear CREG025 grid (~12 km)',
    'comment': 'Monthly means over all model output steps in each month. '
               'Values are NaN over land. Velocities are along the model '
               'grid axes, not eastward/northward.',
}


def _open_gensim() -> xr.Dataset:
    r'''
    Open the GenSIM run, joining the original and the extended store.

    Returns
    -------
    xr.Dataset
        GenSIM states from 1995 to 2024 on the flat ocean grid.
    '''
    first = xr.open_zarr(SIM_DIR / 'gensim_sim.zarr')[VARS]
    extend = xr.open_zarr(SIM_DIR / 'gensim_sim_extend.zarr')[VARS]
    return xr.concat([
        first.sel(time=slice(None, '2014-12-31')),
        extend.sel(time=slice('2015-01-01', None)),
    ], dim='time')


def _open_deterministic() -> xr.Dataset:
    r'''
    Open the deterministic baseline run.

    Returns
    -------
    xr.Dataset
        Deterministic states from 1995 to 2024 on the flat ocean grid.
    '''
    return xr.open_zarr(DET_PATH)[VARS]


def _monthly_mean(ds: xr.Dataset) -> Tuple[xr.Dataset, xr.DataArray]:
    r'''
    Average the states per calendar month with dask.

    Parameters
    ----------
    ds : xr.Dataset
        States with dims (time, ensemble, grid).

    Returns
    -------
    xr.Dataset
        Monthly means (time, grid) in float32, labelled by month start.
    xr.DataArray
        Number of states per month.

    Raises
    ------
    ValueError
        If the time axis is not strictly increasing.
    '''
    ds = ds.isel(ensemble=0, drop=True)
    times = ds.indexes['time']
    if not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError('Time axis is not strictly increasing')
    monthly = ds.resample(time='1MS').mean().astype('float32')
    counts = ds['time'].resample(time='1MS').count()
    return monthly.compute(), counts.compute()


def _to_2d(monthly: xr.Dataset, ds_aux: xr.Dataset) -> xr.Dataset:
    r'''
    Put the flat ocean points back on the 2D grid.

    The flat grid holds the ocean points (``mask > 0``) in row-major
    (y, x) order, as in ``runner.utils.unmask_dataarray``.

    Parameters
    ----------
    monthly : xr.Dataset
        Monthly means with dims (time, grid).
    ds_aux : xr.Dataset
        Auxiliary grid data with mask, latitude, longitude, cell_area.

    Returns
    -------
    xr.Dataset
        Monthly means with dims (time, y, x) and grid metadata.

    Raises
    ------
    ValueError
        If the number of ocean points does not match the grid size.
    '''
    mask = ds_aux['mask'].values.astype(bool)
    if mask.sum() != monthly.sizes['grid']:
        raise ValueError(
            f'Mask has {mask.sum()} ocean points, data has '
            f'{monthly.sizes["grid"]}'
        )
    out = xr.Dataset(coords={'time': monthly['time']})
    for name in VARS:
        field = np.full(
            (monthly.sizes['time'], *mask.shape), np.nan, dtype=np.float32
        )
        field[:, mask] = monthly[name].transpose('time', 'grid').values
        attrs = {**VAR_ATTRS[name], 'coordinates': 'latitude longitude',
                 'cell_methods': 'time: mean'}
        out[name] = (('time', 'y', 'x'), field, attrs)
    out = out.assign_coords(
        latitude=(
            ('y', 'x'), ds_aux['latitude'].values.astype(np.float32),
            {'standard_name': 'latitude', 'units': 'degrees_north'}
        ),
        longitude=(
            ('y', 'x'), ds_aux['longitude'].values.astype(np.float32),
            {'standard_name': 'longitude', 'units': 'degrees_east'}
        ),
    )
    out['cell_area'] = (
        ('y', 'x'), ds_aux['cell_area'].values.astype(np.float32),
        {'standard_name': 'cell_area', 'units': 'm2'}
    )
    out['mask'] = (
        ('y', 'x'), mask.astype(np.int8),
        {'long_name': 'ocean mask', 'flag_values': np.array([0, 1], 'i1'),
         'flag_meanings': 'land ocean'}
    )
    starts = out.indexes['time']
    ends = starts + pd.offsets.MonthBegin(1)
    out['time_bnds'] = (
        ('time', 'bnds'), np.stack([starts.values, ends.values], axis=1)
    )
    out['time'].attrs.update(
        {'bounds': 'time_bnds', 'long_name': 'start of month'}
    )
    return out


def _write(ds: xr.Dataset, path: Path) -> None:
    r'''
    Write the dataset as lossless zlib-compressed NetCDF4.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from ``_to_2d``.
    path : Path
        Output file.
    '''
    encoding = {
        name: {'zlib': True, 'complevel': 4, 'shuffle': True,
               'chunksizes': (1, *ds[name].shape[1:])}
        for name in VARS
    }
    for name in ['time', 'time_bnds']:
        encoding[name] = {'units': TIME_UNITS,
                          'calendar': 'proleptic_gregorian'}
    ds.to_netcdf(path, encoding=encoding)


def main(args: argparse.Namespace) -> None:
    r'''
    Export both runs and pack them into a tar.gz archive.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    '''
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cluster = LocalCluster(
        n_workers=args.workers, threads_per_worker=1,
        memory_limit=f'{args.memory_gb}GB'
    )
    client = Client(cluster)
    main_logger.info(f'Dask dashboard: {client.dashboard_link}')
    ds_aux = xr.open_dataset(AUX_PATH).load()

    openers = {'gensim': _open_gensim, 'deterministic': _open_deterministic}
    paths = []
    for name, opener in openers.items():
        ds = opener()
        if args.test:
            ds = ds.sel(time=slice('2014-11-01', '2015-02-28'))
        main_logger.info(f'{name}: {ds.sizes["time"]} time steps')
        monthly, counts = _monthly_mean(ds)
        main_logger.info(
            f'{name}: {monthly.sizes["time"]} months '
            f'({monthly.indexes["time"][0]:%Y-%m} to '
            f'{monthly.indexes["time"][-1]:%Y-%m}), '
            f'{int(counts.min())}-{int(counts.max())} steps per month'
        )
        out = _to_2d(monthly, ds_aux)
        out.attrs = {**GLOBAL_ATTRS[name], **COMMON_ATTRS}
        path = out_dir / f'{name}.nc'
        _write(out, path)
        main_logger.info(
            f'Wrote {path} ({path.stat().st_size / 1e9:.2f} GB)'
        )
        paths.append(path)

    client.close()
    cluster.close()

    tar_path = out_dir / 'monthly_means.tar.gz'
    with tarfile.open(tar_path, 'w:gz') as tar:
        for path in paths:
            tar.add(path, arcname=path.name)
    main_logger.info(
        f'Wrote {tar_path} ({tar_path.stat().st_size / 1e9:.2f} GB)'
    )


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s'
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out_dir', type=str,
        default=str(DATA / 'zenodo')
    )
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--memory_gb', type=int, default=8)
    parser.add_argument(
        '--test', action='store_true',
        help='Only process Nov 2014 to Feb 2015 into a test directory.'
    )
    main(parser.parse_args())
