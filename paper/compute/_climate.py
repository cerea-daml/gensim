#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Loaders shared by the long-term climate analyses of the paper.

The module bundles everything that is needed by ``fig05_volume.py``,
``fig05b_volume_transport.py``, ``figS05_extent.py``,
``figS06_area_thickness.py`` and ``figS08_coarse.py``:

* GenSIM simulation and neXtSIM (train/validation/test zarr) loaders,
* neXtSIM-F Moorings reader,
* observation products on their native grids: PIOMAS, CS2SMOS, ICESat-2,
  OSI SAF (SSMIS and 25 km extent file), NSIDC CDR monthly,
* xESMF bilinear regridders (xesmf is imported lazily, because it is not
  available in every environment),
* the combined 25 km EASE-grid mask (``volume_mask.nc``) that defines
  the area of the volume, extent and area estimates.

Observation file names are sub-paths of the observation directory
``--obs-dir`` (see ``paths.py``):

``piomas_1979-2023.nc``
    PIOMAS monthly thickness and area on its 120 x 360 grid.
``cs2smos_awi/merged_YYYY.nc``
    AWI CS2SMOS L4 sea-ice thickness, per-year merged daily files.
``osisaf_ssmis_cs2smos.zarr``
    Daily OSI SAF SSMIS concentration on the CS2SMOS grid.
``extent_osisaf.nc``
    Monthly OSI SAF concentration CDR on the 25 km EASE grid.
``icesat2/IS2SITMOGR4_01_YYYYMM_006_003.nc``
    ICESat-2 monthly gridded thickness (NSIDC IS2SITMOGR4 v3).
``nsidc_conc_cdr/sic_psn25_YYYYMM*.nc``
    NSIDC CDR monthly sea-ice concentration (25 km polar stereographic).
``oceanmask_nh_ease_125.nc``
    Ocean mask on the EASE-Grid 12.5 km (found in the repository at
    ``data/auxiliary``, copy it to the observation directory).
'''

# System modules
import argparse
import glob
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# External modules
import numpy as np
import pandas as pd
import xarray as xr

main_logger = logging.getLogger(__name__)
__all__ = [
    'setup_logging', 'require_xesmf', 'build_regridder', 'train_dir_from',
    'open_gensim', 'open_nextsim_cube', 'open_nextsim_moorings',
    'open_piomas', 'open_cs2smos', 'open_osisaf_ssmis',
    'open_osisaf_extent', 'open_icesat', 'open_nsidc', 'nsidc_aux',
    'build_volume_mask', 'load_volume_mask', 'add_mask_args',
    'resolve_mask', 'add_period_args', 'sel_period',
    'months_in_range', 'THRESHOLD', 'CELL_AREA', 'GENSIM_SWITCH'
]

THRESHOLD = 0.15
CELL_AREA = 25. ** 2  # km2, EASE-Grid 25 km
GENSIM_SWITCH = '2015-01-01 03:00'  # end of gensim_sim.zarr in the merge
OSISAF_SSMIS = 'osisaf_ssmis_cs2smos.zarr'
OSISAF_EXTENT = 'extent_osisaf.nc'
PIOMAS_FILE = 'piomas_1979-2023.nc'
EASE_OCEANMASK = 'oceanmask_nh_ease_125.nc'
ICESAT_PATTERN = 'icesat2/IS2SITMOGR4_01_{date:%Y%m}_006_003.nc'
NSIDC_PATTERN = 'nsidc_conc_cdr/sic_psn25_{year:04d}*'


def setup_logging(verbose: bool = False) -> None:
    r'''
    Configure the root logger of a compute script.

    Parameters
    ----------
    verbose : bool, optional, default = False
        Use the DEBUG level instead of INFO.
    '''
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        datefmt='%H:%M:%S'
    )


def require_xesmf():
    r'''
    Import xesmf lazily.

    Returns
    -------
    module
        The imported ``xesmf`` module.

    Raises
    ------
    ImportError
        If xesmf (and ESMF) is not installed in the current environment.
    '''
    try:
        import xesmf
    except ImportError as err:
        raise ImportError(
            'xesmf (with esmpy) is required for the bilinear regridding. '
            'Install it with `conda install -c conda-forge xesmf`.'
        ) from err
    return xesmf


def build_regridder(src: xr.Dataset, trg: xr.Dataset):
    r'''
    Build a bilinear xESMF regridder between two curvilinear grids.

    Parameters
    ----------
    src : xr.Dataset
        Source grid with ``lon``/``lat`` (or ``longitude``/``latitude``).
        A variable ``mask`` is interpreted as the valid-point mask.
    trg : xr.Dataset
        Target grid with the same coordinate conventions.

    Returns
    -------
    xesmf.Regridder
        Bilinear regridder.
    '''
    xesmf = require_xesmf()
    return xesmf.Regridder(src, trg, method='bilinear')


def train_dir_from(test_zarr: Path) -> Path:
    r'''
    Directory with the neXtSIM train/validation/test zarr stores.

    Parameters
    ----------
    test_zarr : Path
        Path of ``test.zarr`` (``--test-zarr``).

    Returns
    -------
    Path
        Parent directory of the test split, which holds the other splits.
    '''
    return Path(test_zarr).parent


def sel_period(
        data: xr.Dataset, start: Optional[str], end: Optional[str]
) -> xr.Dataset:
    r'''
    Select a time period, an open end stays open.

    Parameters
    ----------
    data : xr.Dataset
        Dataset or data array with a ``time`` coordinate.
    start : str, optional
        First time stamp (inclusive).
    end : str, optional
        Last time stamp (inclusive, whole day).

    Returns
    -------
    xr.Dataset
        Selected data.
    '''
    end = None if end is None else f'{end}'
    return data.sel(time=slice(start, end))


def months_in_range(
        start: Optional[str], end: Optional[str], default: Sequence[str]
) -> pd.DatetimeIndex:
    r'''
    Month-end index between ``start`` and ``end``.

    Parameters
    ----------
    start : str, optional
        First date, defaults to ``default[0]``.
    end : str, optional
        Last date, defaults to ``default[1]``.
    default : Sequence[str]
        Default start and end.

    Returns
    -------
    pd.DatetimeIndex
        Month-end time stamps.
    '''
    start = default[0] if start is None else start
    end = default[1] if end is None else end
    return pd.date_range(start, end, freq='1ME')


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------
def open_gensim(
        sim_dir: Path, variables: List[str], extended_only: bool = False,
        name: str = 'gensim_sim_extend.zarr'
) -> xr.Dataset:
    r'''
    Open the 30-year GenSIM simulation (masked grid, no ensemble dim).

    The first simulation file ``gensim_sim.zarr`` is used up to
    ``2015-01-01 03:00``, from then on the extended simulation.

    Parameters
    ----------
    sim_dir : Path
        Directory with the simulation zarr files.
    variables : List[str]
        Variables to keep.
    extended_only : bool, optional, default = False
        Only open ``name`` (used by the 96 km comparison).
    name : str, optional
        Name of the extended zarr store.

    Returns
    -------
    xr.Dataset
        Dataset with dimensions (time, grid).
    '''
    sim_dir = Path(sim_dir)
    extended = xr.open_zarr(sim_dir / name)[variables]
    if extended_only:
        return extended.squeeze('ensemble')
    first = xr.open_zarr(sim_dir / 'gensim_sim.zarr')[variables]
    data = xr.concat(
        (first.sel(time=slice(None, GENSIM_SWITCH)), extended), dim='time'
    )
    return data.squeeze('ensemble')


def open_nextsim_cube(
        train_dir: Path, variables: List[str], step: int = 2,
        splits: Sequence[str] = ('train', 'validation', 'test')
) -> xr.Dataset:
    r'''
    Open the neXtSIM-OPA training data (masked grid).

    Parameters
    ----------
    train_dir : Path
        Directory with ``train.zarr``, ``validation.zarr``, ``test.zarr``.
    variables : List[str]
        Variables of the ``datacube`` to keep.
    step : int, optional, default = 2
        Temporal sub-sampling, the 6-hourly data are reduced to 12 h.
    splits : Sequence[str], optional
        Splits to concatenate.

    Returns
    -------
    xr.Dataset
        Dataset with dimensions (time, grid), chunked per time step.
    '''
    paths = [str(Path(train_dir) / f'{s}.zarr') for s in splits]
    cube = xr.open_mfdataset(paths, engine='zarr')['datacube']
    cube = cube.chunk({'time': 1, 'var_names': 1, 'grid': -1})
    data = cube.to_dataset('var_names')[variables]
    return data.isel(time=slice(None, None, step))


def open_nextsim_moorings(
        nextsim_dir: Path, time_index: pd.DatetimeIndex,
        drop_variables: Optional[List[str]] = None
) -> xr.Dataset:
    r'''
    Open the neXtSIM-F Moorings files that cover a time index.

    Parameters
    ----------
    nextsim_dir : Path
        Directory with ``Moorings_YYYYmMM.nc``.
    time_index : pd.DatetimeIndex
        Times of interest, every year/month combination is opened.
    drop_variables : List[str], optional
        Variables to drop while opening.

    Returns
    -------
    xr.Dataset
        Concatenated Moorings on the model domain, cropped to the
        512 x 512 model window (``y[91:]``, ``x[8:-8]``).
    '''
    years = time_index.year.unique()
    months = time_index.month.unique()
    files = [
        str(Path(nextsim_dir) / f'Moorings_{y:d}m{m:02d}.nc')
        for y in years for m in months
    ]
    files = [f for f in files if Path(f).exists()]
    data = xr.open_mfdataset(
        files, engine='netcdf4', drop_variables=drop_variables,
        data_vars='minimal', coords='minimal', compat='override',
        chunks={'time': 31}
    )
    return data.isel(y=slice(91, None), x=slice(8, -8))


# ---------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------
def open_piomas(obs_dir: Path) -> xr.Dataset:
    r'''
    Open PIOMAS and unstack its grid into (time, j, i) with lon/lat.

    Parameters
    ----------
    obs_dir : Path
        Observation directory.

    Returns
    -------
    xr.Dataset
        Variables ``thickness`` (m) and ``area`` (fraction) with the
        coordinates ``lon`` and ``lat`` (renamed from x and y).
    '''
    grid = np.meshgrid(np.arange(360), np.arange(120))
    grid = pd.MultiIndex.from_arrays(
        (grid[1].flatten(), grid[0].flatten()), names=['j', 'i']
    )
    coords = xr.Coordinates.from_pandas_multiindex(grid, 'grid')
    data = xr.open_dataset(
        Path(obs_dir) / PIOMAS_FILE, chunks={'time': 1}
    ).astype(np.float32)
    data = data.assign_coords(coords).unstack('grid')
    return data.rename({'x': 'lon', 'y': 'lat'})


def open_cs2smos(obs_dir: Path) -> xr.Dataset:
    r'''
    Open the AWI CS2SMOS merged L4 thickness files.

    Parameters
    ----------
    obs_dir : Path
        Observation directory.

    Returns
    -------
    xr.Dataset
        Dataset on the 432 x 432 EASE grid (dims time, yc, xc).
    '''
    return xr.open_mfdataset(
        str(Path(obs_dir) / 'cs2smos_awi' / 'merged_*.nc'),
        engine='netcdf4'
    )


def open_osisaf_ssmis(obs_dir: Path) -> xr.Dataset:
    r'''
    Open the daily OSI SAF SSMIS concentration on the CS2SMOS grid.

    Parameters
    ----------
    obs_dir : Path
        Observation directory.

    Returns
    -------
    xr.Dataset
        Dataset with ``ice_conc`` in percent.
    '''
    return xr.open_zarr(Path(obs_dir) / OSISAF_SSMIS)


def open_osisaf_extent(obs_dir: Path) -> xr.Dataset:
    r'''
    Open the monthly OSI SAF CDR concentration on the 25 km EASE grid.

    Parameters
    ----------
    obs_dir : Path
        Observation directory.

    Returns
    -------
    xr.Dataset
        Dataset with ``ice_conc`` in percent and ``lon``/``lat``.
    '''
    return xr.open_dataset(Path(obs_dir) / OSISAF_EXTENT)


def open_icesat(
        obs_dir: Path, start: Optional[str] = None,
        end: Optional[str] = None
) -> Optional[xr.Dataset]:
    r'''
    Open the monthly ICESat-2 files between 2018-11 and 2025-05.

    Parameters
    ----------
    obs_dir : Path
        Observation directory.
    start : str, optional
        First month to read.
    end : str, optional
        Last month to read.

    Returns
    -------
    xr.Dataset or None
        Concatenated months with a ``time`` stamped at month end, or None
        if no file exists in the requested period.
    '''
    dates = pd.date_range('2018-11', '2025-05', freq='1ME')
    opened: Dict[pd.Timestamp, xr.Dataset] = {}
    first = _month_end(start) if start is not None else dates[0]
    last = _month_end(end) if end is not None else dates[-1]
    for date in dates:
        if date < first or date > last:
            continue
        path = Path(obs_dir) / ICESAT_PATTERN.format(date=date)
        try:
            opened[date] = xr.open_dataset(path)
        except FileNotFoundError:
            main_logger.debug('No ICESat-2 file %s', path)
    if not opened:
        return None
    data = xr.concat(list(opened.values()), dim='time')
    return data.assign_coords(time=list(opened.keys()))


def _month_end(date: str) -> pd.Timestamp:
    r'''
    Month-end time stamp of the month that contains ``date``.

    Parameters
    ----------
    date : str
        Any date string.

    Returns
    -------
    pd.Timestamp
        Last day of the month at 00:00.
    '''
    return pd.Timestamp(date).to_period('M').to_timestamp('M').normalize()


def icesat_aux(ds_icesat: xr.Dataset) -> xr.Dataset:
    r'''
    Grid description (lon/lat/mask) of the ICESat-2 product.

    Parameters
    ----------
    ds_icesat : xr.Dataset
        Output of :func:`open_icesat`.

    Returns
    -------
    xr.Dataset
        Dataset with longitude, latitude, and the valid-region mask.
    '''
    aux = ds_icesat.isel(time=0)[['longitude', 'latitude']]
    region = ds_icesat['region_mask'][0]
    aux['mask'] = np.logical_and(region > 0, region < 30)
    return aux


def open_nsidc(
        obs_dir: Path, start_year: int = 1994, end_year: int = 2024
) -> xr.DataArray:
    r'''
    Open the NSIDC CDR monthly concentration files.

    Parameters
    ----------
    obs_dir : Path
        Observation directory.
    start_year : int, optional, default = 1994
        First year.
    end_year : int, optional, default = 2024
        Last year.

    Returns
    -------
    xr.DataArray
        ``cdr_seaice_conc_monthly`` with dims (time, y, x).
    '''
    files: List[str] = []
    for year in range(start_year, end_year + 1):
        pattern = str(Path(obs_dir) / NSIDC_PATTERN.format(year=year))
        files += sorted(glob.glob(pattern))
    return xr.open_mfdataset(files, engine='netcdf4')[
        'cdr_seaice_conc_monthly'
    ]


def nsidc_aux(ds_nsidc: xr.DataArray) -> xr.Dataset:
    r'''
    Grid description of the NSIDC polar stereographic (EPSG:3411) grid.

    Parameters
    ----------
    ds_nsidc : xr.DataArray
        Output of :func:`open_nsidc`.

    Returns
    -------
    xr.Dataset
        Dataset with ``longitude``, ``latitude`` and ``mask``.
    '''
    import cartopy.crs as ccrs
    import pyproj
    proj = ccrs.Projection(pyproj.CRS('EPSG:3411'))
    grid_x, grid_y = np.meshgrid(
        ds_nsidc['x'], ds_nsidc['y'], indexing='xy'
    )
    coords = ccrs.PlateCarree().transform_points(proj, grid_x, grid_y)
    return xr.Dataset(
        {
            'longitude': (('y', 'x'), coords[..., 0]),
            'latitude': (('y', 'x'), coords[..., 1]),
            'mask': (('y', 'x'), ~np.isnan(ds_nsidc[0].values)),
        }, coords={'x': ds_nsidc['x'], 'y': ds_nsidc['y']}
    )


# ---------------------------------------------------------------------
# Mask
# ---------------------------------------------------------------------
def build_volume_mask(
        obs_dir: Path, ds_aux: xr.Dataset, ease_mask_path: Path
) -> xr.DataArray:
    r'''
    Build the combined 25 km EASE mask of the volume estimates.

    A cell is valid if it is fully (>= 0.999 after bilinear regridding)
    covered by the model domain, by PIOMAS (thickness < 100 m), by the
    EASE ocean mask (any time), and by the ICESat-2 region mask.

    Parameters
    ----------
    obs_dir : Path
        Observation directory.
    ds_aux : xr.Dataset
        Auxiliary dataset of the model grid.
    ease_mask_path : Path
        ``oceanmask_nh_ease_125.nc``.

    Returns
    -------
    xr.DataArray
        Boolean mask with dimensions (yc, xc) on the CS2SMOS grid.
    '''
    ds_cs2smos = open_cs2smos(obs_dir)
    trg = ds_cs2smos[['lon', 'lat', 'xc', 'yc']]
    if 'time' in trg['lon'].dims:
        trg = trg.isel(time=0, drop=True)
    grid = trg
    main_logger.info('Building the volume mask.')
    ds_icesat = open_icesat(obs_dir, '2018-11', '2018-11')
    aux_icesat = icesat_aux(ds_icesat)
    reg_icesat = build_regridder(aux_icesat, trg)
    icesat_mask = reg_icesat(aux_icesat['mask'].values)

    ds_piomas = open_piomas(obs_dir)
    reg_piomas = build_regridder(ds_piomas[['lon', 'lat']], trg)
    piomas_mask = ds_piomas['thickness'][0] < 100.
    piomas_mask = reg_piomas(piomas_mask.astype(float).values)

    ds_ease = xr.open_dataset(ease_mask_path)
    ds_ease = ds_ease.rename({'xc': 'xc_ease', 'yc': 'yc_ease'})
    reg_ease = build_regridder(ds_ease, trg)
    ease_mask = (ds_ease['oceanmask'] == 1).any('time')
    ease_mask = reg_ease(ease_mask.astype(float).values)

    reg_model = build_regridder(
        ds_aux.assign(mask=ds_aux['mask'].astype(bool)), trg
    )
    model_mask = reg_model(ds_aux['mask'].values)

    valid = np.ones(model_mask.shape, dtype=bool)
    for ratio in (ease_mask, piomas_mask, model_mask, icesat_mask):
        valid = valid * ~(ratio < 0.999)
    return xr.DataArray(
        valid, dims=['yc', 'xc'], coords=dict(grid.coords)
    )


def load_volume_mask(
        path: Path, obs_dir: Path, ds_aux: xr.Dataset,
        ease_mask_path: Path
) -> xr.DataArray:
    r'''
    Load the volume mask or build and save it, if the file is missing.

    Parameters
    ----------
    path : Path
        Location of ``volume_mask.nc``.
    obs_dir : Path
        Observation directory.
    ds_aux : xr.Dataset
        Auxiliary dataset of the model grid.
    ease_mask_path : Path
        ``oceanmask_nh_ease_125.nc``.

    Returns
    -------
    xr.DataArray
        Boolean mask (yc, xc).
    '''
    path = Path(path)
    if path.exists():
        main_logger.info('Loading volume mask %s', path)
        return xr.open_dataarray(path).load()
    mask = build_volume_mask(obs_dir, ds_aux, ease_mask_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mask.to_netcdf(path)
    main_logger.info('Saved volume mask to %s', path)
    return mask


def add_mask_args(parser: argparse.ArgumentParser) -> None:
    r'''
    Add ``--volume-mask`` and ``--ease-mask`` to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to extend.
    '''
    parser.add_argument(
        '--volume-mask', type=Path, default=None,
        help='volume_mask.nc, built and saved if missing. '
             'Default: <out-dir>/volume_mask.nc')
    parser.add_argument(
        '--ease-mask', type=Path, default=None,
        help='oceanmask_nh_ease_125.nc, only needed to build the mask. '
             'Default: <obs-dir>/oceanmask_nh_ease_125.nc')


def add_period_args(parser: argparse.ArgumentParser) -> None:
    r'''
    Add ``--start``, ``--end``, ``--smoke``, ``--suffix``, ``-v``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to extend.
    '''
    parser.add_argument('--start', default=None,
                        help='First date to process, e.g. 2018-11.')
    parser.add_argument('--end', default=None,
                        help='Last date to process, e.g. 2019-04-30.')
    parser.add_argument('--smoke', action='store_true',
                        help='Cheap test run (six months 2018-11 to '
                             '2019-04 if --start is not given).')
    parser.add_argument('--suffix', default='',
                        help='Suffix of the output names (for tests).')
    parser.add_argument('-v', '--verbose', action='store_true')


def resolve_mask(
        args: argparse.Namespace, ds_aux: xr.Dataset
) -> xr.DataArray:
    r'''
    Load or build the volume mask from the parsed arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Namespace with ``out_dir``, ``obs_dir``, ``volume_mask`` and
        ``ease_mask``.
    ds_aux : xr.Dataset
        Auxiliary dataset of the model grid.

    Returns
    -------
    xr.DataArray
        Boolean mask (yc, xc).
    '''
    path = args.volume_mask or Path(args.out_dir) / 'volume_mask.nc'
    ease = args.ease_mask or Path(args.obs_dir) / EASE_OCEANMASK
    return load_volume_mask(path, args.obs_dir, ds_aux, ease)
