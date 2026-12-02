#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 5d: sea-ice volume transport through Fram Strait.

Intermediate written to ``--out-dir``:

``fig_03_volume_transport.csv``
    Monthly (month start) volume export through the Fram Strait gate
    from (79.9N, 14.9W) to (77.0N, 2.9E): columns ``gensim`` and
    ``nextsim`` (km3 per month, from the 12-hourly sit * sic * normal
    drift * segment length), ``obs`` (negated observed volume transport)
    and ``obs_std`` (its standard deviation).

Observation: ``--uls-csv``, the file ``Fram Strait Sea Ice Volume Flux -
ULS thickness + JPL ice drift - 1992-2014.csv`` (semicolon separated,
columns ``Date [year/month]``, ``Volume transport [km^3/day]``,
``Standard deviation volume transport``). It is the monthly Fram Strait
sea-ice volume flux 1992-2014 of the Norwegian Polar Institute, based on
upward-looking-sonar (ULS) ice draft of the Fram Strait Arctic Outflow
Observatory (raw ULS files, contact H. Sumata, NPI, are in
``<obs-dir>/ULS_ncfiles_incl_README``) multiplied with JPL ice drift.
The column is named per day, but its magnitudes (about 100-500) are the
monthly volume transport in km3 and are used without conversion, as in
the notebook. The origin (download page / DOI) of the CSV is not
recorded in the repository.

Source notebook: ``notebooks/paper/estimate_volume_transport.ipynb``.
Does not need xesmf. Runtime: about 30 min for 30 years (reads sit, sic,
siu, siv at 12 h; roughly 2 GB memory per year). ``--smoke``: one year.

Examples
--------
python paper/compute/fig05b_volume_transport.py --start 2016 --end 2016
'''

# System modules
import argparse
import logging
from pathlib import Path
from typing import List, Optional, Tuple

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
import _climate as clim
from _utils import load_aux, unmask_dataarray
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main', 'volume_transport', 'estimate_rotation_matrices',
           'rotate_wind_back']

EARTH_RADIUS = 6371e3  # m
GATE_START = (79.9, -14.9)
GATE_END = (77.0, 2.9)
ULS_NAME = ('Fram Strait Sea Ice Volume Flux - ULS thickness + JPL ice '
            'drift - 1992-2014.csv')


def estimate_rotation_matrices(
        ds_aux: xr.Dataset
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Sine and cosine of the angle between the model grid and east/north.

    Inspired by ``geo2ocean.F90`` of NEMO.

    Parameters
    ----------
    ds_aux : xr.Dataset
        Auxiliary dataset with ``x_coord``, ``y_coord``, ``longitude``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Sine and cosine of the rotation angle (512 x 512).
    '''
    mesh = np.stack(
        (ds_aux['x_coord'].values, ds_aux['y_coord'].values), axis=0)
    x_north, y_north = -mesh[0], -mesh[1]
    x_diff = mesh[0, 1:, :] - mesh[0, :-1, :]
    y_diff = mesh[1, 1:, :] - mesh[1, :-1, :]
    x_diff = np.concatenate((x_diff[..., [0], :], x_diff), axis=-2)
    y_diff = np.concatenate((y_diff[..., [0], :], y_diff), axis=-2)
    norm = np.sqrt((x_diff ** 2 + y_diff ** 2)
                   * (x_north ** 2 + y_north ** 2)).clip(min=1E-7)
    sin_rot = (x_north * y_diff - y_north * x_diff) / norm
    cos_rot = (x_north * x_diff + y_north * y_diff) / norm
    lon = ds_aux['longitude'].values
    lon_diff = (lon[..., 1:, :] - lon[..., :-1, :]) % 360
    lon_diff = np.concatenate((lon_diff[..., [0], :], lon_diff), axis=-2)
    lon_mask = lon_diff > 1E-8
    return np.where(lon_mask, sin_rot, 0.), np.where(lon_mask, cos_rot, 1.)


def rotate_wind_back(
        wind: Tuple[xr.DataArray, xr.DataArray],
        rot: Tuple[np.ndarray, np.ndarray],
) -> Tuple[xr.DataArray, xr.DataArray]:
    r'''
    Rotate drift from curvilinear x/y into east/north components.

    Parameters
    ----------
    wind : Tuple[xr.DataArray, xr.DataArray]
        Drift components (u, v) on the model grid.
    rot : Tuple[np.ndarray, np.ndarray]
        Sine and cosine of the rotation angle.

    Returns
    -------
    Tuple[xr.DataArray, xr.DataArray]
        Eastward and northward drift.
    '''
    sin_rot, cos_rot = rot
    u_east = wind[0] * cos_rot - wind[1] * sin_rot
    v_north = wind[1] * cos_rot + wind[0] * sin_rot
    return u_east, v_north


def haversine(
        lat1: xr.DataArray, lon1: xr.DataArray, lat2: xr.DataArray,
        lon2: xr.DataArray
) -> xr.DataArray:
    r'''
    Great-circle distance in meters.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : xr.DataArray
        Coordinates of the two points in degrees.

    Returns
    -------
    xr.DataArray
        Distance in m.
    '''
    lat1, lon1, lat2, lon2 = (np.deg2rad(v) for v in
                              (lat1, lon1, lat2, lon2))
    h_a = (np.sin((lat2 - lat1) / 2.0) ** 2
           + np.cos(lat1) * np.cos(lat2)
           * np.sin((lon2 - lon1) / 2.0) ** 2)
    return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(h_a))


def volume_transport(
        sit: xr.DataArray, sic: xr.DataArray, u: xr.DataArray,
        v: xr.DataArray, lat: xr.DataArray, lon: xr.DataArray,
        start: Tuple[float, float], end: Tuple[float, float],
        npts: int = 200
) -> xr.DataArray:
    r'''
    Sea-ice volume transport through a transect on the model grid.

    Parameters
    ----------
    sit : xr.DataArray
        Thickness (m).
    sic : xr.DataArray
        Concentration (0-1).
    u, v : xr.DataArray
        Eastward and northward drift (m/s).
    lat, lon : xr.DataArray
        Curvilinear coordinates in degrees (y, x).
    start, end : Tuple[float, float]
        (lat, lon) of the transect end points.
    npts : int, optional, default = 200
        Number of sampling points before removing duplicates.

    Returns
    -------
    xr.DataArray
        Transport in m3/s through the left-hand normal of the transect.
    '''
    lats = np.linspace(start[0], end[0], npts)
    lons = np.linspace(start[1], end[1], npts)
    lat2d, lon2d = lat.values, lon.values
    iy = np.empty(npts, dtype=int)
    ix = np.empty(npts, dtype=int)
    for i in range(npts):
        dist2 = (lat2d - lats[i]) ** 2 + (lon2d - lons[i]) ** 2
        iy[i], ix[i] = np.unravel_index(np.argmin(dist2), dist2.shape)
    pts = np.unique(np.stack([iy, ix], axis=1), axis=0)
    gate = dict(y=xr.DataArray(pts[:, 0], dims='gate'),
                x=xr.DataArray(pts[:, 1], dims='gate'))
    sit_g, sic_g = sit.isel(**gate), sic.isel(**gate)
    u_g, v_g = u.isel(**gate), v.isel(**gate)
    lat_g, lon_g = lat.isel(**gate), lon.isel(**gate)

    seg = haversine(lat_g[:-1], lon_g[:-1], lat_g[1:], lon_g[1:])
    dlat = np.deg2rad(lat_g[1:] - lat_g[:-1])
    dlon = np.deg2rad(lon_g[1:] - lon_g[:-1])
    mean_lat = np.deg2rad(0.5 * (lat_g[1:] + lat_g[:-1]))
    t_x, t_y = dlon * np.cos(mean_lat), dlat
    norm = np.sqrt(t_x ** 2 + t_y ** 2)
    t_x, t_y = t_x / norm, t_y / norm
    n_x, n_y = -t_y, t_x

    def mid(arr: xr.DataArray) -> xr.DataArray:
        return 0.5 * (arr[..., :-1] + arr[..., 1:])

    u_norm = mid(u_g) * n_x + mid(v_g) * n_y
    flux = mid(sit_g) * mid(sic_g) * u_norm * seg
    transport = flux.sum(dim='gate')
    transport.attrs['units'] = 'm^3 s^-1'
    return transport


def _model_transport(
        data: xr.Dataset, ds_aux: xr.Dataset, rot: tuple,
        years: List[int], start: Optional[str], end: Optional[str]
) -> pd.Series:
    r'''
    Monthly transport of a model, estimated year by year.

    Parameters
    ----------
    data : xr.Dataset
        Masked model data with sit, sic, siu, siv.
    ds_aux : xr.Dataset
        Auxiliary dataset.
    rot : tuple
        Rotation arrays.
    years : List[int]
        Years to process.
    start, end : str, optional
        Period limits.

    Returns
    -------
    pd.Series
        Transport in km3 per month (month start index).
    '''
    parts = []
    for year in years:
        sub = clim.sel_period(
            data.sel(time=slice(f'{year}-01-01', f'{year}-12-31')),
            start, end)
        if sub.sizes['time'] == 0:
            continue
        main_logger.info('Transport of year %d', year)
        sub = unmask_dataarray(sub, ds_aux)
        sub['siu'], sub['siv'] = rotate_wind_back(
            (sub['siu'], sub['siv']), rot)
        trans = volume_transport(
            sub['sit'], sub['sic'], sub['siu'], sub['siv'],
            ds_aux['latitude'], ds_aux['longitude'], GATE_START, GATE_END
        ).compute()
        parts.append((trans * 12 * 3600 / 10 ** 9).resample(
            time='1MS').sum().to_pandas())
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
        description='Fig. 5d: Fram Strait volume transport.')
    add_path_args(parser, 'sim_dir', 'obs_dir', 'test_zarr', 'aux_path',
                  'out_dir')
    parser.add_argument('--uls-csv', type=Path, default=None,
                        help='Observed Fram Strait volume flux CSV. '
                             'Default: <obs-dir>/' + ULS_NAME)
    parser.add_argument('--start', default=None,
                        help='First date, default 1995-01-01.')
    parser.add_argument('--end', default=None,
                        help='Last date, default 2024-12-31.')
    parser.add_argument('--smoke', action='store_true',
                        help='Only the year 2016.')
    parser.add_argument('--suffix', default='',
                        help='Suffix of the output name (tests).')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args(argv)
    clim.setup_logging(args.verbose)
    if args.smoke and args.start is None:
        args.start, args.end = '2016-01-01', '2016-12-31'
    first = pd.Timestamp(args.start).year if args.start else 1995
    last = pd.Timestamp(args.end).year if args.end else 2024
    years = list(range(first, last + 1))

    ds_aux = load_aux(args.aux_path)
    rot = estimate_rotation_matrices(ds_aux)
    nextsim = clim.open_nextsim_cube(
        clim.train_dir_from(args.test_zarr), ['sit', 'sic', 'siu', 'siv'])
    gensim = clim.open_gensim(
        args.sim_dir, ['sit', 'sic', 'siu', 'siv'])
    res_nextsim = _model_transport(
        nextsim, ds_aux, rot, years, args.start, args.end)
    res_gensim = _model_transport(
        gensim, ds_aux, rot, years, args.start, args.end)

    uls = args.uls_csv or args.obs_dir / ULS_NAME
    obs = pd.read_csv(uls, sep=';', index_col='Date [year/month]')
    obs = obs.dropna()
    obs.index = pd.to_datetime(obs.index, format='%Y/%m')
    index = res_nextsim.index.union(res_gensim.index)
    obs = obs.reindex(index)
    df = pd.DataFrame({
        'gensim': res_gensim, 'nextsim': res_nextsim,
        'obs': -obs['Volume transport [km^3/day]'],
        'obs_std': obs['Standard deviation volume transport'],
    })
    df.index.name = 'time'
    path = result_path(
        args.out_dir, f'fig_03_volume_transport{args.suffix}.csv')
    df.to_csv(path)
    main_logger.info('Wrote %s', path)


if __name__ == '__main__':
    main()
