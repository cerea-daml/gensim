#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Spatio-temporal scaling of deformation moments (Fig. 4 e-f, Fig. S13).

Figure : Fig. 4 d-f (deformation histogram, moments vs spatial and
    temporal scale) and Fig. S13 (coarse 96 km simulation).
Writes : ``fig_04_gensim_scaling.nc``, ``fig_04_nextsim_scaling.nc``,
    ``fig_04_coarse_scaling.nc`` (moments of divergence, convergence,
    shear and total deformation, dims time_scale x spatial_scale x
    moments) and ``fig_05_hist_data.csv`` (density of the total
    deformation at 12 h, 12 km).
Source : ``notebooks/paper/estimate_scaling.ipynb``.
Inputs : ``<test_zarr>`` and the ``validation.zarr`` next to it (neXtSIM),
    ``<sim_dir>/gensim_sim_extend.zarr``,
    ``<sim_dir>/gensim_sim_extend_96km.zarr``, ``<aux_path>``.
Cost   : the 4-month period (245 snapshots) fits in about 10 GB RAM and
    takes some minutes per dataset. ``--start/--end`` shorten the period;
    time scales longer than the period are dropped then.

Note
----
The notebook passes the x positions as ``y_coord`` to ``estimate_grads``
in ``get_advected_area_grad``. This is kept to reproduce the published
intermediate files (see ``estimate_grads_scaling``).
'''

# System modules
import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
from _advection import Advection
from _utils import load_aux, unmask_dataarray
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['get_advected_area_grad', 'get_time_spatial_moments', 'main']

BASE_AREA = 150_000_000
TIME_SCALES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
SPATIAL_SCALES = [1, 2, 4, 8, 16, 32]
MOMENTS = np.linspace(0.2, 3.6, 18)
XY_CORNER = (212, 347)
HIST_BINS = np.logspace(-3, 0.2, base=10, num=51)

_MESH = np.stack(
    np.meshgrid(np.arange(65), np.arange(65), indexing='xy'), axis=0)
IDX_RECT = np.stack((
    _MESH[:, 1:, 1:], _MESH[:, :-1, 1:], _MESH[:, :-1, :-1],
    _MESH[:, 1:, :-1],
), axis=-1).reshape(2, 64, 64, 4)


def estimate_area(x_coord: np.ndarray, y_coord: np.ndarray) -> np.ndarray:
    r'''
    Area of quadrilaterals with the shoelace formula.

    Parameters
    ----------
    x_coord, y_coord : np.ndarray
        Vertex coordinates with the vertices in the last dimension.

    Returns
    -------
    np.ndarray
        Areas without the vertex dimension.
    '''
    return 0.5 * (
        x_coord * np.roll(y_coord, -1, axis=-1)
        - np.roll(x_coord, -1, axis=-1) * y_coord
    ).sum(axis=-1)


def estimate_grads_scaling(
        siu: np.ndarray, siv: np.ndarray, x_coord: np.ndarray,
        y_coord: np.ndarray, area: np.ndarray
) -> Dict[str, np.ndarray]:
    r'''
    Velocity gradients of quadrilaterals via Green's theorem.

    Parameters
    ----------
    siu, siv : np.ndarray
        Vertex velocities, vertices in the last dimension.
    x_coord, y_coord : np.ndarray
        Vertex positions.
    area : np.ndarray
        Quadrilateral areas.

    Returns
    -------
    Dict[str, np.ndarray]
        Gradients du_dx, du_dy, dv_dx and dv_dy.
    '''
    dx = np.roll(x_coord, -1, axis=-1) - x_coord
    dy = np.roll(y_coord, -1, axis=-1) - y_coord
    out = {}
    for name, vel in (('u', siu), ('v', siv)):
        mean = 0.5 * (np.roll(vel, -1, axis=-1) + vel)
        out[f'd{name}_dx'] = (mean * dy).sum(axis=-1) / area
        out[f'd{name}_dy'] = -(mean * dx).sum(axis=-1) / area
    return out


def estimate_deform(grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    r'''
    Deformation rates in 1/day from velocity gradients.

    Parameters
    ----------
    grads : Dict[str, np.ndarray]
        Output of ``estimate_grads_scaling``.

    Returns
    -------
    Dict[str, np.ndarray]
        divergence, convergence, shear and total deformation.
    '''
    div = grads['du_dx'] + grads['dv_dy']
    shear = ((grads['du_dx'] - grads['dv_dy']) ** 2
             + (grads['du_dy'] + grads['dv_dx']) ** 2) ** 0.5
    total = (div ** 2 + shear ** 2) ** 0.5
    return {
        'divergence': np.where(div > 0, div, 0.) * 86400,
        'convergence': np.where(div < 0, -div, 0.) * 86400,
        'shear': shear * 86400,
        'total': total * 86400
    }


def get_win_sum(to_average: np.ndarray, win_size: int = 1) -> np.ndarray:
    r'''
    Sum over non-overlapping spatial windows.

    Parameters
    ----------
    to_average : np.ndarray
        Array with the dimensions (..., ny, nx).
    win_size : int, optional, default = 1
        Window size in grid cells.

    Returns
    -------
    np.ndarray
        Window sums with shape (..., ny // win_size, nx // win_size).
    '''
    ny, nx = to_average.shape[-2:]
    prep = to_average.reshape(
        *to_average.shape[:-2], ny // win_size, win_size,
        nx // win_size, win_size
    )
    return prep.sum(axis=(-3, -1))


def invert_dict_list(
        list_of_dicts: List[Dict[str, np.ndarray]]
) -> Dict[str, list]:
    r'''
    Turn a list of dicts into a dict of lists.

    Parameters
    ----------
    list_of_dicts : List[Dict[str, np.ndarray]]
        Dicts with identical keys.

    Returns
    -------
    Dict[str, list]
        One list per key.
    '''
    return {n: [d[n] for d in list_of_dicts] for n in list_of_dicts[0]}


def estimate_moments(
        deformation: Dict[str, np.ndarray], mask: np.ndarray
) -> Dict[str, np.ndarray]:
    r'''
    Moments of the positive deformation rates inside a mask.

    Parameters
    ----------
    deformation : Dict[str, np.ndarray]
        Deformation rates.
    mask : np.ndarray
        Boolean mask of valid cells.

    Returns
    -------
    Dict[str, np.ndarray]
        Moments with the shape (n_moments,) per deformation type.
    '''
    values = {n: d[mask] for n, d in deformation.items()}
    values = {n: d[d > 0] for n, d in values.items()}
    out = [{n: (d ** q).mean() for n, d in values.items()}
           for q in MOMENTS]
    return {n: np.stack(v, axis=0)
            for n, v in invert_dict_list(out).items()}


def get_advected_area_grad(
        ds: xr.Dataset, advection: Advection, start_coords: np.ndarray,
        time_scales: List[int]
) -> Tuple[List[np.ndarray], List[Dict[str, np.ndarray]]]:
    r'''
    Advect a 65 x 65 point mesh and estimate areas and gradients.

    Parameters
    ----------
    ds : xr.Dataset
        Velocities siu / siv on the 2D grid with a time dimension.
    advection : Advection
        Advection object of the grid of ``ds``.
    start_coords : np.ndarray
        Start positions with shape (4225, 2).
    time_scales : List[int]
        Time scales in model steps (12 h).

    Returns
    -------
    Tuple[List[np.ndarray], List[Dict[str, np.ndarray]]]
        Areas and gradients for each time scale.
    '''
    traj = advection.advect_coordinates(start_coords, ds)
    traj = np.moveaxis(traj.reshape(-1, 65, 65, 2), 3, 1)
    areas, grads = [], []
    for scale in time_scales:
        vel = (traj[scale:] - traj[:-scale]) / (scale * 43_200)
        pos = traj[:-scale]
        px = pos[:, 0, IDX_RECT[0], IDX_RECT[1]]
        area = estimate_area(px, pos[:, 1, IDX_RECT[0], IDX_RECT[1]])
        grads.append(estimate_grads_scaling(
            vel[:, 0, IDX_RECT[0], IDX_RECT[1]],
            vel[:, 1, IDX_RECT[0], IDX_RECT[1]],
            px, px,  # as in the notebook: x is passed as y_coord, too
            area
        ))
        areas.append(area)
    return areas, grads


def get_time_spatial_moments(
        areas: List[np.ndarray], grads: List[Dict[str, np.ndarray]],
        spatial_scales: List[int] = SPATIAL_SCALES
) -> Dict[str, np.ndarray]:
    r'''
    Moments of the deformation at all time and spatial scales.

    Parameters
    ----------
    areas : List[np.ndarray]
        Areas per time scale.
    grads : List[Dict[str, np.ndarray]]
        Gradients per time scale.
    spatial_scales : List[int], optional
        Window sizes in grid cells.

    Returns
    -------
    Dict[str, np.ndarray]
        Moments with shape (time_scale, spatial_scale, moments).
    '''
    all_moments = []
    for area, grad in zip(areas, grads):
        prod = {n: area * g for n, g in grad.items()}
        per_scale = []
        for scale in spatial_scales:
            area_sum = get_win_sum(area, scale)
            mean = {n: get_win_sum(p, scale) / area_sum
                    for n, p in prod.items()}
            ratio = area_sum / BASE_AREA
            valid = (ratio > 0.5 * scale ** 2) & (ratio < 2 * scale ** 2)
            per_scale.append(estimate_moments(estimate_deform(mean), valid))
        per_scale = invert_dict_list(per_scale)
        all_moments.append({n: np.stack(v, axis=0)
                            for n, v in per_scale.items()})
    all_moments = invert_dict_list(all_moments)
    return {n: np.stack(v, axis=0) for n, v in all_moments.items()}


def _to_dataset(
        moments: Dict[str, np.ndarray], time_scales: List[int]
) -> xr.Dataset:
    r'''
    Wrap the moments into a dataset with the scale coordinates.

    Parameters
    ----------
    moments : Dict[str, np.ndarray]
        Output of ``get_time_spatial_moments``.
    time_scales : List[int]
        Time scales in model steps (12 h).

    Returns
    -------
    xr.Dataset
        Dataset as stored in ``fig_04_*_scaling.nc``.
    '''
    dims = ('time_scale', 'spatial_scale', 'moments')
    return xr.Dataset(
        data_vars={n: (dims, v) for n, v in moments.items()},
        coords={
            'time_scale': pd.to_timedelta(
                np.array(time_scales) * 0.5, unit='d'),
            'spatial_scale': np.array(SPATIAL_SCALES) * np.sqrt(BASE_AREA),
            'moments': MOMENTS
        }
    )


def _load(
        ds: xr.Dataset, ds_aux: xr.Dataset, dates: pd.DatetimeIndex
) -> xr.Dataset:
    r'''
    Mask by sea-ice cover, select dates and unmask to the 2D grid.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with sic, siu and siv on the masked grid.
    ds_aux : xr.Dataset
        Auxiliary dataset of the grid of ``ds``.
    dates : pd.DatetimeIndex
        Times to select.

    Returns
    -------
    xr.Dataset
        Loaded velocities with NaN outside the sea-ice cover.
    '''
    ds = ds.where(ds['sic'] > 0.15)[['siu', 'siv']].sel(time=dates)
    return unmask_dataarray(ds, ds_aux).compute()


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
        parser, 'sim_dir', 'test_zarr', 'aux_path', 'out_dir'
    )
    parser.add_argument('--start', default='2017-12-01 03:00')
    parser.add_argument('--end', default='2018-03-31 15:00')
    parser.add_argument(
        '--skip-coarse', action='store_true',
        help='Do not process the 96 km simulation (Fig. S13).'
    )
    parser.add_argument(
        '--suffix', default='',
        help='Suffix for the output names, e.g. _test.'
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    dates = pd.date_range(args.start, args.end, freq='12h')
    time_scales = [t for t in TIME_SCALES if t < len(dates)]
    if len(time_scales) < len(TIME_SCALES):
        main_logger.warning('Period too short, time scales: %s',
                            time_scales)
    out_dir = args.out_dir

    ds_aux = load_aux(args.aux_path)
    aux_coarse = ds_aux.coarsen(x=8, y=8).mean()
    aux_coarse['mask'] = (aux_coarse['mask'] == 1).astype(float)
    start_idx = np.stack(np.meshgrid(
        np.arange(65), np.arange(65), indexing='xy'), axis=-1) + 0.5
    start_idx += np.array(XY_CORNER)[None, None, :]
    start_idx = start_idx.reshape(-1, 2).astype(int)
    start_coords = np.stack((
        ds_aux['x_coord'].values[start_idx[:, 1], start_idx[:, 0]],
        ds_aux['y_coord'].values[start_idx[:, 1], start_idx[:, 0]],
    ), axis=1)

    def run(ds: xr.Dataset, aux: xr.Dataset, name: str) -> tuple:
        adv = Advection(
            aux['x_coord'].values, aux['y_coord'].values,
            delta_t=3600., delta_t_model=3600 * 12.,
            avg_win_model=3600 * 6.
        )
        # The coarse run uses the same physical start positions.
        areas, grads = get_advected_area_grad(
            ds, adv, start_coords, time_scales
        )
        moments = get_time_spatial_moments(areas, grads)
        res = _to_dataset(moments, time_scales)
        path = result_path(out_dir, f'fig_04_{name}_scaling{args.suffix}.nc')
        # Hourly units, as in the published files (and readable again).
        res.to_netcdf(path, encoding={
            'time_scale': {'units': 'hours', 'dtype': 'int64'}})
        main_logger.info('Wrote %s', path)
        return areas, grads

    val_zarr = Path(args.test_zarr).parent / 'validation.zarr'
    ds_nx = xr.open_mfdataset(
        [val_zarr, args.test_zarr], engine='zarr'
    )['datacube'].to_dataset('var_names')
    ds_gen = xr.open_zarr(Path(args.sim_dir) / 'gensim_sim_extend.zarr')
    ds_gen = ds_gen.squeeze('ensemble', drop=True)
    area_gen, grad_gen = run(_load(ds_gen, ds_aux, dates), ds_aux, 'gensim')
    area_nx, grad_nx = run(_load(ds_nx, ds_aux, dates), ds_aux, 'nextsim')
    if not args.skip_coarse:
        ds_co = xr.open_zarr(
            Path(args.sim_dir) / 'gensim_sim_extend_96km.zarr')
        ds_co = ds_co.squeeze('ensemble', drop=True)
        run(_load(ds_co, aux_coarse, dates), aux_coarse, 'coarse')

    hist = {}
    for name, area, grad in (
            ('nextsim', area_nx, grad_nx), ('gensim', area_gen, grad_gen)
    ):
        ratio = area[0] / BASE_AREA
        valid = (ratio > 0.5) & (ratio < 2)
        total = estimate_deform(grad[0])['total'][valid]
        hist[name] = np.histogram(
            total.flatten(), bins=HIST_BINS, density=True)[0]
    frame = pd.DataFrame(
        hist, index=(HIST_BINS[1:] + HIST_BINS[:-1]) / 2)
    frame.to_csv(
        result_path(out_dir, f'fig_05_hist_data{args.suffix}.csv'),
        index_label='rate'
    )


if __name__ == '__main__':
    main(sys.argv[1:])
