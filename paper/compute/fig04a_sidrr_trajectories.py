#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Lagrangian SAR (SIDRR), neXtSIM and GenSIM drift trajectories (Fig. 4).

Figure : Fig. 4 a-c (total deformation on SAR triangles) and the
    deformation histograms of the supplement (via ``fig_04_obs_hist.pk``).
Writes : ``fig_04_sidrr.pk`` (observed triangles and start / end
    positions), ``fig_04_nextsim.pk`` and ``fig_04_gensim.pk`` (same
    triangles with the end positions advected with the simulated ice
    velocities), ``fig_04_obs_hist.pk`` (histograms of divergence,
    convergence, shear and total deformation).
Source : ``notebooks/paper/estimate_sidrr.ipynb``.
Inputs : ``<obs_dir>/SIDRR_v1.1/SIDRR_YYYYMMDD.nc``, ``<test_zarr>``
    (neXtSIM), ``<sim_dir>/gensim_sim_extend.zarr``, ``<aux_path>``,
    ``--central-arctic`` (GeoJSON of the central Arctic, by default
    ``central_arctic.json`` next to ``<aux_path>``).
Cost   : roughly 1 h and 30 GB RAM for Dec 2017 - Mar 2018 (SIDRR
    triangulation, 2 x 245 advection runs). Use ``--start/--end`` for
    smoke tests.
'''

# System modules
import argparse
import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# External modules
import cartopy.crs as ccrs
import numpy as np
import pandas as pd
import xarray as xr
from shapely import from_geojson
from shapely.geometry import Point
from tqdm import tqdm

# Internal modules
from _advection import Advection
from _utils import load_aux, unmask_dataarray
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = [
    'read_sidrr', 'advect_triangles', 'estimate_area', 'estimate_grads',
    'estimate_deform', 'main'
]

SRC_PROJ = ccrs.PlateCarree()
TRG_PROJ = ccrs.NorthPolarStereo()
AREA_LIMITS = [5000, 15000]
HIST_BINS = np.logspace(-3, 0.5, num=41)
HORIZON = pd.Timedelta('144h')


def read_sidrr(
        obs_path: str, timesteps: pd.DatetimeIndex, pad_days: int = 0
) -> Dict[pd.Timestamp, List[Dict[str, Any]]]:
    r'''
    Read the SIDRR triangulations and bin them to the 12-hourly steps.

    Parameters
    ----------
    obs_path : str
        Path pattern with a ``{date}`` format field, e.g.
        ``SIDRR_{date:%Y%m%d}.nc`` inside the SIDRR directory.
    timesteps : pd.DatetimeIndex
        12-hourly start times used for binning.
    pad_days : int, optional, default = 0
        Additional daily files read before and after the period. The
        published results use 0; use 1 to get complete edge bins, e.g.
        in short smoke tests.

    Returns
    -------
    Dict[pd.Timestamp, List[Dict[str, Any]]]
        For each time step a list of satellite pairs with the keys
        triangles, start_pos, end_pos, start_date, end_date and snr.
    '''
    all_data = {d: [] for d in timesteps}
    days = timesteps.round('1d').unique()
    pad = pd.Timedelta(days=pad_days)
    days = pd.date_range(days[0] - pad, days[-1] + pad, freq='1d')
    for date in tqdm(days):
        with xr.open_dataset(
                obs_path.format(date=date), decode_times=False
        ) as ds_obs:
            ref = pd.to_datetime(
                ds_obs.attrs['referenceTime'], format='%Y%m%d %H:%M:%S'
            )
            for sat_id in np.unique(ds_obs['idpair']):
                tri_idx = np.where(ds_obs['idpair'] == sat_id)[0]
                lo, hi = tri_idx[0], tri_idx[-1] + 1
                obs_mask = ds_obs['pts_idpair'] == sat_id
                start_date = ref + pd.to_timedelta(
                    ds_obs['start_time'].values[lo], unit='s')
                end_date = ref + pd.to_timedelta(
                    ds_obs['end_time'].values[lo], unit='s')
                triangles = np.stack([
                    ds_obs[f'ids{i}'][lo:hi].values for i in (1, 2, 3)
                ], axis=-1)
                pos = {
                    k: TRG_PROJ.transform_points(
                        SRC_PROJ, ds_obs[f'{k}_lon'][obs_mask].values,
                        ds_obs[f'{k}_lat'][obs_mask].values
                    )[:, :2] for k in ('start', 'end')
                }
                near = timesteps.get_indexer(
                    [start_date], method='nearest',
                    tolerance=pd.Timedelta('6h')
                )[0]
                if near > -1:
                    all_data[timesteps[near]].append({
                        'triangles': triangles,
                        'start_pos': pos['start'],
                        'end_pos': pos['end'],
                        'start_date': start_date,
                        'end_date': end_date,
                        'snr': ds_obs['s2n'][lo:hi].values ** 2
                    })
    return all_data


def advect_triangles(
        all_data: Dict[pd.Timestamp, List[Dict[str, Any]]],
        ds_sim: xr.Dataset, advection: Advection
) -> Dict[pd.Timestamp, List[Dict[str, Any]]]:
    r'''
    Advect the observed start positions with simulated ice velocities.

    Parameters
    ----------
    all_data : Dict[pd.Timestamp, List[Dict[str, Any]]]
        Output of ``read_sidrr``.
    ds_sim : xr.Dataset
        Simulated siu / siv on the 2D grid with a time dimension.
    advection : Advection
        Advection object of the model grid.

    Returns
    -------
    Dict[pd.Timestamp, List[Dict[str, Any]]]
        Same structure as ``all_data`` with simulated end positions.
    '''
    result = {}
    for t, sats in tqdm(all_data.items()):
        if len(sats) == 0:
            result[t] = []
            continue
        start = np.concatenate([s['start_pos'] for s in sats], axis=0)
        curr = ds_sim.sel(time=slice(t, t + HORIZON)).compute()
        end_idx = curr.indexes['time'].get_indexer(
            [s['end_date'] for s in sats], method='nearest',
            tolerance=pd.Timedelta('6h')
        )
        curr = curr.isel(time=slice(0, end_idx.max() + 1))
        end_pos = advection.advect_coordinates(start, curr)
        splits = np.cumsum([len(s['end_pos']) for s in sats])
        end_pos = np.split(end_pos, splits, axis=1)[:-1]
        end_pos = [pos[idx] for idx, pos in zip(end_idx, end_pos)]
        result[t] = [{
            'triangles': sats[k]['triangles'],
            'start_pos': sats[k]['start_pos'],
            'end_pos': pos,
            'start_date': t,
            'end_date': curr.indexes['time'][end_idx[k]]
        } for k, pos in enumerate(end_pos)]
    return result


def estimate_area(start_tri: np.ndarray) -> np.ndarray:
    r'''
    Area of triangles with the shoelace formula.

    Parameters
    ----------
    start_tri : np.ndarray
        Vertex positions with shape (n_tri, 3, 2).

    Returns
    -------
    np.ndarray
        Signed areas with shape (n_tri,).

    Examples
    --------
    >>> estimate_area(np.array([[[0., 0.], [1., 0.], [0., 1.]]]))
    array([0.5])
    '''
    roll = np.roll(start_tri, -1, axis=1)
    return 0.5 * (
        start_tri[..., 0] * roll[..., 1] - roll[..., 0] * start_tri[..., 1]
    ).sum(axis=1)


def estimate_grads(
        start_tri: np.ndarray, vel_tri: np.ndarray
) -> Dict[str, np.ndarray]:
    r'''
    Velocity gradients of triangles via Green's theorem.

    Parameters
    ----------
    start_tri : np.ndarray
        Vertex positions with shape (n_tri, 3, 2).
    vel_tri : np.ndarray
        Vertex velocities with shape (n_tri, 3, 2).

    Returns
    -------
    Dict[str, np.ndarray]
        Gradients du_dx, du_dy, dv_dx and dv_dy.
    '''
    area = estimate_area(start_tri) + 1E-3
    r_pos = np.roll(start_tri, -1, axis=1)
    d_pos = r_pos - start_tri
    out = {}
    for i, name in enumerate(('u', 'v')):
        mean_vel = 0.5 * (np.roll(vel_tri[..., i], -1, axis=1)
                          + vel_tri[..., i])
        out[f'd{name}_dx'] = (mean_vel * d_pos[..., 1]).sum(axis=1) / area
        out[f'd{name}_dy'] = -(mean_vel * d_pos[..., 0]).sum(axis=1) / area
    return out


def estimate_deform(grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    r'''
    Deformation rates in 1/day from velocity gradients.

    Parameters
    ----------
    grads : Dict[str, np.ndarray]
        Output of ``estimate_grads``.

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


def _valid_masks(
        all_data: Dict[pd.Timestamp, List[Dict[str, Any]]],
        central_arctic: Any
) -> Dict[pd.Timestamp, List[np.ndarray]]:
    r'''
    Triangle masks: central Arctic, scale 5-15 km and mean SNR > 0.5.

    Parameters
    ----------
    all_data : Dict[pd.Timestamp, List[Dict[str, Any]]]
        Observed triangles.
    central_arctic : Any
        Shapely geometry of the central Arctic.

    Returns
    -------
    Dict[pd.Timestamp, List[np.ndarray]]
        Boolean masks per satellite pair.
    '''
    masks = {t: [] for t in all_data}
    for t, sats in tqdm(all_data.items()):
        for sat in sats:
            tri = sat['start_pos'][sat['triangles']]
            inside = np.array([
                central_arctic.contains(Point(p)) for p in sat['start_pos']
            ])
            central = np.all(inside[sat['triangles']], axis=1)
            scale = np.sqrt(estimate_area(tri))
            area_ok = (scale > AREA_LIMITS[0]) & (scale < AREA_LIMITS[1])
            snr_ok = sat['snr'].mean() > 0.5
            masks[t].append(central * area_ok * snr_ok)
    return masks


def _collect_deform(
        data: Dict[pd.Timestamp, List[Dict[str, Any]]],
        masks: Dict[pd.Timestamp, List[np.ndarray]]
) -> Dict[str, np.ndarray]:
    r'''
    Concatenate the deformation of all valid triangles.

    Parameters
    ----------
    data : Dict[pd.Timestamp, List[Dict[str, Any]]]
        Triangles with start and end positions.
    masks : Dict[pd.Timestamp, List[np.ndarray]]
        Validity masks.

    Returns
    -------
    Dict[str, np.ndarray]
        Deformation rates of all valid triangles.
    '''
    collected = []
    for t, sats in data.items():
        for mask, sat in zip(masks[t], sats):
            start = sat['start_pos'][sat['triangles']][mask]
            end = sat['end_pos'][sat['triangles']][mask]
            delta = (sat['end_date'] - sat['start_date']).total_seconds()
            grads = estimate_grads(start, (end - start) / delta)
            collected.append(estimate_deform(grads))
    if not collected:
        raise ValueError('No valid triangles in the selected period.')
    return {k: np.concatenate([d[k] for d in collected], axis=0)
            for k in collected[0]}


def _load_sim(
        ds: xr.Dataset, ds_aux: xr.Dataset, start: pd.Timestamp,
        end: pd.Timestamp
) -> xr.Dataset:
    r'''
    Select siu / siv of the period, mask by ice cover and unmask.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with sic, siu, siv on the masked grid.
    ds_aux : xr.Dataset
        Auxiliary dataset.
    start, end : pd.Timestamp
        Period to load.

    Returns
    -------
    xr.Dataset
        Loaded velocities on the 2D grid, zero without sea ice.
    '''
    ds = ds.where(ds['sic'] > 0.15, other=0.)[['siu', 'siv']]
    ds = ds.sel(time=slice(start, end))
    return unmask_dataarray(ds, ds_aux).load()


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
        parser, 'sim_dir', 'obs_dir', 'test_zarr', 'aux_path', 'out_dir'
    )
    parser.add_argument(
        '--central-arctic', type=Path, default=None,
        help='GeoJSON of the central Arctic. Default: '
             'central_arctic.json next to the auxiliary file.'
    )
    parser.add_argument('--start', default='2017-12-01 03:00')
    parser.add_argument('--end', default='2018-03-31 15:00')
    parser.add_argument(
        '--pad-days', type=int, default=0,
        help='Read this many extra SIDRR days before / after the period '
             '(0 reproduces the published run).'
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    timesteps = pd.date_range(args.start, args.end, freq='12h')
    load_end = timesteps[-1] + pd.Timedelta('8d')
    ca_path = args.central_arctic or (
        Path(args.aux_path).parent / 'central_arctic.json')

    ds_aux = load_aux(args.aux_path)
    ds_nx = xr.open_zarr(args.test_zarr)['datacube'].to_dataset('var_names')
    ds_nx = ds_nx.sel(time=slice(timesteps[0], load_end))
    ds_nx = _load_sim(ds_nx.isel(time=slice(None, None, 2)), ds_aux,
                      timesteps[0], load_end)
    ds_gen = xr.open_zarr(Path(args.sim_dir) / 'gensim_sim_extend.zarr')
    ds_gen = ds_gen.squeeze('ensemble', drop=True)
    ds_gen = _load_sim(ds_gen, ds_aux, timesteps[0], load_end)

    obs_path = str(Path(args.obs_dir) / 'SIDRR_v1.1'
                   / 'SIDRR_{date:%Y%m%d}.nc')
    all_data = read_sidrr(obs_path, timesteps, args.pad_days)
    with open(result_path(args.out_dir, 'fig_04_sidrr.pk'), 'wb') as f:
        pickle.dump(all_data, f)

    advection = Advection(
        ds_aux['x_coord'].values, ds_aux['y_coord'].values, pbar=False
    )
    all_nextsim = advect_triangles(all_data, ds_nx, advection)
    with open(result_path(args.out_dir, 'fig_04_nextsim.pk'), 'wb') as f:
        pickle.dump(all_nextsim, f)
    all_gensim = advect_triangles(all_data, ds_gen, advection)
    with open(result_path(args.out_dir, 'fig_04_gensim.pk'), 'wb') as f:
        pickle.dump(all_gensim, f)

    with open(ca_path, 'r') as f:
        central_arctic = from_geojson(f.read())
    masks = _valid_masks(all_data, central_arctic)
    hists = {}
    for name, data in (
            ('obs', all_data), ('nextsim', all_nextsim),
            ('gensim', all_gensim)
    ):
        deform = _collect_deform(data, masks)
        hists[name] = {
            k: np.histogram(v, bins=HIST_BINS, density=True)[0]
            for k, v in deform.items()
        }
    with open(result_path(args.out_dir, 'fig_04_obs_hist.pk'), 'wb') as f:
        pickle.dump(hists, f)
    main_logger.info('Finished, wrote results to %s', args.out_dir)


if __name__ == '__main__':
    main(sys.argv[1:])
