#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Shared code of the supplementary comparison figures S8 and S9.

Used by ``figS08_deterministic.py`` and ``figS09_eulerian_scaling.py``.
Consolidates the helpers of the notebooks
``estimate_deterministic_comparison.py``, ``estimate_eulerian_scaling.py``
and ``estimate_eulerian_scaling_2024.py``.
'''

# System modules
import logging
from pathlib import Path
from typing import Dict, Iterable, Tuple

# External modules
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

# Internal modules
from _utils import unmask_dataarray

main_logger = logging.getLogger(__name__)
__all__ = [
    'open_gensim', 'open_deterministic', 'open_nextsim', 'estimate_volume',
    'estimate_deform', 'estimate_snapshot', 'build_region',
    'estimate_box_deform', 'iter_drift', 'estimate_moments',
    'fit_structure_function', 'estimate_deform_fd2024',
    'estimate_deform_contour', 'coarsen_mean', 'estimate_moments_2024',
    'fit_beta', 'REGION_SLICES',
    'SNAPSHOT'
]

SNAPSHOT = pd.Timestamp('2024-02-13 03:00')
SIC_THRES = 0.15
# Central-Arctic square of Fig. S1 (as used for the spectra)
REGION_SLICES = (slice(315, 443), slice(180, 308))
SCALES = (1, 2, 4, 8, 16, 32)
MOMENTS = (1., 2., 3.)
COARSENING = 2 ** np.arange(7)
MOMENTS_2024 = np.array([1., 2., 3.])
BASE_DX = 12500.
PERIODS = (2, 4)


def open_gensim(sim_dir: Path) -> xr.Dataset:
    r'''
    Open the concatenated 30-year GenSIM simulation.

    Parameters
    ----------
    sim_dir : Path
        Directory with ``gensim_sim.zarr`` and ``gensim_sim_extend.zarr``.

    Returns
    -------
    xr.Dataset
        GenSIM simulation on the masked, stacked grid.
    '''
    ds_first = xr.open_zarr(Path(sim_dir) / 'gensim_sim.zarr')
    ds_extend = xr.open_zarr(Path(sim_dir) / 'gensim_sim_extend.zarr')
    return xr.concat((
        ds_first.sel(time=slice(None, '2015-01-01 03:00')),
        ds_extend
    ), dim='time').squeeze('ensemble')


def open_deterministic(det_path: Path) -> xr.Dataset:
    r'''
    Open the 30-year deterministic simulation.

    Parameters
    ----------
    det_path : Path
        Path to ``deterministic_paperenv.zarr``.

    Returns
    -------
    xr.Dataset
        Deterministic simulation on the masked, stacked grid.
    '''
    return xr.open_zarr(det_path).squeeze('ensemble')


def open_nextsim(test_zarr: Path) -> xr.DataArray:
    r'''
    Open the neXtSIM datacube of the test split.

    Parameters
    ----------
    test_zarr : Path
        neXtSIM ``test.zarr`` (masked grid, dims time, var_names, grid).

    Returns
    -------
    xr.DataArray
        The ``datacube`` variable.
    '''
    return xr.open_zarr(test_zarr)['datacube']


def estimate_volume(
        ds: xr.Dataset,
        cell_area: xr.DataArray,
        start: str = None,
        end: str = None,
) -> pd.Series:
    r'''
    Estimate the monthly sea-ice volume on the native mesh.

    Thickness and concentration are set to zero where the concentration
    is below 15 %, averaged per month, and multiplied with each other and
    the cell area.

    Parameters
    ----------
    ds : xr.Dataset
        Simulation with ``sit`` (m) and ``sic`` on the stacked grid.
    cell_area : xr.DataArray
        Cell area (m^2) on the same stacked grid.
    start, end : str, optional
        Restrict the time range (inclusive), e.g. for smoke tests.

    Returns
    -------
    pd.Series
        Monthly sea-ice volume (km^3), indexed by month end.
    '''
    ds = ds.sel(time=slice(start, end))
    volumes = []
    years = np.unique(ds.indexes['time'].year)
    for year in tqdm(years):
        curr = ds[['sit', 'sic']].sel(time=str(year)).load()
        sic_mask = curr['sic'] > SIC_THRES
        sit = curr['sit'].clip(min=0).where(sic_mask, 0.)
        sic = curr['sic'].clip(min=0, max=1).where(sic_mask, 0.)
        sit = sit.resample(time='1ME').mean('time')
        sic = sic.resample(time='1ME').mean('time')
        vol = (sit / 1E3 * sic * cell_area / 1E6).sum('grid')
        volumes.append(vol.to_series())
    return pd.concat(volumes)


def estimate_deform(
        siu: xr.DataArray,
        siv: xr.DataArray,
        x_coord: xr.DataArray,
        y_coord: xr.DataArray,
) -> xr.Dataset:
    r'''
    Estimate deformation rates with the contour-integral method.

    Parameters
    ----------
    siu, siv : xr.DataArray
        Drift components (m/s) at the four corners ``abcd`` of each cell.
    x_coord, y_coord : xr.DataArray
        Coordinates (m) at the four corners ``abcd`` of each cell.

    Returns
    -------
    xr.Dataset
        Divergence, shear, and total deformation rates (1/s).
    '''
    def _roll(arr: xr.DataArray) -> xr.DataArray:
        return arr.roll(abcd=-1)

    area = 0.5 * (
        x_coord * _roll(y_coord) - _roll(x_coord) * y_coord
    ).sum('abcd', skipna=False)
    du_x = (
        0.5 * (_roll(siu) + siu) * (_roll(y_coord) - y_coord)
    ).sum('abcd', skipna=False) / area
    du_y = -(
        0.5 * (_roll(siu) + siu) * (_roll(x_coord) - x_coord)
    ).sum('abcd', skipna=False) / area
    dv_x = (
        0.5 * (_roll(siv) + siv) * (_roll(y_coord) - y_coord)
    ).sum('abcd', skipna=False) / area
    dv_y = -(
        0.5 * (_roll(siv) + siv) * (_roll(x_coord) - x_coord)
    ).sum('abcd', skipna=False) / area
    div = du_x + dv_y
    shear = ((du_x - dv_y)**2 + (du_y + dv_x)**2)**0.5
    total = (div**2 + shear**2)**0.5
    return xr.Dataset({'divergence': div, 'shear': shear, 'total': total})


def estimate_snapshot(
        ds: xr.Dataset,
        ds_aux: xr.Dataset,
        time: pd.Timestamp = SNAPSHOT,
) -> xr.Dataset:
    r'''
    Estimate deformation rates and state for the snapshot time.

    Parameters
    ----------
    ds : xr.Dataset
        Simulation on the masked, stacked grid.
    ds_aux : xr.Dataset
        Auxiliary dataset with the mesh.
    time : pd.Timestamp, optional, default = SNAPSHOT
        Snapshot time.

    Returns
    -------
    xr.Dataset
        Deformation rates (1/day) on the 511 x 511 cell-corner grid
        (dims ``yc``, ``xc``) and ``sic``/``sit`` on the 512 x 512 grid.
    '''
    snap = ds[['siu', 'siv', 'sic', 'sit']].sel(time=time)
    snap = unmask_dataarray(snap, ds_aux).load()
    idx_mesh = np.stack(
        np.meshgrid(np.arange(512), np.arange(512), indexing='xy'), axis=0
    )
    idx_rect = np.stack((
        idx_mesh[:, :-1, :-1],
        idx_mesh[:, :-1, 1:],
        idx_mesh[:, 1:, 1:],
        idx_mesh[:, 1:, :-1],
    ), axis=-1).reshape(2, 511, 511, 4)
    sel = dict(
        y=xr.DataArray(idx_rect[1], dims=('yc', 'xc', 'abcd')),
        x=xr.DataArray(idx_rect[0], dims=('yc', 'xc', 'abcd')),
    )
    deform = estimate_deform(
        snap['siu'].isel(**sel), snap['siv'].isel(**sel),
        ds_aux['x_coord'].isel(**sel), ds_aux['y_coord'].isel(**sel),
    ) * 86400
    deform['sic'] = snap['sic']
    deform['sit'] = snap['sit']
    return deform.drop_vars('time', errors='ignore')


def build_region(ds_aux: xr.Dataset) -> np.ndarray:
    r'''
    Build the valid-node mask for the central-Arctic square of Fig. S1.

    Parameters
    ----------
    ds_aux : xr.Dataset
        Auxiliary dataset with ``mask``.

    Returns
    -------
    np.ndarray
        Boolean (512, 512) mask of ocean nodes within the square.
    '''
    region = np.zeros(ds_aux['mask'].shape, dtype=bool)
    region[REGION_SLICES] = True
    return region & (ds_aux['mask'].values > 0)


def _box_all_valid(valid: np.ndarray, n: int) -> np.ndarray:
    r'''
    Check if all nodes of each non-overlapping n x n box are valid.

    Parameters
    ----------
    valid : np.ndarray
        Boolean node mask of shape (ny, nx).
    n : int
        Box size in cells.

    Returns
    -------
    np.ndarray
        Boolean mask for the boxes with lower-left corner ``[::n, ::n]``.
    '''
    cum = np.pad(
        valid.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))
    )
    ny, nx = valid.shape
    i0 = np.arange(0, ny - n, n)
    j0 = np.arange(0, nx - n, n)
    i1, j1 = i0 + n + 1, j0 + n + 1
    count = (
        cum[i1][:, j1] - cum[i0][:, j1] - cum[i1][:, j0] + cum[i0][:, j0]
    )
    return count == (n + 1) ** 2


def estimate_box_deform(
        siu: np.ndarray,
        siv: np.ndarray,
        x_coord: np.ndarray,
        y_coord: np.ndarray,
        n: int,
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Estimate the total deformation rate on non-overlapping n x n boxes.

    Parameters
    ----------
    siu, siv : np.ndarray
        Drift components (m/s) with shape (ny, nx).
    x_coord, y_coord : np.ndarray
        Node coordinates (m) with shape (ny, nx).
    n : int
        Box size in cells.

    Returns
    -------
    total : np.ndarray
        Total deformation rate (1/day) per box.
    length : np.ndarray
        Box length scale sqrt(|area|) (m) per box.
    '''
    ny, nx = siu.shape
    rows = slice(0, ny - n, n)
    cols = slice(0, nx - n, n)
    rows_n = slice(n, ny, n)
    cols_n = slice(n, nx, n)
    corners = (
        (rows, cols), (rows, cols_n), (rows_n, cols_n), (rows_n, cols)
    )

    def _stack(arr: np.ndarray) -> np.ndarray:
        return np.stack([arr[r, c] for r, c in corners], axis=-1)

    u, v = _stack(siu), _stack(siv)
    x, y = _stack(x_coord), _stack(y_coord)
    u_r, v_r = np.roll(u, -1, -1), np.roll(v, -1, -1)
    x_r, y_r = np.roll(x, -1, -1), np.roll(y, -1, -1)
    area = 0.5 * (x * y_r - x_r * y).sum(-1)
    du_x = (0.5 * (u_r + u) * (y_r - y)).sum(-1) / area
    du_y = -(0.5 * (u_r + u) * (x_r - x)).sum(-1) / area
    dv_x = (0.5 * (v_r + v) * (y_r - y)).sum(-1) / area
    dv_y = -(0.5 * (v_r + v) * (x_r - x)).sum(-1) / area
    div = du_x + dv_y
    shear = np.sqrt((du_x - dv_y) ** 2 + (du_y + dv_x) ** 2)
    total = np.sqrt(div ** 2 + shear ** 2) * 86400
    return total, np.sqrt(np.abs(area))


def iter_drift(
        source: object,
        ds_aux: xr.Dataset,
        times: pd.DatetimeIndex,
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    r'''
    Yield unmasked (siu, siv) fields from a simulation or neXtSIM cube.

    Parameters
    ----------
    source : xr.Dataset or xr.DataArray
        Stacked simulation dataset (variables ``siu``, ``siv``), or the
        neXtSIM datacube (dim ``var_names``).
    ds_aux : xr.Dataset
        Auxiliary dataset for unmasking.
    times : pd.DatetimeIndex
        Times to yield.

    Yields
    ------
    Tuple[np.ndarray, np.ndarray]
        Drift components with shape (512, 512).
    '''
    for t in times:
        if isinstance(source, xr.DataArray):
            snap = source.sel(time=t, var_names=['siu', 'siv'])
            snap = snap.to_dataset('var_names')
        else:
            snap = source[['siu', 'siv']].sel(time=t)
        snap = unmask_dataarray(snap, ds_aux).load()
        yield snap['siu'].values, snap['siv'].values


def estimate_moments(
        drift_iter: Iterable[Tuple[np.ndarray, np.ndarray]],
        ds_aux: xr.Dataset,
        region: np.ndarray,
        n_times: int,
) -> pd.DataFrame:
    r'''
    Average the deformation moments over boxes and time per scale.

    Parameters
    ----------
    drift_iter : Iterable[Tuple[np.ndarray, np.ndarray]]
        Iterator over (siu, siv) fields.
    ds_aux : xr.Dataset
        Auxiliary dataset with the node coordinates.
    region : np.ndarray
        Boolean node mask of the analysis region.
    n_times : int
        Number of fields, for the progress bar.

    Returns
    -------
    pd.DataFrame
        Index ``n``; columns ``L_km``, ``count``, and ``q1``, ``q2``,
        ``q3`` with the moments of the total deformation rate.
    '''
    x_coord = ds_aux['x_coord'].values
    y_coord = ds_aux['y_coord'].values
    sums = {n: np.zeros(len(MOMENTS)) for n in SCALES}
    counts = {n: 0 for n in SCALES}
    lengths = {n: 0. for n in SCALES}
    for siu, siv in tqdm(drift_iter, total=n_times):
        valid = region & np.isfinite(siu) & np.isfinite(siv)
        for n in SCALES:
            total, length = estimate_box_deform(
                siu, siv, x_coord, y_coord, n
            )
            keep = _box_all_valid(valid, n) & np.isfinite(total)
            total = total[keep]
            sums[n] += np.array([np.sum(total ** q) for q in MOMENTS])
            counts[n] += total.size
            lengths[n] += length[keep].sum()
    rows = []
    for n in SCALES:
        row = {'n': n, 'L_km': lengths[n] / counts[n] / 1E3,
               'count': counts[n]}
        for k, q in enumerate(MOMENTS):
            row[f'q{int(q)}'] = sums[n][k] / counts[n]
        rows.append(row)
    return pd.DataFrame(rows).set_index('n')


def fit_structure_function(moments: pd.DataFrame) -> Dict[str, float]:
    r'''
    Fit the power laws and the quadratic structure function.

    Parameters
    ----------
    moments : pd.DataFrame
        Output of :func:`estimate_moments`.

    Returns
    -------
    Dict[str, float]
        ``beta_q`` exponents per moment and the coefficients ``a``, ``b``.
    '''
    log_l = np.log10(moments['L_km'].values)
    betas = []
    for q in MOMENTS:
        slope = np.polyfit(log_l, np.log10(moments[f'q{int(q)}']), 1)[0]
        betas.append(-slope)
    q_arr = np.asarray(MOMENTS)
    coeffs = np.linalg.lstsq(
        np.stack((q_arr ** 2, q_arr), axis=1), np.asarray(betas),
        rcond=None
    )[0]
    out = {f'beta_{int(q)}': b for q, b in zip(MOMENTS, betas)}
    out.update({'a': coeffs[0], 'b': coeffs[1]})
    return out


def estimate_deform_fd2024(siu: np.ndarray, siv: np.ndarray) -> np.ndarray:
    r'''
    Total deformation rate with the finite differences of Finn et al. 2024.

    Parameters
    ----------
    siu, siv : np.ndarray
        Drift components (m/s) on the (y, x) grid.

    Returns
    -------
    np.ndarray
        Total deformation rate (1/day) on the (y-1, x-1) grid.
    '''
    du_x = (siu[1:, 1:] - siu[1:, :-1]) / BASE_DX
    du_y = (siu[1:, 1:] - siu[:-1, 1:]) / BASE_DX
    dv_x = (siv[1:, 1:] - siv[1:, :-1]) / BASE_DX
    dv_y = (siv[1:, 1:] - siv[:-1, 1:]) / BASE_DX
    div = du_x + dv_y
    shear = np.sqrt((du_x - dv_y) ** 2 + (du_y + dv_x) ** 2)
    return np.sqrt(div ** 2 + shear ** 2) * 86400


def estimate_deform_contour(
        siu: np.ndarray,
        siv: np.ndarray,
        x_coord: np.ndarray,
        y_coord: np.ndarray,
) -> np.ndarray:
    r'''
    Total deformation rate with the contour integral on the cell corners.

    Parameters
    ----------
    siu, siv : np.ndarray
        Drift components (m/s) on the (y, x) grid.
    x_coord, y_coord : np.ndarray
        Node coordinates (m) on the (y, x) grid.

    Returns
    -------
    np.ndarray
        Total deformation rate (1/day) on the (y-1, x-1) grid.
    '''
    total, _ = estimate_box_deform(siu, siv, x_coord, y_coord, 1)
    return total


def coarsen_mean(field: np.ndarray, c: int) -> np.ndarray:
    r'''
    Block-average a field over non-overlapping c x c boxes.

    Incomplete boxes at the upper edges are trimmed, and NaNs are ignored
    within a box as in ``xarray.DataArray.coarsen(...).mean()``.

    Parameters
    ----------
    field : np.ndarray
        Field with shape (ny, nx).
    c : int
        Box size in cells.

    Returns
    -------
    np.ndarray
        Coarse-grained field with shape (ny // c, nx // c).
    '''
    ny, nx = (field.shape[0] // c) * c, (field.shape[1] // c) * c
    blocks = field[:ny, :nx].reshape(ny // c, c, nx // c, c)
    with np.errstate(invalid='ignore'):
        return np.nanmean(blocks, axis=(1, 3))


def estimate_moments_2024(
        drift_iter: Iterable[Tuple[np.ndarray, np.ndarray]],
        x_coord: np.ndarray,
        y_coord: np.ndarray,
        n_times: int,
) -> Dict[str, np.ndarray]:
    r'''
    Raw moments of the coarse-grained deformation for both methods.

    Parameters
    ----------
    drift_iter : Iterable[Tuple[np.ndarray, np.ndarray]]
        Iterator over (siu, siv) fields cropped to the region.
    x_coord, y_coord : np.ndarray
        Node coordinates (m) cropped to the region.
    n_times : int
        Number of fields, for the progress bar.

    Returns
    -------
    Dict[str, np.ndarray]
        Moments with shape (n_coarsening, n_moments) per method.
    '''
    methods = ('contour', 'fd2024')
    shape = (len(COARSENING), len(MOMENTS_2024))
    sums = {m: np.zeros(shape) for m in methods}
    counts = {m: np.zeros(len(COARSENING)) for m in methods}
    for siu, siv in tqdm(drift_iter, total=n_times):
        fields = {
            'contour': estimate_deform_contour(siu, siv, x_coord, y_coord),
            'fd2024': estimate_deform_fd2024(siu, siv),
        }
        for method, field in fields.items():
            for k, c in enumerate(COARSENING):
                coarse = coarsen_mean(field, c)
                coarse = coarse[np.isfinite(coarse)]
                sums[method][k] += (
                    coarse[:, None] ** MOMENTS_2024[None, :]
                ).sum(axis=0)
                counts[method][k] += coarse.size
    return {m: sums[m] / counts[m][:, None] for m in methods}


def fit_beta(
        scales: np.ndarray,
        moments: np.ndarray,
) -> Dict[str, np.ndarray]:
    r'''
    Fit the scaling exponents as in Finn et al. (2024).

    Parameters
    ----------
    scales : np.ndarray
        Spatial scales (km) with shape (n_coarsening, ).
    moments : np.ndarray
        Moments with shape (n_coarsening, n_moments).

    Returns
    -------
    Dict[str, np.ndarray]
        ``beta`` (n_moments, ), ``beta_min``/``beta_max`` from the
        pairwise slopes, ``log_mean`` for the fitted lines, and the
        quadratic structure-function coefficients ``a`` and ``b``.
    '''
    log_res = np.log10(scales)
    log_res_perts = log_res - log_res.mean()
    log_mom = np.log10(moments)
    log_mean = log_mom.mean(axis=0)
    beta = -np.linalg.lstsq(
        log_res_perts[:, None], log_mom - log_mean, rcond=None
    )[0].squeeze()
    pairwise = -np.diff(log_mom, axis=0) / np.diff(log_res)[:, None]
    coeffs = np.linalg.lstsq(
        np.stack((MOMENTS_2024 ** 2, MOMENTS_2024), axis=1), beta,
        rcond=None
    )[0]
    return {
        'beta': beta, 'beta_min': pairwise.min(axis=0),
        'beta_max': pairwise.max(axis=0), 'log_mean': log_mean,
        'a': coeffs[0], 'b': coeffs[1],
    }
