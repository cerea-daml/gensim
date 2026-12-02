#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Export the plotted data of all manuscript and SI figures.

For every data figure of the GenSIM paper, this script recomputes the
quantities that are drawn in the figure (not the raw data behind them),
re-using the logic of the plotting notebooks in ``notebooks/paper``, and
writes one file per figure: CSV for curves, bars, and tables, and NetCDF
for figures with map panels. The files are named after the paper
numbering (``fig02_*`` for Figure 2, ``figS05_*`` for Figure S5).

Usage
-----
``python scripts/export_figure_data.py --out-dir <dir> [--figs fig02 ...]``
'''

# System modules
import argparse
import logging
import os
import pickle
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# External modules
import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import curve_fit

main_logger = logging.getLogger(__name__)
__all__ = ['EXPORTS', 'main']

REPO = Path(__file__).resolve().parents[1]
# Same data layout as compute/paths.py (GENSIM_PAPER_DATA, see README)
DATA = Path(os.environ.get('GENSIM_PAPER_DATA', REPO / 'paper/data'))
RESULTS = Path(os.environ.get('GENSIM_PAPER_RESULTS', DATA / 'results'))
SIMS = DATA / 'simulations'
OBS = DATA / 'observations'
TEST_PATH = DATA / 'train_data' / 'test.zarr'
PRED = DATA / 'predictions'
AUX_PATH = REPO / 'data/auxiliary/ds_auxiliary.nc'
OUT_DIR = DATA / 'figure_data'
CACHE_DIR = Path('/tmp/export_figure_data_cache')

STD = xr.DataArray(
    [1.0540, 0.4746, 0.4307, 0.0621, 0.0653, 0.1283],
    dims=['var_names'],
    coords={'var_names': ['sit', 'sic', 'sid', 'siu', 'siv', 'snt']}
)
VAR_UNITS = {
    'sit': 'm', 'sic': '1', 'sid': '1', 'siu': 'm s-1', 'siv': 'm s-1',
    'snt': 'm'
}
CSV_COLUMNS = [
    'panel', 'series', 'kind', 'x', 'y', 'y_lo', 'y_hi', 'x_unit', 'y_unit'
]
MONTH_LABELS = list('JFMAMJJASOND')


# ---------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------
def load_aux() -> xr.Dataset:
    r'''
    Load the auxiliary dataset with the 512 x 512 model grid.

    Returns
    -------
    xr.Dataset
        Auxiliary dataset with latitude, longitude, mask, and coordinates.
    '''
    return xr.open_dataset(AUX_PATH).load()


def unmask(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    r'''
    Restore the flat grid dimension onto the full row-major (y, x) grid.

    Parameters
    ----------
    array : np.ndarray
        Array with the flat, masked grid as last dimension.
    mask : np.ndarray
        Boolean mask with shape (ny, nx); True for retained grid points.

    Returns
    -------
    np.ndarray
        Array with trailing dimensions (ny, nx) and NaN where masked.
    '''
    ny, nx = mask.shape
    out = np.full(array.shape[:-1] + (ny * nx,), np.nan, dtype=np.float32)
    out[..., mask.reshape(-1)] = array
    return out.reshape(array.shape[:-1] + (ny, nx))


def deformation(
        siu: np.ndarray,
        siv: np.ndarray,
        x_coord: np.ndarray,
        y_coord: np.ndarray,
) -> Dict[str, np.ndarray]:
    r'''
    Estimate deformation rates on the quadrilateral cells of the mesh.

    Follows the line-integral estimate of the plotting notebooks; cell
    (j, i) is spanned by the nodes (j, i), (j, i+1), (j+1, i+1), and
    (j+1, i).

    Parameters
    ----------
    siu, siv : np.ndarray
        Drift components in m s-1 with trailing dimensions (ny, nx).
    x_coord, y_coord : np.ndarray
        Projected node coordinates in m with shape (ny, nx).

    Returns
    -------
    Dict[str, np.ndarray]
        Divergence, shear, and total deformation in s-1 on the
        (ny-1, nx-1) cell grid. NaN where a corner is NaN.
    '''
    def corners(field: np.ndarray) -> List[np.ndarray]:
        return [
            field[..., :-1, :-1], field[..., :-1, 1:],
            field[..., 1:, 1:], field[..., 1:, :-1]
        ]

    def nxt(items: List[np.ndarray], i: int) -> np.ndarray:
        return items[(i + 1) % 4]

    xc, yc = corners(x_coord), corners(y_coord)
    uc, vc = corners(siu.astype(np.float64)), corners(siv.astype(np.float64))
    area = sum(
        0.5 * (xc[i] * nxt(yc, i) - nxt(xc, i) * yc[i]) for i in range(4)
    )

    def grad(comp: List[np.ndarray], along: List[np.ndarray],
             sign: float) -> np.ndarray:
        total = sum(
            0.5 * (nxt(comp, i) + comp[i]) * (nxt(along, i) - along[i])
            for i in range(4)
        )
        return sign * total / area

    du_x, du_y = grad(uc, yc, 1.), grad(uc, xc, -1.)
    dv_x, dv_y = grad(vc, yc, 1.), grad(vc, xc, -1.)
    div = du_x + dv_y
    shear = ((du_x - dv_y) ** 2 + (du_y + dv_x) ** 2) ** 0.5
    return {
        'divergence': div, 'shear': shear,
        'total': (div ** 2 + shear ** 2) ** 0.5
    }


def pad_cells(cells: np.ndarray) -> np.ndarray:
    r'''
    Anchor cell values on the lower-left node of the cell.

    Parameters
    ----------
    cells : np.ndarray
        Cell values with trailing dimensions (ny-1, nx-1).

    Returns
    -------
    np.ndarray
        Array with trailing dimensions (ny, nx); the last row and column
        are NaN.
    '''
    pad = [(0, 0)] * (cells.ndim - 2) + [(0, 1), (0, 1)]
    return np.pad(cells.astype(np.float32), pad, constant_values=np.nan)


def grid_coords(
        x_coord: np.ndarray,
        y_coord: np.ndarray,
        dims: Tuple[str, str] = ('y', 'x'),
        suffix: str = '',
) -> Dict[str, xr.DataArray]:
    r'''
    Build 2-D coordinate arrays (lat, lon, projected) for a map grid.

    Parameters
    ----------
    x_coord, y_coord : np.ndarray
        Projected coordinates (north polar stereographic, m).
    dims : Tuple[str, str], optional, default = ('y', 'x')
        Names of the dimensions.
    suffix : str, optional, default = ''
        Suffix for the coordinate names.

    Returns
    -------
    Dict[str, xr.DataArray]
        Coordinates ``latitude``, ``longitude``, ``x_coord``, ``y_coord``.
    '''
    import cartopy.crs as ccrs
    pts = ccrs.PlateCarree().transform_points(
        ccrs.NorthPolarStereo(), x_coord, y_coord
    )
    attrs = {
        'latitude': ('degrees_north', 'Latitude'),
        'longitude': ('degrees_east', 'Longitude'),
        'x_coord': ('m', 'x coordinate in north polar stereographic'),
        'y_coord': ('m', 'y coordinate in north polar stereographic'),
    }
    values = {
        'latitude': pts[..., 1], 'longitude': pts[..., 0],
        'x_coord': x_coord, 'y_coord': y_coord
    }
    return {
        f'{k}{suffix}': xr.DataArray(
            values[k].astype(np.float64), dims=dims,
            attrs={'units': attrs[k][0], 'long_name': attrs[k][1]}
        )
        for k in attrs
    }


def aux_coords(ds_aux: xr.Dataset) -> Dict[str, xr.DataArray]:
    r'''
    Coordinates of the 512 x 512 model grid from the auxiliary dataset.

    Parameters
    ----------
    ds_aux : xr.Dataset
        Auxiliary dataset.

    Returns
    -------
    Dict[str, xr.DataArray]
        2-D latitude, longitude, x_coord, and y_coord.
    '''
    coords = grid_coords(ds_aux['x_coord'].values, ds_aux['y_coord'].values)
    coords['latitude'] = xr.DataArray(
        ds_aux['latitude'].values.astype(np.float64), dims=('y', 'x'),
        attrs=coords['latitude'].attrs
    )
    coords['longitude'] = xr.DataArray(
        ds_aux['longitude'].values.astype(np.float64), dims=('y', 'x'),
        attrs=coords['longitude'].attrs
    )
    return coords


def var(
        data: np.ndarray, dims: Sequence[str], units: str, long_name: str,
        **attrs: str
) -> xr.Variable:
    r'''
    Create a NetCDF variable with units and a long name.

    Parameters
    ----------
    data : np.ndarray
        Variable values.
    dims : Sequence[str]
        Dimension names.
    units : str
        Units (CF style).
    long_name : str
        Descriptive name.

    Returns
    -------
    xr.Variable
        Variable with attributes.
    '''
    attrs = dict(attrs, long_name=long_name)
    if np.asarray(data).dtype.kind != 'M':
        attrs['units'] = units
    return xr.Variable(tuple(dims), data, attrs)


def save_nc(
        ds: xr.Dataset, name: str, out_dir: Path, title: str, notes: str
) -> Path:
    r'''
    Write a compressed NetCDF file with global attributes.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset to write.
    name : str
        File name.
    out_dir : Path
        Output directory.
    title : str
        Title attribute.
    notes : str
        Description attribute.

    Returns
    -------
    Path
        Path of the written file.
    '''
    ds = ds.copy()
    ds.attrs.update({
        'title': title, 'comment': notes, 'Conventions': 'CF-1.8',
        'institution': 'CEREA, ENPC and EDF R&D',
        'source': 'scripts/export_figure_data.py',
    })
    enc = {}
    for key, arr in ds.variables.items():
        if arr.dtype.kind == 'f':
            enc[key] = {'zlib': True, 'complevel': 4, 'shuffle': True}
        elif arr.dtype.kind in 'iu' and arr.size > 1000:
            enc[key] = {'zlib': True, 'complevel': 4, 'shuffle': True}
    path = out_dir / name
    ds.to_netcdf(path, encoding=enc)
    main_logger.info('Wrote %s', path)
    return path


def tidy(
        panel: str,
        series: str,
        kind: str,
        x: Sequence,
        y: Sequence,
        x_unit: str,
        y_unit: str,
        y_lo: Optional[Sequence] = None,
        y_hi: Optional[Sequence] = None,
) -> pd.DataFrame:
    r'''
    Build a tidy long-format table for one series of one panel.

    Parameters
    ----------
    panel : str
        Panel letter.
    series : str
        Series name (model, variable, ...).
    kind : str
        Drawing type (line, scatter, cell, bar, errorbar, ...).
    x, y : Sequence
        Coordinates of the drawn points.
    x_unit, y_unit : str
        Units of x and y.
    y_lo, y_hi : Sequence, optional
        Lower and upper bounds, e.g. for error bars.

    Returns
    -------
    pd.DataFrame
        Table with the columns in ``CSV_COLUMNS``.
    '''
    x, y = np.asarray(x), np.asarray(y, dtype=float)
    y = np.where(np.isfinite(y), y, np.nan)
    return pd.DataFrame({
        'panel': panel, 'series': series, 'kind': kind, 'x': x, 'y': y,
        'y_lo': np.nan if y_lo is None else np.asarray(y_lo, dtype=float),
        'y_hi': np.nan if y_hi is None else np.asarray(y_hi, dtype=float),
        'x_unit': x_unit, 'y_unit': y_unit
    })[CSV_COLUMNS]


def save_csv(frames: List[pd.DataFrame], name: str, out_dir: Path) -> Path:
    r'''
    Concatenate tidy tables and write them as CSV.

    Parameters
    ----------
    frames : List[pd.DataFrame]
        Tidy tables.
    name : str
        File name.
    out_dir : Path
        Output directory.

    Returns
    -------
    Path
        Path of the written file.
    '''
    path = out_dir / name
    pd.concat(frames, ignore_index=True).to_csv(
        path, index=False, float_format='%.8g'
    )
    main_logger.info('Wrote %s', path)
    return path


def iso(index: pd.Index) -> np.ndarray:
    r'''
    Format a datetime index as ISO date strings.

    Parameters
    ----------
    index : pd.Index
        Datetime index.

    Returns
    -------
    np.ndarray
        Array of ``YYYY-MM-DD`` (or with time) strings.
    '''
    index = pd.DatetimeIndex(index)
    fmt = '%Y-%m-%d %H:%M' if (index.hour != 0).any() else '%Y-%m-%d'
    return np.asarray(index.strftime(fmt))


def month_series(
        df: pd.DataFrame, column: str, months: Sequence[int],
        lo: str = '1995-01-01', hi: str = '2024-12-31',
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Select the drawn months and axis range of a monthly series.

    Parameters
    ----------
    df : pd.DataFrame
        Monthly data with datetime index.
    column : str
        Column name.
    months : Sequence[int]
        Calendar months that are drawn.
    lo, hi : str, optional
        Axis limits of the figure.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ISO dates and values.
    '''
    sub = df.loc[lo:hi]
    sub = sub[sub.index.month.isin(months)]
    return iso(sub.index), sub[column].values


def estimate_trend(extent: pd.Series) -> xr.Dataset:
    r'''
    Estimate 20-year trends per month in sliding windows.

    Parameters
    ----------
    extent : pd.Series
        Monthly extent from 1995 to 2024 (km2).

    Returns
    -------
    xr.Dataset
        Trend ``mean`` and ``std`` (km2 per year) over (year, month).
    '''
    n_years = 20
    years = np.arange(n_years, 30)
    predictor = np.arange(n_years).astype(float)
    predictor -= predictor.mean()
    trend = []
    for year in years:
        trend.append([])
        for month in range(12):
            curr = extent[
                (year - n_years) * 12 + month:year * 12 + month:12
            ].values
            if len(curr) == n_years:
                curr = curr - curr.mean()
                coef, unc = curve_fit(
                    lambda t, x: x * t, predictor, curr, p0=(0.),
                    method='lm'
                )
                trend[-1].append((coef[0], np.sqrt(unc[0, 0])))
            else:
                trend[-1].append((np.nan, np.nan))
    return xr.DataArray(
        np.array(trend), dims=['year', 'month', 'coeff'],
        coords={'year': years, 'month': range(12),
                'coeff': ['mean', 'std']}
    ).to_dataset('coeff')


# ---------------------------------------------------------------------
# Figure 2: short-term forecast qualities
# ---------------------------------------------------------------------
def export_fig02(out_dir: Path) -> List[Path]:
    r'''
    Export Figure 2 (short-term forecast qualities).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds = xr.open_dataset(
        RESULTS / 'fig_02_results.nc', decode_timedelta=True
    ).load()
    gen, det = ds['mse_gensim_mean'], ds['mse_det']
    improvement = 100 * (1 - np.sqrt(gen) / np.sqrt(det))
    spread = np.sqrt(17 / 16 * ds['ens_var_gensim'] / STD ** 2) / np.sqrt(
        gen / STD ** 2
    )
    lead_h = (ds['lead_time'] / pd.Timedelta('1h')).values[1:]
    frames = []
    for name in STD.var_names.values:
        frames.append(tidy(
            'a', name, 'cell', lead_h, improvement.sel(
                var_names=name).values[1:], 'hour', 'percent'
        ))
    for name in STD.var_names.values:
        frames.append(tidy(
            'b', name, 'cell', lead_h, spread.sel(
                var_names=name).values[1:], 'hour', '1'
        ))
    # Revised version: stored bin k holds radius k (wavelength 128 dx / k,
    # dx = 12 km nominal), bin 0 (the mean) is dropped, and the spectra are
    # scaled by dx^2 to a power spectral density in field^2 km^2.
    dx_km = 12.0
    wavelength = 128 * dx_km / np.arange(1, 64)
    for panel, idx, unit in (('c', 0, 'm2 km2'), ('d', 3, 'm2 s-2 km2')):
        curves = {
            'neXtSIM': ds['spectrum_nextsim'][idx].values,
            'Deterministic': ds['spectrum_det'][idx].values,
            'GenSIM_ensemble_mean': ds['spectrum_gensim_mean'][idx].values,
            'GenSIM_member': ds['spectrum_gensim_member'][idx].mean(
                'ensemble').values,
        }
        for key, values in curves.items():
            frames.append(tidy(
                panel, key, 'line', wavelength,
                np.asarray(values, dtype=np.float64)[1:] * dx_km ** 2,
                'km', unit
            ))
    time = iso(ds.indexes['init_time'] + pd.Timedelta('10d'))
    accs = {
        'Persistence': ds['acc_persist'].values,
        'Deterministic': ds['acc_det'].values,
        'GenSIM_member_median': ds['acc_gensim_member'].median(
            'ensemble').values,
        'GenSIM_mean': ds['acc_gensim_mean'].values,
    }
    for key, values in accs.items():
        frames.append(tidy('e', key, 'line', time, values, 'date', '1'))
    return [save_csv(frames, 'fig02_forecast.csv', out_dir)]


# ---------------------------------------------------------------------
# Figure 3: physical consistency snapshots
# ---------------------------------------------------------------------
def export_fig03(out_dir: Path) -> List[Path]:
    r'''
    Export Figure 3 (snapshots of a 30-year GenSIM simulation).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds_aux = load_aux()
    mask = ds_aux['mask'].values.astype(bool)
    t0 = pd.Timestamp('2024-02-13 03:00')
    times = [t0 + pd.Timedelta(f'{h:d}h') for h in (0, 12, 24)]
    sim = xr.open_zarr(SIMS / 'gensim_sim_extend.zarr').sel(time=times)
    sim = sim.isel(ensemble=0)[['sic', 'sit', 'siu', 'siv']].compute()
    fields = {
        k: unmask(sim[k].values, mask) for k in ['sic', 'sit', 'siu', 'siv']
    }
    deform = deformation(
        fields['siu'][:2], fields['siv'][:2],
        ds_aux['x_coord'].values, ds_aux['y_coord'].values
    )
    coords = aux_coords(ds_aux)
    out = xr.Dataset(
        {
            'sic': var(fields['sic'][:2], ('time', 'y', 'x'), '1',
                       'Sea-ice concentration'),
            'divergence': var(
                pad_cells(deform['divergence'] * 86400),
                ('time', 'y', 'x'), 'day-1',
                'Divergence rate, anchored at the lower-left cell node'),
            'sit_change': var(
                np.diff(fields['sit'], axis=0), ('time', 'y', 'x'),
                'm', 'Change in sea-ice thickness within the following '
                '12 hours'),
        },
        coords={'time': times[:2], **coords}
    )
    out['time'].attrs['long_name'] = 'Snapshot time (UTC)'
    note = (
        'Figure 3 (a, d) concentration, (b, e) divergence rate, (c, f) '
        'thickness change within 12 h, for the two snapshot times. '
        'Divergence is a cell quantity (mesh cell between nodes (y, x) '
        'and (y+1, x+1)) stored at node (y, x); last row and column are '
        'NaN. Fields are NaN outside the model mask.'
    )
    return [save_nc(out, 'fig03_consistency.nc', out_dir,
                    'GenSIM physical consistency snapshots', note)]


# ---------------------------------------------------------------------
# Figure 4: fractal scaling
# ---------------------------------------------------------------------
def tri_area(tri: np.ndarray) -> np.ndarray:
    r'''
    Signed area of triangles.

    Parameters
    ----------
    tri : np.ndarray
        Triangle vertices with shape (n, 3, 2).

    Returns
    -------
    np.ndarray
        Signed areas in m2.
    '''
    return 0.5 * (
        tri[..., 0] * np.roll(tri[..., 1], -1, axis=1)
        - np.roll(tri[..., 0], -1, axis=1) * tri[..., 1]
    ).sum(axis=1)


def tri_total_deformation(
        start_tri: np.ndarray, vel_tri: np.ndarray
) -> np.ndarray:
    r'''
    Total deformation rate of triangles from their vertex velocities.

    Parameters
    ----------
    start_tri : np.ndarray
        Start positions of triangle vertices (n, 3, 2) in m.
    vel_tri : np.ndarray
        Vertex velocities (n, 3, 2) in m s-1.

    Returns
    -------
    np.ndarray
        Total deformation rate in day-1.
    '''
    area = tri_area(start_tri) + 1E-3

    def integral(comp: int, along: int, sign: float) -> np.ndarray:
        v = vel_tri[..., comp]
        p = start_tri[..., along]
        total = 0.5 * ((np.roll(v, -1, axis=1) + v) * (
            np.roll(p, -1, axis=1) - p)).sum(axis=1)
        return sign * total / area

    du_dx, du_dy = integral(0, 1, 1.), integral(0, 0, -1.)
    dv_dx, dv_dy = integral(1, 1, 1.), integral(1, 0, -1.)
    div = du_dx + dv_dy
    shear = ((du_dx - dv_dy) ** 2 + (du_dy + dv_dx) ** 2) ** 0.5
    return (div ** 2 + shear ** 2) ** 0.5 * 86400


def collect_triangles(
        data: dict,
        pos_obs: dict,
        plot_range: pd.DatetimeIndex,
        obs_style: bool,
) -> Dict[str, np.ndarray]:
    r'''
    Collect triangle geometry and deformation of the drawn snapshots.

    Parameters
    ----------
    data : dict
        Tracked feature positions per snapshot (SAR, GenSIM, or neXtSIM).
    pos_obs : dict
        SAR positions, used for the signal-to-noise mask.
    plot_range : pd.DatetimeIndex
        Drawn snapshots.
    obs_style : bool
        If True, use the mask definition of the SAR panel.

    Returns
    -------
    Dict[str, np.ndarray]
        Vertex coordinates, deformation, snapshot index, and pass index.
    '''
    tris, vals, snap, npass = [], [], [], []
    for it, t in enumerate(plot_range):
        for k, sat in enumerate(data[t]):
            if obs_style:
                keep = (sat['snr'] ** 2).mean() > 0.5
            else:
                keep = pos_obs[t][k]['snr'].mean() > 0.5
            if not keep:
                continue
            start = sat['start_pos'][sat['triangles']]
            end = sat['end_pos'][sat['triangles']]
            dt = (sat['end_date'] - sat['start_date']).total_seconds()
            vals.append(tri_total_deformation(start, (end - start) / dt))
            tris.append(start.astype(np.float32))
            snap.append(np.full(len(start), it, dtype=np.int16))
            npass.append(np.full(len(start), k, dtype=np.int16))
    return {
        'tri': np.concatenate(tris), 'value': np.concatenate(vals),
        'snap': np.concatenate(snap), 'pass': np.concatenate(npass)
    }


def structure_fit(
        predictor: np.ndarray, moments: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Fit power laws to the moments (least squares in log-log space).

    Parameters
    ----------
    predictor : np.ndarray
        Spatial or temporal scales.
    moments : np.ndarray
        Moments with shape (scale, moment order).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Exponents (positive for decaying moments) and log10 mean moments.
    '''
    log_pred = np.log10(predictor)
    log_pred = log_pred - log_pred.mean()
    log_mom = np.log10(moments)
    log_mean = log_mom.mean(axis=0)
    coeff = -np.linalg.lstsq(
        log_pred[:, None], log_mom - log_mean, rcond=None
    )[0].squeeze()
    return coeff, log_mean


def export_fig04(out_dir: Path) -> List[Path]:
    r'''
    Export Figure 4 (fractal scaling of GenSIM's dynamics).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    plot_range = pd.date_range('2018-02-16 03:00', '2018-02-25 15:00',
                               freq='12h')
    with open(RESULTS / 'fig_04_sidrr.pk', 'rb') as f:
        pos_obs = pickle.load(f)
    panels = {'sar': (pos_obs, True)}
    for name in ('gensim', 'nextsim'):
        with open(RESULTS / f'fig_04_{name}.pk', 'rb') as f:
            panels[name] = (pickle.load(f), False)
    out = xr.Dataset(coords={
        'snapshot_time': var(
            plot_range.values, ['snapshot'], '', 'Snapshot start time')
    })
    letters = {'sar': 'a', 'gensim': 'b', 'nextsim': 'c'}
    names = {'sar': 'Sentinel-1 SAR', 'gensim': 'GenSIM',
             'nextsim': 'neXtSIM'}
    for name, (data, obs_style) in panels.items():
        col = collect_triangles(data, pos_obs, plot_range, obs_style)
        dim = f'tri_{name}'
        cx = col['tri'][..., 0].mean(axis=1).astype(np.float64)
        cy = col['tri'][..., 1].mean(axis=1).astype(np.float64)
        cc = grid_coords(cx, cy, dims=(dim,), suffix=f'_{name}')
        out[f'{name}_vertex_x'] = var(
            col['tri'][..., 0], (dim, 'vertex'), 'm',
            f'{names[name]} triangle vertex x (north polar stereographic)')
        out[f'{name}_vertex_y'] = var(
            col['tri'][..., 1], (dim, 'vertex'), 'm',
            f'{names[name]} triangle vertex y (north polar stereographic)')
        out[f'{name}_total_deformation'] = var(
            col['value'].astype(np.float32), (dim,), 'day-1',
            f'Total deformation rate of triangle, panel {letters[name]}')
        out[f'{name}_snapshot_index'] = var(
            col['snap'], (dim,), '1',
            'Index into snapshot_time of the plotted 12-hourly snapshot')
        out[f'{name}_pass_index'] = var(
            col['pass'], (dim,), '1', 'Index of the SAR pass in snapshot')
        for key, arr in cc.items():
            if key.startswith(('latitude', 'longitude')):
                out[f'{name}_centroid_{key.split("_")[0]}'] = arr.astype(
                    np.float32)
    # Panel d: histogram
    hist = pd.read_csv(RESULTS / 'fig_05_hist_data.csv', index_col='rate')
    out['rate'] = var(hist.index.values, ['rate'], 'day-1',
                      'Total deformation rate bin centre')
    for name in ('gensim', 'nextsim'):
        out[f'{name}_density'] = var(
            hist[name].values, ['rate'], 'day',
            f'Probability density of total deformation, {names[name]}')
    # Panels e, f: scaling
    scal = {n: xr.open_dataset(RESULTS / f'fig_04_{n}_scaling.nc').load()
            for n in ('gensim', 'nextsim')}
    sel = [4, 9, 14]
    out['moment_order'] = var(
        scal['gensim']['moments'].values[sel], ['q'], '1',
        'Moment order q of the plotted moments')
    out['spatial_scale'] = var(
        scal['gensim']['spatial_scale'].values / 1000, ['L'], 'km',
        'Spatial scale of coarse-graining')
    out['time_scale'] = var(
        scal['gensim']['time_scale'].values / np.timedelta64(1, 'D'),
        ['T'],
        'day', 'Temporal averaging window')
    for name, ds in scal.items():
        total = ds['total'].values
        for tag, dim, pred, mom in (
                ('spatial', 'L', ds['spatial_scale'].values,
                 total[0, :, :]),
                ('temporal', 'T',
                 ds['time_scale'].values / np.timedelta64(1, 'D'),
                 total[:, 0, :])):
            coeff, log_mean = structure_fit(pred, mom)
            log_pred = np.log10(pred) - np.log10(pred).mean()
            fit = np.power(10, log_mean[None, sel]
                           - log_pred[:, None] * coeff[None, sel])
            out[f'{name}_{tag}_moment'] = var(
                mom[:, sel], (dim, 'q'), 'day-q',
                f'Moments of total deformation vs {tag} scale, '
                f'{names[name]}')
            out[f'{name}_{tag}_powerlaw'] = var(
                fit, (dim, 'q'), 'day-q',
                f'Fitted power law of the moments, {names[name]}')
    note = (
        'Figure 4. Panels a-c: total deformation rate on tracked '
        'triangles (one entry per triangle, plotted as flat-coloured '
        'triangles); vertex coordinates are the start positions in the '
        'north polar stereographic projection. Panel d: density of the '
        'total deformation rate at 12 h and 12 km. Panels e and f: '
        'moments q=1, 2, 3 (markers) and fitted power laws (lines) '
        'against the spatial scale (12 h window) and the temporal scale '
        '(12 km), respectively.'
    )
    return [save_nc(out, 'fig04_scaling.nc', out_dir,
                    'Fractal scaling of GenSIM deformation', note)]


# ---------------------------------------------------------------------
# Figure 5: long-term simulation qualities
# ---------------------------------------------------------------------
def export_fig05(out_dir: Path) -> List[Path]:
    r'''
    Export Figure 5 (long-term simulation qualities).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds_aux = load_aux()
    res = xr.open_dataset(RESULTS / 'fig_03_fields.nc').load()
    vol = pd.read_csv(RESULTS / 'fig_03_volume_series.csv', index_col='time',
                      parse_dates=True)
    vol = vol[vol > 0] / 1E3
    vol = vol.loc['1995-01-01':'2024-12-31']
    vol = vol[vol.index.month.isin([4, 9])]
    # Revised: ICESat-2 September values (2019-2023) are drawn; CS2SMOS
    # is only drawn for April.
    vol.loc[vol.index.month == 9, 'smos'] = np.nan
    trans = pd.read_csv(RESULTS / 'fig_03_volume_transport.csv',
                        index_col='time', parse_dates=True)
    trans = trans.loc['1995-01-01':'2024-12-31']
    ext = pd.read_csv(RESULTS / 'fig_app_extent.csv', index_col='time',
                      parse_dates=True)
    trend = estimate_trend(ext.loc['1995':'2024', 'gensim'].dropna())

    out = xr.Dataset(coords=aux_coords(ds_aux))
    out['time_volume'] = var(
        vol.index.values, ['time_volume'], '', 'Month (April, September)')
    names = {'smos': 'CS2/SMOS', 'icesat': 'IceSAT2', 'piomas': 'PIOMAS',
             'nextsim': 'neXtSIM', 'gensim': 'GenSIM'}
    for col, label in names.items():
        out[f'volume_{col}'] = var(
            vol[col].values, ['time_volume'], '1e3 km3',
            f'Monthly mean sea-ice volume, {label} (panel a)')
    out['gensim_thickness_change'] = var(
        res['gensim_change_thick'].values, ('y', 'x'), 'm',
        'Change in winter (Jan-Apr) thickness 2020-2024 minus 2000-2004, '
        'GenSIM (panel b)')
    pio = res['piomas_change_thick']
    out['piomas_latitude'] = var(
        res['lat'].values, ('j', 'i'), 'degrees_north', 'PIOMAS latitude')
    out['piomas_longitude'] = var(
        res['lon'].values, ('j', 'i'), 'degrees_east', 'PIOMAS longitude')
    out['piomas_thickness_change'] = var(
        pio.values, ('j', 'i'), 'm',
        'Change in winter (Jan-Apr) thickness 2020-2024 minus 2000-2004, '
        'PIOMAS on its native grid (panel c)')
    out['time_transport'] = var(
        trans.index.values, ['time_transport'], '', 'Month')
    # Revised panel d: standardised monthly export (z-score); each series
    # minus its mean, divided by its standard deviation (ddof=1) over the
    # months 2000-01 to 2014-12 in which all three series exist.
    cols = ['gensim', 'nextsim', 'obs']
    overlap = trans.loc['2000-01-01':'2014-12-01'].dropna(subset=cols)
    zscore = (trans[cols] - overlap[cols].mean()) / overlap[cols].std(ddof=1)
    obs_end = zscore['obs'].dropna().index.max()
    zscore.loc[zscore.index > obs_end, 'obs'] = np.nan
    corr = {c: float(overlap['obs'].corr(overlap[c]))
            for c in ('gensim', 'nextsim')}
    labels_z = {'gensim': 'GenSIM', 'nextsim': 'neXtSIM',
                'obs': 'observations (Spreen et al., 2020)'}
    for col in cols:
        out[f'transport_zscore_{col}'] = var(
            zscore[col].values, ['time_transport'], '1',
            f'Standardised monthly sea-ice volume export through Fram '
            f'Strait, {labels_z[col]} (panel d); NaN where missing')
    out.attrs['fram_pearson_r_2000_2014_gensim_obs'] = round(
        corr['gensim'], 3)
    out.attrs['fram_pearson_r_2000_2014_nextsim_obs'] = round(
        corr['nextsim'], 3)
    out['trend_window_label_year'] = var(
        2015 + np.arange(10), ['trend_year'], '1',
        'Year label of the trend columns as printed on the axis')
    out['trend_month'] = var(
        np.arange(1, 13), ['trend_month'], '1', 'Calendar month')
    out['gensim_extent_trend'] = var(
        trend['mean'].values / 1E5, ('trend_year', 'trend_month'),
        '1e6 km2 (10 yr)-1',
        '20-year sea-ice extent trend of GenSIM (panel e)')
    note = (
        'Figure 5. Panel a: monthly volume for April (all products) and '
        'September (PIOMAS, neXtSIM, GenSIM), 1995-2024. Panels b, c: '
        'change in winter thickness; GenSIM on the 512 x 512 grid, PIOMAS '
        'on its own (j, i) lat/lon grid. Panel d: monthly Fram Strait '
        'volume export as z-score (standardised over 2000-2014; '
        'observations of Spreen et al., 2020, until 2014). '
        'Panel e: 20-year trend of GenSIM extent per '
        'calendar month; column i is labelled 2015+i in the figure and '
        'covers a 20-year window starting in year 1995+i.'
    )
    return [save_nc(out, 'fig05_longterm.nc', out_dir,
                    'GenSIM long-term simulation qualities', note)]


# ---------------------------------------------------------------------
# Figure 6: ocean-like patterns
# ---------------------------------------------------------------------
def export_fig06(out_dir: Path) -> List[Path]:
    r'''
    Export Figure 6 (long-term ocean-like patterns).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds_aux = load_aux()
    res = xr.open_dataset(RESULTS / 'fig_06_long_term_ocean.nc').load()
    out = xr.Dataset(coords=aux_coords(ds_aux))
    labels = {'gensim': 'GenSIM', 'nextsim': 'neXtSIM',
              'bottom': 'neXtSIM net bottom growth minus bottom melt'}
    letters = {'gensim': 'a', 'nextsim': 'b', 'bottom': 'c'}
    for key in ('gensim', 'nextsim', 'bottom'):
        out[f'{key}_volume_change'] = var(
            res[f'{key}_change'].values * 2 / 1E6, ('y', 'x'),
            '1e-3 km3 day-1',
            f'Volume change per day (dynamic part removed for GenSIM and '
            f'neXtSIM), {labels[key]} (panel {letters[key]})')
    out['era5_t2m_mean'] = var(
        res['mean_temp'].values - 273.15, ('y', 'x'), 'degC',
        'Averaged ERA5 2-metre temperature (panel d); the black contour '
        'is the -1.8 degC isotherm')
    sources = {'gensim': ('GenSIM sea ice', 'e', 'm s-1'),
               'nextsim': ('neXtSIM sea ice', 'f', 'm s-1'),
               'ocean': ('neXtSIM-OPA ocean surface', 'g', 'm s-1'),
               'atm': ('ERA5 10-metre wind', 'h', 'm s-1')}
    for key, (label, letter, unit) in sources.items():
        for comp in ('u', 'v', 'speed'):
            out[f'{key}_{comp}'] = var(
                res[f'{key}_{comp}'].values, ('y', 'x'), unit,
                f'Averaged {label}, {comp} (panel {letter})')
    note = (
        'Figure 6, averaged over 2015-2018 on the 512 x 512 grid '
        '(NaN where masked). Panels a-d: volume change per day; panel d: '
        '2-metre temperature (degC). Panels e-h: speed (background) and '
        'the u/v components from which the streamlines are drawn.'
    )
    return [save_nc(out, 'fig06_ocean.nc', out_dir,
                    'GenSIM long-term ocean-like patterns', note)]


# ---------------------------------------------------------------------
# Figures S2 and S3: score cards
# ---------------------------------------------------------------------
def _scorecard_worker(args: Tuple[int, str]) -> Tuple[int, np.ndarray]:
    r'''
    Squared errors per region for one initialisation time.

    Parameters
    ----------
    args : Tuple[int, str]
        Index of the initialisation time and model name.

    Returns
    -------
    Tuple[int, np.ndarray]
        Index and mean squared error with shape (lead, var, 12), where
        region index 0 is the whole Arctic and 1-11 are the regions.
    '''
    idx, model = args
    names = list(STD.var_names.values)
    path = (
        PRED / 'gensim_patch_2_test_degree_days_tuned.zarr'
        if model == 'gensim'
        else PRED / 'deterministic_test_degree_days.zarr'
    )
    pred = xr.open_zarr(path).sortby('init_time')
    pred = pred.isel(init_time=idx)
    init = pred['init_time'].values
    times = init + pred['lead_time'].values
    truth = xr.open_zarr(TEST_PATH)['datacube']
    truth = truth.sel(var_names=names, time=times).values
    truth = np.moveaxis(truth, 1, 0)
    mean = np.stack(
        [pred[n].mean('ensemble').values for n in names], axis=0
    )
    ice = truth[names.index('sic')] > 0.15
    err = np.where(ice[None], (mean - truth) ** 2, np.nan)
    aux = load_aux()
    regions = aux['regions'].values.reshape(-1)
    regions = regions[aux['mask'].values.reshape(-1) > 0]
    out = np.full((mean.shape[1], len(names), 12), np.nan)
    with np.errstate(all='ignore'):
        out[..., 0] = np.nanmean(err, axis=-1).T
        for reg in range(1, 12):
            out[..., reg] = np.nanmean(
                err[..., regions == reg], axis=-1
            ).T
    return idx, out


def compute_scorecard(workers: int, cache_dir: Path) -> xr.Dataset:
    r'''
    Compute (or load from cache) the score-card MSE tables.

    Parameters
    ----------
    workers : int
        Number of worker processes.
    cache_dir : Path
        Directory for the intermediate cache.

    Returns
    -------
    xr.Dataset
        MSE of GenSIM ensemble mean and of the deterministic model with
        dimensions (init_time, lead_time, var_names, regions).
    '''
    cache = cache_dir / 'scorecard_mse.nc'
    if cache.exists():
        ds = xr.open_dataset(cache, decode_timedelta=False).load()
        lead = pd.to_timedelta(np.arange(ds.sizes['lead_time']) * 12, 'h')
        return ds.assign_coords(lead_time=lead.values)
    pred = xr.open_zarr(PRED / 'gensim_patch_2_test_degree_days_tuned.zarr')
    pred = pred.sortby('init_time')
    n_init = pred.sizes['init_time'] - 1
    coords = {
        'init_time': pred['init_time'].values[:n_init],
        'lead_time': pred['lead_time'].values,
        'var_names': STD.var_names.values, 'regions': np.arange(12)
    }
    dims = ('init_time', 'lead_time', 'var_names', 'regions')
    result = {}
    for model in ('gensim', 'deterministic'):
        arr = np.full([len(v) for v in coords.values()], np.nan)
        jobs = [(i, model) for i in range(n_init)]
        with ProcessPoolExecutor(workers) as pool:
            for idx, val in pool.map(_scorecard_worker, jobs):
                arr[idx] = val
                main_logger.info('%s %d/%d', model, idx, n_init)
        result[f'mse_{model}'] = (dims, arr)
    ds = xr.Dataset(result, coords=coords)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(cache)
    return ds


def export_scorecards(
        out_dir: Path, workers: int = 16, cache_dir: Path = CACHE_DIR
) -> List[Path]:
    r'''
    Export Figures S2 and S3 (RMSE score cards).

    Parameters
    ----------
    out_dir : Path
        Output directory.
    workers : int, optional, default = 16
        Number of worker processes for the error estimation.
    cache_dir : Path, optional
        Directory for intermediate results.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds = compute_scorecard(workers, cache_dir)
    season = xr.DataArray(
        (ds['init_time'].dt.month.values - 1) // 3, dims='init_time'
    )
    scores = {}
    for model in ('gensim', 'deterministic'):
        mse = ds[f'mse_{model}'].isel(lead_time=slice(1, None)) / STD
        total = mse.mean('var_names').expand_dims(var_names=['total'])
        mse = xr.concat([total, mse], dim='var_names')
        seasonal = [mse.mean('init_time')]
        for s in range(4):
            seasonal.append(mse.isel(init_time=(season == s).values).mean(
                'init_time'))
        scores[model] = xr.concat(seasonal, dim='season')
    rel = np.sqrt(scores['gensim']) / np.sqrt(scores['deterministic'])
    improvement = (1 - rel) * 100
    season_names = ['Total', 'JFM', 'AMJ', 'JAS', 'OND']
    var_labels = ['nRMSE'] + [v.upper() for v in STD.var_names.values]
    region_names = ['Arctic'] + [str(r) for r in range(1, 12)]
    lead_h = (improvement['lead_time'] / pd.Timedelta('1h')).values
    paths = []
    for name, regs in (('figS02_scorecard_a.csv', range(0, 6)),
                       ('figS03_scorecard_b.csv', range(6, 12))):
        rows = []
        for r in regs:
            for s, sname in enumerate(season_names):
                for v, vname in enumerate(var_labels):
                    vals = improvement.isel(
                        regions=r, season=s, var_names=v).values
                    rows.append(pd.DataFrame({
                        'region': region_names[r], 'season': sname,
                        'variable': vname, 'lead_time_h': lead_h,
                        'rmse_improvement_percent': vals
                    }))
        path = out_dir / name
        pd.concat(rows).to_csv(path, index=False, float_format='%.8g')
        paths.append(path)
    return paths


# ---------------------------------------------------------------------
# Figure S4: ensemble evolution
# ---------------------------------------------------------------------
def export_figS04(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S4 (ensemble evolution of the divergence).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds_aux = load_aux()
    mask = ds_aux['mask'].values.astype(bool)
    leads = pd.to_timedelta(['12h', '24h', '36h', '48h'])
    pred = xr.open_zarr(PRED / 'gensim_patch_2_test_degree_days_tuned.zarr')
    pred = pred.sel(init_time='2018-02-19T03:00:00', lead_time=leads)
    pred = pred.isel(ensemble=[0, 1])[['siu', 'siv']].compute()
    siu, siv = [
        unmask(pred[k].transpose(
            'ensemble', 'lead_time', 'grid').values, mask)
        for k in ('siu', 'siv')]
    deform = deformation(
        siu, siv, ds_aux['x_coord'].values, ds_aux['y_coord'].values
    )
    out = xr.Dataset(
        {'divergence': var(
            pad_cells(deform['divergence'] * 86400),
            ('member', 'lead_time', 'y', 'x'), 'day-1',
            'Divergence rate, anchored at the lower-left cell node')},
        coords={
            'member': np.array([1, 2]),
            'lead_time': var(leads / pd.Timedelta('1h'), ['lead_time'],
                             'hour', 'Forecast lead time'),
            **aux_coords(ds_aux)}
    )
    note = (
        'Figure S4: divergence rate of ensemble members 1 and 2 (rows) '
        'at lead times 12-48 h (columns, panels a-h) for the forecast '
        'initialised on 2018-02-19 03:00. Cell quantity anchored at '
        'node (y, x); last row and column are NaN.'
    )
    return [save_nc(out, 'figS04_ensemble.nc', out_dir,
                    'Ensemble evolution of divergence', note)]


# ---------------------------------------------------------------------
# Figures S5 and S6: extent, thickness, and area
# ---------------------------------------------------------------------
PRODUCTS = {'osisaf': 'OSISAF', 'nsidc': 'NSIDC', 'piomas': 'PIOMAS',
            'nextsim': 'neXtSIM', 'gensim': 'GenSIM'}


def export_figS05(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S5 (sea-ice extent).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    df = pd.read_csv(RESULTS / 'fig_app_extent.csv', index_col='time',
                     parse_dates=True)
    cycle = df.loc['2015-01-01':'2018-12-31'].groupby(
        df.loc['2015-01-01':'2018-12-31'].index.month).mean()
    trend = {c: estimate_trend(df.loc['1995':'2024', c].dropna())
             for c in df.columns}
    frames = []
    for col, label in PRODUCTS.items():
        for months in ([4], [9]):
            x, y = month_series(df, col, months)
            frames.append(tidy('a', label, 'line', x, y / 1E6, 'date',
                               '1e6 km2'))
        frames.append(tidy('b', label, 'line', np.arange(1, 13),
                           cycle[col].values / 1E6, 'month', '1e6 km2'))
    years = 2015 + np.arange(10)
    for panel, col in (('c', 'osisaf'), ('d', 'gensim')):
        mean = trend[col]['mean'].values / 1E5
        for m in range(12):
            frames.append(tidy(
                panel, f'month_{MONTH_LABELS[m]}{m + 1:02d}', 'cell',
                years, mean[:, m], 'year', '1e6 km2 (10 yr)-1'))
    for col, label in PRODUCTS.items():
        frames.append(tidy(
            'e', label, 'line', years,
            trend[col]['mean'].values[:, 8] / 1E5, 'year',
            '1e6 km2 (10 yr)-1'))
    return [save_csv(frames, 'figS05_extent.csv', out_dir)]


def export_figS06(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S6 (sea-ice thickness and area).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    df = pd.read_csv(RESULTS / 'fig_app_area_thickness.csv',
                     index_col='time', parse_dates=True)
    sub = df.loc['2015-01-01':'2018-12-31']
    cycle = sub.groupby(sub.index.month).mean()
    thick = {'smos': 'CS2/SMOS', 'icesat': 'IceSAT2', 'piomas': 'PIOMAS',
             'nextsim': 'neXtSIM', 'gensim': 'GenSIM'}
    # OSISAF concentration is in percent: 1e8 = 1e6 * 100
    area = {'osisaf': ('OSISAF', 1E8), 'nsidc': ('NSIDC', 1E6),
            'piomas': ('PIOMAS', 1E6), 'nextsim': ('neXtSIM', 1E6),
            'gensim': ('GenSIM', 1E6)}
    frames = []
    for col, label in thick.items():
        months_list = [[4]] if col in ('smos', 'icesat') else [[4], [9]]
        for months in months_list:
            x, y = month_series(df, f'{col}_mean_thickness', months)
            frames.append(tidy('a', label, 'line', x, y, 'date', 'm'))
        frames.append(tidy('b', label, 'line', np.arange(1, 13),
                           cycle[f'{col}_mean_thickness'].values,
                           'month', 'm'))
    for col, (label, div) in area.items():
        for months in ([4], [9]):
            x, y = month_series(df, f'{col}_area', months)
            frames.append(tidy('c', label, 'line', x, y / div, 'date',
                               '1e6 km2'))
        frames.append(tidy('d', label, 'line', np.arange(1, 13),
                           cycle[f'{col}_area'].values / div, 'month',
                           '1e6 km2'))
    return [save_csv(frames, 'figS06_area_thickness.csv', out_dir)]


# ---------------------------------------------------------------------
# Figure S7: sea-ice age
# ---------------------------------------------------------------------
def export_figS07(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S7 (diagnosed sea-ice age).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds_aux = load_aux()
    out = xr.Dataset(coords=aux_coords(ds_aux))
    last = {}
    for model in ('gensim', 'nextsim'):
        for tag, year in (('2000', '2003'), ('2015', '2018')):
            arr = xr.open_dataarray(
                RESULTS / f'{model}_age_{tag}.nc')[-1].values
            when = pd.Timestamp(xr.open_dataarray(
                RESULTS / f'{model}_age_{tag}.nc')['time'].values[-1])
            age = np.where(arr > 0, arr / 365.25, np.nan)
            out[f'{model}_age_{year}'] = var(
                age.astype(np.float32), ('y', 'x'), 'year',
                f'Sea-ice age of {model} on {when:%Y-%m-%d %H:%M}')
            last[(model, year)] = when
    obs_mask = xr.open_dataset(
        OBS / 'iceage_nh_12.5km_20180101_20181231_v4.1.nc'
    ).isel(time=-1)['age_of_sea_ice'].load() < 20
    for year, fname in (('2003', 'iceage_nh_12.5km_20030101_20031231_v4.1'),
                        ('2018', 'iceage_nh_12.5km_20180101_20181231_v4.1')):
        obs = xr.open_dataset(OBS / f'{fname}.nc').isel(time=-1).load()
        age = obs['age_of_sea_ice'].astype(float)
        drawn = np.where((age > 0) & (age < 20), age - 0.6, np.nan)
        if year == '2003':
            drawn = np.clip(drawn, None, 3.9)
        dim = ('y_obs', 'x_obs')
        out[f'nsidc_age_{year}'] = var(
            drawn.astype(np.float32), dim, 'year',
            'NSIDC EASE-Grid sea-ice age as drawn (product age minus '
            f'0.6) on {str(obs.time.item())[:10]}')
        out[f'nsidc_latitude_{year}'] = var(
            obs['latitude'].values, dim, 'degrees_north',
            'NSIDC grid latitude')
        out[f'nsidc_longitude_{year}'] = var(
            obs['longitude'].values, dim, 'degrees_east',
            'NSIDC grid longitude')
        smooth = age.where(obs_mask.values, other=0.).coarsen(
            x=4, y=4, boundary='trim').mean()
        sm_drawn = np.where(smooth > 0, smooth - 0.6, np.nan)
        out[f'nsidc_age_smoothed_{year}'] = var(
            sm_drawn.astype(np.float32), ('y_smooth', 'x_smooth'), 'year',
            '4x4 block-averaged NSIDC age (minus 0.6) used for the '
            'multi-year-ice contour')
        out[f'nsidc_smoothed_x_{year}'] = var(
            smooth['x'].values, ['x_smooth'], 'm',
            'Smoothed grid x (EASE-Grid 2.0 north, LAEA)')
        out[f'nsidc_smoothed_y_{year}'] = var(
            smooth['y'].values, ['y_smooth'], 'm',
            'Smoothed grid y (EASE-Grid 2.0 north, LAEA)')
    note = (
        'Figure S7: sea-ice age in years for the last time step of each '
        'year (GenSIM and neXtSIM on the 512 x 512 grid, NaN where age '
        '<= 0 or masked; NSIDC product on its own 722 x 722 grid with '
        'its latitude/longitude). Panels a, b, c: 2003; d, e, f: 2018. '
        'The black multi-year-ice contour is the level 1 of the age '
        'fields (the smoothed field for NSIDC). The NSIDC values are '
        'those drawn in the figure, i.e. product age minus 0.6; 2003 is '
        'clipped at 3.9.'
    )
    return [save_nc(out, 'figS07_ice_age.nc', out_dir,
                    'Diagnosed sea-ice age', note)]


# ---------------------------------------------------------------------
# Figure S13: coarse resolution
# ---------------------------------------------------------------------
def export_figS13(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S13 (generalisation to other resolutions).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds_aux = load_aux()
    mask = ds_aux['mask'].values.astype(bool)
    xc, yc = ds_aux['x_coord'].values, ds_aux['y_coord'].values
    xl = xc.reshape(64, 8, 64, 8).mean(axis=(1, 3))
    yl = yc.reshape(64, 8, 64, 8).mean(axis=(1, 3))
    mask_lr = (ds_aux['mask'].values.reshape(64, 8, 64, 8).mean(
        axis=(1, 3)) > 0.999)
    date = pd.Timestamp('2024-02-13 03:00')
    hr = xr.open_zarr(SIMS / 'gensim_sim_extend.zarr').sel(time=date)
    hr = hr.isel(ensemble=0)[['siu', 'siv']].compute()
    lr = xr.open_zarr(SIMS / 'gensim_sim_extend_96km.zarr').sel(time=date)
    lr = lr.isel(ensemble=0)[['siu', 'siv']].compute()
    hr_f = {k: unmask(hr[k].values, mask) for k in ('siu', 'siv')}
    lr_f = {k: unmask(lr[k].values, mask_lr) for k in ('siu', 'siv')}
    coarse = {}
    for k, arr in hr_f.items():
        blocks = arr.reshape(64, 8, 64, 8)
        coarse[k] = np.where(mask_lr, np.mean(blocks, axis=(1, 3)), np.nan)
    div_hr = deformation(hr_f['siu'], hr_f['siv'], xc, yc)['divergence']
    div_co = deformation(coarse['siu'], coarse['siv'], xl, yl)[
        'divergence']
    div_lr = deformation(lr_f['siu'], lr_f['siv'], xl, yl)['divergence']
    coords = aux_coords(ds_aux)
    coords.update(grid_coords(xl, yl, dims=('y_lr', 'x_lr'),
                              suffix='_lr'))
    out = xr.Dataset(coords=coords)
    df = pd.read_csv(RESULTS / 'fig_app_volume_coarse.csv',
                     index_col='time', parse_dates=True)
    df = df.loc['2015-01-01':'2025-01-01']
    out['time_volume'] = var(df.index.values, ['time_volume'], '', 'Month')
    for col, label in (('piomas', 'PIOMAS'),
                       ('high_res', 'GenSIM 12 km'),
                       ('low_res', 'GenSIM 96 km')):
        out[f'volume_{col}'] = var(
            df[col].values / 1E6, ['time_volume'], '1e3 km3',
            f'Monthly averaged sea-ice volume, {label} (panel a)')
    for name, arr, dims, letter, label in (
            ('divergence_12km', div_hr, ('y', 'x'), 'b', 'GenSIM 12 km'),
            ('divergence_12km_to_96km', div_co, ('y_lr', 'x_lr'), 'c',
             'GenSIM drift coarse-grained from 12 km to 96 km'),
            ('divergence_96km', div_lr, ('y_lr', 'x_lr'), 'd',
             'GenSIM 96 km')):
        out[name] = var(
            pad_cells(arr * 86400), dims, 'day-1',
            f'Divergence rate on 2024-02-13 03:00, {label} (panel '
            f'{letter}), anchored at the lower-left cell node')
    note = (
        'Figure S13. Panel a: monthly volume, 2015-2025. Panels b-d: '
        'divergence rate at 2024-02-13 03:00 on the 512 x 512 grid (b) '
        'and on the 64 x 64 coarse grid (c, d; coordinates with suffix '
        '_lr are block means of the fine mesh). Cell quantities are '
        'anchored at the lower-left node; last row and column are NaN.'
    )
    return [save_nc(out, 'figS13_coarse.nc', out_dir,
                    'GenSIM at coarse resolution', note)]


# ---------------------------------------------------------------------
# Figures S8, S9: deterministic comparison
# ---------------------------------------------------------------------
def export_figS08(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S8 (GenSIM versus the deterministic model).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds_aux = load_aux()
    df = pd.read_csv(RESULTS / 'fig_app_deterministic_volume.csv',
                     index_col='time', parse_dates=True) / 1E3
    nextsim = pd.read_csv(RESULTS / 'volume_nextsim_native.csv',
                          index_col='time', parse_dates=True) / 1E3
    piomas = pd.read_csv(RESULTS / 'fig_03_volume_series.csv',
                         index_col='time', parse_dates=True)[['piomas']]
    df = df.join(nextsim, how='outer').join(piomas / 1E3, how='outer')
    df = df.loc['1995-01-01':'2024-12-31']
    df = df[df.index.month.isin([4, 9])]
    ds = xr.open_dataset(RESULTS / 'fig_app_deterministic_deform.nc').load()
    out = xr.Dataset(coords=aux_coords(ds_aux))
    out['time_volume'] = var(df.index.values, ['time_volume'], '',
                             'Month (April, September)')
    for col in ('gensim', 'deterministic', 'nextsim', 'piomas'):
        where = ('native mesh' if col != 'piomas' else
                 'CS2SMOS 25 km grid with the common volume mask '
                 '(series of Fig. 3a), ends 2023')
        out[f'volume_{col}'] = var(
            df[col].values, ['time_volume'], '1e3 km3',
            f'Monthly sea-ice volume on the {where}, {col} (panel a); '
            'NaN outside the period of the product')
    for k, name in enumerate(('gensim', 'deterministic')):
        sic = np.nan_to_num(ds['sic'].sel(model=name).values, nan=0.)
        corner_min = np.minimum.reduce([
            sic[:-1, :-1], sic[:-1, 1:], sic[1:, 1:], sic[1:, :-1]])
        total = np.where(corner_min >= 0.15,
                         ds['total'].sel(model=name).values, np.nan)
        out[f'total_deformation_{name}'] = var(
            pad_cells(total),
            ('y', 'x'), 'day-1',
            f'Total deformation rate on {ds.attrs["time"]}, {name} '
            f'(panel {"bc"[k]}), cells with any corner concentration '
            'below 0.15 masked; anchored at the lower-left cell node')
    note = (
        'Figure S8. Panel a: monthly volume for April and September, '
        '1995-2024. Panels b, c: total deformation rate at '
        f'{ds.attrs["time"]}.'
    )
    return [save_nc(out, 'figS08_deterministic.nc', out_dir,
                    'GenSIM versus deterministic model', note)]


def export_figS09(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S9 (Eulerian multifractal scaling).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    mom = pd.read_csv(RESULTS / 'fig_app_eulerian2024_moments.csv')
    fit = pd.read_csv(RESULTS / 'fig_app_eulerian2024_fits.csv')
    mom = mom[mom['method'] == 'fd2024']
    fit = fit[fit['method'] == 'fd2024']
    labels = {'nextsim': 'neXtSIM', 'gensim': 'GenSIM',
              'deterministic': 'Deterministic'}
    frames = []
    for model, label in labels.items():
        m = mom[mom['model'] == model].sort_values('L_km')
        scales = m['L_km'].values
        log_perts = np.log10(scales) - np.log10(scales).mean()
        for q in (1, 2, 3):
            f = fit[(fit['model'] == model) & (fit['q'] == q)]
            frames.append(tidy(
                'a', f'{label}_q{q}_moment', 'scatter', scales,
                m[f'q{q}'].values, 'km', 'day-q'))
            line = np.power(10, f['log_mean'].item()
                            - log_perts * f['beta'].item())
            frames.append(tidy(
                'a', f'{label}_q{q}_powerlaw', 'line', scales, line, 'km',
                'day-q'))
        f = fit[fit['model'] == model].sort_values('q')
        frames.append(tidy(
            'b', label, 'errorbar', f['q'].values, f['beta'].values, '1',
            '1', y_lo=f['beta_min'].values, y_hi=f['beta_max'].values))
        frames.append(tidy(
            'b', f'{label}_curvature_a', 'legend_value', [np.nan],
            [f['a'].iloc[0]], '1', '1'))
    return [save_csv(frames, 'figS09_eulerian_scaling.csv', out_dir)]


# ---------------------------------------------------------------------
# Figure 7: permutation feature importance
# ---------------------------------------------------------------------
IMPORTANCE_GROUPS = [
    'states_initial', 'states_tendency', 'forcing_initial',
    'forcing_target', 'forcing_degree_days', 'forcing_all'
]


def digitise_importance(pdf_path: Path, tmp_dir: Path) -> np.ndarray:
    r'''
    Read the bar colours of the importance figure and invert the colormap.

    The scores of the permutation feature importance were computed on a
    GPU and were never stored; the plotted values are therefore recovered
    from the fill colours of the vector bars in the figure PDF, using the
    inverse of the ``Reds`` colormap with the limits 0 and 1.

    Parameters
    ----------
    pdf_path : Path
        Path to ``fig_app_importance.pdf``.
    tmp_dir : Path
        Directory for the intermediate SVG.

    Returns
    -------
    np.ndarray
        Normalised importance with shape (group, variable, pseudo time).
    '''
    import re
    import subprocess
    import matplotlib
    tmp_dir.mkdir(parents=True, exist_ok=True)
    svg = tmp_dir / 'importance.svg'
    subprocess.run(['pdftocairo', '-svg', str(pdf_path), str(svg)],
                   check=True)
    pat = re.compile(
        r'fill="rgb\(([\d.]+)%, ([\d.]+)%, ([\d.]+)%\)" '
        r'fill-opacity="1" d="M ([\d.]+) ([\d.]+) L ([\d.]+) '
        r'([\d.]+) L ([\d.]+) ([\d.]+) L ([\d.]+) ([\d.]+) Z'
    )
    rects = []
    for m in pat.finditer(svg.read_text()):
        g = [float(v) for v in m.groups()]
        rgb = tuple(round(c * 2.55) for c in g[:3])
        if rgb != (255, 255, 255):
            rects.append((min(g[3::2]), min(g[4::2]), rgb))
    if len(rects) != 720:
        raise ValueError(f'Expected 720 bars, found {len(rects)}')
    cmap = matplotlib.colormaps['Reds']
    lut = np.round(cmap(np.arange(256))[:, :3] * 255)
    x_keys = sorted({round(r[0], 3) for r in rects})
    y_keys = sorted({round(r[1], 3) for r in rects})
    out = np.full((6, 6, 20), np.nan)
    for x0, y0, rgb in rects:
        ix = x_keys.index(round(x0, 3))
        iy = y_keys.index(round(y0, 3))
        dist = np.abs(lut - np.array(rgb)).sum(axis=1)
        out[ix // 20, iy, ix % 20] = (np.argmin(dist) + 0.5) / 256
    return out


def export_fig07(out_dir: Path) -> List[Path]:
    r'''
    Export Figure 7 (permutation feature importance).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    computed = RESULTS / 'fig07_gpu' / 'fig07_importance.csv'
    if computed.exists():
        # Written by compute/fig07_importance_gpu.py (same columns).
        out_path = Path(out_dir) / 'fig07_importance.csv'
        shutil.copyfile(computed, out_path)
        return [out_path]
    main_logger.warning(
        'No %s, falling back to digitising the published figure', computed
    )
    pdf = REPO / 'manuscript/figures/fig_app_importance.pdf'
    scores = digitise_importance(pdf, CACHE_DIR)
    frames = []
    for g, group in enumerate(IMPORTANCE_GROUPS):
        for v, name in enumerate(STD.var_names.values):
            frames.append(tidy(
                group, name.upper(), 'cell', np.arange(20) / 20,
                scores[g, v], 'pseudo_time', '1'
            ))
    return [save_csv(frames, 'fig07_importance.csv', out_dir)]


# ---------------------------------------------------------------------
# Figure S15: learned loss weighting
# ---------------------------------------------------------------------
CKPT_PATH = DATA / 'checkpoints' / 'flow_patch_2_degree_days.ckpt'


def export_figS15(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S15 (learned weighting of the flow matching loss).

    Evaluates only the small learned log-scale network of the trained
    checkpoint on the CPU (1001 pseudo times, 4 resolutions); no GenSIM
    forward pass is needed.

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    import scipy.special
    import torch
    from gensim.embedding import LogScaleModel
    model = LogScaleModel(
        n_embedding=512, n_time_in=1, n_res_in=1, n_augment_in=3,
        n_vars=6
    )
    ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
    state = {k.replace('log_scale_model.', ''): v
             for k, v in ckpt['state_dict'].items() if 'log_scale' in k}
    model.load_state_dict(state, strict=True)
    model.eval()
    labels = torch.zeros([1001, 3])
    pseudo_time = torch.linspace(0, 1, 1001)[:, None]
    resolutions = [12, 24, 48, 96]
    scales = []
    for res in resolutions:
        with torch.no_grad():
            log_scale = model(
                labels=labels,
                resolution=torch.ones(1001, 1) * float(res),
                pseudo_time=pseudo_time
            ).float()
        scales.append(log_scale.exp())
    scales = torch.stack(scales, dim=0)
    errors = (scales[0] ** 2).mean(dim=1).numpy()
    cdf = np.cumsum(errors)
    cdf /= cdf[-1]
    sig = scipy.special.expit(3 * (cdf - 0.5) + 0.5)
    sig = (sig - sig[0]) / (sig[-1] - sig[0])
    time = np.linspace(0, 1, 1001)
    frames = []
    for i, res in enumerate(resolutions):
        weight = 1 / scales[i].pow(2).mean(dim=1).sqrt().numpy()
        frames.append(tidy('a', f'{res:d} km', 'line', time, weight,
                           'pseudo_time', '1'))
    frames.append(tidy('b', 'Uniform', 'line', [0., 20.], [0., 1.],
                       'sampling_step', 'pseudo_time'))
    frames.append(tidy('b', 'mean_s2_12km', 'line', cdf * 20, time,
                       'sampling_step', 'pseudo_time'))
    frames.append(tidy('b', 'Prediction_scheduler', 'line', cdf * 20, sig,
                       'sampling_step', 'pseudo_time'))
    return [save_csv(frames, 'figS15_weighting.csv', out_dir)]


def export_figS17(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S17 (training and validation losses).

    Training losses are smoothed with a running mean over 200 logged
    points (10 000 iterations, centred). Validation values are exported
    as logged. The validation minimum of the deterministic baseline and
    the selected 150 000-iteration checkpoint are legend_value rows
    (x iteration, y validation loss at that iteration).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    hist = pd.read_csv(RESULTS / 'figS17_loss_histories.csv')
    window = 200
    # panel, series, training key, validation key, y unit
    layout = [
        ('a', 'GenSIM', 'gensim_train', 'gensim_val', 'censored_nll'),
        ('b', 'Deterministic', 'det_train', 'det_val', 'gaussian_nll'),
        ('c', 'Deterministic', None, 'det_val_mse', 'mse'),
    ]
    frames = []
    for panel, name, train_key, val_key, unit in layout:
        if train_key is not None:
            tr = hist[hist.series == train_key].sort_values('step')
            smooth = tr['value'].rolling(
                window, center=True, min_periods=1
            ).mean()
            frames.append(tidy(
                panel, f'{name}_training_running_mean', 'line',
                tr['step'].to_numpy(), smooth.to_numpy(),
                'iteration', unit
            ))
        val = hist[hist.series == val_key].sort_values('step')
        frames.append(tidy(
            panel, f'{name}_validation', 'line', val['step'].to_numpy(),
            val['value'].to_numpy(), 'iteration', unit
        ))
        if panel in ('b', 'c'):
            idx_min = val['value'].idxmin()
            idx_ckpt = (val['step'] - 150000).abs().idxmin()
            frames.append(tidy(
                panel, 'validation_minimum', 'legend_value',
                [val.loc[idx_min, 'step']], [val.loc[idx_min, 'value']],
                'iteration', unit
            ))
            frames.append(tidy(
                panel, 'checkpoint_150k', 'legend_value',
                [val.loc[idx_ckpt, 'step']], [val.loc[idx_ckpt, 'value']],
                'iteration', unit
            ))
    return [save_csv(frames, 'figS17_loss_curves.csv', out_dir)]


# ---------------------------------------------------------------------
# Figure S12: differences and regions of Figure 6
# ---------------------------------------------------------------------
S12_REGIONS = {
    1: 'central_arctic', 3: 'chukchi_sea', 5: 'laptev_sea',
    6: 'kara_sea', 7: 'barents_sea', 8: 'east_greenland_sea',
    10: 'hudson_bay', 11: 'canadian_archipelago'
}
S12_CLASSES = [
    'not_analysed', 'growth', 'no_melt', 'melt', 'no_data'
]
S12_THRESHOLD = 0.05  # 1e-3 km3 day-1


def export_figS12(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S12 (differences and regions of Figure 6).

    The region classes follow the sign of the 2015-2018 region-mean
    volume change of GenSIM and neXtSIM at points that are finite in
    neXtSIM and more than 100 km from the coast; they are identical in
    both models.

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    ds_aux = load_aux()
    res = xr.open_dataset(RESULTS / 'fig_06_long_term_ocean.nc').load()
    gen = res['gensim_change'].values * 2 / 1E6
    nxt = res['nextsim_change'].values * 2 / 1E6
    reg = ds_aux['regions'].values
    from scipy.spatial import cKDTree
    sea = ds_aux['mask'].values > 0
    xy = np.c_[ds_aux['x_coord'].values.ravel(),
               ds_aux['y_coord'].values.ravel()]
    land = xy[(~sea).ravel()]
    dist = cKDTree(land).query(xy)[0].reshape(sea.shape)
    valid = np.isfinite(nxt) & np.isfinite(gen) & (dist > 100e3)
    region_id = np.zeros(reg.shape, dtype=np.int8)
    region_class = np.zeros(reg.shape, dtype=np.int8)
    for rid in S12_REGIONS:
        mask = reg == rid
        region_id[mask] = rid
        sel = mask & valid
        if not sel.any():
            region_class[mask] = S12_CLASSES.index('no_data')
            continue
        classes = []
        for field in (gen, nxt):
            val = field[sel].mean()
            if abs(val) < S12_THRESHOLD:
                classes.append('no_melt')
            else:
                classes.append('growth' if val > 0 else 'melt')
        if classes[0] != classes[1]:
            raise ValueError(f'Region {rid}: classes differ {classes}')
        region_class[mask] = S12_CLASSES.index(classes[0])
    out = xr.Dataset(coords=aux_coords(ds_aux))
    out['volume_change_difference'] = var(
        gen - nxt, ('y', 'x'), '1e-3 km3 day-1',
        'Thermodynamic volume change, GenSIM minus neXtSIM, averaged '
        '2015-2018 (panel a)')
    out['speed_difference'] = var(
        (res['gensim_speed'] - res['nextsim_speed']).values, ('y', 'x'),
        'm s-1', 'Ice drift speed, GenSIM minus neXtSIM, averaged '
        '2015-2018 (panel b)')
    out['region_class'] = var(
        region_class, ('y', 'x'), '1',
        'Class of the named regions of Figure 6 (panel c); 0 for all '
        'points outside the named regions',
        flag_values=np.arange(len(S12_CLASSES), dtype=np.int8),
        flag_meanings=' '.join(S12_CLASSES))
    out['region_id'] = var(
        region_id, ('y', 'x'), '1',
        'NSIDC region of the named regions of Figure 6 (panel c); 0 for '
        'all points outside the named regions',
        flag_values=np.array([0] + list(S12_REGIONS), dtype=np.int8),
        flag_meanings=' '.join(['not_named'] + list(S12_REGIONS.values())))
    note = (
        'Figure S12 on the 512 x 512 grid (NaN where masked). Panels a, b: '
        'GenSIM minus neXtSIM, averaged 2015-2018. Panel c: named regions '
        'of Figure 6 (region_id, NSIDC region numbers) with their class '
        '(region_class: 1 growth, 2 no melt, 3 melt, 4 no data, 0 not '
        'analysed), given by the sign of the 2015-2018 mean volume change '
        'at points more than 100 km from the coast; |mean| below '
        '0.05e-3 km3 day-1 is no melt. The classes are identical in '
        'GenSIM and neXtSIM. Each region is drawn in the colour of its '
        'class; the labels sit at the median position of the region.'
    )
    return [save_nc(out, 'figS12_fig6_regions.nc', out_dir,
                    'Differences and regions of Figure 6', note)]


# ---------------------------------------------------------------------
# Figure S14: emergent relationships
# ---------------------------------------------------------------------
S14_PANELS = {
    'a_winter_dsit': ('a', 'm', 'm day-1'),
    'b_summer_dsic': ('b', 'm', 'day-1'),
    'c_summer_melt': ('c', 'm s-1', 'm day-1'),
}
S14_MIN_COUNT = 1000


def export_figS14(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S14 (emergent relationships of air-sea-ice interaction).

    Conditional means (``kind`` mean) and standard deviations (``kind``
    std) in the bins of the predictor, as drawn; bins with fewer than
    1000 samples are not drawn and not exported.

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    df = pd.read_csv(RESULTS / 'b1_emergent_binned.csv')
    df = df[(df['year'].astype(str) == 'all') & (df['stratum'] == 'all')]
    frames = []
    for name, (panel, x_unit, y_unit) in S14_PANELS.items():
        for model in ('neXtSIM', 'GenSIM', 'Deterministic'):
            sel = df[(df['analysis'] == name) & (df['model'] == model)]
            sel = sel[sel['count'] >= S14_MIN_COUNT].sort_values(
                'bin_center')
            for kind in ('mean', 'std'):
                frames.append(tidy(
                    panel, model, kind, sel['bin_center'].values,
                    sel[kind].values, x_unit, y_unit))
    return [save_csv(frames, 'figS14_emergent.csv', out_dir)]


# ---------------------------------------------------------------------
# Figures S10 and S11: February 2018 snapshot and zoomed events
# ---------------------------------------------------------------------
SI_FIELDS = RESULTS / 'si_fields_winter2018.nc'
SNAPSHOT_FEB2018 = pd.Timestamp('2018-02-13 03:00')


def _rev_utils():
    r'''
    Import the revision helpers of the compute scripts.

    Returns
    -------
    module
        ``compute/_revision_utils`` (ridging candidates, clusters).
    '''
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'compute'))
    import _revision_utils
    return _revision_utils


def export_figS10(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S10 (snapshot of 2018-02-13 03:00 UTC).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    rev = _rev_utils()
    ds_aux = load_aux()
    ds = xr.open_dataset(SI_FIELDS)
    ds = ds.sel(time=[SNAPSHOT_FEB2018 + pd.Timedelta(h)
                      for h in ('-12h', '0h', '12h')]).load()
    out = xr.Dataset(coords=aux_coords(ds_aux))
    for name, label in (('nextsim', 'neXtSIM'), ('gensim', 'GenSIM')):
        snap = ds.sel(model=name, time=SNAPSHOT_FEB2018)
        mask, dsit, _, sic_c = rev.ridging_mask(ds, name, SNAPSHOT_FEB2018)
        boxes = rev.clusters(mask)
        assert len(boxes) == 2, (name, boxes)
        sic = snap['sic'].values
        corner_min = np.minimum.reduce([
            sic[:-1, :-1], sic[:-1, 1:], sic[1:, 1:], sic[1:, :-1]])
        total = np.where(corner_min >= 0.15, snap['total'].values, np.nan)
        out[f'sic_{name}'] = var(
            sic, ('y', 'x'), '1', f'Sea-ice concentration, {label} '
            '(panel a)')
        out[f'sit_{name}'] = var(
            snap['sit'].values, ('y', 'x'), 'm',
            f'Sea-ice thickness, {label} (panel b)')
        out[f'total_deformation_{name}'] = var(
            pad_cells(total), ('y', 'x'), 'day-1',
            f'Total deformation rate, {label} (panel c), cells with any '
            'corner concentration below 0.15 masked; anchored at the '
            'lower-left cell node')
        out[f'thickness_change_{name}'] = var(
            pad_cells(np.where(sic_c > 0.15, dsit, np.nan)),
            ('y', 'x'), 'm day-1',
            f'24-hour thickness change (t+12h minus t-12h), {label} '
            '(panel d), cells with mean corner concentration below 0.15 '
            'masked; anchored at the lower-left cell node')
        out[f'ridging_candidate_{name}'] = var(
            np.pad(mask, [(0, 1), (0, 1)]).astype(np.int8), ('y', 'x'),
            '1', f'Ridging candidate (1) of {label}, drawn as black dots '
            'in panels c and d: mean convergence over t-12h, t, t+12h '
            'above 0.05 day-1, 24-hour thickness gain above 0.1 m, '
            'concentration above 0.9; anchored at the lower-left cell '
            'node')
        x_c, y_c = ds_aux['x_coord'].values, ds_aux['y_coord'].values
        out[f'box_x_{name}'] = var(
            np.array([[x_c[i, j] for i, j in [
                (b[0], b[2]), (b[0], b[3]), (b[1], b[3]), (b[1], b[2])]]
                for b in boxes]), ('box', 'corner'), 'm',
            f'x coordinate of the corners of the two largest ridging '
            f'clusters of {label}')
        out[f'box_y_{name}'] = var(
            np.array([[y_c[i, j] for i, j in [
                (b[0], b[2]), (b[0], b[3]), (b[1], b[3]), (b[1], b[2])]]
                for b in boxes]), ('box', 'corner'), 'm',
            f'y coordinate of the corners of the two largest ridging '
            f'clusters of {label}')
        out[f'box_n_candidates_{name}'] = var(
            np.array([b[4] for b in boxes]), ('box',), '1',
            f'Number of ridging candidates in each box, {label}')
    note = (
        'Figure S10. Fields of neXtSIM and of the 30-year GenSIM '
        f'simulation on {SNAPSHOT_FEB2018:%Y-%m-%d %H:%M} UTC: '
        'concentration (a), thickness (b), total deformation rate (c), '
        '24-hour thickness change (d). Ridging candidates and the '
        'boxes of the two largest clusters per model are drawn in '
        'panels a-d. Cell values (c, d, ridging_candidate) are '
        'anchored at the lower-left node of the cell.'
    )
    return [save_nc(out, 'figS10_snapshot_feb2018.nc', out_dir,
                    'Snapshot of 2018-02-13: neXtSIM and GenSIM', note)]


def export_figS11(out_dir: Path) -> List[Path]:
    r'''
    Export Figure S11 (zoomed deformation events).

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    List[Path]
        Written files.
    '''
    rev = _rev_utils()
    ds_aux = load_aux()
    stats = pd.read_csv(RESULTS / 'si_zoom_events_stats.csv')
    ds = xr.open_dataset(SI_FIELDS)
    x_c, y_c = ds_aux['x_coord'].values, ds_aux['y_coord'].values
    n_box = rev.ZOOM_BOX
    out = xr.Dataset(coords=aux_coords(ds_aux))
    first = stats[stats['model'] == 'nextsim'].sort_values('event')
    times = pd.DatetimeIndex(first['time'].values)
    out['event_time'] = var(times.values, ['event'], '', 'Event time (UTC)')
    out['sic_nextsim_20180115'] = var(
        ds['sic'].sel(model='nextsim', time='2018-01-15 03:00').values,
        ('y', 'x'), '1',
        'Concentration of neXtSIM on 2018-01-15 03:00 UTC (panel d)')
    sub = {m: [] for m in ('nextsim', 'gensim')}
    corners_x, corners_y, centre_x, centre_y = [], [], [], []
    node = {k: [] for k in ('x', 'y', 'lat', 'lon')}
    for _, row in first.iterrows():
        y0, x0 = int(row['y0']), int(row['x0'])
        ys, xs = slice(y0, y0 + n_box + 1), slice(x0, x0 + n_box + 1)
        grid = grid_coords(x_c[ys, xs], y_c[ys, xs])
        node['x'].append(grid['x_coord'].values)
        node['y'].append(grid['y_coord'].values)
        node['lat'].append(ds_aux['latitude'].values[ys, xs])
        node['lon'].append(ds_aux['longitude'].values[ys, xs])
        idx = [(y0, x0), (y0, x0 + n_box), (y0 + n_box, x0 + n_box),
               (y0 + n_box, x0)]
        corners_x.append([x_c[i, j] for i, j in idx])
        corners_y.append([y_c[i, j] for i, j in idx])
        centre_x.append(x_c[y0 + n_box // 2, x0 + n_box // 2])
        centre_y.append(y_c[y0 + n_box // 2, x0 + n_box // 2])
        for m in sub:
            sub[m].append(ds['total'].sel(
                model=m, time=row['time']).values[
                y0:y0 + n_box, x0:x0 + n_box])
    labels = {'nextsim': 'neXtSIM', 'gensim': 'GenSIM'}
    for m, label in labels.items():
        arr = np.stack(sub[m]).astype(np.float32)
        arr[~np.isfinite(arr)] = np.nan
        out[f'total_deformation_{m}'] = var(
            arr, ('event', 'yb', 'xb'), 'day-1',
            f'Total deformation rate of {label} in the three boxes '
            '(panels a-c), cells of the box; the node coordinates are '
            'in x_coord_box, y_coord_box')
        p50, p95, share = zip(*[rev.box_stats(a) for a in arr])
        out[f'p95_{m}'] = var(
            np.array(p95), ('event',), 'day-1',
            f'95th percentile of the total deformation rate in the box, '
            f'{label}')
        out[f'share_above_0p1_{m}'] = var(
            np.array(share), ('event',), '1',
            f'Share of box cells with a total deformation rate above '
            f'0.1 day-1, {label}')
    for key, name, units, long_name in (
            ('x', 'x_coord_box', 'm', 'x coordinate of the box nodes'),
            ('y', 'y_coord_box', 'm', 'y coordinate of the box nodes'),
            ('lat', 'latitude_box', 'degrees_north',
             'Latitude of the box nodes'),
            ('lon', 'longitude_box', 'degrees_east',
             'Longitude of the box nodes')):
        out[name] = var(np.stack(node[key]), ('event', 'yn', 'xn'), units,
                        long_name)
    out['box_x'] = var(np.array(corners_x), ('event', 'corner'), 'm',
                       'x coordinate of the box corners (panel d)')
    out['box_y'] = var(np.array(corners_y), ('event', 'corner'), 'm',
                       'y coordinate of the box corners (panel d)')
    out['box_centre_x'] = var(np.array(centre_x), ('event',), 'm',
                              'x coordinate of the box centre')
    out['box_centre_y'] = var(np.array(centre_y), ('event',), 'm',
                              'y coordinate of the box centre')
    note = (
        'Figure S11. Panels a-c: total deformation rate of neXtSIM and '
        'GenSIM in three boxes of 40 x 40 cells (about 500 km) at the '
        'times in event_time, with the 95th percentile and the share of '
        'cells above 0.1 day-1 as stored scalars. Panel d: box '
        'locations (box_x, box_y) on the neXtSIM concentration of '
        '2018-01-15.'
    )
    return [save_nc(out, 'figS11_zoom_events.nc', out_dir,
                    'Zoomed deformation events in winter 2018', note)]


# ---------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------
EXPORTS: Dict[str, Callable[..., List[Path]]] = {
    'fig02': export_fig02,
    'fig03': export_fig03,
    'fig04': export_fig04,
    'fig05': export_fig05,
    'fig06': export_fig06,
    'fig07': export_fig07,
    'scorecards': export_scorecards,
    'figS04': export_figS04,
    'figS05': export_figS05,
    'figS06': export_figS06,
    'figS07': export_figS07,
    'figS08': export_figS08,
    'figS09': export_figS09,
    'figS10': export_figS10,
    'figS11': export_figS11,
    'figS12': export_figS12,
    'figS13': export_figS13,
    'figS14': export_figS14,
    'figS15': export_figS15,
    'figS17': export_figS17,
}


README_TEXT = """\
GenSIM paper: data plotted in the figures
=========================================

Each file contains exactly the values drawn in one figure of the
manuscript (Figures 2-7) or the Supporting Information (Figures S2-S15 and S17),
after the averaging, differencing, and unit conversions done for the
plot. Figure 1 (schematic), Figure S1 (region map), and Figure S16
(schematic of censored flow matching) show no data and are not included.
All files are produced by scripts/export_figure_data.py of the code
repository.

CSV files (tidy long format)
----------------------------
Columns: panel, series, kind, x, y, y_lo, y_hi, x_unit, y_unit.
  panel   panel letter (Figure 7: name of the feature group)
  series  line / variable / model name
  kind    line, scatter, cell (one coloured cell or bar), errorbar,
          legend_value (a number printed in the legend or inset)
  x, y    drawn coordinates; dates are ISO strings (YYYY-MM-DD)
  y_lo/hi error-bar or bound values, empty otherwise
  x_unit, y_unit  units; '1' is dimensionless
Missing values are empty. Exceptions: Figures S2 and S3 use their own
columns (region, season, variable, lead_time_h,
rmse_improvement_percent).

NetCDF files
------------
CF-1.8 with units and long_name for every variable, zlib compressed.
Map fields on the model mesh are stored on the 512 x 512 (y, x) grid
with 2-D coordinates latitude, longitude (degrees) and x_coord, y_coord
(metres, north polar stereographic projection); NaN where masked.
Cell quantities (divergence, total deformation) belong to the mesh cell
between nodes (y, x) and (y+1, x+1) and are stored at node (y, x); the
last row and column are NaN. Flat 'grid' points of the model are
unmasked in row-major (y, x) order.

Files
-----
fig02_forecast.csv  Figure 2, short-term forecast qualities.
  a: RMSE improvement of the GenSIM ensemble mean over the deterministic
     model in percent (cell per variable and lead time 12-240 h).
  b: spread-skill ratio (sqrt(17/16 * ensemble variance) / RMSE of the
     ensemble mean), dimensionless.
  c, d: 10-day power spectra of a 128 x 128 central-Arctic patch
     (c thickness, m2 km2; d u-drift, m2 s-2 km2; |FFT|^2/N^2 times dx^2,
     azimuthally averaged, log-averaged over initialisations) against
     wavelength 1536/k km (k = 1...63): neXtSIM, Deterministic,
     GenSIM_ensemble_mean (spectrum of the ensemble mean), and
     GenSIM_member (mean of the 16 member spectra).
  e: accuracy of the sea-ice extent of the 10-day forecast against the
     valid date (init time + 10 d): Persistence, Deterministic,
     GenSIM_member_median, GenSIM_mean.
fig03_consistency.nc  Figure 3, snapshots of the 30-year simulation.
  sic (a, d), divergence in day-1 (b, e), sit_change in m per 12 h
  (c, f); dimension time = 2024-02-13 03:00 and 15:00 UTC.
fig04_scaling.nc  Figure 4, fractal scaling.
  a-c: total deformation rate (day-1) of every tracked triangle
     (variables sar_*, gensim_*, nextsim_*): vertex coordinates (metres,
     north polar stereographic; dimension vertex), snapshot_index into
     snapshot_time (12-hourly, 2018-02-16 03:00 to 2018-02-25 15:00),
     pass_index, and centroid latitude/longitude. Only triangles that
     pass the signal-to-noise filter of the figure are included.
  d: probability density (day) of the total deformation rate at 12 h and
     12 km against rate (day-1).
  e, f: moments q = 1, 2, 3 (day-q; markers) and fitted power laws
     (lines) at the plotted scales: *_spatial_* against spatial scale L
     (km, 12 h window) and *_temporal_* against temporal scale T (days,
     12 km scale).
fig05_longterm.nc  Figure 5, long-term simulation.
  a: monthly volume (1e3 km3) for April (all products, CS2SMOS in April
     only) and September (PIOMAS, neXtSIM, GenSIM, ICESat-2 2019-2023),
     dimension time_volume.
  b, c: change in winter (Jan-Apr) thickness 2020-2024 minus 2000-2004
     (m); GenSIM on the model grid, PIOMAS on its own (j, i) grid with
     piomas_latitude/longitude.
  d: z-scores of the monthly volume export through Fram Strait of
     GenSIM, neXtSIM, and the observation-based estimate of Spreen et al.
     (2020; ends August 2014, NaN gaps), standardised over 2000-2014
     (variables transport_zscore_*); the Pearson correlations of GenSIM
     and neXtSIM with the observations are global attributes.
  e: 20-year trend of the GenSIM extent (1e6 km2 per 10 yr) per month;
     column i carries the axis label 2015 + i (trend_window_label_year).
fig06_ocean.nc  Figure 6, ocean-like patterns, average 2015-2018.
  a-c: volume change per day in 1e-3 km3 day-1 (GenSIM, neXtSIM,
     neXtSIM net bottom growth minus melt); d: ERA5 2-metre temperature
     (degC; the contour in the figure is the -1.8 degC isotherm).
  e-h: speed (m s-1) of GenSIM sea ice, neXtSIM sea ice, neXtSIM-OPA
     ocean surface, ERA5 10-m wind; *_u and *_v are the components from
     which the streamlines are drawn. Ice-free cells are NaN and are
     drawn white.
fig07_importance.csv  Figure 7, permutation feature importance.
  panel = feature group (states_initial, states_tendency,
  forcing_initial, forcing_target, forcing_degree_days, forcing_all),
  series = output variable, x = pseudo time (0-0.95), y = normalised
  importance (0 to 1). Recomputed with paper/compute/fig07_importance_gpu.py
  of the GenSIM repository (released weights, 2048 samples, seed 42, one
  A6000 GPU, bf16), because the scores of the published figure were not
  saved. They agree with the values read back from the colours of the
  published figure to within 0.012 (mean absolute difference 0.001).
figS02_scorecard_a.csv, figS03_scorecard_b.csv  Figures S2 and S3.
  RMSE improvement (percent) of the GenSIM ensemble mean over the
  deterministic model, 100 * (1 - RMSE_GenSIM / RMSE_det), for region
  (Arctic = all ice-covered points; 1-5 in S2 and 6-11 in S3),
  season (Total, JFM, AMJ, JAS, OND), variable (nRMSE = normalised
  mean over the six variables; SIT, SIC, SID, SIU, SIV, SNT) and
  lead_time_h = 12 ... 240.
figS04_ensemble.nc  Figure S4. divergence (day-1) for ensemble members 1
  and 2 and lead times 12-48 h, forecast initialised 2018-02-19 03:00.
figS05_extent.csv  Figure S5, sea-ice extent (1e6 km2).
  a: April and September series 1995-2024 (OSISAF, NSIDC, PIOMAS,
  neXtSIM, GenSIM); b: mean seasonal cycle 2015-2018 (x = month);
  c, d: 20-year trend (1e6 km2 per 10 yr) of OSISAF and GenSIM, series
  month_<letter><number>, x = year label as on the axis (column i = 2015
  + i; the window starts in 1995 + i); e: September trend per product.
figS06_area_thickness.csv  Figure S6. a: average thickness (m) for April
  (and September except CS2/SMOS and IceSAT2); b: its seasonal cycle
  2015-2018; c, d: area (1e6 km2), same layout. All area series are in
  1e6 km2; the OSISAF source field is in percent, so its sum is divided
  by 1e8 (1e6 and the conversion from percent to a fraction).
figS07_ice_age.nc  Figure S7, sea-ice age (years) of the last time step
  of 2003 and 2018 (GenSIM and neXtSIM on the model grid; NSIDC on its
  own 722 x 722 grid with nsidc_latitude/longitude, drawn as product age
  minus 0.6; nsidc_age_smoothed_* is the 4 x 4 block mean used for the
  contour, on the grid nsidc_smoothed_x/y in EASE-Grid 2.0 metres).
figS13_coarse.nc  Figure S13. a: monthly volume 2015-2025 (1e3 km3). b-d:
  divergence rate (day-1) on 2024-02-13 03:00 for GenSIM 12 km (b,
  512 x 512), the 12 km drift coarse-grained to 96 km (c), and GenSIM
  96 km (d) on the 64 x 64 grid with latitude_lr/longitude_lr.
figS08_deterministic.nc  Figure S8. a: April and September volume
  (1e3 km3) 1995-2024 for GenSIM and the deterministic baseline on the
  native mesh, neXtSIM (1995-2018), and PIOMAS (CS2SMOS 25 km grid, common
  volume mask, ends 2023); NaN where a product has no data; b, c: total deformation rate (day-1) on
  2024-02-13 03:00, cells with any corner concentration < 0.15 masked.
figS09_eulerian_scaling.csv  Figure S9 (spatial Eulerian scaling,
  Dec 2017 - Mar 2018). a: moments (scatter; day-q) and fitted power laws
  (line) per model and q against scale (km); b: structure function
  beta(q) with error-bar range (y_lo, y_hi); legend_value rows give the
  curvature a. The markers of b are shifted horizontally by -0.06, 0,
  +0.06 (neXtSIM, GenSIM, Deterministic) in the figure.
figS10_snapshot_feb2018.nc  Figure S10, neXtSIM and GenSIM (30-year
  simulation) on 2018-02-13 03:00 UTC as <variable>_nextsim / _gensim:
  sic (a) and sit (b) on nodes; total_deformation (c; masked where any
  corner concentration < 0.15); thickness_change (d; 24-h change,
  t+12 h minus t-12 h; masked where the cell concentration < 0.15);
  ridging_candidate (0/1; the black dots in c, d: mean convergence over
  +-12 h > 0.05 day-1, 24-h thickness gain > 0.1 m, concentration > 0.9);
  box_x, box_y, box_n_candidates (boxes of the two largest clusters).
  Cell values are stored at the lower-left node (last row and column NaN).
figS11_zoom_events.nc  Figure S11, three deformation events (dimension
  event, event_time). total_deformation_{nextsim,gensim}: 40 x 40-cell
  sub-fields with node coordinates x_coord_box, y_coord_box, latitude_box,
  longitude_box; p95_* and share_above_0p1_* are the numbers printed below
  the panels; panel d: sic_nextsim_20180115 on the full grid with box_x,
  box_y, box_centre_x, box_centre_y.
figS12_fig6_regions.nc  Figure S12 on the 512 x 512 grid (NaN where
  masked). a, b: GenSIM minus neXtSIM of the 2015-2018 mean
  thermodynamic volume change (volume_change_difference; 1e-3 km3 day-1)
  and drift speed (speed_difference; m s-1). c: regions of Figure 6;
  region_id is the NSIDC region number and region_class the class
  (0 not_analysed, 1 growth, 2 no_melt, 3 melt, 4 no_data; see the flag
  attributes). The class follows the sign of the 2015-2018 regional mean
  volume change at points more than 100 km from the coast; an absolute
  mean below 0.05e-3 km3 day-1 is no melt. The Canadian Archipelago has no
  valid points (no_data). The classes are identical in both models.
figS14_emergent.csv  Figure S14, emergent relationships 2015-2018 of
  neXtSIM, GenSIM, Deterministic (tidy CSV). panel a: winter (Nov-Apr)
  thickness change vs thickness; b: summer (Jun-Aug) concentration change
  vs thickness; c: summer melt vs drift speed; kind = mean or std within
  bins of the predictor; only bins with at least 1000 samples.
figS15_weighting.csv  Figure S15. a: average weighting against pseudo
  time for 12, 24, 48, 96 km; b: pseudo time against sampling step for
  uniform, the learned variance (12 km), and the prediction scheduler.
figS17_loss_curves.csv  Figure S17, training and validation losses (tidy
  CSV). x = training iteration; y_unit = censored_nll, gaussian_nll, or mse.
  a: GenSIM; b: Gaussian NLL of the deterministic baseline; c: its
  validation MSE. *_training_running_mean is the 10 000-iteration running
  mean of the 1995-2014 training loss; *_validation the 2015 validation
  loss. legend_value rows (b, c): iteration and validation loss of the
  validation minimum (dotted line) and of the 150k checkpoint (dashed).
"""


def write_readme(out_dir: Path) -> Path:
    r'''
    Write the README of the figure data.

    Parameters
    ----------
    out_dir : Path
        Output directory.

    Returns
    -------
    Path
        Path of the README.
    '''
    path = out_dir / 'README.txt'
    path.write_text(README_TEXT)
    return path


def pack(out_dir: Path, tar_path: Path) -> None:
    r'''
    Pack the exported files into a gzipped tar archive.

    Parameters
    ----------
    out_dir : Path
        Directory with the exported files.
    tar_path : Path
        Path of the archive.
    '''
    with tarfile.open(tar_path, 'w:gz') as tar:
        for path in sorted(out_dir.iterdir()):
            tar.add(path, arcname=f'{out_dir.name}/{path.name}')
    main_logger.info('Wrote %s', tar_path)


def main(argv: Optional[Sequence[str]] = None) -> None:
    r'''
    Run the selected exports.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments.
    '''
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    parser.add_argument('--cache-dir', type=Path, default=CACHE_DIR)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--figs', nargs='*', default=list(EXPORTS))
    parser.add_argument('--pack', action='store_true')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for key in args.figs:
        func = EXPORTS[key]
        if key == 'scorecards':
            func(args.out_dir, args.workers, args.cache_dir)
        else:
            func(args.out_dir)
    write_readme(args.out_dir)
    if args.pack:
        pack(args.out_dir, args.out_dir.parent / 'figure_data.tar.gz')


if __name__ == '__main__':
    main()
