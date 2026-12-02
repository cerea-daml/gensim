#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Helpers shared by the compute scripts of the revision figures.

Several scripts append their own section below; each section has a
header comment. No private (``patched_diffusion``) imports.

Sections
--------
* Snapshot and zoom figures (S10, S11): fields on the 512 x 512 grid,
  contour-integral deformation, ridging candidates, event selection.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional, Tuple

# External modules
import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

# Internal modules
from _utils import unmask_dataarray

main_logger = logging.getLogger(__name__)
__all__ = [
    'open_gensim_free', 'open_nextsim_test', 'get_fields', 'cell_mean',
    'ridging_mask', 'clusters', 'box_stats', 'select_events',
    'SI_VARS', 'CONV_THRES', 'DSIT_THRES', 'SIC_MIN', 'MIN_CELLS',
    'ZOOM_BOX', 'ZOOM_STRIDE', 'ZOOM_EVENTS',
    'REGION_IDS', 'unmask_array', 'coast_distance_mask', 'offshore_mask',
    'advective_divergence', 'thermodynamic_source', 'accumulate_bins',
    'region_classes',
]


# ---------------------------------------------------------------------
# Snapshot and zoom figures (S10, S11)
# ---------------------------------------------------------------------
SI_VARS = ['sic', 'sit', 'siu', 'siv']
CONV_THRES, DSIT_THRES, SIC_MIN = 0.05, 0.1, 0.9
MIN_CELLS = 10
ZOOM_BOX, ZOOM_STRIDE, ZOOM_EVENTS = 40, 20, 3

_IDX = np.stack(
    np.meshgrid(np.arange(512), np.arange(512), indexing='xy'), axis=0
)
_IDX_RECT = np.stack((
    _IDX[:, :-1, :-1], _IDX[:, :-1, 1:], _IDX[:, 1:, 1:], _IDX[:, 1:, :-1]
), axis=-1)


def open_gensim_free(sim_dir: Path) -> xr.Dataset:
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

    Examples
    --------
    >>> ds = open_gensim_free(Path('simulations'))  # doctest: +SKIP
    '''
    ds_first = xr.open_zarr(Path(sim_dir) / 'gensim_sim.zarr')
    ds_extend = xr.open_zarr(Path(sim_dir) / 'gensim_sim_extend.zarr')
    return xr.concat((
        ds_first.sel(time=slice(None, '2015-01-01 03:00')), ds_extend
    ), dim='time').squeeze('ensemble')


def open_nextsim_test(test_zarr: Path) -> xr.DataArray:
    r'''
    Open the neXtSIM datacube of the test split (covers 2018).

    Parameters
    ----------
    test_zarr : Path
        ``test.zarr`` (masked grid, dims time, var_names, grid).

    Returns
    -------
    xr.DataArray
        The ``datacube`` variable.

    Examples
    --------
    >>> cube = open_nextsim_test(Path('test.zarr'))  # doctest: +SKIP
    '''
    return xr.open_zarr(test_zarr)['datacube']


def _estimate_deform(
        siu: xr.DataArray, siv: xr.DataArray,
        x_coord: xr.DataArray, y_coord: xr.DataArray,
) -> xr.Dataset:
    r'''
    Contour-integral deformation rates (1/s) of the cells.

    Parameters
    ----------
    siu, siv : xr.DataArray
        Drift (m/s) at the four corners ``abcd`` of each cell.
    x_coord, y_coord : xr.DataArray
        Corner coordinates (m).

    Returns
    -------
    xr.Dataset
        Divergence, shear, and total deformation rate.
    '''
    def _roll(arr: xr.DataArray) -> xr.DataArray:
        return arr.roll(abcd=-1)

    area = 0.5 * (
        x_coord * _roll(y_coord) - _roll(x_coord) * y_coord
    ).sum('abcd', skipna=False)
    du_x = (0.5 * (_roll(siu) + siu) * (_roll(y_coord) - y_coord)
            ).sum('abcd', skipna=False) / area
    du_y = -(0.5 * (_roll(siu) + siu) * (_roll(x_coord) - x_coord)
             ).sum('abcd', skipna=False) / area
    dv_x = (0.5 * (_roll(siv) + siv) * (_roll(y_coord) - y_coord)
            ).sum('abcd', skipna=False) / area
    dv_y = -(0.5 * (_roll(siv) + siv) * (_roll(x_coord) - x_coord)
             ).sum('abcd', skipna=False) / area
    div = du_x + dv_y
    shear = ((du_x - dv_y)**2 + (du_y + dv_x)**2)**0.5
    total = (div**2 + shear**2)**0.5
    return xr.Dataset({'divergence': div, 'shear': shear, 'total': total})


def get_fields(
        src: object, source: str, time: pd.Timestamp, ds_aux: xr.Dataset,
) -> xr.Dataset:
    r'''
    Deformation (1/day, 511 x 511 cells) plus sic and sit (512 x 512).

    Parameters
    ----------
    src : xr.Dataset or xr.DataArray
        GenSIM simulation (``source='gensim'``) or neXtSIM datacube.
    source : str
        Either ``'nextsim'`` or ``'gensim'``.
    time : pd.Timestamp
        Time to read.
    ds_aux : xr.Dataset
        Auxiliary dataset with mask and mesh.

    Returns
    -------
    xr.Dataset
        Variables divergence, shear, total (dims yc, xc), sic, sit.

    Examples
    --------
    >>> f = get_fields(cube, 'nextsim', t, ds_aux)  # doctest: +SKIP
    '''
    if source == 'nextsim':
        vals = src.sel(time=time, var_names=SI_VARS).values
        snap = xr.Dataset({
            v: xr.DataArray(vals[i], dims='grid')
            for i, v in enumerate(SI_VARS)
        })
    else:
        snap = src[SI_VARS].sel(time=time).load()
        snap = snap.drop_vars(['time', 'ensemble'], errors='ignore')
    snap = unmask_dataarray(snap, ds_aux).load()
    sel = dict(
        y=xr.DataArray(_IDX_RECT[1], dims=('yc', 'xc', 'abcd')),
        x=xr.DataArray(_IDX_RECT[0], dims=('yc', 'xc', 'abcd')),
    )
    deform = _estimate_deform(
        snap['siu'].isel(**sel), snap['siv'].isel(**sel),
        ds_aux['x_coord'].isel(**sel), ds_aux['y_coord'].isel(**sel),
    ) * 86400
    deform['sic'] = snap['sic']
    deform['sit'] = snap['sit']
    return deform.drop_vars('time', errors='ignore')


def cell_mean(arr: np.ndarray) -> np.ndarray:
    r'''
    Average a (512, 512) node field to the 511 x 511 cell grid.

    Parameters
    ----------
    arr : np.ndarray
        Node values.

    Returns
    -------
    np.ndarray
        Mean of the four corners of each cell.

    Examples
    --------
    >>> cell_mean(np.ones((512, 512))).shape
    (511, 511)
    '''
    return 0.25 * (arr[:-1, :-1] + arr[:-1, 1:] + arr[1:, 1:]
                   + arr[1:, :-1])


def ridging_mask(
        ds: xr.Dataset, model: str, time: pd.Timestamp,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r'''
    Ridging candidates of one model at one time (511 x 511 cells).

    A cell is a candidate if the mean convergence over t-12h, t, t+12h
    exceeds 0.05 per day, the 24-hour thickness gain (t+12h minus t-12h)
    exceeds 0.1 m, and the concentration exceeds 0.9.

    Parameters
    ----------
    ds : xr.Dataset
        Fields with dims (model, time) as written by the compute scripts.
    model : str
        Model name.
    time : pd.Timestamp
        Central time.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Mask, 24-hour thickness change (m), mean convergence (1/day), and
        cell-mean concentration.

    Examples
    --------
    >>> mask, dsit, conv, sic = ridging_mask(ds, 'gensim', t)
    ... # doctest: +SKIP
    '''
    before = time - pd.Timedelta('12h')
    after = time + pd.Timedelta('12h')
    d = ds.sel(model=model)
    conv = np.mean([
        np.clip(-d['divergence'].sel(time=x).values, 0, None)
        for x in (before, time, after)], axis=0)
    dsit = cell_mean(d['sit'].sel(time=after).values
                     - d['sit'].sel(time=before).values)
    sic = cell_mean(d['sic'].sel(time=time).values)
    mask = (conv > CONV_THRES) & (dsit > DSIT_THRES) & (sic > SIC_MIN)
    return mask, dsit, conv, sic


def clusters(
        mask: np.ndarray, n: int = 2,
) -> List[Tuple[int, int, int, int, int]]:
    r'''
    Bounding boxes of the n largest clusters of a candidate mask.

    Parameters
    ----------
    mask : np.ndarray
        Boolean candidate mask.
    n : int, optional, default = 2
        Number of clusters.

    Returns
    -------
    List[Tuple[int, int, int, int, int]]
        (y0, y1, x0, x1, n_cells) per cluster with at least
        ``MIN_CELLS`` candidates; y1 and x1 are exclusive.

    Examples
    --------
    >>> boxes = clusters(mask)  # doctest: +SKIP
    '''
    lab, n_lab = ndimage.label(ndimage.binary_dilation(mask, iterations=1))
    sizes = ndimage.sum(mask, lab, range(1, n_lab + 1))
    boxes = []
    for k in np.argsort(sizes)[::-1][:n]:
        if sizes[k] < MIN_CELLS:
            continue
        ys, xs = np.where(lab == k + 1)
        boxes.append((int(ys.min()), int(ys.max() + 1), int(xs.min()),
                      int(xs.max() + 1), int(sizes[k])))
    return boxes


def box_stats(total: np.ndarray) -> Tuple[float, float, float]:
    r'''
    Median, 95th percentile, and share of cells above 0.1 per day.

    Parameters
    ----------
    total : np.ndarray
        Total deformation rate in a box (NaN are ignored).

    Returns
    -------
    Tuple[float, float, float]
        p50, p95, and share of cells above 0.1 per day.

    Examples
    --------
    >>> box_stats(np.array([0.05, 0.2, 0.4]))[2]
    0.6666666666666666
    '''
    v = total[np.isfinite(total)]
    return (float(np.percentile(v, 50)), float(np.percentile(v, 95)),
            float((v > 0.1).mean()))


def select_events(
        total: np.ndarray, sic: np.ndarray, times: np.ndarray,
        n_events: int = ZOOM_EVENTS, box: int = ZOOM_BOX,
        stride: int = ZOOM_STRIDE, min_days: float = 2.,
) -> List[Tuple[float, int, int, int]]:
    r'''
    Select the zoom events (box, time) with the strongest deformation.

    Candidate boxes lie on a stride grid inside the pack (mean sic above
    0.9 in both models over the whole period). The score of a (box, time)
    pair is the smaller of the two models' 95th percentile of the total
    deformation. Events are the best pairs with disjoint boxes and times
    at least ``min_days`` apart.

    Parameters
    ----------
    total : np.ndarray
        Total deformation (model, time, 511, 511).
    sic : np.ndarray
        Concentration (model, time, 512, 512).
    times : np.ndarray
        Times (datetime64).
    n_events : int, optional, default = 3
        Number of events.
    box : int, optional, default = 40
        Box size in cells.
    stride : int, optional, default = 20
        Stride of the candidate boxes in cells.
    min_days : float, optional, default = 2.
        Minimum distance between events in time.

    Returns
    -------
    List[Tuple[float, int, int, int]]
        (score, y0, x0, time index) per event.

    Examples
    --------
    >>> events = select_events(tot, sic, times)  # doctest: +SKIP
    '''
    n_time = len(times)
    scores = []
    for y0 in range(0, 511 - box, stride):
        for x0 in range(0, 511 - box, stride):
            s = sic[:, :, y0:y0 + box + 1, x0:x0 + box + 1]
            if not np.isfinite(s).all() or s.mean() < 0.9:
                continue
            q = np.nanpercentile(
                total[:, :, y0:y0 + box, x0:x0 + box].reshape(
                    2, n_time, -1), 95, axis=-1)
            q = np.minimum(q[0], q[1])
            scores.extend((q[k], y0, x0, k) for k in range(n_time))
    scores.sort(reverse=True)
    events: List[Tuple[float, int, int, int]] = []
    for sc, y0, x0, k in scores:
        if any(abs(y0 - e[1]) < box and abs(x0 - e[2]) < box
               for e in events):
            continue
        if any(abs((times[k] - times[e[3]]) / np.timedelta64(1, 'D'))
               < min_days for e in events):
            continue
        events.append((float(sc), y0, x0, k))
        if len(events) == n_events:
            break
    return events


# ---------------------------------------------------------------------
# Fig. 6 regions and emergent relationships (S12, S14)
# ---------------------------------------------------------------------
SECONDS_PER_DAY = 86400.
REGION_IDS = {
    'Central Arctic': 1, 'Chukchi Sea': 3, 'Laptev Sea': 5,
    'Kara Sea': 6, 'Barents Sea': 7, 'East Greenland Sea': 8,
    'Hudson Bay': 10, 'Canadian Archipelago': 11,
}
NO_MELT_THRESHOLD = 0.05  # 1e-3 km3 day-1


def unmask_array(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    r'''
    Put the flat, masked grid onto the row-major (y, x) grid.

    Parameters
    ----------
    array : np.ndarray
        Array with the flat, masked grid as last dimension.
    mask : np.ndarray
        Boolean array of shape (ny, nx), True at retained points.

    Returns
    -------
    np.ndarray
        Array with trailing dimensions (ny, nx), NaN where masked.

    Examples
    --------
    >>> unmask_array(np.ones((2, 3)), np.eye(2, dtype=bool))
    ... # doctest: +SKIP
    '''
    ny, nx = mask.shape
    out = np.full(array.shape[:-1] + (ny * nx,), np.nan, dtype=np.float32)
    out[..., mask.reshape(-1)] = array
    return out.reshape(array.shape[:-1] + (ny, nx))


def coast_distance_mask(
        ds_aux: xr.Dataset, min_distance: float = 100e3
) -> np.ndarray:
    r'''
    Sea points farther than ``min_distance`` from the nearest land cell.

    The distance is the Euclidean distance of the projected cell centres
    (``x_coord``, ``y_coord``) to the nearest land cell; this is the
    filter behind the correlations of the text of Fig. 6 and Fig. S12.

    Parameters
    ----------
    ds_aux : xr.Dataset
        Auxiliary dataset with ``mask``, ``x_coord`` and ``y_coord``.
    min_distance : float, optional, default = 100e3
        Minimum distance to the coast in m.

    Returns
    -------
    np.ndarray
        Boolean array (y, x).

    Examples
    --------
    >>> far = coast_distance_mask(load_aux(path))  # doctest: +SKIP
    '''
    from scipy.spatial import cKDTree
    sea = ds_aux['mask'].values > 0
    xy = np.c_[ds_aux['x_coord'].values.ravel(),
               ds_aux['y_coord'].values.ravel()]
    dist = cKDTree(xy[(~sea).ravel()]).query(xy)[0].reshape(sea.shape)
    return dist > min_distance


def offshore_mask(ds_aux: xr.Dataset, min_distance: float = 100e3):
    r'''
    Sea cells farther than ``min_distance`` from the coast (index space).

    Euclidean distance transform in index space with the median grid
    spacing; cells at the domain boundary count as open ocean.

    Parameters
    ----------
    ds_aux : xr.Dataset
        Auxiliary dataset with ``mask``, ``dx`` and ``dy``.
    min_distance : float, optional, default = 100e3
        Minimum distance to the coast in m.

    Returns
    -------
    np.ndarray
        Boolean array (y, x).

    Examples
    --------
    >>> offshore = offshore_mask(load_aux(path))  # doctest: +SKIP
    '''
    sea = ds_aux['mask'].values > 0
    sampling = (float(np.median(ds_aux['dy'].values)),
                float(np.median(ds_aux['dx'].values)))
    dist = ndimage.distance_transform_edt(sea, sampling=sampling)
    return dist > min_distance


def _face_mean_np(arr: np.ndarray, axis: int) -> np.ndarray:
    r'''Mean of cell i and i+1 along ``axis``, zero at the last index.'''
    out = np.zeros_like(arr)
    lo = [slice(None)] * arr.ndim
    hi = [slice(None)] * arr.ndim
    lo[axis], hi[axis] = slice(None, -1), slice(1, None)
    out[tuple(lo)] = 0.5 * (arr[tuple(lo)] + arr[tuple(hi)])
    return out


def advective_divergence(
        q: np.ndarray, u: np.ndarray, v: np.ndarray, dx: np.ndarray,
        dy: np.ndarray, sea: np.ndarray
) -> np.ndarray:
    r'''
    Flux divergence of ``q u`` with a centred finite-volume scheme.

    The flux through a cell face is the mean flux of both cells times
    the mean face length. Faces to land cells and at the domain boundary
    are closed.

    Parameters
    ----------
    q : np.ndarray
        Quantity per unit area, shape (..., y, x), NaN treated as zero.
    u, v : np.ndarray
        Drift along x and y in m s-1, NaN treated as zero.
    dx, dy : np.ndarray
        Cell widths in m, shape (y, x).
    sea : np.ndarray
        Boolean sea mask (y, x).

    Returns
    -------
    np.ndarray
        Divergence in units of ``q`` per second, NaN over land.

    Examples
    --------
    >>> div = advective_divergence(vol, u, v, dx, dy, sea)
    ... # doctest: +SKIP
    '''
    flux_x = np.where(sea, np.nan_to_num(q) * np.nan_to_num(u), 0.)
    flux_y = np.where(sea, np.nan_to_num(q) * np.nan_to_num(v), 0.)
    open_x, open_y = sea.copy(), sea.copy()
    open_x[:, :-1] &= sea[:, 1:]
    open_x[:, -1] = False
    open_y[:-1] &= sea[1:]
    open_y[-1] = False
    tr_x = np.where(
        open_x, _face_mean_np(flux_x, -1) * _face_mean_np(dy, -1), 0.)
    tr_y = np.where(
        open_y, _face_mean_np(flux_y, -2) * _face_mean_np(dx, -2), 0.)
    out = tr_x + tr_y
    out[..., :, 1:] -= tr_x[..., :, :-1]
    out[..., 1:, :] -= tr_y[..., :-1, :]
    return np.where(sea, out / (dx * dy), np.nan)


def thermodynamic_source(
        sit: np.ndarray, sic: np.ndarray, siu: np.ndarray, siv: np.ndarray,
        dx: np.ndarray, dy: np.ndarray, sea: np.ndarray,
        dt: float = 43200.
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r'''
    Advection-corrected tendencies between two consecutive 12-h states.

    The source of a quantity ``X`` is ``(X1 - X0) / dt + div(u0 X0)``
    with the drift of the window start. Volume is ``sit * sic``.

    Parameters
    ----------
    sit, sic, siu, siv : np.ndarray
        States, shape (n_time, y, x) with n_time >= 2 (ice-only
        thickness, concentration, drift in m s-1).
    dx, dy : np.ndarray
        Cell widths in m, shape (y, x).
    sea : np.ndarray
        Boolean sea mask (y, x).
    dt : float, optional, default = 43200.
        Time step in seconds.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Vertical growth per ice area (m day-1), concentration source
        (day-1) and volume source (m day-1 per cell area), each for the
        n_time - 1 windows.

    Examples
    --------
    >>> g, s_sic, s_vol = thermodynamic_source(
    ...     sit, sic, u, v, dx, dy, sea)  # doctest: +SKIP
    '''
    sic = np.where(sea, np.nan_to_num(sic), np.nan)
    sit = np.where(sea, np.nan_to_num(sit), np.nan)
    vol = sit * sic
    src_vol = (vol[1:] - vol[:-1]) / dt + advective_divergence(
        vol[:-1], siu[:-1], siv[:-1], dx, dy, sea)
    src_sic = (sic[1:] - sic[:-1]) / dt + advective_divergence(
        sic[:-1], siu[:-1], siv[:-1], dx, dy, sea)
    src_vol, src_sic = src_vol * SECONDS_PER_DAY, src_sic * SECONDS_PER_DAY
    mean_sit = 0.5 * (sit[1:] + sit[:-1])
    vertical = src_vol - mean_sit * src_sic
    sic0 = sic[:-1]
    with np.errstate(invalid='ignore', divide='ignore'):
        growth = np.where(sic0 > 0, vertical / sic0, np.nan)
    return growth, src_sic, src_vol


def accumulate_bins(
        x: np.ndarray, y: np.ndarray, mask: np.ndarray, edges: np.ndarray,
        acc: Optional[np.ndarray] = None
) -> np.ndarray:
    r'''
    Per-bin sum, sum of squares and count of ``y`` as function of ``x``.

    Parameters
    ----------
    x, y : np.ndarray
        Predictor and target, same shape.
    mask : np.ndarray
        Boolean selection of the samples.
    edges : np.ndarray
        Bin edges of ``x``.
    acc : np.ndarray, optional
        Accumulator of a previous call, to which the result is added.

    Returns
    -------
    np.ndarray
        Array (3, n_bins): sum, sum of squares, count.

    Examples
    --------
    >>> acc = accumulate_bins(sit, rate, ice, np.arange(0., 4.51, 0.25))
    ... # doctest: +SKIP
    '''
    ok = mask & np.isfinite(x) & np.isfinite(y)
    idx = np.digitize(x[ok], edges) - 1
    n_bins = len(edges) - 1
    keep = (idx >= 0) & (idx < n_bins)
    idx, yy = idx[keep], y[ok][keep].astype(np.float64)
    out = np.stack([
        np.bincount(idx, yy, n_bins), np.bincount(idx, yy ** 2, n_bins),
        np.bincount(idx, minlength=n_bins).astype(float)
    ])
    return out if acc is None else acc + out


def region_classes(
        gen: np.ndarray, nxt: np.ndarray, regions: np.ndarray,
        valid: np.ndarray
) -> pd.DataFrame:
    r'''
    Growth, no melt, or melt class of the named regions of Fig. 6.

    Parameters
    ----------
    gen, nxt : np.ndarray
        Mean volume change (1e-3 km3 day-1) of GenSIM and neXtSIM.
    regions : np.ndarray
        NSIDC region numbers (y, x).
    valid : np.ndarray
        Boolean (y, x): finite in neXtSIM and far from the coast.

    Returns
    -------
    pd.DataFrame
        Per region: points, mean of both models, and the classes.

    Examples
    --------
    >>> tab = region_classes(gen, nxt, regions, valid)  # doctest: +SKIP
    '''
    def cls(val: float, n_pts: int) -> str:
        if n_pts == 0:
            return 'no data'
        if abs(val) < NO_MELT_THRESHOLD:
            return 'no melt'
        return 'growth' if val > 0 else 'melt'

    rows = []
    for name, rid in REGION_IDS.items():
        sel = (regions == rid) & valid
        n_pts = int(sel.sum())
        g = float(gen[sel].mean()) if n_pts else np.nan
        x = float(nxt[sel].mean()) if n_pts else np.nan
        rows.append(dict(
            region=name, nsidc_id=rid, n_points=n_pts, gensim_mean=g,
            nextsim_mean=x, gensim_class=cls(g, n_pts),
            nextsim_class=cls(x, n_pts)))
    return pd.DataFrame(rows)
