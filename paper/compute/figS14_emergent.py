#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S14: emergent relationships of air-sea-ice interaction.

Intermediate written to ``--out-dir``:

``b1_emergent_binned.csv``
    Conditional statistics of the advection-corrected thermodynamic
    tendencies of neXtSIM, GenSIM, and the deterministic baseline in
    2015-2018, from the 12-hourly states (03 and 15 UTC) of the 30-year
    simulations. Columns ``analysis``, ``target``, ``predictor``,
    ``model``, ``year`` (``all``), ``stratum`` (``all``), ``bin_center``,
    ``mean``, ``std``, ``count``. Samples are ocean cells more than
    100 km from the coast with a concentration above 0.15 at the start
    of the 12-h window. Analyses:

    * ``a_winter_dsit``: Nov-Apr, vertical volume source divided by the
      concentration (m day-1) against ``sit`` (bins of 0.25 m);
    * ``b_summer_dsic``: Jun-Aug, concentration source (day-1) against
      ``sit``;
    * ``c_summer_melt``: Jun-Aug, minus the volume source (m day-1 per
      cell area) against the drift speed (bins of 0.01 m s-1).

The sources are ``S = dX/dt + div(u X)`` between consecutive states with
the drift of the window start (volume ``X = sit * sic``). The Eulerian
variants, the per-year curves and the freezing-degree-day strata of the
original analysis are not part of the figure and not computed here.

Source: ``notebooks/paper/analysis/b1_emergent.py`` (with
``process_diagnostics.py``). Reads about 4 x 8 GB per model; runtime of
the order of 30 minutes; ``--smoke`` uses January 2016.

Examples
--------
python paper/compute/figS14_emergent.py --smoke
'''

# System modules
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
import _climate as clim
import _revision_utils as rev
from _utils import load_aux
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main', 'accumulate_model', 'to_frame']

VARS = ['sit', 'sic', 'siu', 'siv']
MODELS = ['neXtSIM', 'GenSIM', 'Deterministic']
MIN_SIC = 0.15
WINTER = (11, 12, 1, 2, 3, 4)
SUMMER = (6, 7, 8)
SIT_EDGES = np.arange(0., 4.51, 0.25)
SPEED_EDGES = np.arange(0., 0.2401, 0.01)
# name -> (target, predictor, edges, season)
ANALYSES = {
    'a_winter_dsit': ('growth_rate', 'sit', SIT_EDGES, WINTER),
    'b_summer_dsic': ('source_sic', 'sit', SIT_EDGES, SUMMER),
    'c_summer_melt': ('melt', 'speed', SPEED_EDGES, SUMMER),
}


def accumulate_model(
        data: xr.Dataset, times: pd.DatetimeIndex, ds_aux: xr.Dataset,
        offshore: np.ndarray, chunk: int
) -> Dict[str, np.ndarray]:
    r'''
    Accumulate the bin statistics of all analyses for one model.

    Parameters
    ----------
    data : xr.Dataset
        Model states ``sit``, ``sic``, ``siu``, ``siv`` (time, grid).
    times : pd.DatetimeIndex
        Consecutive 12-hourly times; windows lie between neighbours.
    ds_aux : xr.Dataset
        Auxiliary dataset (mask, dx, dy).
    offshore : np.ndarray
        Boolean (y, x) mask of cells far from the coast.
    chunk : int
        Number of windows loaded at once.

    Returns
    -------
    Dict[str, np.ndarray]
        Accumulator (3, n_bins) per analysis.

    Examples
    --------
    >>> acc = accumulate_model(ds, times, ds_aux, offshore, 60)
    ... # doctest: +SKIP
    '''
    mask = ds_aux['mask'].values > 0
    dx, dy = ds_aux['dx'].values, ds_aux['dy'].values
    acc: Dict[str, Optional[np.ndarray]] = {k: None for k in ANALYSES}
    for start in range(0, len(times) - 1, chunk):
        sel = times[start:start + chunk + 1]
        main_logger.info('  %s to %s', sel[0], sel[-1])
        state = {
            k: rev.unmask_array(data[k].sel(time=sel).values, mask)
            for k in VARS
        }
        growth, src_sic, src_vol = rev.thermodynamic_source(
            state['sit'], state['sic'], state['siu'], state['siv'],
            dx, dy, mask)
        fields = {
            'growth_rate': growth, 'source_sic': src_sic,
            'melt': -src_vol, 'sit': state['sit'][:-1],
            'speed': np.hypot(state['siu'][:-1], state['siv'][:-1]),
        }
        fields = {k: v.astype(np.float32) for k, v in fields.items()}
        ice = (np.nan_to_num(state['sic'][:-1]) > MIN_SIC) & offshore
        months = sel[:-1].month.values[:, None, None]
        for name, (target, pred, edges, season) in ANALYSES.items():
            use = ice & np.isin(months, season)
            acc[name] = rev.accumulate_bins(
                fields[pred], fields[target], use, edges, acc[name])
    return acc


def to_frame(
        acc: Dict[str, Dict[str, np.ndarray]]
) -> pd.DataFrame:
    r'''
    Convert the accumulators into the long table of bin statistics.

    Parameters
    ----------
    acc : Dict[str, Dict[str, np.ndarray]]
        Accumulators per model and analysis.

    Returns
    -------
    pd.DataFrame
        Table with the columns described in the module docstring.

    Examples
    --------
    >>> df = to_frame(acc)  # doctest: +SKIP
    '''
    rows = []
    for name, (target, pred, edges, _) in ANALYSES.items():
        centers = 0.5 * (edges[1:] + edges[:-1])
        for model in MODELS:
            tot = acc[model][name]
            n = tot[2]
            mean = np.where(n > 0, tot[0] / np.maximum(n, 1), np.nan)
            var = np.where(
                n > 1, tot[1] / np.maximum(n, 1) - mean ** 2, np.nan)
            std = np.sqrt(np.maximum(var, 0))
            for i, center in enumerate(centers):
                rows.append(dict(
                    analysis=name, target=target, predictor=pred,
                    model=model, year='all', stratum='all',
                    bin_center=center, mean=mean[i], std=std[i],
                    count=n[i]))
    return pd.DataFrame(rows)


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(
        description='Fig. S14: emergent relationships.')
    add_path_args(parser, 'sim_dir', 'test_zarr', 'aux_path', 'out_dir')
    parser.add_argument(
        '--det-path', type=Path, default=None,
        help='Deterministic zarr. Default: <sim-dir>/'
             'deterministic_paperenv.zarr')
    parser.add_argument('--start', default='2015-01-01')
    parser.add_argument('--end', default='2018-12-31')
    parser.add_argument('--chunk', type=int, default=60,
                        help='Number of 12-h windows loaded at once.')
    parser.add_argument('--smoke', action='store_true',
                        help='Only January 2016.')
    args = parser.parse_args(argv)
    clim.setup_logging(False)
    if args.smoke:
        args.start, args.end = '2016-01-01', '2016-01-31'
    det_path = args.det_path or args.sim_dir / 'deterministic_paperenv.zarr'

    ds_aux = load_aux(args.aux_path)
    offshore = rev.offshore_mask(ds_aux)
    models = {
        'neXtSIM': clim.open_nextsim_cube(
            clim.train_dir_from(args.test_zarr), VARS, step=1,
            splits=('validation', 'test')),
        'GenSIM': clim.open_gensim(args.sim_dir, VARS),
        'Deterministic': xr.open_zarr(det_path).squeeze('ensemble')[VARS],
    }
    times = pd.date_range(f'{args.start} 03:00', f'{args.end} 15:00',
                          freq='12h')
    # neXtSIM ends before the other models: use the common times
    for data in models.values():
        times = times.intersection(pd.DatetimeIndex(data['time'].values))
    main_logger.info('%d common 12-h states', len(times))
    acc = {}
    for model, data in models.items():
        main_logger.info('Model %s', model)
        acc[model] = accumulate_model(data, times, ds_aux, offshore,
                                      args.chunk)
    path = result_path(args.out_dir, 'b1_emergent_binned.csv')
    to_frame(acc).to_csv(path, index=False)
    main_logger.info('Stored %s', path)


if __name__ == '__main__':
    main()
