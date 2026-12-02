#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S7: diagnosed sea-ice age of GenSIM and neXtSIM.

Intermediates written to ``--out-dir``:

``gensim_age_<YEAR>.nc``, ``nextsim_age_<YEAR>.nc``
    Sea-ice age (variable ``sea_ice_age``, days, dims time, y, x on the
    512 x 512 grid, NaN outside the model mask) for the four-year
    window starting on ``<YEAR>-01-01 03:00`` (12-hourly, until
    ``<YEAR+3>-12-31 15:00``). Default windows are 2000-2003 and
    2015-2018 (tags 2000 and 2015). Ice of age zero starts at the
    beginning of the window; the age is advected with a backward
    semi-Lagrangian scheme (``_advection.py``) using the 12-hourly drift
    and grows by 0.5 day per step inside the ice (concentration > 0.15);
    outside the ice it is reset to zero.

The archived results additionally contain ``gensim_age_2017.nc`` and
``nextsim_age_2017.nc``. They are an early test with the same 2015-2018
period on the masked (time, grid) layout (stored as
``__xarray_dataarray_variable__``) that was superseded by the 2015
files; they are not used by the figure and cannot be traced to the
notebook. The year of the window is a parameter here (``--years``).

Source notebook: ``notebooks/paper/estimate_ice_age.ipynb``. Does not
need xesmf. Runtime: about 5 minutes per model and window (sequential
time loop at about 10 steps/s, 2922 steps, measured on 60 steps);
memory about 20 GB (the full 2922-step 512 x 512 float64 arrays are in
memory); each output file is 6 GB. ``--smoke`` computes only 30 days.

Examples
--------
python paper/compute/figS07_ice_age.py --years 2015 --smoke
'''

# System modules
import argparse
import logging
from typing import List, Optional

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
import _climate as clim
from _advection import Advection
from _utils import load_aux, unmask_dataarray
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main', 'estimate_age', 'time_index_of']

SMOKE_STEPS = 60  # 12-hourly steps, i.e. 30 days


def time_index_of(year: int, n_steps: Optional[int] = None
                  ) -> pd.DatetimeIndex:
    r'''
    Four-year, 12-hourly time index starting on 1 January, 03 UTC.

    Parameters
    ----------
    year : int
        First year of the window.
    n_steps : int, optional
        Truncate the index to the first ``n_steps`` steps.

    Returns
    -------
    pd.DatetimeIndex
        Time stamps of the window.
    '''
    index = pd.date_range(
        f'{year}-01-01 03:00', f'{year + 3}-12-31 15:00', freq='12h')
    return index if n_steps is None else index[:n_steps]


def inc_mask_age(age: np.ndarray, step: int) -> np.ndarray:
    r'''
    Increase the age by half a day (one 12 h step).

    Parameters
    ----------
    age : np.ndarray
        Advected age.
    step : int
        Time step, unused.

    Returns
    -------
    np.ndarray
        Age plus 0.5 days.
    '''
    return age + 0.5


def estimate_age(
        data: xr.Dataset, ds_aux: xr.Dataset, advection: Advection,
        time_index: pd.DatetimeIndex, name: str
) -> xr.DataArray:
    r'''
    Advect the sea-ice age through one time window.

    Parameters
    ----------
    data : xr.Dataset
        Unmasked, NaN-filled ``sic``, ``siu``, ``siv``.
    ds_aux : xr.Dataset
        Auxiliary dataset.
    advection : Advection
        Backward semi-Lagrangian advection.
    time_index : pd.DatetimeIndex
        Time stamps of the window.
    name : str
        Product name for the description (GenSIM or neXtSIM).

    Returns
    -------
    xr.DataArray
        Sea-ice age in days with dims (time, y, x).
    '''
    curr = data.sel(time=time_index).compute()
    curr_mask = curr['sic'] > clim.THRESHOLD
    age0 = np.zeros((1, 512, 512))
    age = advection.advect_tracers(
        age0, curr, inc_mask_age, curr_mask, fill_value=0.)
    age = xr.DataArray(
        age.squeeze(axis=1), dims=['time', 'y', 'x'],
        coords={'x': np.arange(512), 'y': np.arange(512),
                'time': time_index},
        name='sea_ice_age',
        attrs={
            'unit': 'days',
            'desc': f'Post-processed from 12h model output{name} for a '
                    'maximum duration of four years',
            'copyright': 'Tobias Finn, 2025',
        }
    )
    return age.where(ds_aux['mask'].astype(bool))


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(description='Fig. S7: sea-ice age.')
    add_path_args(parser, 'sim_dir', 'test_zarr', 'aux_path', 'out_dir')
    parser.add_argument('--years', type=int, nargs='+',
                        default=[2000, 2015],
                        help='First year of each four-year window.')
    parser.add_argument('--models', nargs='+', default=['gensim', 'nextsim'],
                        choices=['gensim', 'nextsim'])
    parser.add_argument('--n-steps', type=int, default=None,
                        help='Only the first N 12-hourly steps.')
    parser.add_argument('--smoke', action='store_true',
                        help=f'Only {SMOKE_STEPS} steps (30 days).')
    parser.add_argument('--suffix', default='',
                        help='Suffix of the output names (for tests).')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args(argv)
    clim.setup_logging(args.verbose)
    n_steps = SMOKE_STEPS if args.smoke and args.n_steps is None \
        else args.n_steps

    ds_aux = load_aux(args.aux_path)
    advection = Advection(
        ds_aux['x_coord'].values, ds_aux['y_coord'].values,
        delta_t=-3600., delta_t_model=3600 * 12., avg_win_model=3600 * 6.)
    variables = ['sic', 'siu', 'siv']
    for model in args.models:
        if model == 'gensim':
            data = clim.open_gensim(args.sim_dir, variables)
            label = ''
        else:
            data = clim.open_nextsim_cube(
                clim.train_dir_from(args.test_zarr), variables, step=1)
            label = ' of neXtSIM'
        for year in args.years:
            index = time_index_of(year, n_steps)
            main_logger.info('%s age for %d (%d steps)', model, year,
                             len(index))
            sub = data.sel(time=index)
            sub = unmask_dataarray(sub, ds_aux).fillna(0.)
            age = estimate_age(sub, ds_aux, advection, index, label)
            path = result_path(
                args.out_dir, f'{model}_age_{year}{args.suffix}.nc')
            age.to_netcdf(path, mode='w')
            main_logger.info('Wrote %s', path)


if __name__ == '__main__':
    main()
