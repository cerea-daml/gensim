#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Shared default paths and CLI helpers of the paper compute scripts.

All compute scripts take their input and output locations from the
command line. The defaults are defined here and can be changed in one
place, either by editing this file or by setting environment variables:

``GENSIM_PAPER_DATA``
    Root directory of all paper data (default ``<repo>/paper/data``).
``GENSIM_PAPER_RESULTS``
    Directory of the intermediate files (default ``<root>/results``).

Expected layout below the data root::

    simulations/   gensim_sim.zarr, gensim_sim_extend.zarr,
                   gensim_sim_extend_96km.zarr, deterministic_paperenv.zarr
    predictions/   ensemble forecasts of the test period (zarr)
    nextsim/       neXtSIM-F output (Moorings_YYYYmMM.nc) of SASIP
    observations/  OSI SAF, NSIDC, PIOMAS, CS2SMOS, ICESat-2, RGPS,
                   SIDRR, NSIDC sea-ice age, ULS
    era5/          ERA5 forcing (only needed by figures that use it)
    checkpoints/   GenSIM checkpoint(s)
    results/       intermediate files written by the compute scripts
'''

# System modules
import argparse
import logging
import os
from pathlib import Path
from typing import Dict

main_logger = logging.getLogger(__name__)
__all__ = [
    'REPO', 'DATA_ROOT', 'DEFAULTS', 'add_path_args', 'path_dict',
    'result_path'
]

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get('GENSIM_PAPER_DATA', REPO / 'paper/data'))
RESULTS = Path(
    os.environ.get('GENSIM_PAPER_RESULTS', DATA_ROOT / 'results')
)

DEFAULTS: Dict[str, Path] = {
    'sim_dir': DATA_ROOT / 'simulations',
    'pred_dir': DATA_ROOT / 'predictions',
    'nextsim_dir': DATA_ROOT / 'nextsim',
    'obs_dir': DATA_ROOT / 'observations',
    'era5_dir': DATA_ROOT / 'era5',
    'ckpt_dir': DATA_ROOT / 'checkpoints',
    'test_zarr': DATA_ROOT / 'train_data' / 'test.zarr',
    'aux_path': REPO / 'data/auxiliary/ds_auxiliary.nc',
    'out_dir': RESULTS,
}
HELP = {
    'sim_dir': 'Directory with the 30-year GenSIM / deterministic zarr '
               'simulations.',
    'pred_dir': 'Directory with the ensemble forecasts (zarr).',
    'nextsim_dir': 'Directory with the neXtSIM-F monthly Moorings files.',
    'obs_dir': 'Directory with the observation products.',
    'era5_dir': 'Directory with ERA5 data.',
    'ckpt_dir': 'Directory with the GenSIM checkpoints.',
    'test_zarr': 'Test split of the training data (zarr).',
    'aux_path': 'Auxiliary NetCDF with the 512 x 512 model grid.',
    'out_dir': 'Output directory for the intermediate files.',
}


def add_path_args(
        parser: argparse.ArgumentParser, *names: str
) -> argparse.ArgumentParser:
    r'''
    Add the selected path options with the shared defaults to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser that gets the options ``--sim-dir``, ``--out-dir``, etc.
    *names : str
        Keys of ``DEFAULTS`` to add, e.g. ``'sim_dir'``, ``'out_dir'``.

    Returns
    -------
    argparse.ArgumentParser
        The same parser, for chaining.
    '''
    for name in names:
        parser.add_argument(
            '--' + name.replace('_', '-'), dest=name, type=Path,
            default=DEFAULTS[name],
            help=f'{HELP[name]} Default: %(default)s'
        )
    return parser


def path_dict(args: argparse.Namespace) -> Dict[str, Path]:
    r'''
    Collect the path options of a parsed namespace.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    Dict[str, Path]
        All path options that were added with ``add_path_args``.
    '''
    return {k: getattr(args, k) for k in DEFAULTS if hasattr(args, k)}


def result_path(out_dir: Path, name: str) -> Path:
    r'''
    Build the path of an intermediate file and create its directory.

    Parameters
    ----------
    out_dir : Path
        Output directory.
    name : str
        File name, e.g. ``'fig_02_results.nc'``.

    Returns
    -------
    Path
        ``out_dir / name``.
    '''
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / name
