#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S17: training and validation loss histories from Weights & Biases.

GenSIM (flow_patch_2_degree_days) was trained in three W&B segments
(crash and resume); the deterministic baseline (deterministic_degree_days)
in one run. The scalar histories are downloaded (``--fetch``, needs the
``wandb`` package and a login), merged, de-duplicated by iteration, and
stored in one tidy intermediate file ``figS17_loss_histories.csv`` with
the columns ``series``, ``step`` and ``value``. Series: ``gensim_train``
(censored NLL, logged every 50 iterations), ``gensim_val`` (censored NLL,
about every 2000 iterations), ``det_train`` and ``det_val`` (Gaussian
NLL), and ``det_val_mse`` (validation MSE of the deterministic baseline).

Without ``--fetch`` the script re-processes already downloaded raw files
(``wandb_{train,val}_<name>_<run id>.csv`` and
``wandb_history_<name>_<run id>.csv``) in ``--raw-dir``.

Source: ``notebooks/paper/revision_analyses/b3b_fetch_wandb.py`` and
``b3b_loss_curves.py``.

Usage: ``python paper/compute/figS17_loss_curves.py --fetch``
'''

# System modules
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

# External modules
import pandas as pd

# Internal modules
from paths import DEFAULTS, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['fetch_runs', 'merge_segments', 'main']

#: W&B runs: name -> run id. The GenSIM segments are in time order.
RUNS: Dict[str, str] = {
    'gensim_seg1': 'lxz93fii', 'gensim_seg2': 'sght9dbr',
    'gensim_seg3': 'ressv6n1', 'det_dd': 'ca2c0k2v',
}
STEP = 'trainer/global_step'


def fetch_runs(project: str, raw_dir: Path) -> None:
    r'''
    Download the scalar loss histories of all runs from W&B.

    Parameters
    ----------
    project : str
        W&B project as ``entity/project``.
    raw_dir : Path
        Directory for the raw CSV files.

    Returns
    -------
    None

    Examples
    --------
    >>> fetch_runs('entity/project', Path('raw'))  # doctest: +SKIP
    '''
    import wandb
    raw_dir.mkdir(parents=True, exist_ok=True)
    api = wandb.Api(timeout=180)
    for name, run_id in RUNS.items():
        run = api.run(f'{project}/{run_id}')
        for key, tag in (('train/loss', 'train'), ('val/loss', 'val')):
            hist = pd.DataFrame(list(
                run.scan_history(keys=[STEP, key], page_size=5000)
            ))
            hist.to_csv(raw_dir / f'wandb_{tag}_{name}_{run_id}.csv',
                        index=False)
        if name == 'det_dd':
            hist = pd.DataFrame(list(run.scan_history(
                keys=[STEP, 'val/loss_det'], page_size=5000
            )))
            hist.to_csv(raw_dir / f'wandb_history_{name}_{run_id}.csv',
                        index=False)
        main_logger.info('Fetched %s (%s)', name, run_id)


def merge_segments(files: List[Path], column: str) -> pd.DataFrame:
    r'''
    Merge the history files of several segments of one run.

    Parameters
    ----------
    files : List[Path]
        CSV files with the columns ``trainer/global_step`` and ``column``.
    column : str
        Logged quantity.

    Returns
    -------
    pd.DataFrame
        Table with ``step`` and ``value``, sorted by step; later segments
        replace repeated steps of earlier ones.

    Examples
    --------
    >>> merge_segments([Path('a.csv')], 'val/loss')  # doctest: +SKIP
    '''
    data = pd.concat([
        pd.read_csv(f, usecols=[STEP, column]) for f in files
    ]).dropna()
    data = data.rename(columns={STEP: 'step', column: 'value'})
    data = data.sort_values('step', kind='stable')
    return data.drop_duplicates('step', keep='last').reset_index(drop=True)


def process(raw_dir: Path, out_dir: Path) -> Path:
    r'''
    Merge the raw histories into the tidy intermediate file.

    Parameters
    ----------
    raw_dir : Path
        Directory with the raw CSV files.
    out_dir : Path
        Directory of the intermediate file.

    Returns
    -------
    Path
        The written file.
    '''
    def files(tag: str, prefix: str) -> List[Path]:
        return sorted(raw_dir.glob(f'wandb_{tag}_{prefix}_*.csv'))

    parts = {
        'gensim_train': (files('train', 'gensim_seg*'), 'train/loss'),
        'gensim_val': (files('val', 'gensim_seg*'), 'val/loss'),
        'det_train': (files('train', 'det_dd'), 'train/loss'),
        'det_val': (files('val', 'det_dd'), 'val/loss'),
        'det_val_mse': (files('history', 'det_dd'), 'val/loss_det'),
    }
    frames = []
    for series, (paths, column) in parts.items():
        if not paths:
            raise FileNotFoundError(f'No raw files for {series}')
        frames.append(merge_segments(paths, column).assign(series=series))
    result = pd.concat(frames)[['series', 'step', 'value']]
    path = result_path(out_dir, 'figS17_loss_histories.csv')
    result.to_csv(path, index=False)
    main_logger.info('Wrote %s', path)
    return path


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command-line entry point.

    Parameters
    ----------
    argv : list of str, optional, default = None
        Command-line arguments; defaults to ``sys.argv``.
    '''
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--fetch', action='store_true',
                        help='Download the histories from W&B first.')
    parser.add_argument('--project', default='tobifinn/patched_diffusion',
                        help='W&B project as entity/project. '
                             'Default: %(default)s')
    parser.add_argument('--raw-dir', type=Path,
                        default=DEFAULTS['out_dir'] / 'wandb_raw',
                        help='Raw W&B CSV files. Default: %(default)s')
    parser.add_argument('--out-dir', type=Path, default=DEFAULTS['out_dir'],
                        help='Output directory. Default: %(default)s')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.fetch:
        fetch_runs(args.project, args.raw_dir)
    process(args.raw_dir, args.out_dir)


if __name__ == '__main__':
    main()
