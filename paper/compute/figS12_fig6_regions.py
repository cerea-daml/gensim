#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S12: regions of Fig. 6 classified by their volume change.

Intermediate written to ``--out-dir``:

``fig_si_fig6_regions_table.csv``
    For each region named in the text of Fig. 6 (NSIDC region numbers of
    ``ds_auxiliary.nc['regions']``): number of valid points, 2015-2018
    mean thermodynamic volume change of GenSIM and neXtSIM
    (1e-3 km3 day-1, positive = growth), and the class (``growth``,
    ``no melt`` if the absolute mean is below 0.05, ``melt``, or
    ``no data``). Valid points are finite in both models and more than
    100 km from the coast (Euclidean distance of the cell centres to the
    nearest land cell).

Input: ``fig_06_long_term_ocean.nc`` of ``fig06_ocean.py`` in
``--out-dir`` (volume change in m3 per 12 h step, times 2 / 1e6 gives
1e-3 km3 day-1). The difference maps of the figure are the differences
of ``gensim_change``/``nextsim_change`` and of ``gensim_speed``/
``nextsim_speed`` of the same file.

Source: ``notebooks/paper/revision_analyses/scripts/
replot_fig_si_fig6_regions.py``. Runs in seconds.

Examples
--------
python paper/compute/figS12_fig6_regions.py
'''

# System modules
import argparse
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import xarray as xr

# Internal modules
import _revision_utils as rev
from _utils import load_aux
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main']


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Command line entry point.

    Parameters
    ----------
    argv : List[str], optional
        Arguments, ``sys.argv[1:]`` by default.
    '''
    parser = argparse.ArgumentParser(
        description='Fig. S12: region classes of Fig. 6.')
    add_path_args(parser, 'aux_path', 'out_dir')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    ds_aux = load_aux(args.aux_path)
    res = xr.open_dataset(
        result_path(args.out_dir, 'fig_06_long_term_ocean.nc')).load()
    gen = res['gensim_change'].values * 2 / 1E6
    nxt = res['nextsim_change'].values * 2 / 1E6
    valid = (
        (gen == gen) & (nxt == nxt) & rev.coast_distance_mask(ds_aux)
    )
    table = rev.region_classes(
        gen, nxt, ds_aux['regions'].values, valid)
    path = result_path(args.out_dir, 'fig_si_fig6_regions_table.csv')
    table.to_csv(path, index=False)
    main_logger.info('Stored %s\n%s', path, table.round(3).to_string())


if __name__ == '__main__':
    main()
