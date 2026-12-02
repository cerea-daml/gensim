#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S11: zoomed deformation events, neXtSIM versus GenSIM.

Estimates the deformation rates of neXtSIM and of the 30-year GenSIM
simulation at all 12-hourly states between 2018-01-15 and 2018-03-15,
and selects three events: boxes of 40 x 40 cells (about 500 km) on a
stride-20 grid inside the pack (mean concentration above 0.9 in both
models), scored at every time by the smaller of the two models' 95th
percentile of the total deformation rate. Events are the best pairs
with disjoint boxes and at least two days apart.

Intermediates written to ``--out-dir``:

* ``si_fields_winter2018.nc`` (divergence, shear, total deformation in
  1/day on 511 x 511 cells; sic, sit on 512 x 512 nodes; dims model,
  time; about 1.2 GB). Skipped if it exists and ``--reuse`` is set.
* ``si_zoom_events_stats.csv`` (box location, p50, p95, share above
  0.1 per day for the event, and over all times in the box)

Runtime: about 30-60 minutes (reading both simulations), ~16 GB memory.
Needs ``--sim-dir`` (gensim_sim*.zarr), ``--test-zarr`` (neXtSIM) and
``--aux-path``.

Usage: ``python paper/compute/figS11_zoom_events.py [--reuse]``
'''

# System modules
import argparse
import logging
from typing import List, Optional

# External modules
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

# Internal modules
import _revision_utils as rev
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main']

TIMES = pd.date_range('2018-01-15 03:00', '2018-03-15 15:00', freq='12h')


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Compute the winter fields, select the events, and store the stats.

    Parameters
    ----------
    argv : List[str], optional
        Command line arguments, defaults to ``sys.argv[1:]``.

    Examples
    --------
    >>> main(['--reuse', '--out-dir', '/tmp/out'])  # doctest: +SKIP
    '''
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_path_args(parser, 'sim_dir', 'test_zarr', 'aux_path', 'out_dir')
    parser.add_argument('--reuse', action='store_true',
                        help='Use an existing si_fields_winter2018.nc.')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    fields_path = result_path(args.out_dir, 'si_fields_winter2018.nc')
    if not (args.reuse and fields_path.exists()):
        ds_aux = xr.open_dataset(args.aux_path)
        sources = {
            'nextsim': rev.open_nextsim_test(args.test_zarr),
            'gensim': rev.open_gensim_free(args.sim_dir),
        }
        out = []
        for name, src in sources.items():
            fields = [rev.get_fields(src, name, t, ds_aux).astype('float32')
                      for t in tqdm(TIMES, desc=name)]
            out.append(xr.concat(fields, dim=pd.Index(TIMES, name='time')))
        ds = xr.concat(out, dim=pd.Index(list(sources), name='model'))
        ds.to_netcdf(fields_path)
    ds = xr.open_dataset(fields_path).load()

    times = ds.time.values
    total, sic = ds['total'].values, ds['sic'].values
    events = rev.select_events(total, sic, times)
    box = rev.ZOOM_BOX
    rows = []
    for e, (_, y0, x0, k) in enumerate(events):
        for i, model in enumerate(ds.model.values):
            sub = total[i, :, y0:y0 + box, x0:x0 + box]
            p50, p95, share = rev.box_stats(sub[k])
            rows.append(dict(
                event=e, model=str(model), time=str(times[k]), y0=y0,
                x0=x0, box_cells=box, p50=p50, p95=p95,
                share_gt_0p1=share,
                clim_p95_all_times=float(np.nanpercentile(sub, 95)),
                clim_share_gt_0p1_all_times=float(np.nanmean(sub > 0.1))))
    path = result_path(args.out_dir, 'si_zoom_events_stats.csv')
    pd.DataFrame(rows).to_csv(path, index=False)
    main_logger.info('Stored %s', path)


if __name__ == '__main__':
    main()
