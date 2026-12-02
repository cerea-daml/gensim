#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S10: snapshot of 2018-02-13 03:00 UTC, neXtSIM and GenSIM.

Reads the neXtSIM output and the 30-year GenSIM simulation at the
snapshot time and at +-12 h, estimates the deformation rates on the
native mesh (contour-integral method, as in Fig. 3/4), and detects the
ridging candidates of both models: mean convergence over t-12h, t,
t+12h above 0.05 per day, 24-hour thickness gain above 0.1 m, and
concentration above 0.9. The two largest candidate clusters of each
model (at least 10 cells) are summarised by their bounding boxes.

Intermediates written to ``--out-dir``:

* ``si_fields_snapshot_feb2018.nc`` (divergence, shear, total
  deformation in 1/day on 511 x 511 cells; sic, sit on 512 x 512 nodes;
  dims model, time)
* ``si_snapshot_feb2018_stats.csv`` (candidate statistics and boxes)

Runtime: about one minute. Needs ``--sim-dir`` (gensim_sim*.zarr),
``--test-zarr`` (neXtSIM) and ``--aux-path``.

Usage: ``python paper/compute/figS10_snapshot_feb2018.py``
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
import _revision_utils as rev
from paths import add_path_args, result_path

main_logger = logging.getLogger(__name__)
__all__ = ['main']


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Compute the snapshot fields and the ridging statistics.

    Parameters
    ----------
    argv : List[str], optional
        Command line arguments, defaults to ``sys.argv[1:]``.

    Examples
    --------
    >>> main(['--out-dir', '/tmp/out'])  # doctest: +SKIP
    '''
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_path_args(parser, 'sim_dir', 'test_zarr', 'aux_path', 'out_dir')
    parser.add_argument('--snapshot', default='2018-02-13 03:00')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    snap = pd.Timestamp(args.snapshot)
    times = [snap + pd.Timedelta(h) for h in ('-12h', '0h', '12h')]

    ds_aux = xr.open_dataset(args.aux_path)
    sources = {
        'nextsim': rev.open_nextsim_test(args.test_zarr),
        'gensim': rev.open_gensim_free(args.sim_dir),
    }
    out = []
    for name, src in sources.items():
        fields = [rev.get_fields(src, name, t, ds_aux).astype('float32')
                  for t in times]
        out.append(xr.concat(fields, dim=pd.Index(times, name='time')))
    ds = xr.concat(out, dim=pd.Index(list(sources), name='model'))
    ds.to_netcdf(result_path(args.out_dir,
                             'si_fields_snapshot_feb2018.nc'))

    stats = []
    for name in sources:
        mask, dsit, conv, sic = rev.ridging_mask(ds, name, snap)
        boxes = rev.clusters(mask)
        sit = rev.cell_mean(ds['sit'].sel(model=name, time=snap).values)
        ice = sic > 0.15
        stats.append({
            'model': name, 'time': str(snap),
            'ridging_cells': int(mask.sum()),
            'ridging_share_of_ice_cells_pct': 100 * mask.sum() / ice.sum(),
            'conv_mean_in_mask': float(conv[mask].mean()),
            'dsit_mean_in_mask_m': float(dsit[mask].mean()),
            'sit_mean_in_mask_m': float(sit[mask].mean()),
            'sit_mean_ice_m': float(np.nanmean(np.where(ice, sit, np.nan))),
            'n_boxes': len(boxes),
            'box_cells': ';'.join(str(b[4]) for b in boxes),
        })
    path = result_path(args.out_dir, 'si_snapshot_feb2018_stats.csv')
    pd.DataFrame(stats).to_csv(path, index=False)
    main_logger.info('Stored %s', path)


if __name__ == '__main__':
    main()
