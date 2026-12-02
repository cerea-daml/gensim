#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S3: RMSE improvement of GenSIM over the deterministic model.

Same layout as Figure S2 for the regions 6-11. Reads
``figS03_scorecard_b.csv``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import pandas as pd

# Internal modules
from _style import parse_args, save_figure, set_style
from figS02_scorecard_a import plot_scorecard

main_logger = logging.getLogger(__name__)
__all__ = ['main']


def main(argv: Optional[List[str]] = None) -> None:
    r'''
    Read the figure data and store the figure.

    Parameters
    ----------
    argv : list of str, optional, default = None
        Command-line arguments; defaults to ``sys.argv``.
    '''
    args = parse_args(__doc__.splitlines()[0], argv)
    logging.basicConfig(level=logging.INFO)
    set_style(False if args.no_tex else None)
    df = pd.read_csv(
        Path(args.data_dir) / 'figS03_scorecard_b.csv',
        dtype={'region': str}
    )
    fig = plot_scorecard(df, ['6', '7', '8', '9', '10', '11'])
    save_figure(fig, args.out, args.dpi)


if __name__ == '__main__':
    main()
