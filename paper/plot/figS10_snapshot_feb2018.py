#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S10: snapshot of 2018-02-13 03:00 UTC, neXtSIM and GenSIM.

Concentration (a), thickness (b), total deformation rate (c), and
24-hour thickness change (d) of neXtSIM (top) and the 30-year GenSIM
simulation (bottom). Black dots in (c, d) mark ridging candidates; the
boxes mark the two largest clusters of candidates in each model. Reads
``figS10_snapshot_feb2018.nc``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib.colors as mpl_c
import matplotlib.gridspec as mpl_gs
import matplotlib.patches as mpl_p
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
from matplotlib.lines import Line2D

# Internal modules
from _style import bold, parse_args, save_figure, set_style
from _style import strip_map_axis

main_logger = logging.getLogger(__name__)
__all__ = ['plot_snapshot', 'main']

EXTENT = [-2_100_000, 2_100_000, -1_950_000, 2_400_000]
MODELS = {'nextsim': 'neXtSIM', 'gensim': 'GenSIM (free run)'}
TITLES = ['Sea-ice concentration', 'Sea-ice thickness',
          'Total deformation', '24-h SIT change']
SNAPSHOT = '2018-02-13 03:00'


def plot_snapshot(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw the snapshot figure.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS10_snapshot_feb2018.nc``.

    Returns
    -------
    plt.Figure
        The snapshot figure.

    Examples
    --------
    >>> fig = plot_snapshot(xr.open_dataset('figS10.nc'))
    ... # doctest: +SKIP
    '''
    norm = mpl_c.SymLogNorm(
        linthresh=0.1, linscale=0.8, vmin=0., vmax=1., clip=True
    )
    x_node, y_node = ds['x_coord'].values, ds['y_coord'].values
    # cell centres from the four corner nodes
    x_cell = 0.25 * (x_node[:-1, :-1] + x_node[1:, 1:]
                     + x_node[:-1, 1:] + x_node[1:, :-1])
    y_cell = 0.25 * (y_node[:-1, :-1] + y_node[1:, 1:]
                     + y_node[:-1, 1:] + y_node[1:, :-1])
    fig = plt.figure(figsize=(7.0866, 4.7), dpi=600)
    gs = mpl_gs.GridSpec(
        2, 4, figure=fig, wspace=0.02, hspace=0.04, left=0.035,
        right=0.99, top=0.94, bottom=0.21
    )
    axes_all = []
    for i, (name, label) in enumerate(MODELS.items()):
        axes = [
            fig.add_subplot(gs[i, j], projection=ccrs.NorthPolarStereo())
            for j in range(4)
        ]
        for ax in axes:
            strip_map_axis(ax, EXTENT, land_zorder=98)
        mesh = [
            axes[0].pcolormesh(
                x_node, y_node, ds[f'sic_{name}'].values, cmap='cmo.ice',
                vmin=0, vmax=1, rasterized=True),
            axes[1].pcolormesh(
                x_node, y_node, ds[f'sit_{name}'].values, cmap='cmo.dense',
                vmin=0, vmax=5, rasterized=True),
            axes[2].pcolormesh(
                x_node, y_node,
                ds[f'total_deformation_{name}'].values[:-1, :-1],
                cmap='cmo.amp', norm=norm, shading='flat',
                rasterized=True),
            axes[3].pcolormesh(
                x_node, y_node,
                ds[f'thickness_change_{name}'].values[:-1, :-1],
                cmap='cmo.balance', vmin=-0.5, vmax=0.5, shading='flat',
                rasterized=True),
        ]
        cand = ds[f'ridging_candidate_{name}'].values[:-1, :-1] > 0
        for ax in axes[2:]:
            ax.scatter(
                x_cell[cand], y_cell[cand], s=0.4, c='k', lw=0, zorder=99,
                rasterized=True
            )
        for ax in axes:
            for xs, ys in zip(ds[f'box_x_{name}'].values,
                              ds[f'box_y_{name}'].values):
                ax.add_patch(mpl_p.Polygon(
                    np.stack([xs, ys], axis=1), closed=True, fill=False,
                    ec='k', lw=0.8, zorder=100
                ))
        axes[0].text(
            -0.04, 0.5, f'{label}, {SNAPSHOT} UTC',
            transform=axes[0].transAxes, rotation=90, ha='right',
            va='center', fontsize=6
        )
        axes_all.append((axes, mesh))
    specs = [
        ('SIC', 'neither', [0, 0.25, 0.5, 0.75, 1]),
        ('SIT (m)', 'max', [0, 2, 4]),
        (r'Total deformation (day$^{-1}$)', 'max', [0, 0.1, 1]),
        (r'$\Delta$SIT (m day$^{-1}$)', 'both', [-0.5, 0, 0.5]),
    ]
    for j, (lab, ext, ticks) in enumerate(specs):
        ax_top = axes_all[0][0][j]
        ax_top.text(
            0., 1.02, bold('abcd'[j]) + f' {TITLES[j]}', ha='left',
            va='bottom', transform=ax_top.transAxes
        )
        bbox = axes_all[1][0][j].get_position()
        cax = fig.add_axes([bbox.x0 + 0.02, 0.15, bbox.width - 0.04, 0.012])
        cbar = fig.colorbar(
            axes_all[1][1][j], cax, orientation='horizontal', extend=ext
        )
        cbar.set_label(lab, labelpad=1)
        cbar.set_ticks(ticks)
        cbar.set_ticklabels(
            [f'{t:g}'.replace('-', '−') for t in ticks]
        )
    fig.legend(
        handles=[
            Line2D([], [], marker='o', ls='', c='k', ms=2,
                   label=r'Ridging candidate (convergence $>$0.05 '
                         r'day$^{-1}$, $\Delta$SIT $>$0.1 m, SIC $>$0.9);'
                         ' panels c, d'),
            Line2D([], [], marker='s', ls='', mfc='none', mec='k', ms=5,
                   label='Two largest candidate clusters (boxes, all '
                         'panels)'),
        ],
        loc='lower center', ncols=1, bbox_to_anchor=(0.5, -0.01),
        frameon=False, handletextpad=0.3
    )
    return fig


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
    ds = xr.open_dataset(
        Path(args.data_dir) / 'figS10_snapshot_feb2018.nc'
    ).load()
    save_figure(plot_snapshot(ds), args.out, args.dpi)


if __name__ == '__main__':
    main()
