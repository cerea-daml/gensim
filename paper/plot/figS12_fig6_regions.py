#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure S12: differences and regions of Figure 6.

(a) Thermodynamic volume change and (b) drift speed of GenSIM minus
neXtSIM, averaged over 2015-2018, and (c) the regions named in Figure 6,
coloured by the class of their mean volume change (growth, no melt,
melt). Reads ``figS12_fig6_regions.nc``.
'''

# System modules
import logging
from pathlib import Path
from typing import List, Optional

# External modules
import cartopy
import cartopy.crs as ccrs
import cmocean
import matplotlib.colors as mpl_c
import matplotlib.gridspec as mpl_gs
import matplotlib.patches as mpl_p
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# Internal modules
from _style import bold, parse_args, save_figure, set_style
from _style import strip_map_axis

main_logger = logging.getLogger(__name__)
__all__ = ['plot_regions', 'main']

EXTENT = [-3_500_000, 2_000_000, -3_000_000, 2_500_000]
# class code -> (colour, legend label)
CLASSES = {
    1: ('#d6604d', 'Growth'), 2: ('#cfe6d3', 'No melt'),
    3: ('#4393c3', 'Melt'), 4: ('#d9d9d9', 'No data'),
}
LABELS = {
    'central_arctic': 'Central Arctic', 'chukchi_sea': 'Chukchi',
    'laptev_sea': 'Laptev', 'kara_sea': 'Kara', 'barents_sea': 'Barents',
    'east_greenland_sea': 'E. Greenland', 'hudson_bay': 'Hudson Bay',
    'canadian_archipelago': 'Can. Arch.',
}
LAND = 'xkcd:putty'


def _region_names(ds: xr.Dataset) -> dict:
    r'''
    Map the region identifiers to their names.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS12_fig6_regions.nc``.

    Returns
    -------
    dict
        Region identifier to region name.
    '''
    attrs = ds['region_id'].attrs
    return dict(zip(
        np.asarray(attrs['flag_values']).tolist(),
        attrs['flag_meanings'].split()
    ))


def plot_regions(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw the difference maps and the region classification.

    Parameters
    ----------
    ds : xr.Dataset
        Contents of ``figS12_fig6_regions.nc``.

    Returns
    -------
    plt.Figure
        The figure of the differences and regions.

    Examples
    --------
    >>> fig = plot_regions(xr.open_dataset('figS12_fig6_regions.nc'))
    ... # doctest: +SKIP
    '''
    x, y = ds['x_coord'].values, ds['y_coord'].values
    fig = plt.figure(figsize=(6.95, 2.75), dpi=300)
    gs = mpl_gs.GridSpec(
        nrows=2, ncols=3, height_ratios=(1, 0.05), hspace=0.32,
        wspace=0.08, left=0.01, right=0.99, bottom=0.0, top=0.92
    )
    axs = [fig.add_subplot(gs[0, i], projection=ccrs.NorthPolarStereo())
           for i in range(3)]
    for ax in axs:
        ax.set_anchor('N')
        strip_map_axis(ax, EXTENT, land_zorder=None)
        ax.add_feature(
            cartopy.feature.LAND, fc=LAND, zorder=98
        )
    cmap = cmocean.cm.balance
    maps = [
        ('volume_change_difference', 2.5, 'a',
         r' Thermodynamic $\Delta$Volume (GenSIM $-$ neXtSIM)',
         r'$10^{-3}$ km$^{3}$ day$^{-1}$'),
        ('speed_difference', 0.1, 'b',
         r' $\Delta$Speed (GenSIM $-$ neXtSIM)', r'm s$^{-1}$'),
    ]
    for k, (name, half, letter, title, unit) in enumerate(maps):
        axs[k].set_facecolor(cmap(0.5))
        mesh = axs[k].pcolormesh(
            x, y, ds[name].values, cmap=cmap, rasterized=True,
            norm=mpl_c.CenteredNorm(halfrange=half)
        )
        axs[k].text(
            x=0.0, y=1.01, s=bold(letter) + title, ha='left', va='bottom',
            transform=axs[k].transAxes, fontsize=6.5
        )
        cax = fig.add_subplot(gs[1, k])
        cbar = fig.colorbar(mesh, cax, orientation='horizontal',
                            extend='both')
        cbar.set_label(unit, labelpad=4)
    ax = axs[2]
    ax.set_facecolor('white')
    codes = sorted(CLASSES)
    cls = ds['region_class'].values
    shown = np.where(cls > 0, cls, np.nan).astype(float)
    ax.pcolormesh(
        x, y, shown, rasterized=True, zorder=2,
        cmap=mpl_c.ListedColormap([CLASSES[c][0] for c in codes]),
        norm=mpl_c.BoundaryNorm(np.arange(1, 6) - 0.5, len(codes)),
    )
    reg = ds['region_id'].values
    names = _region_names(ds)
    for rid, name in names.items():
        if rid == 0:
            continue
        mask = (reg == rid).astype(float)
        ax.contour(x, y, mask, levels=[0.5], colors='black',
                   linewidths=0.4, zorder=4)
        ok = ((mask > 0) & (x > -2.9e6) & (x < 1.5e6) & (y > -2.6e6)
              & (y < 2.1e6))
        ax.text(
            np.median(x[ok]), np.median(y[ok]), LABELS[name],
            fontsize=6.5, ha='center', va='center', zorder=100,
            bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none',
                      alpha=0.75)
        )
    ax.text(
        x=0.0, y=1.01, s=bold('c') + ' Regions', ha='left', va='bottom',
        transform=ax.transAxes
    )
    lax = fig.add_subplot(gs[1, 2])
    lax.axis('off')
    handles = [
        mpl_p.Patch(fc=CLASSES[1][0], label='Growth'),
        mpl_p.Patch(fc=CLASSES[2][0], ec='0.5', lw=0.4, label='No melt'),
        mpl_p.Patch(fc=CLASSES[3][0], label='Melt'),
        mpl_p.Patch(fc=CLASSES[4][0], label='No data'),
        mpl_p.Patch(fc='white', ec='0.4', lw=0.5, label='Not analysed'),
    ]
    lax.legend(
        handles=handles, ncols=3, loc='center', bbox_to_anchor=(0.5, 0.5),
        bbox_transform=lax.transAxes, fontsize=7, handlelength=1.8,
        handleheight=1.3, columnspacing=0.9, frameon=False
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
    ds = xr.open_dataset(Path(args.data_dir) / 'figS12_fig6_regions.nc')
    save_figure(plot_regions(ds), args.out, args.dpi)


if __name__ == '__main__':
    main()
