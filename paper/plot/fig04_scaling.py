#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 4: fractal scaling of the deformation rates.'''

# System modules
import logging
from typing import Optional, Sequence

# External modules
import cartopy
import cartopy.crs as ccrs
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib.cm as mpl_cm
import matplotlib.collections as mpl_col
import matplotlib.colors as mpl_c
import matplotlib.gridspec as mpl_gs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# Internal modules
from _style import bold, parse_args, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_fig04', 'main']

C_GENSIM = '#E65007'
C_NEXTSIM = '#00A9B3'
MARKERS = ['x', '.', '+']


def plot_triangles(
    ax: plt.Axes,
    ds: xr.Dataset,
    name: str,
    cmap: object,
    norm: mpl_c.Normalize,
) -> mpl_col.PolyCollection:
    r'''
    Draw flat-coloured deformation triangles on a map axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Map axis in the north polar stereographic projection.
    ds : xarray.Dataset
        Contents of ``fig04_scaling.nc``.
    name : str
        Product prefix: 'sar', 'gensim', or 'nextsim'.
    cmap : object
        Colormap.
    norm : matplotlib.colors.Normalize
        Normalisation of the deformation rate.

    Returns
    -------
    matplotlib.collections.PolyCollection
        The drawn collection.

    Examples
    --------
    >>> plot_triangles(ax, ds, 'sar', cmap, norm)  # doctest: +SKIP
    '''
    vx = ds[f'{name}_vertex_x'].values
    vy = ds[f'{name}_vertex_y'].values
    verts = np.stack([vx, vy], axis=-1)
    value = ds[f'{name}_total_deformation'].values
    coll = mpl_col.PolyCollection(
        verts, array=value, cmap=cmap, norm=norm, edgecolors='none',
        rasterized=True,
    )
    ax.add_collection(coll)
    return coll


def scaling_panel(
    ax: plt.Axes,
    ds: xr.Dataset,
    tag: str,
    scale: np.ndarray,
) -> None:
    r'''
    Draw moments (markers) and fitted power laws (lines) of one panel.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to draw on.
    ds : xarray.Dataset
        Contents of ``fig04_scaling.nc``.
    tag : str
        'spatial' or 'temporal'.
    scale : numpy.ndarray
        Scales on the x-axis (km or days).

    Returns
    -------
    None

    Examples
    --------
    >>> scaling_panel(ax, ds, 'spatial', ds['spatial_scale'].values)
    ...  # doctest: +SKIP
    '''
    for name, color, lw, ls in [
        ('gensim', C_GENSIM, 0.75, '-'), ('nextsim', C_NEXTSIM, 0.5, '--'),
    ]:
        ax.loglog(
            scale, ds[f'{name}_{tag}_powerlaw'].values, c=color, lw=lw,
            ls=ls, zorder=2,
        )
        for i, marker in enumerate(MARKERS):
            ax.scatter(
                scale, ds[f'{name}_{tag}_moment'].values[:, i], c=color,
                marker=marker, zorder=3, lw=0.25,
            )
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks([], minor=True)
    ax.set_ylabel(r'$\dot{\epsilon}^q_{\mathrm{tot}} (\text{day}^{-q})$')


def plot_fig04(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw Figure 4.

    Parameters
    ----------
    ds : xarray.Dataset
        Contents of ``fig04_scaling.nc``.

    Returns
    -------
    matplotlib.figure.Figure
        The finished figure.

    Examples
    --------
    >>> fig = plot_fig04(xr.open_dataset('fig04_scaling.nc'))
    ...  # doctest: +SKIP
    '''
    fig = plt.figure(figsize=(7, 4), dpi=300)
    gs_map = mpl_gs.GridSpec(
        nrows=1, ncols=3, figure=fig, bottom=0.4, top=0.95, left=0.1,
        right=0.95,
    )
    ax_map = [
        fig.add_subplot(gs, projection=ccrs.NorthPolarStereo())
        for gs in gs_map
    ]
    cmap = plt.get_cmap('cmo.amp')
    norm = mpl_c.SymLogNorm(
        linthresh=0.1, linscale=0.8, vmin=0., vmax=1., clip=True,
    )
    for axi in ax_map:
        axi.xaxis.set_visible(False)
        axi.yaxis.set_visible(False)
        axi.set_yticks([])
        for side in ['left', 'right', 'bottom']:
            axi.spines[side].set_visible(False)
        axi.set_extent(
            [-2_000_000, 2_000_000, -1_500_000, 2_500_000],
            ccrs.NorthPolarStereo(),
        )
        axi.add_feature(
            cartopy.feature.LAND, fc='xkcd:putty', zorder=98,
            rasterized=True,
        )
    for axi, name, title in zip(
        ax_map, ['sar', 'gensim', 'nextsim'],
        ['Sentinel-1 SAR', 'GenSIM', 'neXtSIM'],
    ):
        plot_triangles(axi, ds, name, cmap, norm)
    for axi, letter, title in zip(
        ax_map, 'abc', ['Sentinel-1 SAR', 'GenSIM', 'neXtSIM'],
    ):
        axi.text(
            0., 1.01, bold(letter) + ' ' + title, ha='left', va='bottom',
            transform=axi.transAxes,
        )

    bbox = ax_map[0].get_position()
    cax = fig.add_axes(
        [bbox.x0 - 0.01, bbox.y0 + 0.015, 0.005, bbox.y1 - bbox.y0 - 0.03]
    )
    sm = mpl_cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax, orientation='vertical', extend='max')
    cbar.set_label(
        r'Total deformation rate $\dot{\epsilon}_{\mathrm{tot}}$ '
        r'(day$^{-1}$)', labelpad=3.55,
    )
    cbar.set_ticks([0., 0.1, 1.])
    cbar.set_ticklabels(['0', '0.1', '1'])
    cax.yaxis.set_ticks_position('left')
    cax.yaxis.set_label_position('left')

    gs_sc = mpl_gs.GridSpec(
        nrows=1, ncols=3, figure=fig, left=0.1, right=0.95, bottom=0.1,
        top=0.38, wspace=0.35,
    )
    ax_sc = [fig.add_subplot(gs) for gs in gs_sc]

    # Panel d: density
    ax = ax_sc[0]
    ax.loglog(
        ds['rate'].values, ds['gensim_density'].values, c=C_GENSIM,
        lw=0.75, ls='-', label='GenSIM',
    )
    ax.loglog(
        ds['rate'].values, ds['nextsim_density'].values, c=C_NEXTSIM,
        lw=0.5, ls='--', label='neXtSIM',
    )
    ax.set_ylabel('Density', labelpad=3)
    ax.set_xlabel(r'$\dot{\epsilon}_{\mathrm{tot}}$ (day$^{-1}$)', labelpad=1)
    ax.set_xlim(2E-3, 1)
    ax.set_ylim(1E-3, 50)
    ax.text(
        0., 1.01, bold('d') + ' Rate at 12 h and 12 km', ha='left',
        va='bottom', transform=ax.transAxes,
    )
    ax.legend(loc=3)

    # Panel e: spatial scaling
    ax = ax_sc[1]
    scaling_panel(ax, ds, 'spatial', ds['spatial_scale'].values)
    ax.set_xlim(10, 1000)
    ax.set_xticks(
        [12, 24, 48, 96, 192, 384],
        ['12', '24', '48', '96', '192', '384'],
    )
    ax.set_xticks([], minor=True)
    ax.set_ylim(1E-5, 4E-2)
    for y, q in [(2.1E-2, 1), (5E-4, 2), (1.7E-5, 3)]:
        ax.text(500, y, s=f'q={q}', ha='left', va='center')
    ax.set_xlabel('Spatial scale (km)')
    ax.text(
        0., 1.01, bold('e') + ' Spatial scaling at 12 h', ha='left',
        va='bottom', transform=ax.transAxes,
    )

    # Panel f: temporal scaling
    ax = ax_sc[2]
    scaling_panel(ax, ds, 'temporal', ds['time_scale'].values)
    ax.set_xlim(0.4, 100)
    ax.set_ylim(3E-6, 4E-2)
    for y, q in [(1.2E-2, 1), (2.2E-4, 2), (6E-6, 3)]:
        ax.text(50, y, s=f'q={q}', ha='left', va='center')
    ax.set_xlabel('Temporal scale (day)')
    ax.text(
        0., 1.01, bold('f') + ' Temporal scaling at 12 km', ha='left',
        va='bottom', transform=ax.transAxes,
    )
    return fig


def main(argv: Optional[Sequence[str]] = None) -> None:
    r'''
    Command-line entry point.

    Parameters
    ----------
    argv : sequence of str, optional, default = None
        Command-line arguments; defaults to ``sys.argv``.

    Returns
    -------
    None

    Examples
    --------
    >>> main(['--out', 'fig04.pdf'])  # doctest: +SKIP
    '''
    args = parse_args('Plot Figure 4 (fractal scaling).', argv)
    set_style(False if args.no_tex else None)
    ds = xr.open_dataset(args.data_dir / 'fig04_scaling.nc').load()
    fig = plot_fig04(ds)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight')


if __name__ == '__main__':
    main()
