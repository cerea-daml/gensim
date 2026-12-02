#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Figure 5: long-term GenSIM simulation 1995-2024.'''

# System modules
import logging
from typing import Optional, Sequence

# External modules
import cartopy
import cartopy.crs as ccrs
import cmocean  # noqa: F401 (registers the cmo colormaps)
import matplotlib.dates as mpl_d
import matplotlib.gridspec as mpl_gs
import matplotlib.patches as mpl_p
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
from _style import parse_args, set_style

main_logger = logging.getLogger(__name__)
__all__ = ['plot_fig05', 'main']

C_GENSIM = '#E65007'
C_NEXTSIM = '#00A9B3'
C_PIOMAS = '#0072B2'
C_ICESAT = '#666666'
C_OBS = 'black'
LW = 1.2


def panel_title(ax: plt.Axes, letter: str, text: str) -> None:
    r'''
    Add a panel title with a bold letter above an axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to annotate.
    letter : str
        Panel letter.
    text : str
        Title text.

    Returns
    -------
    None

    Examples
    --------
    >>> panel_title(ax, 'a', 'Volume')  # doctest: +SKIP
    '''
    ax.text(
        0.0, 1.02, r'$\mathbf{' + letter + r'}$ ' + text, ha='left',
        va='bottom', transform=ax.transAxes,
    )


def plot_fig05(ds: xr.Dataset) -> plt.Figure:
    r'''
    Draw Figure 5.

    Parameters
    ----------
    ds : xarray.Dataset
        Contents of ``fig05_longterm.nc``.

    Returns
    -------
    matplotlib.figure.Figure
        The finished figure.

    Examples
    --------
    >>> fig = plot_fig05(xr.open_dataset('fig05_longterm.nc'))
    ...  # doctest: +SKIP
    '''
    fig = plt.figure(figsize=(7.0866, 4.1), dpi=300)
    gs = mpl_gs.GridSpec(nrows=2, ncols=2, hspace=0.5, wspace=0.2)

    # Panel a: volume
    ax_vol = fig.add_subplot(gs[0, 0])
    ax_vol.grid(axis='y', lw=0.3, c='0.8')
    ax_vol.axvline(
        x=pd.to_datetime('2007-01-01'), c='black', lw=0.5, ls='-', zorder=9,
    )
    ax_vol.arrow(
        x=pd.to_datetime('2007-02-01'), y=26, dx=360 * 6.5, dy=0,
        width=.002, head_width=0.3, head_length=60, ec='black', fc='black',
    )
    ax_vol.text(
        pd.Timestamp('2007-03-01'), 22.5, 'Regime shift', ha='left',
        va='bottom',
    )
    ax_vol.add_artist(mpl_p.Ellipse(
        (pd.Timestamp('2012-09-30'), 4), 360., 6., ec='black', fc='none',
        lw=0.5, zorder=9,
    ))
    ax_vol.text(
        pd.Timestamp('2012-09-30'), 7.5, 'Observed\nminimum', ha='center',
        va='bottom',
    )
    time = pd.to_datetime(ds['time_volume'].values)
    april = time.month == 4
    sept = time.month == 9
    series = [
        ('smos', 'CS2SMOS', 'black', 1.0, 5),
        ('icesat', 'ICESat-2', C_ICESAT, 1.3, 5),
        ('piomas', 'PIOMAS', C_PIOMAS, LW, 6),
        ('nextsim', 'neXtSIM', C_NEXTSIM, LW, 7),
        ('gensim', 'GenSIM', C_GENSIM, LW + 0.3, 8),
    ]
    handles = {}
    for key, label, color, lw, zorder in series:
        vals = ds[f'volume_{key}'].values
        handles[key], = ax_vol.plot(
            time[april], vals[april], c=color, label=label, lw=lw,
            zorder=zorder,
        )
        if key != 'smos':
            ax_vol.plot(time[sept], vals[sept], c=color, lw=lw, zorder=zorder)
    ax_vol.set_xlim(
        pd.to_datetime('1995-01-01'), pd.to_datetime('2024-12-31'),
    )
    ax_vol.set_xticks(pd.date_range('1995-01-01', '2025-01-01', freq='5YS'))
    ax_vol.xaxis.set_major_formatter(mpl_d.DateFormatter('%Y'))
    ax_vol.set_ylabel(r'Volume (10$^3$ km$^3$)')
    ax_vol.set_ylim(0, 27)
    ax_vol.set_yticks([0., 5., 10, 15, 20, 25])
    panel_title(ax_vol, 'a', 'Avg. volume for April and September')

    # Panels b, c: thickness change maps
    sub = gs[0, 1].subgridspec(1, 3, width_ratios=(0.49, 0.49, 0.02))
    ax_map = [
        fig.add_subplot(g, projection=ccrs.NorthPolarStereo())
        for g in list(sub)[:2]
    ]
    for axi in ax_map:
        axi.xaxis.set_visible(False)
        axi.yaxis.set_visible(False)
        axi.set_yticks([])
        for side in ['left', 'right', 'bottom']:
            axi.spines[side].set_visible(False)
        axi.set_extent(
            [-3_000_000, 2_000_000, -2_500_000, 2_500_000],
            ccrs.NorthPolarStereo(),
        )
        axi.add_feature(cartopy.feature.LAND, fc='xkcd:putty', zorder=98)
    ax_map[0].set_facecolor(cmocean.cm.balance(0.))
    mesh = ax_map[0].pcolormesh(
        ds['x_coord'].values, ds['y_coord'].values,
        ds['gensim_thickness_change'].values, cmap='cmo.balance',
        vmin=-2, vmax=2, rasterized=True,
    )
    panel_title(ax_map[0], 'b', 'GenSIM')
    ax_map[1].set_facecolor(cmocean.cm.ice(0.))
    ax_map[1].pcolormesh(
        ds['piomas_longitude'].values, ds['piomas_latitude'].values,
        ds['piomas_thickness_change'].values, cmap='cmo.balance',
        vmin=-2, vmax=2, rasterized=True, transform=ccrs.PlateCarree(),
    )
    panel_title(ax_map[1], 'c', 'PIOMAS')
    bbox = ax_map[0].get_position()
    bbox_1 = ax_map[1].get_position()
    cax = fig.add_subplot(sub[2])
    cbar = fig.colorbar(mesh, cax, orientation='vertical', extend='both')
    cbar.set_label(r'$\Delta$Thick (m) / 20 yr', labelpad=4)
    fig.text(
        (bbox.x0 + bbox_1.x1) / 2, bbox.y0 - 0.05,
        'Change in winter thickness 2000s→2020s', ha='center',
        va='bottom',
    )

    # Panel d: standardised volume export
    ax_tr = fig.add_subplot(gs[1, 0])
    ax_tr.axhline(0, c='black', lw=0.5)
    ttime = pd.to_datetime(ds['time_transport'].values)
    p_nxt, = ax_tr.plot(
        ttime, ds['transport_zscore_nextsim'].values, c=C_NEXTSIM, lw=0.6,
        zorder=3,
    )
    p_gen, = ax_tr.plot(
        ttime, ds['transport_zscore_gensim'].values, c=C_GENSIM, lw=0.6,
        zorder=4,
    )
    obs = ds['transport_zscore_obs'].values
    p_obs, = ax_tr.plot(
        ttime, obs, c=C_OBS, lw=0.7, marker='o', ms=1.5, zorder=6,
    )
    ax_tr.set_xlim(
        pd.to_datetime('1995-01-01'), pd.to_datetime('2024-12-31'),
    )
    ax_tr.set_xticks(pd.date_range('1995-01-01', '2025-01-01', freq='5YS'))
    ax_tr.xaxis.set_major_formatter(mpl_d.DateFormatter('%Y'))
    ax_tr.set_ylabel('Standardised export\n(z-score)')
    ax_tr.set_ylim(-3, 4)
    ax_tr.set_yticks([-2, 0, 2, 4])
    panel_title(ax_tr, 'd', 'Volume export through Fram Strait')
    ax_tr.text(
        0.99, 0.97,
        '$r$ (2000–2014), GenSIM / neXtSIM vs obs.: '
        f"{ds.attrs['fram_pearson_r_2000_2014_gensim_obs']:.2f} / "
        f"{ds.attrs['fram_pearson_r_2000_2014_nextsim_obs']:.2f}",
        transform=ax_tr.transAxes, ha='right', va='top', fontsize=6,
    )

    # Panel e: extent trend
    sub = gs[1, 1].subgridspec(1, 2, width_ratios=(0.98, 0.02))
    ax_hi = fig.add_subplot(sub[0])
    cf = ax_hi.pcolormesh(
        ds['gensim_extent_trend'].values.T, cmap='RdBu', vmin=-1.5,
        vmax=1.5,
    )
    ax_hi.set_ylim(12, 0)
    labels = ds['trend_window_label_year'].values
    ax_hi.set_xticks(np.arange(1, 10, 2) + 0.5, labels[1::2])
    ax_hi.set_yticks(
        np.arange(12) + 0.5,
        ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'],
        fontsize=6,
    )
    panel_title(ax_hi, 'e', '20-year extent trend for GenSIM')
    cax = fig.add_subplot(sub[1])
    cbar = fig.colorbar(cf, cax, orientation='vertical', extend='both')
    cbar.set_label(r'Trend (10$^6$ km$^{2}$ 10yr$^{-1}$)', labelpad=4)

    # Legend
    fig.legend(
        [handles['smos'], handles['icesat'], handles['piomas'], p_nxt,
         p_gen, Line2D([0], [0], c=C_OBS, lw=0.7, marker='o', ms=1.5)],
        ['CS2SMOS', 'ICESat-2', 'PIOMAS', 'neXtSIM', 'GenSIM',
         'Obs. (Spreen et al., 2020)'],
        ncols=6, loc='upper center', bbox_to_anchor=(0.5, 0.0),
        columnspacing=1.0, handlelength=1.5, fontsize=6.5, frameon=False,
    )
    fig.align_ylabels([ax_vol, ax_tr])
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
    >>> main(['--out', 'fig05.pdf'])  # doctest: +SKIP
    '''
    args = parse_args('Plot Figure 5 (long-term simulation).', argv)
    # The published Figure 5 was drawn without LaTeX (mathtext).
    set_style(False)
    ds = xr.open_dataset(args.data_dir / 'fig05_longterm.nc').load()
    fig = plot_fig05(ds)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight')


if __name__ == '__main__':
    main()
