#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Helpers shared by the paper compute scripts (no private imports).'''

# System modules
import logging
from typing import Tuple

# External modules
import numpy as np
import xarray as xr

main_logger = logging.getLogger(__name__)
__all__ = ['mask_dataarray', 'unmask_dataarray', 'load_aux']

STD_VARS = ['sit', 'sic', 'sid', 'siu', 'siv', 'snt']
STD = [1.0540, 0.4746, 0.4307, 0.0621, 0.0653, 0.1283]


def load_aux(aux_path: str) -> xr.Dataset:
    r'''
    Load the auxiliary dataset of the 512 x 512 model grid.

    Parameters
    ----------
    aux_path : str
        Path to ``ds_auxiliary.nc``.

    Returns
    -------
    xr.Dataset
        Auxiliary dataset (mask, latitude, longitude, x/y coordinates).
    '''
    return xr.open_dataset(aux_path).load()


def mask_dataarray(array: xr.DataArray, mask: np.ndarray) -> xr.DataArray:
    r'''
    Select the retained grid points of a (y, x) array into a flat grid.

    Parameters
    ----------
    array : xr.DataArray
        Array with dimensions y and x.
    mask : np.ndarray
        Boolean array of the flattened grid, True for retained points.

    Returns
    -------
    xr.DataArray
        Array with the stacked dimension ``grid``.
    '''
    array = array.stack(grid=['y', 'x'])
    array = array.isel(grid=mask)
    return array.drop_vars(['grid', 'y', 'x'])


def unmask_dataarray(
        array: xr.DataArray, ds_aux: xr.Dataset
) -> xr.DataArray:
    r'''
    Restore a flat, masked ``grid`` dimension onto the (y, x) grid.

    Parameters
    ----------
    array : xr.DataArray
        Array with the dimension ``grid``.
    ds_aux : xr.Dataset
        Auxiliary dataset with the mask and the x/y coordinates.

    Returns
    -------
    xr.DataArray
        Array with dimensions y and x, NaN at masked points.
    '''
    stacked = ds_aux.stack(grid=['y', 'x'])
    masked = stacked.isel(grid=stacked['mask'].astype(bool).values)
    array = array.assign_coords(grid=masked['grid'])
    array = array.unstack('grid')
    array = array.reindex(x=ds_aux['x'], y=ds_aux['y'])
    return array.chunk({'y': -1, 'x': -1})
