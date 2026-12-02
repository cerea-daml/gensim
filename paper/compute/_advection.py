#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Tobias Sebastian Finn, tobias.finn@enpc.fr
#
#    Copyright (C) {2025}  {Tobias Sebastian Finn}

# System modules
import logging
from typing import Callable, Optional

# External modules
import xarray as xr
import numpy as np

from tqdm.autonotebook import tqdm

from scipy.interpolate import RegularGridInterpolator, griddata

# Internal modules


main_logger = logging.getLogger(__name__)


def estimate_delta_dist(
        x_coords: np.ndarray, y_coords: np.ndarray
):
    """
    Estimate horizontal (dx) and vertical (dy) distances between adjacent
    grid points.

    Parameters:
    x_coords : np.ndarray
        X-coordinate values of the grid.
    y_coords : np.ndarray
        Y-coordinate values of the grid.

    Returns:
    tuple of np.ndarray
        (dx, dy) arrays representing distances in x and y directions.
    """
    # Stack x and y coordinates into a single array for vectorized ops.
    # Resulting shape: (2, ny, nx)
    coords = np.stack((x_coords, y_coords), axis=0)

    # Compute horizontal differences between adjacent grid points.
    # Centered difference: (next - previous) / 2
    dx = (np.roll(coords, -1, axis=2)-np.roll(coords, 1, axis=2))/2
    dx[:, :, 0] = coords[:, :, 1]-coords[:, :, 0]
    dx[:, :, -1] = coords[:, :, -1]-coords[:, :, -2]
    dx = np.sqrt((dx**2).sum(axis=0))

    # Compute vertical differences between adjacent grid points.
    dy = (np.roll(coords, -1, axis=1)-np.roll(coords, 1, axis=1))/2
    dy[:, 0] = coords[:, 1]-coords[:, 0]
    dy[:, -1] = coords[:, -1]-coords[:, -2]
    dy = np.sqrt((dy**2).sum(axis=0))
    return dx, dy


class CoordinateToIndexInterpolator(object):
    """
    Interpolator converting (x, y) coordinates to fractional grid indices.
    """
    def __init__(
            self,
            x_coords: np.ndarray,
            y_coords: np.ndarray,
            interp_method: str = "linear",
            fill_value: float = -1.
    ):
        """
        Initialize interpolator with coordinate grids.

        Parameters:
        x_coords, y_coords : array_like, shape (ny, nx)
            Coordinate arrays defining the grid
        interp_method : str, optional
            Interpolation method ('linear', 'nearest', 'cubic')
        fill_value : float, optional
            Value for out-of-bounds points
        """
        # Convert inputs to NumPy arrays for uniform handling.
        self.x_coords = np.asarray(x_coords)
        self.y_coords = np.asarray(y_coords)

        # Validate input shapes – both grids must share the same dimensions.
        if self.x_coords.shape != self.y_coords.shape:
            raise ValueError("x_coords and y_coords must have the same shape")

        ny, nx = self.x_coords.shape

        # Create index grids. Offsetting by 0.5 yields cell-centre indices.
        self.index_x, self.index_y = np.meshgrid(
            np.arange(nx) + 0.5, np.arange(ny) + 0.5
        )

        # Flatten coordinate and index grids for use with griddata.
        self.coords_flat = np.column_stack((
            self.x_coords.ravel(),
            self.y_coords.ravel()
        ))
        self.indices_flat = np.column_stack((
            self.index_x.ravel(),
            self.index_y.ravel()
        ))
        self.interp_method = interp_method
        self.fill_value = fill_value

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """
        Interpolate points to grid indices.

        Parameters:
        points : array_like, shape (n_points, 2)
            Coordinates to interpolate to indices

        Returns:
        indices : ndarray, shape (n_points, 2)
            Interpolated grid indices
        """
        # Ensure input is an ndarray.
        points = np.asarray(points)
        # Allow a single point to be passed as a 1‑D array.
        if points.ndim == 1:
            points = points.reshape(-1, 2)
        elif points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Points must be of shape (n_points, 2)")
        # Perform interpolation using SciPy's griddata.
        indices = griddata(
            points=self.coords_flat,
            values=self.indices_flat,
            xi=points,
            method=self.interp_method,
            fill_value=self.fill_value
        )
        return indices


class IndexToCoordinateInterpolator:
    """
    Interpolator that maps grid indices back to physical coordinates
    using regular grid interpolation.
    """
    def __init__(
            self,
            x_coords: np.ndarray,
            y_coords: np.ndarray,
            interp_method: str = "linear",
            fill_value: float = -1.
    ):
        """
        Initialize interpolator for index -> coordinate conversion.
        
        Parameters:
        x_coords, y_coords : array_like, shape (ny, nx)
            Coordinate arrays defining the grid
        """
        # Store coordinate arrays as NumPy arrays.
        self.x_coords = np.asarray(x_coords)
        self.y_coords = np.asarray(y_coords)
        
        # Verify that both coordinate grids share the same shape.
        if self.x_coords.shape != self.y_coords.shape:
            raise ValueError("x_coords and y_coords must have the same shape")
            
        ny, nx = self.x_coords.shape
        
        # Build interpolators for the x‑ and y‑components separately.
        self.x_interpolator = RegularGridInterpolator(
            (np.arange(ny) + 0.5, np.arange(nx) + 0.5), 
            self.x_coords, 
            method=interp_method,
            bounds_error=False,
            fill_value=fill_value
        )
        
        self.y_interpolator = RegularGridInterpolator(
            (np.arange(ny) + 0.5, np.arange(nx) + 0.5), 
            self.y_coords, 
            method=interp_method,
            bounds_error=False,
            fill_value=fill_value
        )
    
    def __call__(self, indices):
        """
        Interpolate indices to coordinates.
        
        Parameters:
        indices : array_like, shape (n_points, 2)
            Index coordinates (x, y) to interpolate to physical coordinates
            
        Returns:
        coordinates : ndarray, shape (n_points, 2)
            Interpolated physical coordinates (x, y)
        """
        # Ensure indices are a NumPy array.
        indices = np.asarray(indices)
        
        # Accept a single index as a 1‑D array.
        if indices.ndim == 1:
            indices = indices.reshape(-1, 2)
        elif indices.ndim != 2 or indices.shape[1] != 2:
            raise ValueError("Indices must be of shape (n_points, 2)")
            
        # Swap order to (y, x) because RegularGridInterpolator expects that.
        interp_indices = np.column_stack((indices[:, 1], indices[:, 0]))
        
        # Interpolate each component independently.
        x_coords = self.x_interpolator(interp_indices)
        y_coords = self.y_interpolator(interp_indices)
        
        # Stack the results back into (x, y) pairs.
        coordinates = np.column_stack((x_coords, y_coords))
        
        return coordinates


class AdvectionCore(object):
    """
    Core advection engine handling time interpolation, index updates,
    and velocity integration for a spatial grid.
    """
    def __init__(
            self,
            delta_t: float = 3600,
            delta_t_model: float = 3600 * 12,
            avg_win_model: float = 3600 * 6
    ) -> None:
        """
        Initialize advection core parameters.

        Parameters:
        delta_t : float
            Time step for advection (seconds).
        delta_t_model : float, optional
            Model time step (default 12 * delta_t).
        avg_win_model : float, optional
            Averaging window for model (default 6 * delta_t).
        """
        # Store the advection time step.
        self.delta_t = delta_t
        # Pre‑compute interpolation weights for the whole interval.
        self.interp_weights = self._estimate_weights(
            delta_t_model, avg_win_model
        )

    @property
    def backward(self) -> bool:
        """
        True if advection is backward in time (negative delta_t).
        """
        return self.delta_t < 0

    @property
    def abs_delta_t(self) -> float:
        """
        Absolute value of the advection time step.
        """
        return np.abs(self.delta_t)
        
    def _estimate_weights(
            self, delta_t_model: float, avg_win_model: float
    ) -> np.ndarray:
        """
        Compute interpolation weights for temporal advection.

        Parameters:
        delta_t_model : float
            Model time step.
        avg_win_model : float
            Averaging window for the model.

        Returns:
        np.ndarray
            Array of shape (n_int_steps, 2) containing forward and backward
            interpolation weights for each intermediate step.
        """
        # Number of internal time steps required to span the model interval.
        n_int_steps = int(delta_t_model / self.abs_delta_t)
        # Number of averaging steps (including the final step).
        n_avg_steps = int(
            (delta_t_model-avg_win_model) / self.abs_delta_t
        ) + 1

        # Linear weights decreasing from 1 to 0 across the interval.
        interp_weights = np.arange(n_int_steps+1)
        interp_weights = (
            (n_avg_steps-interp_weights)/n_avg_steps
        ).clip(min=0, max=1)
        interp_weights = np.stack([
            interp_weights, 1-interp_weights
        ], axis=1)
        # Reverse order if advecting backwards in time.
        if self.backward:
            interp_weights = interp_weights[::-1]
        # Drop the last weight (no need for a step at the final index).
        interp_weights = interp_weights[:-1]
        return interp_weights

    def _time_interpolate_velocities(
            self,
            start_velocity: np.ndarray,
            end_velocity: np.ndarray
    ) -> np.ndarray:
        """
        Interpolate velocities between start and end times.

        Parameters:
        start_velocity : np.ndarray
            Velocity field at start time.
        end_velocity : np.ndarray
            Velocity field at end time.

        Returns:
        np.ndarray
            Velocity field interpolated for each intermediate time step.
        """
        # Stack start and end velocity fields along a new axis.
        interp_velocity = np.stack([start_velocity, end_velocity], axis=0)
        # Apply pre‑computed weights via Einstein summation.
        interp_velocity = np.einsum(
            "kt,tcyx->kcyx", self.interp_weights, interp_velocity
        )
        return interp_velocity

    def _index_velocity(
        self, index: np.ndarray, velocity: np.ndarray
    ) -> np.ndarray:
        """
        Sample velocity field at integer grid indices.
    
        Parameters:
        index : np.ndarray
            Array of interpolated indices (float) to be rounded.
        velocity : np.ndarray
            Velocity field to sample.
    
        Returns:
        np.ndarray
            Velocity values sampled at integer grid positions.
        """
        # Convert floating‑point indices to integer positions.
        int_index = index.astype(int)
    
        # Determine grid dimensions from the velocity field shape.
        ny, nx = velocity.shape[-2:]
    
        # Clip indices to the valid range for safe array indexing.
        # This prevents IndexError when advected indices fall outside the domain.
        int_index[..., 0] = np.clip(int_index[..., 0], 0, nx - 1)
        int_index[..., 1] = np.clip(int_index[..., 1], 0, ny - 1)
    
        # Sample the velocity field at those (now safe) integer locations.
        indexed_velocity = velocity[:, int_index[..., 1], int_index[..., 0]]
    
        # Move the time axis to the last dimension for consistency.
        return np.moveaxis(indexed_velocity, 0, -1)

    def _integration_step(
            self, index: np.ndarray, indexed_velocity: np.ndarray
    ) -> np.ndarray:
        """
        Perform one integration step using the provided velocity.

        Parameters:
        index : np.ndarray
            Current grid index positions.
        indexed_velocity : np.ndarray
            Velocity values at integer indices.

        Returns:
        np.ndarray
            Updated grid indices after applying the velocity over delta_t.
        """
        return index + indexed_velocity * self.delta_t

    def _constrain_index(
            self, index: np.ndarray, nx: int, ny: int
    ) -> np.ndarray:
        """
        Constrain index positions to lie within the domain bounds.

        Parameters:
        index : np.ndarray
            Index coordinates to be constrained.
        nx : int
            Number of points in x-direction.
        ny : int
            Number of points in y-direction.

        Returns:
        np.ndarray
            Constrained index array.
        """
        # Clip indices to the valid range [0, nx] and [0, ny].
        index[..., 0] = index[..., 0].clip(min=0, max=nx)
        index[..., 1] = index[..., 1].clip(min=0, max=ny)
        return index

    def __call__(
            self,
            index: np.ndarray,
            start_velocity: np.ndarray,
            end_velocity: np.ndarray
    ) -> np.ndarray:
        """
        Apply advection to an initial index using start and end velocity fields.

        Parameters:
        index : np.ndarray
            Initial index positions.
        start_velocity : np.ndarray
            Velocity field at the start of the interval.
        end_velocity : np.ndarray
            Velocity field at the end of the interval.

        Returns:
        np.ndarray
            Updated index positions after advection.
        """
        # Determine the grid dimensions from the velocity field shape.
        ny, nx = start_velocity.shape[-2:]
        # Interpolate velocities for each sub‑step of the time interval.
        interp_velocity = self._time_interpolate_velocities(
            start_velocity, end_velocity
        )
        # Sequentially update the index for each interpolated velocity.
        for velocity in interp_velocity:
            indexed_velocity = self._index_velocity(index, velocity)
            index = self._integration_step(index, indexed_velocity)
            index = self._constrain_index(index, nx, ny)
        return index


class Advection(object):
    """
    High-level wrapper that uses `AdvectionCore` and interpolation utilities
    to advect coordinates based on provided velocity data.
    """
    def __init__(
            self,
            x_coords: np.ndarray,
            y_coords: np.ndarray,
            delta_t: float = 3600,
            delta_t_model: float = 3600 * 12,
            avg_win_model: float = 3600 * 6,
            pbar: bool = True
    ):
        """
        Initialize the advection wrapper.

        Parameters:
        x_coords, y_coords : np.ndarray
            Coordinate arrays defining the spatial grid.
        delta_t : float, optional
            Time step for advection (seconds).
        delta_t_model : float, optional
            Model time step (default 12 * delta_t).
        avg_win_model : float, optional
            Averaging window for the model (default 6 * delta_t).
        pbar : bool, optional
            If the progressbar should be activated (default True).
        """
        # To activate progressbar
        self.pbar = pbar

        # Create the core advection engine.
        self._core = AdvectionCore(
            delta_t=delta_t,
            delta_t_model=delta_t_model,
            avg_win_model=avg_win_model
        )
        # Build interpolators for coordinate ↔ index conversion.
        self._interpolator_to_index = CoordinateToIndexInterpolator(
            x_coords=x_coords, y_coords=y_coords
        )
        self._interpolator_to_coords = IndexToCoordinateInterpolator(
            x_coords=x_coords, y_coords=y_coords
        )
        # Pre‑compute grid spacing for velocity normalization.
        self.dx, self.dy = estimate_delta_dist(x_coords, y_coords)
    
    def _convert_into_local_velocity(
        self, dataset: xr.Dataset
    ) -> xr.Dataset:
        """
        Convert dataset wind components to local velocity units.

        Parameters:
        dataset : xr.Dataset
            Input dataset containing 'siu' and 'siv' wind components.

        Returns:
        xr.Dataset
            Dataset with local velocity fields normalized by grid spacing.
        """
        # Convert wind components to velocities in grid units.
        local_velocity = xr.concat([
            dataset["siu"]/self.dx,
            dataset["siv"]/self.dy
        ], "coord_name")
        # Reorder dimensions to (time, coord_name, y, x).
        local_velocity = local_velocity.transpose(
            "time", "coord_name", "y", "x"
        )
        return local_velocity

    @staticmethod
    def _interpolate_tracers(
            tracers: np.ndarray, adv_idx: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """
        Interpolate tracer fields onto advected grid indices.
    
        Parameters
        ----------
        tracers : np.ndarray
            Tracer values with shape (..., ny, nx). The last two
            dimensions correspond to the spatial grid.
        adv_idx : np.ndarray
            Advected index positions with shape (..., 2) where the final
            dimension holds (x, y) coordinates in grid units.
        mask : np.ndarray
            Mask of updated indices (True=updated, False=masked) with shape 
            (ny, nx).
    
        Returns
        -------
        np.ndarray
            Tracer values interpolated at the advected positions,
            preserving the original shape of ``tracers``.
        """
        # Extract spatial dimensions.
        ny, nx = tracers.shape[-2:]
    
        # Build a (N, 2) array of (y, x) positions for the interpolator.
        interp_index = np.column_stack(
            (adv_idx[..., 1].flatten(), adv_idx[..., 0].flatten())
        )
    
        # Interpolate each time slice independently.
        interp_tracers = []
        for t in tracers.reshape(-1, ny, nx):
            interp = RegularGridInterpolator(
                (np.arange(ny) + 0.5, np.arange(nx) + 0.5),
                t,
                method="linear",
                bounds_error=False,
                fill_value=np.nan,
            )
            interp_tracers.append(interp(interp_index))
        # Re‑stack and reshape to the original tracer layout.
        advected_tracers = tracers.copy()
        advected_tracers[..., mask] = np.stack(interp_tracers, axis=0)
        return advected_tracers

    def advect_coordinates(
        self,
        start_coords: np.ndarray,
        dataset: xr.Dataset
    ):
        """
        Advect a set of start coordinates using the provided dataset.

        Parameters:
        start_coords : np.ndarray
            Initial coordinates (e.g., latitude/longitude) to advect.
        dataset : xr.Dataset
            Dataset containing wind fields for advection.

        Returns:
        np.ndarray
            Trajectory of coordinates over time steps.
        """
        # Number of time steps in the dataset.
        n_time_steps = len(dataset["time"])
        
        # Convert the dataset to local velocity (grid units).
        local_velocity = self._convert_into_local_velocity(dataset)
        # Extract the NumPy array for fast indexing.
        local_velocity = local_velocity.values
        
        # Map the start coordinates to fractional index space.
        start_idx = self._interpolator_to_index(
            start_coords.reshape(-1, 2)
        )
        # Initialise trajectory with the starting index.
        traj_idx = [start_idx]
        curr_idx = start_idx
        
        # Progress through each time step, updating the index via the core.
        for t in tqdm(range(n_time_steps-1), disable=not self.pbar):
            curr_idx = self._core(
                curr_idx, local_velocity[t], local_velocity[t+1]
            )
            traj_idx.append(curr_idx)

        # Stack all intermediate indices into a single array.
        traj_idx = np.stack(traj_idx, axis=0)
        traj_idx = traj_idx.reshape(-1, 2)
        
        # Convert back to physical coordinates.
        traj_coords = self._interpolator_to_coords(traj_idx)
        # Restore original coordinate shape.
        traj_coords = traj_coords.reshape(n_time_steps, *start_coords.shape)
        return traj_coords

    def advect_tracers(
            self,
            tracers: np.ndarray,
            dataset: xr.Dataset,
            func: Optional[Callable] = None,
            mask: Optional[np.ndarray] = None,
            fill_value: float = 0.
    ) -> np.ndarray:
        """
        Advect tracer fields through time using the supplied velocity dataset.
    
        Parameters
        ----------
        tracers : np.ndarray
            Initial tracer field(s) with shape (..., ny, nx).
        dataset : xr.Dataset
            Dataset containing ``siu`` and ``siv`` wind components.
        func : Callable, optional
            Optional post-processing function applied to the interpolated
            tracers at each step. It receives the tracer array and the
            current time step index.
        mask : np.ndarray, optional
            Optional mask applied to the advected tracers, filling masked 
            values with 'fill_value'. To stay consistent with the other parts
            of the repository, 'True' means unmasked and 'False' masked. The
            shape of this array should be (time, ny, nx). When the default 
            option None is given, masking is deactivated.
        fill_value : float, optional
            Optional value used to fill masked grid cells (default=0).
                
        Returns
        -------
        np.ndarray
            Predicted tracer fields for each time step, including the
            initial state.
        """
        # Check if backward semi-Lagrangian integration (delta_t < 0) is used
        assert self._core.backward, \
            "Backward semi-Lagrangian integration is currently only supported!"
        
        # Number of time steps in the dataset.
        n_time_steps = len(dataset["time"])
    
        # Convert wind components to local velocity (grid units).
        local_velocity = self._convert_into_local_velocity(dataset)
            
        # Set default for no masking
        curr_mask = np.ones(tracers.shape[-2:], dtype=bool)
        
        # Build a grid of integer indices for the tracer domain.
        index_y, index_x = np.where(curr_mask)
        cell_idx = np.stack([index_x + 0.5, index_y + 0.5], axis=1)
        cell_idx = cell_idx.astype(float).reshape(*tracers.shape[-2:], 2)

        # Initialise list of predictions with the initial tracer field.
        predictions = [tracers]
    
        # Iterate over each time interval, advecting and interpolating.
        for t in tqdm(range(n_time_steps - 1), disable=not self.pbar):
            if mask is not None:
                # Update mask
                curr_mask = mask[t+1]
            # Get advected indices
            adv_idx = self._core(
                cell_idx[curr_mask],
                local_velocity[t].values,
                local_velocity[t + 1].values,
            )
            # Interpolate tracers to advected indices
            adv_tracers = self._interpolate_tracers(
                predictions[-1], adv_idx, curr_mask
            )
            if func is not None:
                # Use function if given
                adv_tracers = func(adv_tracers, t)
            # Apply current mask on advected tracers
            adv_tracers = np.where(curr_mask, adv_tracers, fill_value)
            predictions.append(adv_tracers)
    
        # Stack predictions along a new time axis.
        predictions = np.stack(predictions, axis=0)
        return predictions
