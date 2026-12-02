#!/usr/bin/env python
# -*- coding: utf-8 -*-

r'''Permutation feature importance of GenSIM (Figure 7 of the paper).

Re-computes the scores drawn in the permutation-feature-importance figure
(``notebooks/paper/fig_app_importance.ipynb`` of the development repo)
with the public ``gensim`` package and stores the raw scores, so that
they do not have to be digitised from the figure.

Method (identical to the notebook)
----------------------------------
* A 80 x 80 patch (``y=339:419``, ``x=204:284``) of the neXtSIM-OPA test
  data is used.  Valid samples are the times for which the sea-ice
  concentration is above 0.15 in the whole patch (and no value is NaN).
  The first two valid times are dropped, then ``n_samples`` (2048) times
  are drawn without replacement with ``numpy.random.default_rng(42)``.
  Each sample is a 12 h forecast step: initial state at ``idx - 2``,
  target at ``idx``, forcings at ``idx - 2`` and ``idx``, degree days at
  ``idx - 2``.
* The flow-matching network is evaluated at 20 pseudo times
  ``t = 0, 0.05, ..., 0.95`` on the *interpolated* latent
  ``x_t = t * tendency + (1 - t) * noise`` (single fixed noise draw per
  sample, ``torch.manual_seed(42)`` then ``randn_like``), conditioned on
  the encoded initial state, forcings, and degree days.
* Score: RMSE per output variable between the network output and the
  true flow-matching velocity ``tendency - noise`` over the 64 x 64
  inner points of the patch (8 grid points of border are ignored).
* Permutation: one feature group is shuffled across the batch
  (``torch.roll(x, 1, dim=0)``, i.e. permutation 0) while all other
  inputs stay unchanged.  Groups (panels of the figure):
  ``states_initial`` (conditioning channels 0-5), ``states_tendency``
  (the tendency in the interpolated latent, not the conditioning),
  ``forcing_initial`` (6-9), ``forcing_target`` (10-13),
  ``forcing_degree_days`` (14-17), ``forcing_all`` (6-17).
* Importance per output variable, group, and pseudo time:
  ``(rmse_group - rmse_baseline) / max_groups(rmse_group - rmse_baseline)``
  where the maximum runs over all groups and the baseline (the baseline
  contributes 0).  The figure colours this value with ``Reds`` on [0, 1].

Extension: ``--n_perm`` > 1 adds ``n_perm - 1`` random batch permutations
(``torch.randperm``, seed ``seed + p``) on top of the roll, and the
importance is computed from the permutation-mean RMSE.  ``--n_perm 1``
(default) is exactly the published single-roll computation.

Output
------
``--out`` is a NetCDF file; a long CSV with the same columns as
``fig07_importance.csv`` (``panel,series,kind,x,y,y_lo,y_hi,x_unit,
y_unit``) is written next to it (same stem, ``.csv``).

NetCDF variables
    ``rmse_baseline`` (pseudo_time, variable)
    ``rmse_perm`` (perm, group, pseudo_time, variable)
    ``importance`` (group, pseudo_time, variable), unclipped, from the
    permutation-mean RMSE
    ``importance_perm`` (perm, group, pseudo_time, variable)
    ``sampled_idx`` (sample), time indices of the test zarr
    Coordinates: ``group`` (the six panel names above), ``variable``
    (SIT, SIC, SID, SIU, SIV, SNT), ``pseudo_time`` (0 ... 0.95).
CSV
    ``panel`` = group, ``series`` = variable, ``kind`` = cell,
    ``x`` = pseudo time, ``y`` = importance clipped to [0, 1] (as drawn),
    ``y_lo``/``y_hi`` empty, ``x_unit`` = pseudo_time, ``y_unit`` = 1.

Resuming: after every (permutation, group) the partial RMSEs are saved
to ``<out>.partial.npz``; a re-run with the same arguments skips what is
done.  The partial file is removed after the final files are written.

Cost estimate
-------------
Forward passes: (1 baseline + 6 groups * n_perm) * 20 pseudo times
* 2048 samples = 286,720 for ``n_perm = 1`` (the notebook's 7 * 20 * 2048)
and 573,440 for ``n_perm = 2``.  One forward pass of one 80 x 80 sample is
roughly 0.2 TFLOP (about 30 M parameters, 1600 tokens), so ``n_perm = 1``
needs about 60 PFLOP: roughly 15-30 min on an A100/A6000-class GPU with
bf16 autocast, 2-3 times that without autocast.  Reading the zarr to find
valid times (18 GB, threaded) takes a few minutes.  Memory: the 2048
encoded conditionings (1.3 GB) plus one batch of 512.

Reproducibility: seeds, sample selection, noise draw (first CUDA RNG call
after ``manual_seed``), mesh dtype (float64), and bf16 autocast follow the
notebook, so on the same checkpoint the scores should match to bf16
precision.  Differences are possible if the public EMA weights differ from
the development checkpoint ``flow_patch_2_degree_days.ckpt`` or from
``torch.compile`` numerics.  On CPU the noise differs (other RNG).

Usage
-----
``python paper/compute/fig07_importance_gpu.py --data test.zarr
--aux data/auxiliary/ds_auxiliary.nc
--checkpoint data/models/model_weights_ema.safetensors
--out fig07_importance.nc --device cuda``
'''

# System modules
import argparse
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# External modules
import numpy as np
import pandas as pd
import torch
import xarray as xr
import zarr
from omegaconf import OmegaConf
from hydra.utils import instantiate

# Internal modules
# (the repository root has to be on the path, e.g. via ``pip install -e .``)
import gensim  # noqa: F401

main_logger = logging.getLogger(__name__)
__all__ = ['main']

REPO = Path(__file__).resolve().parents[2]
VARIABLES = ('SIT', 'SIC', 'SID', 'SIU', 'SIV', 'SNT')
# Group name -> conditioning channels that are permuted (None: tendency)
GROUPS: Dict[str, Optional[slice]] = {
    'states_initial': slice(0, 6),
    'states_tendency': None,
    'forcing_initial': slice(6, 10),
    'forcing_target': slice(10, 14),
    'forcing_degree_days': slice(14, 18),
    'forcing_all': slice(6, 18),
}
CROP = 8
# Channels of the zarr datacube
STATE_CH = slice(0, 6)
FORCING_CH = slice(6, 10)
DEGREE_DAY_CH = slice(11, 15)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    r'''
    Parse the command line arguments.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments, ``sys.argv[1:]`` if None.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    '''
    p = argparse.ArgumentParser(
        description='Permutation feature importance of GenSIM (Fig. 7).'
    )
    p.add_argument('--data', required=True,
                   help='Test (or validation) zarr with datacube.')
    p.add_argument('--aux', default=str(
        REPO / 'data/auxiliary/ds_auxiliary.nc'),
        help='Auxiliary netCDF with mask, x_coord, y_coord.')
    p.add_argument('--checkpoint', default=str(
        REPO / 'data/models/model_weights_ema.safetensors'),
        help='safetensors weights (or Lightning .ckpt with EMA).')
    p.add_argument('--config', default=str(REPO / 'config_forecast.yaml'),
                   help='Config with surrogate network/encoder/decoder.')
    p.add_argument('--out', required=True, help='Output NetCDF path.')
    p.add_argument('--device', default='cuda', help='cuda, cuda:1, cpu.')
    p.add_argument('--n_samples', type=int, default=2048,
                   help='Number of samples (default 2048 as in paper).')
    p.add_argument('--n_perm', type=int, default=1,
                   help='Permutations per group; 1 = published roll.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--n_steps', type=int, default=20,
                   help='Pseudo times t = k / n_steps, k < n_steps.')
    p.add_argument('--patch', type=int, nargs=4, default=(339, 419, 204, 284),
                   metavar=('Y0', 'Y1', 'X0', 'X1'),
                   help='Patch slices (default: paper patch).')
    p.add_argument('--n_times', type=int, default=None,
                   help='Only use the first n times of the zarr (tests).')
    p.add_argument('--amp', choices=('auto', 'on', 'off'), default='auto',
                   help='bf16 autocast (auto: on for cuda).')
    p.add_argument('--compile', choices=('auto', 'on', 'off'),
                   default='auto', help='torch.compile (auto: cuda only).')
    p.add_argument('--threads', type=int, default=16,
                   help='Threads to read the zarr.')
    return p.parse_args(argv)


def _patch_columns(
        mask: np.ndarray, patch: Sequence[int]
) -> np.ndarray:
    r'''
    Get the columns of the masked zarr grid that lie in the patch.

    Parameters
    ----------
    mask : np.ndarray
        Land-sea mask with shape (y, x).
    patch : Sequence[int]
        (y0, y1, x0, x1).

    Returns
    -------
    np.ndarray
        Integer columns of the masked grid, in row-major patch order.

    Raises
    ------
    ValueError
        If the patch contains masked (land) points.
    '''
    y0, y1, x0, x1 = patch
    flat_mask = mask.astype(bool).ravel()
    rank = np.cumsum(flat_mask) - 1
    sub_mask = mask.astype(bool)[y0:y1, x0:x1]
    if not sub_mask.all():
        raise ValueError(
            'Patch contains land points; the paper patch is all ocean.'
        )
    return rank.reshape(mask.shape)[y0:y1, x0:x1].ravel()


def _read_patch(
        zarr_path: str, columns: np.ndarray, n_times: Optional[int],
        n_threads: int
) -> np.ndarray:
    r'''
    Read the patch of all times from the masked zarr (threaded).

    Parameters
    ----------
    zarr_path : str
        Path of the zarr.
    columns : np.ndarray
        Columns of the masked grid.
    n_times : int, optional
        Restrict to the first n times.
    n_threads : int
        Reader threads.

    Returns
    -------
    np.ndarray
        Data with shape (time, variable, n_columns), float32.
    '''
    datacube = zarr.open(zarr_path, mode='r')['datacube']
    n_total = datacube.shape[0] if n_times is None else n_times
    out = np.empty((n_total, datacube.shape[1], len(columns)), np.float32)

    def _read(i: int) -> None:
        out[i] = datacube[i][:, columns]

    with ThreadPoolExecutor(n_threads) as pool:
        for k, _ in enumerate(pool.map(_read, range(n_total))):
            if k % 500 == 0:
                main_logger.info(f'Read time {k}/{n_total}')
    return out


def _sample_indices(
        data: np.ndarray, n_samples: int, seed: int
) -> np.ndarray:
    r'''
    Choose valid sample times as in the notebook.

    Parameters
    ----------
    data : np.ndarray
        Patch data (time, variable, points).
    n_samples : int
        Number of samples.
    seed : int
        Seed of ``default_rng``.

    Returns
    -------
    np.ndarray
        Time indices.
    '''
    sic_ok = (data[:, 1] > 0.15).all(axis=-1)
    finite = np.isfinite(data).all(axis=(1, 2))
    valid_idx = np.flatnonzero(sic_ok & finite)[2:]
    rnd = np.random.default_rng(seed)
    return rnd.choice(valid_idx, size=n_samples, replace=False)


def _load_model(
        config: str, checkpoint: str, device: torch.device
) -> Tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    r'''
    Instantiate network, encoder, and decoder and load the weights.

    Parameters
    ----------
    config : str
        Path to the config with a ``surrogate`` section.
    checkpoint : str
        safetensors file or Lightning checkpoint.
    device : torch.device
        Target device.

    Returns
    -------
    Tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]
        Network, encoder, decoder (eval mode, float32).
    '''
    cfg = OmegaConf.load(config)['surrogate']
    network = instantiate(cfg['network'])
    encoder = instantiate(cfg['encoder'])
    decoder = instantiate(cfg['decoder'])
    if checkpoint.endswith('.safetensors'):
        from safetensors.torch import load_file
        state = load_file(checkpoint)
    else:
        prefix = 'ema_model.module.'
        ckpt = torch.load(checkpoint, weights_only=False,
                          map_location='cpu')
        state = {k[len(prefix):]: v for k, v in ckpt['state_dict'].items()
                 if k.startswith(prefix)}
    network.load_state_dict(state)
    modules = [m.eval().to(device=device, dtype=torch.float32)
               for m in (network, encoder, decoder)]
    return modules[0], modules[1], modules[2]


class ImportanceExperiment:
    r'''
    Holds the tensors of the experiment and evaluates permuted inputs.

    Parameters
    ----------
    network : torch.nn.Module
        Flow-matching network.
    tensors : Dict[str, torch.Tensor]
        Pre-computed ``tendency``, ``noise``, ``velocity``,
        ``conditioning`` (encoded), ``mesh``, ``mask`` on the device.
    batch_size : int
        Batch size for the forward passes.
    amp : bool
        Use bf16 autocast.

    Attributes
    ----------
    n_samples : int
        Number of samples.
    '''
    def __init__(
            self, network: torch.nn.Module,
            tensors: Dict[str, torch.Tensor], batch_size: int, amp: bool
    ) -> None:
        self.network = network
        self.t = tensors
        self.batch_size = batch_size
        self.n_samples = tensors['noise'].shape[0]
        device = tensors['noise'].device
        self.labels = torch.zeros(1, 3, device=device)
        self.resolution = torch.tensor([[12.5]], device=device)
        self.pseudo_time = torch.ones(1, 1, device=device)
        self.amp_context = (
            torch.amp.autocast(device.type, dtype=torch.bfloat16)
            if amp else torch.autocast(device.type, enabled=False)
        )

    def _build_input(
            self, group: Optional[str], t: float, sl: slice,
            perm: torch.Tensor
    ) -> torch.Tensor:
        r'''
        Build the network input for a batch slice.

        Parameters
        ----------
        group : str, optional
            Group to permute; None for the baseline.
        t : float
            Pseudo time.
        sl : slice
            Batch slice.
        perm : torch.Tensor
            Index permutation over all samples.

        Returns
        -------
        torch.Tensor
            Input with shape (batch, 6 + 18, y, x).
        '''
        tend = self.t['tendency'][sl]
        cond = self.t['conditioning'][sl]
        if group == 'states_tendency':
            tend = self.t['tendency'][perm[sl]]
        elif group is not None:
            cond = cond.clone()
            chans = GROUPS[group]
            cond[:, chans] = self.t['conditioning'][perm[sl]][:, chans]
        latent = t * tend + (1 - t) * self.t['noise'][sl]
        return torch.cat((latent, cond), dim=1)

    @torch.no_grad()
    def rmse(
            self, group: Optional[str], t: float, perm: torch.Tensor
    ) -> np.ndarray:
        r'''
        Velocity RMSE per output variable at one pseudo time.

        Parameters
        ----------
        group : str, optional
            Group to permute; None for the baseline.
        t : float
            Pseudo time.
        perm : torch.Tensor
            Index permutation over all samples.

        Returns
        -------
        np.ndarray
            RMSE with shape (6,).
        '''
        self.pseudo_time.fill_(t)
        sum_sq = torch.zeros(self.t['velocity'].shape[1],
                             dtype=torch.float64,
                             device=self.pseudo_time.device)
        inner = (Ellipsis, slice(CROP, -CROP), slice(CROP, -CROP))
        for start in range(0, self.n_samples, self.batch_size):
            sl = slice(start, min(start + self.batch_size, self.n_samples))
            inp = self._build_input(group, t, sl, perm)
            with self.amp_context:
                pred = self.network(
                    inp, mask=self.t['mask'][sl], mesh=self.t['mesh'][sl],
                    labels=self.labels, resolution=self.resolution,
                    pseudo_time=self.pseudo_time
                )
            err = self.t['velocity'][sl][inner] - pred.float()[inner]
            sum_sq += err.double().pow(2).sum(dim=(0, 2, 3))
        n_points = self.n_samples * err.shape[-1] * err.shape[-2]
        return (sum_sq / n_points).sqrt().cpu().numpy()


def _prepare_tensors(
        data: np.ndarray, idx: np.ndarray, ds_aux: xr.Dataset,
        patch: Sequence[int], encoder: torch.nn.Module,
        decoder: torch.nn.Module, device: torch.device, seed: int
) -> Dict[str, torch.Tensor]:
    r'''
    Build the experiment tensors for the sampled times.

    Parameters
    ----------
    data : np.ndarray
        Patch data (time, variable, points).
    idx : np.ndarray
        Sampled time indices.
    ds_aux : xr.Dataset
        Auxiliary dataset (full grid).
    patch : Sequence[int]
        (y0, y1, x0, x1).
    encoder, decoder : torch.nn.Module
        Encoder and decoder.
    device : torch.device
        Device.
    seed : int
        Torch seed, set right before the noise draw.

    Returns
    -------
    Dict[str, torch.Tensor]
        Tensors on the device.
    '''
    y0, y1, x0, x1 = patch
    ny, nx = y1 - y0, x1 - x0
    n = len(idx)

    def get(t_idx: np.ndarray, ch: slice) -> torch.Tensor:
        arr = data[t_idx][:, ch].reshape(n, -1, ny, nx)
        return torch.as_tensor(arr, device=device, dtype=torch.float32)

    init = get(idx - 2, STATE_CH)
    target = get(idx, STATE_CH)
    forcing = torch.cat(
        (get(idx - 2, FORCING_CH), get(idx, FORCING_CH)), dim=1
    )
    degree_days = get(idx - 2, DEGREE_DAY_CH)

    torch.manual_seed(seed)
    noise = torch.randn_like(target)

    aux = ds_aux.isel(y=slice(y0, y1), x=slice(x0, x1))
    mesh = aux[['x_coord', 'y_coord']].to_dataarray('c').values / 1000
    mesh = torch.as_tensor(np.repeat(mesh[None], n, 0), device=device)
    mask = torch.as_tensor(
        np.repeat(aux['mask'].values[None, None], n, 0), device=device
    )
    with torch.no_grad():
        tendency = decoder.to_latent(target, init, mask=mask)
        conditioning, _, _ = encoder(
            torch.cat((init, forcing, degree_days), dim=1),
            mesh=mesh, mask=mask
        )
    return {
        'tendency': tendency, 'noise': noise, 'velocity': tendency - noise,
        'conditioning': conditioning, 'mesh': mesh, 'mask': mask
    }


def _get_permutation(
        n: int, p: int, seed: int
) -> torch.Tensor:
    r'''
    Permutation index; ``p = 0`` is the roll by one of the paper.

    Parameters
    ----------
    n : int
        Number of samples.
    p : int
        Permutation number.
    seed : int
        Base seed.

    Returns
    -------
    torch.Tensor
        Index tensor with shape (n,), on the CPU.
    '''
    if p == 0:
        return (torch.arange(n) - 1) % n
    gen = torch.Generator().manual_seed(seed + p)
    return torch.randperm(n, generator=gen)


def _importance(
        rmse_baseline: np.ndarray, rmse_groups: np.ndarray
) -> np.ndarray:
    r'''
    Normalised importance as in the figure.

    Parameters
    ----------
    rmse_baseline : np.ndarray
        Shape (time, variable).
    rmse_groups : np.ndarray
        Shape (..., group, time, variable).

    Returns
    -------
    np.ndarray
        ``(rmse - baseline) / max_groups(rmse - baseline)``.
    '''
    diff = rmse_groups - rmse_baseline
    normaliser = np.maximum(diff.max(axis=-3, keepdims=True), 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return diff / normaliser


def _save_partial(path: Path, results: Dict[str, np.ndarray]) -> None:
    r'''
    Atomically save the partial results.

    Parameters
    ----------
    path : Path
        Target file.
    results : Dict[str, np.ndarray]
        Partial RMSEs.
    '''
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **results)
    os.replace(tmp, path)


def _write_outputs(
        out: Path, results: Dict[str, np.ndarray], times: np.ndarray,
        idx: np.ndarray, n_perm: int, attrs: Dict[str, object]
) -> None:
    r'''
    Write the NetCDF and CSV outputs from the RMSE results.

    Parameters
    ----------
    out : Path
        NetCDF path.
    results : Dict[str, np.ndarray]
        ``baseline`` and ``<group>__<perm>`` RMSE arrays (time, var).
    times : np.ndarray
        Pseudo times.
    idx : np.ndarray
        Sampled time indices.
    n_perm : int
        Number of permutations.
    attrs : Dict[str, object]
        Global attributes.
    '''
    groups = list(GROUPS)
    base = results['baseline']
    perm_arr = np.stack([
        np.stack([results[f'{g}__{p}'] for g in groups])
        for p in range(n_perm)
    ])
    imp_perm = _importance(base, perm_arr)
    imp = _importance(base, perm_arr.mean(axis=0))
    dims = ('perm', 'group', 'pseudo_time', 'variable')
    coords = {
        'perm': np.arange(n_perm), 'group': groups,
        'pseudo_time': times, 'variable': list(VARIABLES)
    }
    ds = xr.Dataset(
        {
            'rmse_baseline': (('pseudo_time', 'variable'), base),
            'rmse_perm': (dims, perm_arr),
            'importance': (dims[1:], imp),
            'importance_perm': (dims, imp_perm),
            'sampled_idx': (('sample',), idx),
        },
        coords=coords, attrs=attrs
    )
    ds.to_netcdf(out)
    rows = ds['importance'].to_dataframe().reset_index()
    csv = pd.DataFrame({
        'panel': rows['group'], 'series': rows['variable'], 'kind': 'cell',
        'x': rows['pseudo_time'].round(6),
        'y': rows['importance'].clip(0, 1), 'y_lo': np.nan, 'y_hi': np.nan,
        'x_unit': 'pseudo_time', 'y_unit': 1,
    })
    csv.to_csv(out.with_suffix('.csv'), index=False)


def _run_scores(
        exp: ImportanceExperiment, times: np.ndarray, n_perm: int,
        seed: int, partial_path: Path
) -> Dict[str, np.ndarray]:
    r'''
    Compute all RMSEs, resuming from the partial file if present.

    Parameters
    ----------
    exp : ImportanceExperiment
        Experiment.
    times : np.ndarray
        Pseudo times.
    n_perm : int
        Permutations per group.
    seed : int
        Base seed of the random permutations.
    partial_path : Path
        Partial result file.

    Returns
    -------
    Dict[str, np.ndarray]
        ``baseline`` and ``<group>__<perm>`` RMSEs (time, variable).
    '''
    results: Dict[str, np.ndarray] = {}
    if partial_path.exists():
        with np.load(partial_path) as f:
            results = {k: f[k] for k in f.files}
        main_logger.info(f'Resuming with {sorted(results)}')
    jobs: List[Tuple[str, Optional[str], int]] = [('baseline', None, 0)]
    jobs += [(f'{g}__{p}', g, p) for p in range(n_perm) for g in GROUPS]
    for key, group, p in jobs:
        if key in results:
            continue
        start = time.time()
        perm = _get_permutation(exp.n_samples, p, seed).to(
            exp.pseudo_time.device
        )
        results[key] = np.stack([exp.rmse(group, float(t), perm)
                                 for t in times])
        _save_partial(partial_path, results)
        main_logger.info(f'{key} done in {time.time() - start:.0f} s')
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    r'''
    Run the permutation feature importance experiment.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command line arguments.
    '''
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s'
    )
    device = torch.device(args.device)
    is_cuda = device.type == 'cuda'
    amp = args.amp == 'on' or (args.amp == 'auto' and is_cuda)
    compile_model = args.compile == 'on' or (
        args.compile == 'auto' and is_cuda
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    ds_aux = xr.open_dataset(args.aux)
    columns = _patch_columns(ds_aux['mask'].values, args.patch)
    data = _read_patch(args.data, columns, args.n_times, args.threads)
    idx = _sample_indices(data, args.n_samples, args.seed)
    main_logger.info(f'Sampled {len(idx)} times, first {idx[:5]}')

    network, encoder, decoder = _load_model(
        args.config, args.checkpoint, device
    )
    if compile_model:
        network = torch.compile(network)
    tensors = _prepare_tensors(
        data, idx, ds_aux, args.patch, encoder, decoder, device, args.seed
    )
    del data
    exp = ImportanceExperiment(network, tensors, args.batch_size, amp)

    times = np.arange(args.n_steps) / args.n_steps
    results = _run_scores(
        exp, times, args.n_perm, args.seed,
        out.with_name(out.name + '.partial.npz')
    )
    attrs = {
        'description': 'GenSIM permutation feature importance (Fig. 7)',
        'seed': args.seed, 'n_samples': len(idx), 'n_perm': args.n_perm,
        'patch': str(tuple(args.patch)), 'checkpoint': args.checkpoint,
        'data': args.data, 'amp_bf16': int(amp),
    }
    _write_outputs(out, results, times, idx, args.n_perm, attrs)
    out.with_name(out.name + '.partial.npz').unlink()
    main_logger.info(f'Wrote {out} and {out.with_suffix(".csv")}')


if __name__ == '__main__':
    main()
