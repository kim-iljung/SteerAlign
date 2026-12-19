#!/usr/bin/env python3
"""Single-GPU SteerAlign training/fine-tuning script.

The script expects a pickle file containing paired query/template ligand graphs.
Each record can be a PyG Data object or a dict with these fields:

    atom_type, edge_index, edge_type, pos
    atom_type_r, edge_index_r, edge_type_r, pos_r

Model exports carry the prediction target and model settings for inference.
A separate latest.pt stores all state required to resume at an epoch boundary.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, Dataset, RandomSampler, get_worker_info
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from models.epsnet.diffusion import DiffAlign
from utils.checkpoint_metadata import load_model_weights
from utils.runtime import configure_runtime, compile_compute_kernels
from utils.training_state import (
    append_jsonl, atomic_json, atomic_torch_save, capture_rng_state,
    checkpoint_prediction_target, restore_rng_state, utc_now,
)


PROJECT_ROOT = Path(__file__).resolve().parent


class DataFormatError(ValueError):
    """Raised when a dataset record cannot be converted to paired graphs."""


def _load_pickle_records(path: Path) -> list[Any]:
    with path.open("rb") as fin:
        obj = pickle.load(fin)

    if isinstance(obj, list):
        return obj
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, dict):
        for key in ("data", "train_data", "train", "items", "records"):
            value = obj.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        if obj and all(isinstance(key, int) for key in obj):
            return [obj[key] for key in sorted(obj)]

    raise TypeError(
        f"Unsupported dataset pickle format at {path}. Expected a list/tuple of "
        "paired graph records or a dict containing one."
    )


class PicklePairDataset(Dataset):
    """A thin pickle-backed Dataset for SteerAlign query/template graph pairs."""

    def __init__(self, path: Path, max_items: int | None = None):
        if not path.exists():
            raise FileNotFoundError(
                f"Training data not found: {path}\n"
                "Place the filtered training pickle in data/, "
                "or pass --data-path."
            )

        self.path = path
        self.records = _load_pickle_records(path)
        if max_items is not None and max_items > 0:
            self.records = self.records[:max_items]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Any:
        item = self.records[idx]
        if hasattr(item, "clone"):
            return item.clone()
        return copy.deepcopy(item)


def _get_value(record: Any, key: str) -> Any:
    if isinstance(record, dict):
        return record.get(key)

    try:
        value = getattr(record, key)
    except Exception:
        value = None
    if value is not None:
        return value

    try:
        return record[key]
    except Exception:
        return None


def _as_tensor(value: Any, *, dtype: torch.dtype, key: str) -> torch.Tensor:
    if value is None:
        raise DataFormatError(f"missing field: {key}")
    if isinstance(value, torch.Tensor):
        try:
            return value.detach().clone().to(dtype=dtype)
        except Exception as exc:
            raise DataFormatError(f"{key} cannot be converted to {dtype}") from exc
    try:
        return torch.as_tensor(value, dtype=dtype)
    except Exception as exc:
        raise DataFormatError(f"{key} cannot be converted to {dtype}") from exc


def _normalize_edge_index(edge_index: Any, num_nodes: int, key: str) -> torch.Tensor:
    if edge_index is None:
        return torch.empty((2, 0), dtype=torch.long)

    tensor = _as_tensor(edge_index, dtype=torch.long, key=key)
    if tensor.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    if tensor.ndim != 2:
        raise DataFormatError(f"{key} must be a rank-2 tensor, got shape {tuple(tensor.shape)}")
    if tensor.size(0) != 2 and tensor.size(1) == 2:
        tensor = tensor.t()
    if tensor.size(0) != 2:
        raise DataFormatError(f"{key} must have shape [2, E], got {tuple(tensor.shape)}")
    if tensor.numel() and (tensor.min() < 0 or tensor.max() >= num_nodes):
        raise DataFormatError(f"{key} contains atom indices outside [0, {num_nodes})")
    return tensor.contiguous()


def _normalize_edge_type(edge_type: Any, num_edges: int, key: str) -> torch.Tensor:
    if edge_type is None:
        return torch.ones((num_edges,), dtype=torch.long)

    tensor = _as_tensor(edge_type, dtype=torch.long, key=key).view(-1)
    if tensor.numel() != num_edges:
        raise DataFormatError(
            f"{key} length ({tensor.numel()}) does not match edge count ({num_edges})"
        )
    return tensor.contiguous()


def _graph_from_record(record: Any, suffix: str = "") -> Data:
    atom_key = f"atom_type{suffix}"
    pos_key = f"pos{suffix}"
    edge_index_key = f"edge_index{suffix}"
    edge_type_key = f"edge_type{suffix}"

    atom_type = _as_tensor(_get_value(record, atom_key), dtype=torch.long, key=atom_key).view(-1)
    pos = _as_tensor(_get_value(record, pos_key), dtype=torch.float32, key=pos_key)
    if pos.ndim != 2 or pos.size(-1) != 3:
        raise DataFormatError(f"{pos_key} must have shape [N, 3], got {tuple(pos.shape)}")
    if atom_type.numel() != pos.size(0):
        raise DataFormatError(
            f"{atom_key} length ({atom_type.numel()}) does not match {pos_key} nodes ({pos.size(0)})"
        )

    num_nodes = int(atom_type.numel())
    edge_index = _normalize_edge_index(_get_value(record, edge_index_key), num_nodes, edge_index_key)
    edge_type = _normalize_edge_type(_get_value(record, edge_type_key), edge_index.size(1), edge_type_key)

    graph = Data(atom_type=atom_type, edge_index=edge_index, edge_type=edge_type, pos=pos)
    graph.num_nodes = num_nodes
    return graph


def _pair_from_record(record: Any) -> tuple[Data, Data]:
    if isinstance(record, (tuple, list)) and len(record) == 2:
        query = _graph_from_record(record[0])
        reference = _graph_from_record(record[1])
    else:
        query = _graph_from_record(record)
        reference = _graph_from_record(record, suffix="_r")
    return query, reference


def random_rotation_matrix() -> torch.Tensor:
    z = torch.randn(3, 3)
    q, r = torch.linalg.qr(z)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1
    q = q * signs.unsqueeze(0)
    if torch.det(q) < 0:
        q[:, 0] *= -1
    return q


def apply_se3(graph: Data, rotation: torch.Tensor, translation: torch.Tensor) -> Data:
    rotation = rotation.to(dtype=graph.pos.dtype)
    translation = translation.to(dtype=graph.pos.dtype)
    out = Data(
        atom_type=graph.atom_type,
        edge_index=graph.edge_index,
        edge_type=graph.edge_type,
        pos=(graph.pos @ rotation.t()) + translation,
    )
    out.num_nodes = graph.num_nodes
    return out


class PairCollate:
    """Build matched query/reference batches and apply shared SE(3) augmentation."""

    def __init__(self, *, augment: bool = True, translation_std: float = 0.1, strict: bool = False):
        self.augment = bool(augment)
        self.translation_std = float(translation_std)
        self.strict = bool(strict)

    def __call__(self, records: list[Any]) -> tuple[Batch, Batch] | None:
        query_graphs: list[Data] = []
        reference_graphs: list[Data] = []

        rotation = random_rotation_matrix()
        translation = torch.randn(3) * self.translation_std

        for record in records:
            try:
                query, reference = _pair_from_record(record)
            except DataFormatError:
                if self.strict:
                    raise
                continue

            if self.augment:
                query = apply_se3(query, rotation, translation)
                reference = apply_se3(reference, rotation, translation)

            query_graphs.append(query)
            reference_graphs.append(reference)

        if not query_graphs:
            return None

        return Batch.from_data_list(query_graphs), Batch.from_data_list(reference_graphs)


def configure_tf32(device: torch.device, deterministic=False):
    """
    Enable TF32 on CUDA for faster FP32 matmul/cuDNN kernels (Ampere+).
    """
    if device.type != "cuda":
        print("TF32 disabled (CUDA not available).")
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = not deterministic
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    print(
        "TF32 enabled: "
        f"matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
        f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}, "
        f"cudnn.benchmark={torch.backends.cudnn.benchmark}"
    )


def resolve_amp_dtype(device: torch.device, amp_enabled: bool, amp_dtype: str):
    if (not amp_enabled) or (device.type != "cuda"):
        return None

    mode = str(amp_dtype).lower()
    if mode in ("bf16", "bfloat16"):
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        print("[warn] bf16 requested but not supported on this GPU; fallback to fp16.")
        return torch.float16
    if mode in ("fp16", "float16", "half"):
        return torch.float16

    print(f"[warn] unknown amp_dtype={amp_dtype}; fallback to bf16/fp16 auto.")
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def make_autocast_context(device: torch.device, amp_dtype):
    if device.type != "cuda" or amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def maybe_compile_model(model, args):
    if not bool(args.compile_model):
        return model
    compiled = compile_compute_kernels(model, mode=args.compile_mode, dynamic=bool(args.compile_dynamic))
    print(f"torch.compile compute kernels enabled (mode={args.compile_mode}, dynamic={bool(args.compile_dynamic)}).")
    return compiled


def unwrap_model(model):
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def build_ema_model(model):
    ema_model = copy.deepcopy(unwrap_model(model)).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    return ema_model


@torch.no_grad()
def ema_update_(ema_model, model, decay):
    src_model = unwrap_model(model)
    # Keep the original multiply-then-add arithmetic; batch kernel launches by
    # device/dtype instead of dispatching two kernels for every parameter.
    groups = {}
    for targets, sources in ((dict(ema_model.named_parameters()), src_model.named_parameters()),
                             (dict(ema_model.named_buffers()), src_model.named_buffers())):
        for name, source in sources:
            if name.rsplit('.', 1)[-1] in ('_frequencies', '_rbf_centers'):
                # Execution caches contain constants, not learned EMA state.
                continue
            target = targets.get(name)
            if target is None:
                continue
            if torch.is_floating_point(source):
                group = groups.setdefault((target.device, target.dtype), ([], []))
                group[0].append(target)
                group[1].append(source.detach())
            else:
                target.copy_(source.detach())
    for targets, sources in groups.values():
        torch._foreach_mul_(targets, decay)
        torch._foreach_add_(targets, sources, alpha=1.0 - decay)


class EpochCollate:
    """Re-seed CPU augmentation once per worker/epoch, including after resume."""
    def __init__(self, epoch_counter, args):
        self.collate = PairCollate(augment=not args.disable_se3_augment,
                                   translation_std=args.augment_translation_std,
                                   strict=args.strict_data)
        self.epoch_counter = epoch_counter
        self.seed = int(args.seed)
        self.last_epoch = None

    def __call__(self, examples):
        epoch = int(self.epoch_counter.value)
        if epoch != self.last_epoch:
            worker = get_worker_info()
            worker_id = worker.id if worker is not None else 0
            epoch_seed = (self.seed + 1000003 * epoch + worker_id) % (2 ** 63)
            # CPU-only seeding avoids initializing CUDA in DataLoader workers.
            torch.default_generator.manual_seed(epoch_seed)
            np.random.seed(epoch_seed % (2 ** 32))
            random.seed(epoch_seed)
            self.last_epoch = epoch
        return self.collate(examples)


def _training_model_kwargs(args):
    defaults = {name: parameter.default for name, parameter in inspect.signature(DiffAlign.__init__).parameters.items()
                if name != 'self' and parameter.default is not inspect.Parameter.empty}
    defaults.update(num_timesteps=int(args.num_timesteps),
                    self_condition_prob=float(args.self_condition_prob),
                    prediction_target=args.prediction_target,
                    min_snr_gamma=float(args.min_snr_gamma))
    return defaults


def _check_resume_compatibility(checkpoint, config, model_kwargs):
    required = {'model', 'ema', 'optimizer', 'scheduler', 'scaler', 'rng_state',
                'dataloader_generator_state', 'completed_epochs', 'global_step', 'model_kwargs'}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f'--resume requires a complete training checkpoint; missing: {sorted(missing)}')
    if checkpoint_prediction_target(checkpoint) != model_kwargs['prediction_target']:
        raise ValueError('Resume prediction_target metadata differs from the requested target')
    if checkpoint['model_kwargs'] != model_kwargs:
        raise ValueError('Resume model_kwargs differ from requested model settings; use the original run arguments.')
    previous = checkpoint.get('config', {})
    if int(previous.get('data_on_gpu', 0)) != int(config.get('data_on_gpu', 0)):
        raise ValueError('Resume data_on_gpu backend differs from the checkpoint')
    for name in ('data_path', 'batch_size', 'num_workers', 'persistent_workers', 'learning_rate',
                 't0', 't_mult', 'eta_min', 'ema_decay', 'grad_clip_norm', 'amp', 'amp_dtype',
                 'seed', 'deterministic', 'max_items', 'drop_last', 'disable_se3_augment',
                 'augment_translation_std', 'strict_data'):
        if name in previous and previous[name] != config[name]:
            raise ValueError(f'Resume setting {name} differs: checkpoint={previous[name]!r}, requested={config[name]!r}')


def train(args):
    """Train to a total epoch target, with atomic epoch-boundary resume state."""
    if args.iter_num <= 0 or args.batch_size <= 0 or args.save_interval <= 0 or args.log_interval <= 0:
        raise ValueError('iter_num, batch_size, save_interval and log_interval must be positive')
    if args.checkpoint and args.resume:
        raise ValueError('Use --checkpoint for weight initialization or --resume for full-state continuation, not both')
    if not 0.0 <= float(args.ema_decay) < 1.0:
        raise ValueError('ema_decay must satisfy 0 <= ema_decay < 1')
    if not 0 <= args.self_condition_prob <= 1:
        raise ValueError('self_condition_prob must be a probability')
    if args.data_on_gpu and (args.disable_se3_augment or args.augment_translation_std != 0.1):
        raise ValueError('Custom SE(3) augmentation requires the CPU data loader (--data-on-gpu 0)')
    if args.min_snr_gamma <= 0:
        raise ValueError('min_snr_gamma must be positive')

    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_path = save_dir / 'latest.pt'
    status_path = save_dir / 'status.json'
    metrics_path = save_dir / 'metrics.jsonl'
    if latest_path.exists() and not args.resume:
        raise ValueError(f'{latest_path} already exists; use --resume or a new --save_dir')
    config = vars(args).copy()
    config['data_path'] = str(Path(args.data_path).resolve())
    config['save_dir'] = str(save_dir)
    config['checkpoint'] = str(Path(args.checkpoint).resolve()) if args.checkpoint else None
    config['resume'] = str(Path(args.resume).resolve()) if args.resume else None
    started_at = utc_now()
    status = dict(state='initializing', pid=os.getpid(), started_at_utc=started_at,
                  updated_at_utc=started_at, requested_epochs=int(args.iter_num),
                  completed_epochs=0, global_step=0, prediction_target=args.prediction_target,
                  save_dir=str(save_dir), latest_checkpoint=None, config=config)
    atomic_json(status_path, status)
    try:
        configure_runtime(seed=args.seed, deterministic=bool(args.deterministic), num_threads=args.num_threads)
        device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if device.type == 'cuda' and not torch.cuda.is_available():
            print('[warn] CUDA unavailable. Switching to CPU.')
            device = torch.device('cpu')
        configure_tf32(device, deterministic=bool(args.deterministic))
        print(f'Runtime: seed={args.seed}, deterministic={bool(args.deterministic)}, CPU threads={torch.get_num_threads()}', flush=True)

        resume = None
        if args.resume:
            resume = torch.load(args.resume, map_location='cpu', weights_only=False)
            if not isinstance(resume, dict):
                raise ValueError('Invalid resume checkpoint')
        train_set = PicklePairDataset(Path(config['data_path']), max_items=args.max_items)
        model_kwargs = _training_model_kwargs(args)
        # Separate generators keep worker base-seed creation from changing the
        # sampling permutation when a persistent DataLoader is reconstructed.
        shuffle_generator = torch.Generator().manual_seed(int(args.seed))
        worker_generator = torch.Generator().manual_seed(int(args.seed) + 1)
        cache_stats = None
        if bool(args.data_on_gpu):
            if device.type != 'cuda':
                raise ValueError('--data_on_gpu requires CUDA')
            from utils.gpu_dataset import GPUConformationCache, GPUBatchLoader
            status.update(state='caching_dataset', updated_at_utc=utc_now(), dataset_pairs=len(train_set))
            atomic_json(status_path, status)
            cache = GPUConformationCache(train_set.records, device,
                                         repulsion_hops=model_kwargs['repulsion_exclude_hops'])
            cache_stats = cache.stats
            train_loader = GPUBatchLoader(cache, int(args.batch_size), shuffle_generator,
                                         int(args.seed), drop_last=bool(args.drop_last))
            epoch_counter = None
        else:
            epoch_counter = mp.Value('q', 0)
            loader_kwargs = dict(dataset=train_set, batch_size=int(args.batch_size),
                                 sampler=RandomSampler(train_set, generator=shuffle_generator),
                                 generator=worker_generator, num_workers=int(args.num_workers),
                                 pin_memory=(device.type == 'cuda'), drop_last=bool(args.drop_last),
                                 collate_fn=EpochCollate(epoch_counter, args))
            if args.num_workers > 0:
                loader_kwargs.update(persistent_workers=bool(args.persistent_workers),
                                     prefetch_factor=max(1, int(args.prefetch_factor)))
            train_loader = DataLoader(**loader_kwargs)
        steps_per_epoch = len(train_loader)
        if steps_per_epoch == 0:
            raise ValueError('No training batches. Check the dataset, batch size and --drop-last')
        if resume is not None:
            _check_resume_compatibility(resume, config, model_kwargs)
        model = DiffAlign(**model_kwargs).to(device)
        if resume is not None:
            model.load_state_dict(resume['model'], strict=True)
        elif args.checkpoint:
            if not Path(args.checkpoint).is_file():
                raise FileNotFoundError(args.checkpoint)
            initialization = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
            load_model_weights(model, initialization)
            print('Weights initialized; epoch starts at 0. Checkpoint filenames do not set the epoch.', flush=True)
        else:
            print('Fresh random initialization.', flush=True)
        ema_model = build_ema_model(model)
        amp_dtype = resolve_amp_dtype(device, bool(args.amp), args.amp_dtype)
        scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype == torch.float16))
        model = maybe_compile_model(model, args)
        optimizer_kwargs = dict(lr=float(args.learning_rate))
        if device.type == 'cuda':
            optimizer_kwargs['fused'] = True
        try:
            optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
        except TypeError:
            optimizer_kwargs.pop('fused', None)
            optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=args.t0, T_mult=args.t_mult, eta_min=args.eta_min)
        completed_epochs = 0
        global_step = 0
        skipped_batches = 0
        prior_training_seconds = 0.0
        if resume is not None:
            completed_epochs = int(resume['completed_epochs'])
            global_step = int(resume['global_step'])
            ema_model.load_state_dict(resume['ema'], strict=True)
            optimizer.load_state_dict(resume['optimizer'])
            scheduler.load_state_dict(resume['scheduler'])
            scaler.load_state_dict(resume['scaler'])
            shuffle_generator.set_state(resume['dataloader_generator_state'])
            if resume.get('worker_generator_state') is not None:
                worker_generator.set_state(resume['worker_generator_state'])
            skipped_batches = int(resume.get('skipped_batches', 0))
            prior_training_seconds = float(resume.get('training_elapsed_seconds', 0.0))
            started_at = resume.get('started_at_utc', started_at)
            restore_rng_state(resume['rng_state'])
            print(f'Resumed epoch boundary: completed_epochs={completed_epochs}, optimizer_steps={global_step}', flush=True)
        if completed_epochs > args.iter_num:
            raise ValueError(f'Checkpoint already completed {completed_epochs} epochs, greater than requested total {args.iter_num}')
        atomic_json(save_dir / 'config.json', dict(config=config, model_kwargs=model_kwargs,
                    dataset_pairs=len(train_set), steps_per_epoch=steps_per_epoch,
                    requested_total_optimizer_steps=int(args.iter_num) * steps_per_epoch,
                    epoch_boundary_resume=True, augmentation_reseeded_each_epoch=True,
                    data_on_gpu=bool(args.data_on_gpu), cache=cache_stats,
                    effective_num_workers=0 if args.data_on_gpu else args.num_workers))
        training_start = time.monotonic()
        last_loss = None
        last_epoch_loss = None
        current_epoch = completed_epochs
        step_in_epoch = 0

        def training_seconds():
            return prior_training_seconds + time.monotonic() - training_start

        def update_status(state='training', **extra):
            elapsed = training_seconds()
            mean_step = elapsed / global_step if global_step else None
            remaining = max(0, (args.iter_num - completed_epochs) * steps_per_epoch - step_in_epoch)
            status.update(state=state, pid=os.getpid(), started_at_utc=started_at,
                          updated_at_utc=utc_now(), completed_epochs=completed_epochs,
                          current_epoch=current_epoch, step_in_epoch=step_in_epoch,
                          steps_per_epoch=steps_per_epoch, dataset_pairs=len(train_set),
                          global_step=global_step, skipped_batches=skipped_batches,
                          total_planned_optimizer_steps=args.iter_num * steps_per_epoch,
                          training_elapsed_seconds=elapsed, mean_step_seconds=mean_step,
                          estimated_remaining_seconds=remaining * mean_step if mean_step is not None else None,
                          last_loss=last_loss, last_epoch_loss=last_epoch_loss,
                          learning_rate=optimizer.param_groups[0]['lr'], device=str(device),
                          gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                          amp_dtype=str(amp_dtype), model_kwargs=model_kwargs)
            status.update(data_on_gpu=bool(args.data_on_gpu), cache=cache_stats,
                          effective_num_workers=0 if args.data_on_gpu else args.num_workers)
            status.update(extra)
            atomic_json(status_path, status)
            return status

        def export_weights(path, source):
            atomic_torch_save(path, dict(checkpoint_format='diffalign_weights_v1',
                state_dict=unwrap_model(source).state_dict(), prediction_target=args.prediction_target,
                model_kwargs=model_kwargs, completed_epochs=completed_epochs, global_step=global_step))

        def save_resume():
            atomic_torch_save(latest_path, dict(checkpoint_format='diffalign_training_v1',
                model=unwrap_model(model).state_dict(), ema=ema_model.state_dict(),
                prediction_target=args.prediction_target, model_kwargs=model_kwargs,
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                rng_state=capture_rng_state(), dataloader_generator_state=shuffle_generator.get_state(),
                worker_generator_state=worker_generator.get_state(), config=config,
                completed_epochs=completed_epochs, global_step=global_step, skipped_batches=skipped_batches,
                training_elapsed_seconds=training_seconds(), started_at_utc=started_at,
                saved_at_utc=utc_now()))

        model.train()
        if resume is None:
            # No DataLoader iterator has been created yet, so this state can
            # restart epoch 1 exactly if startup or the first epoch is interrupted.
            save_resume()
        update_status(latest_checkpoint=str(latest_path), checkpoint_epoch=completed_epochs)
        print(f'Dataset={len(train_set):,}; steps/epoch={steps_per_epoch:,}; target epochs={args.iter_num:,}; target={args.prediction_target}; AMP={amp_dtype}; optimizer={optimizer_kwargs}', flush=True)
        for current_epoch in range(completed_epochs + 1, int(args.iter_num) + 1):
            if args.data_on_gpu:
                train_loader.set_epoch(current_epoch)
            else:
                epoch_counter.value = current_epoch
            epoch_started = time.monotonic()
            epoch_loss_sum = 0.0
            epoch_steps = 0
            consecutive_nonfinite = 0
            unwrap_model(model).self_condition_prob = float(args.self_condition_prob)
            iterator = tqdm(enumerate(train_loader), total=steps_per_epoch,
                            desc=f'[Epoch {current_epoch}/{args.iter_num}]',
                            disable=not bool(args.progress), leave=True)
            for step_idx, batch in iterator:
                step_in_epoch = step_idx + 1
                if batch is None or batch[0] is None:
                    skipped_batches += 1
                    continue
                if args.data_on_gpu:
                    query_batch, reference_batch, graph_context = batch
                else:
                    query_batch, reference_batch = batch
                    query_batch = query_batch.to(device, non_blocking=True)
                    reference_batch = reference_batch.to(device, non_blocking=True)
                    graph_context = None
                optimizer.zero_grad(set_to_none=True)
                with make_autocast_context(device, amp_dtype):
                    loss_kwargs = dict(query_batch=query_batch, reference_batch=reference_batch)
                    if graph_context is not None:
                        loss_kwargs['_graph_context'] = graph_context
                    loss = model.get_loss(**loss_kwargs)
                if not torch.isfinite(loss):
                    skipped_batches += 1
                    consecutive_nonfinite += 1
                    print(f'[warn] Nonfinite loss at epoch={current_epoch}, batch={step_in_epoch}; skipped.', flush=True)
                    if consecutive_nonfinite >= 10:
                        raise FloatingPointError('Ten consecutive nonfinite training losses')
                    continue
                consecutive_nonfinite = 0
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    if args.grad_clip_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < old_scale:
                        skipped_batches += 1
                        continue
                else:
                    loss.backward()
                    if args.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm), error_if_nonfinite=True)
                    optimizer.step()
                ema_update_(ema_model, model, float(args.ema_decay))
                global_step += 1
                scheduler.step((current_epoch - 1) + step_idx / steps_per_epoch)
                last_loss = float(loss.detach())
                epoch_loss_sum += last_loss
                epoch_steps += 1
                if bool(args.progress):
                    iterator.set_postfix(loss=f'{last_loss:.4f}', avg_loss=f'{epoch_loss_sum / epoch_steps:.4f}',
                                         lr=f'{optimizer.param_groups[0]["lr"]:.2e}')
                if global_step == 1 or global_step % int(args.log_interval) == 0:
                    update_status()
                    row = dict(type='step', time_utc=utc_now(), epoch=current_epoch,
                               step_in_epoch=step_in_epoch, global_step=global_step,
                               loss=last_loss, epoch_average_loss=epoch_loss_sum / epoch_steps,
                               learning_rate=optimizer.param_groups[0]['lr'],
                               self_condition_used=bool(getattr(unwrap_model(model), '_last_training_sc', False)),
                               mean_step_seconds=status['mean_step_seconds'],
                               estimated_remaining_seconds=status['estimated_remaining_seconds'])
                    append_jsonl(metrics_path, row)
                    print(f'[step {global_step:,}] epoch={current_epoch}/{args.iter_num}, batch={step_in_epoch}/{steps_per_epoch}, loss={last_loss:.6f}, avg={epoch_loss_sum / epoch_steps:.6f}, sec/step={status["mean_step_seconds"]:.4f}', flush=True)
            if epoch_steps == 0:
                raise RuntimeError(f'Epoch {current_epoch} had no finite optimizer updates')
            completed_epochs = current_epoch
            step_in_epoch = 0
            last_epoch_loss = epoch_loss_sum / epoch_steps
            save_resume()
            if current_epoch % int(args.save_interval) == 0 or current_epoch == args.iter_num:
                export_weights(save_dir / f'{current_epoch}.pt', model)
                export_weights(save_dir / 'ema' / f'{current_epoch}.pt', ema_model)
            update_status(latest_checkpoint=str(latest_path), checkpoint_epoch=completed_epochs)
            append_jsonl(metrics_path, dict(type='epoch', time_utc=utc_now(), epoch=completed_epochs,
                         global_step=global_step, average_loss=last_epoch_loss,
                         valid_steps=epoch_steps, epoch_seconds=time.monotonic() - epoch_started,
                         learning_rate=optimizer.param_groups[0]['lr'], skipped_batches=skipped_batches))
            print(f'[epoch {completed_epochs}/{args.iter_num}] loss={last_epoch_loss:.6f}, steps={epoch_steps}, saved={latest_path}', flush=True)
        export_weights(save_dir / 'final.pt', model)
        export_weights(save_dir / 'ema' / 'final.pt', ema_model)
        update_status(state='complete', completed_at_utc=utc_now(), latest_checkpoint=str(latest_path),
                      checkpoint_epoch=completed_epochs, estimated_remaining_seconds=0.0)
        print(f'Training finished: epochs={completed_epochs}, optimizer_steps={global_step}, save_dir={save_dir}', flush=True)
        return status
    except BaseException as exc:
        status.update(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      updated_at_utc=utc_now(), error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc())
        atomic_json(status_path, status)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or fine-tune SteerAlign with cosine warm restarts.")

    parser.add_argument("--data-path", "--data_path", dest="data_path", default=str(PROJECT_ROOT / "data/train_data_ecfp4_le_0p4.pkl"))
    parser.add_argument("--checkpoint", help="Initialize weights only. The prediction target must match.")
    parser.add_argument("--resume", help="Resume from a trusted full training state (latest.pt).")
    parser.add_argument("--data-on-gpu", "--data_on_gpu", type=int, default=0, choices=[0, 1],
                        help="Keep paired PyG records and graph metadata on the GPU.")
    parser.add_argument("--save-dir", "--save_dir", dest="save_dir", default=str(PROJECT_ROOT / "checkpoints/train_runs"))
    parser.add_argument("--save-interval", "--save_interval", dest="save_interval", type=int, default=10)

    parser.add_argument("--iter-num", "--iter_num", dest="iter_num", type=int, default=250,
                        help="Total target epochs including epochs already completed at resume.")
    parser.add_argument("--max-train-iter", "--max_train_iter", dest="max_train_iter", type=int, default=0)
    parser.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=32)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=4)
    parser.add_argument("--drop-last", "--drop_last", dest="drop_last", type=int, choices=[0, 1], default=1)
    parser.add_argument("--max-items", "--max_items", dest="max_items", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)

    parser.add_argument("--num-timesteps", "--num_timesteps", dest="num_timesteps", type=int, default=32)
    parser.add_argument("--prediction-target", "--prediction_target", choices=["x0", "delta", "v"], default="x0")
    parser.add_argument("--min-snr-gamma", "--min_snr_gamma", type=float, default=5.0)
    parser.add_argument("--self-condition-prob", "--self_condition_prob", type=float, default=0.5)
    parser.add_argument("--deterministic", type=int, choices=[0, 1], default=0)
    parser.add_argument("--num-threads", "--num_threads", type=int, default=4)
    parser.add_argument("--log-interval", "--log_interval", type=int, default=100)
    parser.add_argument("--progress", type=int, choices=[0, 1], default=int(sys.stderr.isatty()))

    parser.add_argument("--t0", type=int, default=64)
    parser.add_argument("--t-mult", "--t_mult", dest="t_mult", type=int, default=1)
    parser.add_argument("--eta-min", "--eta_min", dest="eta_min", type=float, default=5e-7)

    parser.add_argument("--amp", type=int, choices=[0, 1], default=1)
    parser.add_argument("--amp-dtype", "--amp_dtype", dest="amp_dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--grad-clip-norm", "--grad_clip_norm", dest="grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", "--ema_decay", dest="ema_decay", type=float, default=0.999)

    parser.add_argument("--prefetch-factor", "--prefetch_factor", dest="prefetch_factor", type=int, default=4)
    parser.add_argument("--persistent-workers", "--persistent_workers", dest="persistent_workers", type=int, choices=[0, 1], default=1)
    parser.add_argument("--compile-model", "--compile_model", dest="compile_model", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--compile-mode",
        "--compile_mode",
        dest="compile_mode",
        choices=["default", "reduce-overhead", "max-autotune"],
        default="reduce-overhead",
    )
    parser.add_argument("--compile-dynamic", "--compile_dynamic", dest="compile_dynamic", type=int, choices=[0, 1], default=1)

    parser.add_argument("--disable-se3-augment", "--disable_se3_augment", dest="disable_se3_augment", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--augment-translation-std",
        "--augment_translation_std",
        dest="augment_translation_std",
        type=float,
        default=0.1,
    )
    parser.add_argument("--strict-data", "--strict_data", dest="strict_data", type=int, choices=[0, 1], default=0)

    args = parser.parse_args()
    if args.max_train_iter > 0:
        args.iter_num = min(args.iter_num, args.max_train_iter)
    return args


if __name__ == "__main__":
    train(parse_args())
