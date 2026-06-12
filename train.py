#!/usr/bin/env python3
"""Single-GPU SteerAlign training/fine-tuning script.

The script expects a pickle file containing paired query/template ligand graphs.
Each record can be a PyG Data object or a dict with these fields:

    atom_type, edge_index, edge_type, pos
    atom_type_r, edge_index_r, edge_type_r, pos_r

Generated checkpoints are written as plain model state_dict files so they can be
loaded by steeralign_single.py.
"""

from __future__ import annotations

import argparse
import copy
import pickle
import random
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from models.epsnet.diffusion import DiffAlign


DROP_SUFFIXES = {
    "betas",
    "alphas",
    "alphas_cumprod",
    "alphas_cumprod_prev",
    "sqrt_alphas",
    "sqrt_alphas_cumprod",
    "sqrt_one_minus_alphas_cumprod",
    "log_one_minus_alphas_cumprod",
    "sqrt_recip_alphas_cumprod",
    "sqrt_recipm1_alphas_cumprod",
    "posterior_variance",
    "posterior_mean_coef1",
    "posterior_mean_coef2",
    "snr_weights",
}


class DataFormatError(ValueError):
    """Raised when a dataset record cannot be converted to paired graphs."""


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
                "Download train_data.pkl and place it at data/train_data.pkl, "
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


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor] | Any:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "module", "net"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    return checkpoint


def _load_torch_checkpoint(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _normalize_state_key(key: Any) -> str:
    key = str(key)
    for prefix in ("module.", "_orig_mod."):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key


def drop_diffusion_buffers(state_dict: dict[str, torch.Tensor], *, verbose: bool = True) -> dict[str, torch.Tensor]:
    cleaned = {_normalize_state_key(key): value for key, value in state_dict.items()}
    dropped = [key for key in list(cleaned) if key.split(".")[-1] in DROP_SUFFIXES]
    for key in dropped:
        cleaned.pop(key, None)

    if verbose and dropped:
        print(f"[checkpoint] dropped {len(dropped)} diffusion schedule buffers")
    return cleaned


def drop_incompatible_shapes(
    state_dict: dict[str, torch.Tensor],
    model: torch.nn.Module,
    *,
    verbose: bool = True,
) -> dict[str, torch.Tensor]:
    model_state = model.state_dict()
    cleaned = dict(state_dict)
    dropped: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    for key, value in state_dict.items():
        target = model_state.get(key)
        if isinstance(value, torch.Tensor) and isinstance(target, torch.Tensor):
            if tuple(value.shape) != tuple(target.shape):
                dropped.append((key, tuple(value.shape), tuple(target.shape)))
                cleaned.pop(key, None)

    if verbose and dropped:
        print(f"[checkpoint] dropped {len(dropped)} tensors with incompatible shapes")
        for key, source_shape, target_shape in dropped:
            print(f"  - {key}: checkpoint{source_shape} != model{target_shape}")
    return cleaned


def load_checkpoint_safely(
    model: torch.nn.Module,
    checkpoint_path: Path,
    *,
    strict: bool = False,
    verbose: bool = True,
) -> None:
    checkpoint = _load_torch_checkpoint(checkpoint_path)
    state_dict = _extract_state_dict(checkpoint)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    state_dict = drop_diffusion_buffers(state_dict, verbose=verbose)
    state_dict = drop_incompatible_shapes(state_dict, model=model, verbose=verbose)
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)

    if verbose:
        print(f"[checkpoint] loaded {checkpoint_path}")
        if missing:
            print(f"[checkpoint] missing keys: {len(missing)}")
        if unexpected:
            print(f"[checkpoint] unexpected keys: {len(unexpected)}")


def parse_checkpoint_step(checkpoint_path: Path | None) -> int:
    if checkpoint_path is None:
        return 0
    match = re.search(r"(\d+)\.pt$", checkpoint_path.name)
    return int(match.group(1)) if match else 0


def configure_tf32(device: torch.device) -> None:
    if device.type != "cuda":
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def resolve_amp_dtype(device: torch.device, amp_enabled: bool, amp_dtype: str) -> torch.dtype | None:
    if not amp_enabled or device.type != "cuda":
        return None

    mode = str(amp_dtype).lower()
    if mode in ("bf16", "bfloat16"):
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        print("[warn] bf16 requested but unsupported; falling back to fp16.")
        return torch.float16
    if mode in ("fp16", "float16", "half"):
        return torch.float16

    raise ValueError(f"Unsupported AMP dtype: {amp_dtype}")


def make_autocast_context(device: torch.device, amp_dtype: torch.dtype | None):
    if device.type != "cuda" or amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def maybe_compile_model(model: torch.nn.Module, args: argparse.Namespace) -> torch.nn.Module:
    if not bool(args.compile_model):
        return model
    if not hasattr(torch, "compile"):
        print("[warn] torch.compile is not available; continuing in eager mode.")
        return model
    try:
        compiled = torch.compile(
            model,
            mode=args.compile_mode,
            dynamic=bool(args.compile_dynamic),
        )
        print(f"torch.compile enabled (mode={args.compile_mode}, dynamic={bool(args.compile_dynamic)})")
        return compiled
    except Exception as exc:
        print(f"[warn] torch.compile setup failed ({exc}); continuing in eager mode.")
        return model


def build_ema_model(model: torch.nn.Module) -> torch.nn.Module:
    ema_model = copy.deepcopy(unwrap_model(model)).eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)
    return ema_model


@torch.no_grad()
def ema_update_(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    source_model = unwrap_model(model)

    ema_params = dict(ema_model.named_parameters())
    for name, source_param in source_model.named_parameters():
        target_param = ema_params.get(name)
        if target_param is not None:
            target_param.mul_(decay).add_(source_param.detach(), alpha=1.0 - decay)

    ema_buffers = dict(ema_model.named_buffers())
    for name, source_buffer in source_model.named_buffers():
        target_buffer = ema_buffers.get(name)
        if target_buffer is None:
            continue
        if torch.is_floating_point(source_buffer):
            target_buffer.mul_(decay).add_(source_buffer.detach(), alpha=1.0 - decay)
        else:
            target_buffer.copy_(source_buffer.detach())


def save_checkpoint(model: torch.nn.Module, ema_model: torch.nn.Module, save_dir: Path, step: int) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    ema_dir = save_dir / "ema"
    ema_dir.mkdir(parents=True, exist_ok=True)

    model_path = save_dir / f"{step}.pt"
    ema_path = ema_dir / f"{step}.pt"
    torch.save(unwrap_model(model).state_dict(), model_path)
    torch.save(ema_model.state_dict(), ema_path)
    print(f"[checkpoint] saved {model_path} and {ema_path}")


def make_dataloader(dataset: Dataset, args: argparse.Namespace, device: torch.device) -> DataLoader:
    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(args.batch_size),
        "shuffle": True,
        "num_workers": int(args.num_workers),
        "pin_memory": device.type == "cuda",
        "drop_last": bool(args.drop_last),
        "collate_fn": PairCollate(
            augment=not bool(args.disable_se3_augment),
            translation_std=float(args.augment_translation_std),
            strict=bool(args.strict_data),
        ),
    }

    if int(args.num_workers) > 0:
        loader_kwargs["persistent_workers"] = bool(args.persistent_workers)
        loader_kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))

    return DataLoader(**loader_kwargs)


def train(args: argparse.Namespace) -> None:
    seed_everything(int(args.seed))

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable; using CPU.")
        device = torch.device("cpu")
    configure_tf32(device)

    dataset = PicklePairDataset(Path(args.data_path), max_items=args.max_items)
    train_loader = make_dataloader(dataset, args, device)
    if len(train_loader) == 0:
        raise RuntimeError("DataLoader has zero batches. Lower --batch-size or disable --drop-last.")

    print(f"Dataset: {args.data_path} ({len(dataset)} records)")
    print(f"Device: {device}")

    model = DiffAlign(
        num_timesteps=int(args.num_timesteps),
        self_condition_prob=float(args.self_condition_prob),
        self_condition_dropout_prob=float(args.self_condition_dropout_prob),
    ).to(device)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    start_iter = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        load_checkpoint_safely(model, checkpoint_path, strict=False, verbose=True)
        start_iter = parse_checkpoint_step(checkpoint_path)
        if start_iter:
            print(f"Starting from checkpoint step inferred from filename: {start_iter}")
    elif checkpoint_path is not None:
        print(f"[warn] checkpoint not found: {checkpoint_path}; training from scratch.")

    if not (0.0 <= float(args.ema_decay) < 1.0):
        raise ValueError(f"--ema-decay must satisfy 0 <= decay < 1, got {args.ema_decay}")

    ema_model = build_ema_model(model)
    model = maybe_compile_model(model, args)

    optimizer_kwargs: dict[str, Any] = {"lr": float(args.learning_rate)}
    if device.type == "cuda":
        optimizer_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
    except TypeError:
        optimizer_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)

    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=int(args.t0),
        T_mult=int(args.t_mult),
        eta_min=float(args.eta_min),
    )

    amp_dtype = resolve_amp_dtype(device, bool(args.amp), args.amp_dtype)
    amp_enabled = amp_dtype is not None
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)
    print(
        "AMP: "
        f"enabled={amp_enabled}, "
        f"dtype={str(amp_dtype).replace('torch.', '') if amp_dtype is not None else 'none'}, "
        f"scaler={scaler.is_enabled()}"
    )

    requested_target_iter = start_iter + int(args.iter_num)
    max_train_iter = int(args.max_train_iter)
    if max_train_iter > 0:
        if start_iter >= max_train_iter:
            print(f"Checkpoint step {start_iter} is already >= --max-train-iter {max_train_iter}.")
            return
        target_iter = min(requested_target_iter, max_train_iter)
    else:
        target_iter = requested_target_iter

    if target_iter <= start_iter:
        print("Nothing to train.")
        return

    model.train()
    global_step = 0
    print(f"Training iterations: {start_iter + 1}..{target_iter}")

    for current_iter in range(start_iter + 1, target_iter + 1):
        losses: list[float] = []
        epoch_loss_sum = 0.0
        epoch_steps = 0

        unwrap_model(model).self_condition_prob = float(args.self_condition_prob)

        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"[Iter {current_iter}/{target_iter}]",
            leave=True,
        )

        for step_idx, batch in progress:
            if batch is None:
                continue

            query_batch, reference_batch = batch
            query_batch = query_batch.to(device)
            reference_batch = reference_batch.to(device)

            if query_batch.num_graphs != reference_batch.num_graphs:
                raise RuntimeError(
                    "Mismatched query/reference batch sizes: "
                    f"{query_batch.num_graphs} vs {reference_batch.num_graphs}"
                )

            optimizer.zero_grad(set_to_none=True)

            with make_autocast_context(device=device, amp_dtype=amp_dtype):
                loss = model.get_loss(query_batch=query_batch, reference_batch=reference_batch)

            if not torch.isfinite(loss):
                print(f"[warn] non-finite loss at iter={current_iter}, step={global_step}; skipped.")
                continue

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if float(args.grad_clip_norm) > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_norm))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if float(args.grad_clip_norm) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_norm))
                optimizer.step()

            ema_update_(ema_model, model, float(args.ema_decay))

            global_step += 1
            epoch_progress = step_idx / max(1, len(train_loader))
            scheduler.step((current_iter - 1) + epoch_progress)

            loss_item = float(loss.detach().item())
            losses.append(loss_item)
            epoch_loss_sum += loss_item
            epoch_steps += 1

            progress.set_postfix(
                loss=f"{loss_item:.4f}",
                avg_loss=f"{epoch_loss_sum / max(1, epoch_steps):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        if losses:
            print(
                f"[Iter {current_iter}/{target_iter}] "
                f"avg_loss={float(np.mean(losses)):.4f}, lr={optimizer.param_groups[0]['lr']:.2e}"
            )
        else:
            print(f"[Iter {current_iter}/{target_iter}] no valid loss recorded.")

        should_save = int(args.save_interval) > 0 and current_iter % int(args.save_interval) == 0
        if should_save or current_iter == target_iter:
            save_checkpoint(model, ema_model, Path(args.save_dir), current_iter)

    print("Training finished.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or fine-tune SteerAlign with cosine warm restarts.")

    parser.add_argument("--data-path", "--data_path", dest="data_path", type=Path, default=Path("data/train_data.pkl"))
    parser.add_argument("--checkpoint", type=str, default="checkpoints/steeralign_1370.pt")
    parser.add_argument("--save-dir", "--save_dir", dest="save_dir", type=Path, default=Path("checkpoints/train_runs"))
    parser.add_argument("--save-interval", "--save_interval", dest="save_interval", type=int, default=10)

    parser.add_argument("--iter-num", "--iter_num", dest="iter_num", type=int, default=100)
    parser.add_argument("--max-train-iter", "--max_train_iter", dest="max_train_iter", type=int, default=0)
    parser.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=32)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=4)
    parser.add_argument("--drop-last", "--drop_last", dest="drop_last", type=int, choices=[0, 1], default=1)
    parser.add_argument("--max-items", "--max_items", dest="max_items", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default=None)

    parser.add_argument("--num-timesteps", "--num_timesteps", dest="num_timesteps", type=int, default=32)
    parser.add_argument("--self-condition-prob", "--self_condition_prob", dest="self_condition_prob", type=float, default=0.8)
    parser.add_argument(
        "--self-condition-dropout-prob",
        "--self_condition_dropout_prob",
        dest="self_condition_dropout_prob",
        type=float,
        default=0.2,
    )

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

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
