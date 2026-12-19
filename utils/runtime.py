"""Explicit RNG, CPU threading and optional compilation settings."""
import os
import random

import numpy as np
import torch


def configure_runtime(seed=0, deterministic=False, num_threads=4):
    if num_threads > 0:
        torch.set_num_threads(num_threads)
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(bool(deterministic))
    torch.backends.cudnn.deterministic = bool(deterministic)
    if deterministic:
        torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compile_compute_kernels(model, mode='default', dynamic=True):
    """Compile neural compute, leaving dynamic graph construction in Python.

    Compiling the outer model does not compile calls to get_loss() or custom
    sampling methods. Patching these bound methods reaches both entrypoints
    and preserves every checkpoint key. Compilation is opt-in because fused
    kernels can change rounding and the training dropout RNG stream.
    """
    if getattr(model, '_compute_kernels_compiled', False):
        return model
    if not hasattr(torch, 'compile'):
        raise RuntimeError('This PyTorch build does not support torch.compile')
    for encoder in (model.intra_encoder, model.intra_encoder_2):
        encoder.forward = torch.compile(encoder.forward, mode=mode, dynamic=dynamic)
    for layer in model.cross_aligner.layers:
        layer.forward_dense = torch.compile(layer.forward_dense, mode=mode, dynamic=dynamic)
    model._compute_kernels_compiled = True
    return model
