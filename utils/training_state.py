"""Atomic run artifacts and complete epoch-boundary training state."""
import json
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path, writer, binary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 'wb' if binary else 'w'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent,
                                         prefix='.' + path.name + '.', suffix='.tmp',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    _atomic_write(path, lambda stream: json.dump(value, stream, indent=2, allow_nan=False), False)


def atomic_torch_save(path, value):
    _atomic_write(path, lambda stream: torch.save(value, stream), True)


def append_jsonl(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()


def capture_rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state.get('torch_cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def checkpoint_prediction_target(checkpoint):
    """Untagged historical checkpoints use the original delta parameterization."""
    candidates = []
    if isinstance(checkpoint, dict):
        candidates.append(checkpoint.get('prediction_target'))
        for name in ('model_kwargs', 'config'):
            metadata = checkpoint.get(name)
            if isinstance(metadata, dict):
                candidates.append(metadata.get('prediction_target'))
    candidates = {value for value in candidates if value is not None}
    if len(candidates) > 1:
        raise ValueError(f'Conflicting checkpoint prediction targets: {sorted(candidates)}')
    return next(iter(candidates), 'delta')
