"""Load target-tagged DiffAlign checkpoints and historical delta weights."""
from pathlib import Path

import torch

from .training_state import checkpoint_prediction_target


SCHEDULE_BUFFERS = {
    'betas', 'alphas', 'alphas_cumprod', 'alphas_cumprod_prev',
    'sqrt_alphas', 'sqrt_alphas_cumprod', 'sqrt_one_minus_alphas_cumprod',
    'log_one_minus_alphas_cumprod', 'sqrt_recip_alphas_cumprod',
    'sqrt_recipm1_alphas_cumprod', 'posterior_variance',
    'posterior_mean_coef1', 'posterior_mean_coef2', 'snr_weights',
}


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError('Checkpoint must contain a state dictionary')
    for key in ('state_dict', 'model', 'module', 'net'):
        if isinstance(checkpoint.get(key), dict):
            return checkpoint[key]
    return checkpoint


def checkpoint_model_kwargs(checkpoint):
    """Untagged historical state dicts use the original delta interface."""
    if not isinstance(checkpoint, dict):
        raise ValueError('Checkpoint must contain a state dictionary')
    kwargs = dict(checkpoint.get('model_kwargs', {}))
    target = checkpoint_prediction_target(checkpoint)
    if target not in ('x0', 'delta', 'v'):
        raise ValueError(f'Unsupported checkpoint prediction target: {target}')
    kwargs['prediction_target'] = target
    return kwargs


def load_model_weights(model, checkpoint):
    """Keep the requested schedule but require all learned weights to match."""
    target = checkpoint_prediction_target(checkpoint)
    if target != model.prediction_target:
        raise ValueError(f'Checkpoint target is {target}, requested {model.prediction_target}')
    state = {key.removeprefix('module.').removeprefix('_orig_mod.'): value
             for key, value in extract_state_dict(checkpoint).items()
             if key.split('.')[-1] not in SCHEDULE_BUFFERS}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_weights = sorted(set(missing) - SCHEDULE_BUFFERS)
    if missing_weights or unexpected:
        raise ValueError(f'Incompatible checkpoint: missing weights={missing_weights}, unexpected={unexpected}')
    return list(missing)


def load_diffalign_checkpoint(path, device='cpu', num_timesteps=None, prediction_target='auto'):
    from models.epsnet.diffusion import DiffAlign

    path = Path(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    kwargs = checkpoint_model_kwargs(checkpoint)
    if prediction_target != 'auto':
        if prediction_target != kwargs['prediction_target']:
            raise ValueError(f"Checkpoint target is {kwargs['prediction_target']}, requested {prediction_target}")
    if num_timesteps is not None:
        kwargs['num_timesteps'] = int(num_timesteps)
    model = DiffAlign(**kwargs)
    missing = load_model_weights(model, checkpoint)
    info = dict(path=str(path), prediction_target=model.prediction_target,
                model_kwargs=kwargs, recomputed_buffers=missing,
                completed_epochs=checkpoint.get('completed_epochs'), global_step=checkpoint.get('global_step'))
    return model.to(device), info
