#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _default_vdw_radii(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Same coarse table used in models/epsnet/diffusion.py
    vdw = torch.full((119,), 1.70, dtype=dtype, device=device)
    vdw[1] = 1.20
    vdw[6] = 1.70
    vdw[7] = 1.55
    vdw[8] = 1.52
    vdw[9] = 1.47
    vdw[15] = 1.80
    vdw[16] = 1.80
    vdw[17] = 1.75
    vdw[35] = 1.85
    vdw[53] = 1.98
    return vdw


def _ensure_batched_pos(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim == 2 and x.size(-1) == 3:
        return x.unsqueeze(0)
    if x.ndim == 3 and x.size(-1) == 3:
        return x
    raise ValueError(f"{name} must be [N,3] or [B,N,3], got {tuple(x.shape)}")


def _ensure_batched_index(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim == 1:
        return x.unsqueeze(0)
    if x.ndim == 2:
        return x
    raise ValueError(f"{name} must be [N] or [B,N], got {tuple(x.shape)}")


def _ensure_batched_feat(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(0)
    if x.ndim == 3:
        return x
    raise ValueError(f"{name} must be [N,C] or [B,N,C], got {tuple(x.shape)}")


def _broadcast_batch(x: torch.Tensor, target_b: int, name: str) -> torch.Tensor:
    b = x.size(0)
    if b == target_b:
        return x
    if b == 1:
        return x.expand(target_b, *x.shape[1:])
    raise ValueError(f"{name} batch mismatch: got B={b}, expected B={target_b} (or 1)")


def atomtype_color_features(
    atomic_numbers: torch.Tensor,
    num_atom_types: int = 119,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build differentiable color features from atom types via one-hot channels.
    This is an atom-type color proxy (not full pharmacophore typing).
    """
    z = atomic_numbers.long().clamp(min=0, max=num_atom_types - 1)
    return F.one_hot(z, num_classes=num_atom_types).to(dtype=dtype)


def sigma_from_atomic_numbers(
    atomic_numbers: torch.Tensor,
    sigma_scale: float = 1.0,
    min_sigma: float = 0.30,
) -> torch.Tensor:
    z = atomic_numbers.long()
    vdw = _default_vdw_radii(device=z.device, dtype=torch.float32)
    sigma = vdw[z.clamp(min=1, max=118)] * float(sigma_scale)
    sigma = sigma.clamp(min=float(min_sigma))
    return sigma


def _gaussian_pair_overlap(
    pos_a: torch.Tensor,   # [B,Na,3]
    sigma_a: torch.Tensor, # [B,Na]
    pos_b: torch.Tensor,   # [B,Nb,3]
    sigma_b: torch.Tensor, # [B,Nb]
) -> torch.Tensor:
    """
    Integral of isotropic unnormalized Gaussians:
      g_i(x)=exp(-||x-r_i||^2/(2*sigma_i^2))
    Pair overlap:
      O_ij = (2*pi)^(3/2) * (sigma_i*sigma_j/sqrt(sigma_i^2+sigma_j^2))^3
             * exp(-||r_i-r_j||^2/(2*(sigma_i^2+sigma_j^2)))
    """
    d2 = torch.cdist(pos_a, pos_b).pow(2)  # [B,Na,Nb]
    s2_a = sigma_a.pow(2).unsqueeze(2)     # [B,Na,1]
    s2_b = sigma_b.pow(2).unsqueeze(1)     # [B,1,Nb]
    s2_sum = s2_a + s2_b

    pref = ((2.0 * math.pi) ** 1.5) * (
        (sigma_a.unsqueeze(2) * sigma_b.unsqueeze(1)) / torch.sqrt(s2_sum)
    ).pow(3)
    ov = pref * torch.exp(-d2 / (2.0 * s2_sum))
    return ov


def _masked_overlap_sum(
    overlap_mat: torch.Tensor,      # [B,Na,Nb]
    mask_a: torch.Tensor,           # [B,Na]
    mask_b: torch.Tensor,           # [B,Nb]
    sim_mat: Optional[torch.Tensor] = None,  # [B,Na,Nb]
) -> torch.Tensor:
    pair_mask = mask_a.unsqueeze(2) * mask_b.unsqueeze(1)
    val = overlap_mat * pair_mask
    if sim_mat is not None:
        val = val * sim_mat
    return val.sum(dim=(1, 2))


def gaussian_shape_color_tanimoto(
    query_pos: torch.Tensor,
    ref_pos: torch.Tensor,
    *,
    query_atomic_numbers: Optional[torch.Tensor] = None,
    ref_atomic_numbers: Optional[torch.Tensor] = None,
    query_sigma: Optional[torch.Tensor] = None,
    ref_sigma: Optional[torch.Tensor] = None,
    query_color: Optional[torch.Tensor] = None,
    ref_color: Optional[torch.Tensor] = None,
    query_mask: Optional[torch.Tensor] = None,
    ref_mask: Optional[torch.Tensor] = None,
    sigma_scale: float = 1.0,
    min_sigma: float = 0.30,
    normalize_color_features: bool = True,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """
    Differentiable GPU Gaussian overlap Tanimoto (shape + color).

    Args:
      query_pos/ref_pos: [N,3] or [B,N,3]
      query_sigma/ref_sigma: optional [N] or [B,N]
      query_atomic_numbers/ref_atomic_numbers: used to derive sigma and/or default color
      query_color/ref_color: optional color features [N,C] or [B,N,C]
      query_mask/ref_mask: optional valid masks [N] or [B,N] (1/0 or bool)

    Returns dict with tensors [B]:
      shape_tanimoto, color_tanimoto,
      shape_overlap_ab, shape_overlap_aa, shape_overlap_bb,
      color_overlap_ab, color_overlap_aa, color_overlap_bb
    """
    q_pos = _ensure_batched_pos(query_pos, "query_pos")
    r_pos = _ensure_batched_pos(ref_pos, "ref_pos")
    b = max(q_pos.size(0), r_pos.size(0))
    q_pos = _broadcast_batch(q_pos, b, "query_pos")
    r_pos = _broadcast_batch(r_pos, b, "ref_pos")

    if query_sigma is None:
        if query_atomic_numbers is None:
            raise ValueError("Provide query_sigma or query_atomic_numbers")
        q_z = _ensure_batched_index(query_atomic_numbers, "query_atomic_numbers")
        q_z = _broadcast_batch(q_z, b, "query_atomic_numbers")
        q_sigma = sigma_from_atomic_numbers(q_z, sigma_scale=sigma_scale, min_sigma=min_sigma)
    else:
        q_sigma = _ensure_batched_index(query_sigma, "query_sigma").to(dtype=q_pos.dtype, device=q_pos.device)
        q_sigma = _broadcast_batch(q_sigma, b, "query_sigma")

    if ref_sigma is None:
        if ref_atomic_numbers is None:
            raise ValueError("Provide ref_sigma or ref_atomic_numbers")
        r_z = _ensure_batched_index(ref_atomic_numbers, "ref_atomic_numbers")
        r_z = _broadcast_batch(r_z, b, "ref_atomic_numbers")
        r_sigma = sigma_from_atomic_numbers(r_z, sigma_scale=sigma_scale, min_sigma=min_sigma)
    else:
        r_sigma = _ensure_batched_index(ref_sigma, "ref_sigma").to(dtype=r_pos.dtype, device=r_pos.device)
        r_sigma = _broadcast_batch(r_sigma, b, "ref_sigma")

    if query_mask is None:
        q_mask = torch.ones((b, q_pos.size(1)), dtype=q_pos.dtype, device=q_pos.device)
    else:
        q_mask = _ensure_batched_index(query_mask, "query_mask").to(dtype=q_pos.dtype, device=q_pos.device)
        q_mask = _broadcast_batch(q_mask, b, "query_mask")

    if ref_mask is None:
        r_mask = torch.ones((b, r_pos.size(1)), dtype=r_pos.dtype, device=r_pos.device)
    else:
        r_mask = _ensure_batched_index(ref_mask, "ref_mask").to(dtype=r_pos.dtype, device=r_pos.device)
        r_mask = _broadcast_batch(r_mask, b, "ref_mask")

    # Shape overlaps
    ov_ab = _gaussian_pair_overlap(q_pos, q_sigma, r_pos, r_sigma)
    ov_aa = _gaussian_pair_overlap(q_pos, q_sigma, q_pos, q_sigma)
    ov_bb = _gaussian_pair_overlap(r_pos, r_sigma, r_pos, r_sigma)

    shape_ab = _masked_overlap_sum(ov_ab, q_mask, r_mask)
    shape_aa = _masked_overlap_sum(ov_aa, q_mask, q_mask)
    shape_bb = _masked_overlap_sum(ov_bb, r_mask, r_mask)
    shape_tani = shape_ab / (shape_aa + shape_bb - shape_ab + eps)

    # Color features
    if query_color is None:
        if query_atomic_numbers is None:
            raise ValueError("Provide query_color or query_atomic_numbers")
        q_z = _ensure_batched_index(query_atomic_numbers, "query_atomic_numbers")
        q_z = _broadcast_batch(q_z, b, "query_atomic_numbers")
        q_col = atomtype_color_features(q_z).to(device=q_pos.device, dtype=q_pos.dtype)
    else:
        q_col = _ensure_batched_feat(query_color, "query_color").to(device=q_pos.device, dtype=q_pos.dtype)
        q_col = _broadcast_batch(q_col, b, "query_color")

    if ref_color is None:
        if ref_atomic_numbers is None:
            raise ValueError("Provide ref_color or ref_atomic_numbers")
        r_z = _ensure_batched_index(ref_atomic_numbers, "ref_atomic_numbers")
        r_z = _broadcast_batch(r_z, b, "ref_atomic_numbers")
        r_col = atomtype_color_features(r_z).to(device=r_pos.device, dtype=r_pos.dtype)
    else:
        r_col = _ensure_batched_feat(ref_color, "ref_color").to(device=r_pos.device, dtype=r_pos.dtype)
        r_col = _broadcast_batch(r_col, b, "ref_color")

    if normalize_color_features:
        q_col = F.normalize(q_col, p=2, dim=-1, eps=eps)
        r_col = F.normalize(r_col, p=2, dim=-1, eps=eps)

    sim_ab = torch.einsum("bnc,bmc->bnm", q_col, r_col)
    sim_aa = torch.einsum("bnc,bmc->bnm", q_col, q_col)
    sim_bb = torch.einsum("bnc,bmc->bnm", r_col, r_col)

    color_ab = _masked_overlap_sum(ov_ab, q_mask, r_mask, sim_ab)
    color_aa = _masked_overlap_sum(ov_aa, q_mask, q_mask, sim_aa)
    color_bb = _masked_overlap_sum(ov_bb, r_mask, r_mask, sim_bb)
    color_tani = color_ab / (color_aa + color_bb - color_ab + eps)

    return {
        "shape_tanimoto": shape_tani,
        "color_tanimoto": color_tani,
        "shape_overlap_ab": shape_ab,
        "shape_overlap_aa": shape_aa,
        "shape_overlap_bb": shape_bb,
        "color_overlap_ab": color_ab,
        "color_overlap_aa": color_aa,
        "color_overlap_bb": color_bb,
    }

