# ===== Standard library =====
import math
import copy
from typing import Optional, Tuple

# ===== Third-party =====
import torch
from torch import autograd
from torch import nn
import torch.nn.functional as F
from torch_cluster import knn as _knn
from torch_geometric.data import Batch
from torch_scatter import scatter_add, scatter_max
from uff_torch import UFFTorch, build_uff_inputs, merge_uff_inputs
from uff_torch.optimizer import armijo_uff_update
from vinasf_torch import VinaSFTorch
from utils.gaussian_overlap_torch import gaussian_shape_color_tanimoto

# ===== Local (project) =====
# NOTE: 기존 프로젝트 구조를 유지합니다. 아래 경로는 원본 DiffAlign이 쓰던 것과 동일.
from ..encoder.egnn import EGNN
from ..encoder.edge import MLPEdgeEncoder
from ..common import extend_graph_order_radius
from ..graph_context import prepare_graph_context

from concurrent.futures import ProcessPoolExecutor   # [ADD]
import multiprocessing as mp     
from rdkit import Chem                                # [ADD]
from rdkit.Chem import AllChem                        # [ADD]
from rdkit.Geometry import Point3D                    # [ADD]
import numpy as np   

# ===== UFF helper (single-mol gradient worker) =====
def _uff_grad_worker2(args):
    """RDKit UFF: coords → (-∇E) 반환. args = (q_bytes, _, coords)"""
    q_bytes, _unused, coords = args
    qm = Chem.Mol(q_bytes) if isinstance(q_bytes, bytes) else Chem.Mol(q_bytes.ToBinary())
    conf = qm.GetConformer(0)
    for a, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(int(a), Point3D(float(x), float(y), float(z)))
    ff = AllChem.UFFGetMoleculeForceField(qm)
    grad = ff.CalcGrad()
    g = np.asarray(grad, dtype=np.float32).reshape(-1, 3)
    return -g  # (-∇E)

# ---------------- Schedules ----------------

def linear_beta_schedule(num_timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)

def cosine_beta_schedule(num_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Nichol & Dhariwal (2021): https://arxiv.org/abs/2102.09672
    Returns betas of length T (float32).
    """
    steps = num_timesteps + 1
    x = torch.linspace(0, num_timesteps, steps, dtype=torch.float32)
    alphas_cumprod = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1. - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999).float()


# ---------------- Positional / time encoders ----------------

class SinusoidalPosEmb(nn.Module):
    """타임스텝용 사인·코사인 임베딩 (float32)."""
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"Embedding dimension ({dim}) must be even.")
        self.dim = dim
        self.register_buffer('_frequencies', None, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        t = t.float()
        half_dim = self.dim // 2
        if self._frequencies is None or self._frequencies.device != device or self._frequencies.dtype != torch.float32:
            scale = math.log(10000) / (half_dim - 1)
            self._frequencies = torch.exp(torch.arange(half_dim, device=device).float() * -scale)
        emb = self._frequencies
        pos = t.unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat((pos.sin(), pos.cos()), dim=-1).float()


class DDPMTimeEncoder(nn.Module):
    """SinusoidalPosEmb + MLP로 타임스텝 임베딩."""
    def __init__(self, embed_dim: int, activation=nn.SiLU):
        super().__init__()
        sine_embed_dim = embed_dim if (embed_dim % 2 == 0) else (embed_dim - 1)
        self.pos_emb = SinusoidalPosEmb(sine_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(sine_embed_dim, embed_dim),
            activation(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.pos_emb(t)).float()


# ---------------- Geometry helpers ----------------

def get_distance(pos: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    if edge_index.numel() == 0:
        return torch.empty((0,), dtype=pos.dtype, device=pos.device)
    return (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1)


def get_sc_edge_cosine(
    pos_for_edge: torch.Tensor,
    x_pred_full: torch.Tensor,
    x_t_full: torch.Tensor,
    edge_index: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Edge-wise cosine similarity between:
      1) EGNN update edge vector: (x_i - x_j) from current coordinates.
      2) Self-conditioning displacement edge vector:
         ((x0_pred_i - x_t_i) - (x0_pred_j - x_t_j)).
    Returns shape [E, 1].
    """
    if edge_index.numel() == 0:
        return torch.empty((0, 1), dtype=pos_for_edge.dtype, device=pos_for_edge.device)
    row, col = edge_index
    edge_vec = pos_for_edge[row] - pos_for_edge[col]
    sc_disp = x_pred_full - x_t_full
    sc_edge_vec = sc_disp[row] - sc_disp[col]
    cos = F.cosine_similarity(edge_vec, sc_edge_vec, dim=-1, eps=eps)
    return cos.unsqueeze(-1)


def get_sc_edge_features(
    pos_for_edge: torch.Tensor,
    x_pred_full: torch.Tensor,
    x_t_full: torch.Tensor,
    edge_index: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Build 6 invariant self-conditioning edge features while preserving the
    existing encoder input width:
      1) predicted edge distance
      2) predicted-vs-current edge distance delta
      3) cosine(edge_vec, d_i - d_j)
      4) signed parallel projection of (d_i - d_j) onto current edge
      5) perpendicular norm of (d_i - d_j) w.r.t. current edge
      6) norm of (d_i - d_j)
    where d_i = x_self_cond_i - x_t_i.
    """
    if edge_index.numel() == 0:
        return torch.empty((0, 6), dtype=pos_for_edge.dtype, device=pos_for_edge.device)

    row, col = edge_index
    edge_vec = pos_for_edge[row] - pos_for_edge[col]
    edge_norm = torch.linalg.norm(edge_vec, dim=-1, keepdim=True).clamp_min(eps)
    edge_unit = edge_vec / edge_norm

    d_pred = get_distance(x_pred_full, edge_index).unsqueeze(-1)
    delta_d = d_pred - edge_norm

    sc_disp = x_pred_full - x_t_full
    sc_edge_vec = sc_disp[row] - sc_disp[col]
    sc_cos = F.cosine_similarity(edge_vec, sc_edge_vec, dim=-1, eps=eps).unsqueeze(-1)

    sc_parallel = (sc_edge_vec * edge_unit).sum(dim=-1, keepdim=True)
    sc_perp = sc_edge_vec - sc_parallel * edge_unit
    sc_perp_norm = torch.linalg.norm(sc_perp, dim=-1, keepdim=True)
    sc_rel_norm = torch.linalg.norm(sc_edge_vec, dim=-1, keepdim=True)

    return torch.cat([d_pred, delta_d, sc_cos, sc_parallel, sc_perp_norm, sc_rel_norm], dim=-1)


# ---------------- Cross-graph attention (same spirit as original) ----------------


class CrossAttention(nn.Module):
    """
    Q <- R masked dense cross-attention.

    v1 패치:
      - null token 쪽으로 간 확률을 atom-wise gate로 사용해서
        좌표 업데이트 강도를 조절함.
      - feature(h)는 기존과 완전히 동일하게 업데이트.
      - coord_update=True일 때만 좌표 업데이트 수행.
    """
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0, coord_update: bool = True):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.dh = dim // heads
        self.coord_update = coord_update

        # 프로젝션/정규화/FF
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_r = nn.LayerNorm(dim)

        # [수정6] Distance-aware attention bias (RBF encoding)
        self.num_rbf = 16
        self.register_buffer('_rbf_centers', None, persistent=False)
        self.dist_proj = nn.Sequential(
            nn.Linear(self.num_rbf, heads),  # [num_rbf] → [H]
        )
        self.ff_q = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.SiLU(),
            nn.Linear(4 * dim, dim),
        )

        # Null token (헤드별)
        self.k_null = nn.Parameter(torch.randn(self.heads, self.dh) * 0.02)   # [H,Dh]
        self.v_null = nn.Parameter(torch.randn(self.heads, self.dh) * 0.02)   # [H,Dh]
        self.b_null = nn.Parameter(torch.full((self.heads,), -1.0))           # [H]

        # 좌표 업데이트 (EGNN-like)
        self.coord_edge_mlp = nn.Sequential(
            nn.Linear(2 * dim + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
        )
        self.coord_scalar = nn.Linear(dim, 1, bias=False)
        nn.init.xavier_uniform_(self.coord_scalar.weight, gain=1e-2)

    @staticmethod
    def _masked_logsumexp(
        logits: torch.Tensor,
        mask: torch.Tensor,
        dim: int = -1,
        eps: float = 1e-9,
    ) -> torch.Tensor:
        # logits: [..., L], mask: [..., L] (bool)
        neg_inf = torch.finfo(logits.dtype).min
        masked = torch.where(mask, logits, torch.full_like(logits, neg_inf))
        m = torch.amax(masked, dim=dim, keepdim=True)
        sumexp = torch.sum(torch.exp(masked - m), dim=dim, keepdim=True)
        return (m + torch.log(sumexp + eps)).squeeze(dim)

    # --- 레이어 시작 시 R측 LN/Proj 1회 준비 ---
    def preproject_R(self, h_r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        h_r: [B,M,D]  ->  (rh [B,M,D], k_r [B,H,M,Dh], v_r [B,H,M,Dh])
        """
        rh = self.norm_r(h_r)
        k_lin = self.k_proj(rh).contiguous().view(
            rh.size(0), rh.size(1), self.heads, self.dh
        )  # [B,M,H,Dh]
        v_lin = self.v_proj(h_r).contiguous().view(
            h_r.size(0), h_r.size(1), self.heads, self.dh
        )  # [B,M,H,Dh]
        k_r = k_lin.permute(0, 2, 1, 3).contiguous()  # [B,H,M,Dh]
        v_r = v_lin.permute(0, 2, 1, 3).contiguous()  # [B,H,M,Dh]
        return rh, k_r, v_r

    # --- 마스킹된 dense path (메인) ---
    def forward_dense(
        self,
        h_q: torch.Tensor,
        x_q: torch.Tensor,
        h_r: torch.Tensor,
        x_r: torch.Tensor,
        mask_q: torch.Tensor,
        mask_r: torch.Tensor,
        *,
        pre_k: torch.Tensor | None = None,
        pre_v: torch.Tensor | None = None,
        pre_rh: torch.Tensor | None = None,
        coord_chunk_M: int = 256,
        populated_chunks: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        h_q: [B,N,D], x_q: [B,N,3], mask_q: [B,N] (True=valid)
        h_r: [B,M,D], x_r: [B,M,3], mask_r: [B,M]
        """
        B, N, D = h_q.shape
        _, M, _ = h_r.shape
        H, Dh = self.heads, self.dh
        inv_sqrt_dh = 1.0 / math.sqrt(Dh)

        # Query 정규화/프로젝션
        qh = self.norm_q(h_q)                                      # [B,N,D]
        q_lin = self.q_proj(qh).contiguous().view(B, N, H, Dh)     # [B,N,H,Dh]
        q = q_lin.permute(0, 2, 1, 3).contiguous()                 # [B,H,N,Dh]

        # Reference 프로젝션(레이어당 1회)
        if pre_k is None or pre_v is None or pre_rh is None:
            rh, k_r, v_r = self.preproject_R(h_r)
        else:
            rh, k_r, v_r = pre_rh, pre_k, pre_v                    # [B,M,D], [B,H,M,Dh], [B,H,M,Dh]

        # 마스크 브로드캐스트
        mq = mask_q[:, None, :, None]       # [B,1,N,1]
        mr = mask_r[:, None, None, :]       # [B,1,1,M]
        pair_mask = mq & mr                  # [B,1,N,M]

        # logits (real)
        logits_real = torch.einsum(
            "bhnd,bhdm->bhnm",
            q,
            k_r.transpose(-1, -2),
        ) * inv_sqrt_dh  # [B,H,N,M]

        # [수정6] Distance-aware attention bias
        dist_qr = torch.cdist(x_q, x_r)  # [B,N,M]
        if self._rbf_centers is None or self._rbf_centers.device != dist_qr.device or self._rbf_centers.dtype != torch.float32:
            self._rbf_centers = torch.linspace(0, 10, self.num_rbf, device=dist_qr.device)
        rbf_centers = self._rbf_centers
        rbf = torch.exp(-((dist_qr.unsqueeze(-1) - rbf_centers) ** 2) / 1.0)  # [B,N,M,num_rbf]
        dist_bias = self.dist_proj(rbf).permute(0, 3, 1, 2)  # [B,H,N,M]
        logits_real = logits_real + dist_bias

        neg_inf = torch.finfo(logits_real.dtype).min
        logits_real = torch.where(
            pair_mask,
            logits_real,
            torch.full_like(logits_real, neg_inf),
        )

        # logits (null)
        logits_null = torch.einsum("bhnd,hd->bhn", q, self.k_null) * inv_sqrt_dh  # [B,H,N]
        logits_null = logits_null + self.b_null.view(1, H, 1)

        # LogSumExp (real + null)
        lse_real = self._masked_logsumexp(logits_real, pair_mask, dim=-1)     # [B,H,N]
        lse_all = torch.logaddexp(lse_real, logits_null)                      # [B,H,N]

        # attention weights
        alpha_real = torch.exp(logits_real - lse_all[:, :, :, None])          # [B,H,N,M]
        alpha_null = torch.exp(logits_null - lse_all)                          # [B,H,N]
        alpha_real = self.dropout(alpha_real)
        alpha_null = self.dropout(alpha_null)

        # -------- feature 업데이트 --------
        msg_real = torch.einsum("bhnm,bhmd->bhnd", alpha_real, v_r)           # [B,H,N,Dh]
        msg_null = alpha_null[:, :, :, None] * self.v_null.view(1, H, 1, Dh)  # [B,H,N,Dh]
        h_msg = (msg_real + msg_null).permute(0, 2, 1, 3).contiguous().view(B, N, D)  # [B,N,D]

        h_out = h_q + self.out_proj(h_msg)
        h_out = h_out + self.ff_q(h_out)

        # -------- 좌표 업데이트 없음인 경우 --------
        if (not self.coord_update) or M == 0 or N == 0:
            return h_out, x_q

        # ======================================================
        # v1: atom-wise coord gating with null probability
        # ------------------------------------------------------
        # alpha_real: [B,H,N,M], alpha_null: [B,H,N]
        # p_real(q) = Σ_m alpha_real(q,m)
        # gate_q ∈ [gate_min, 1] 로 좌표 업데이트 강도 조절
        # ======================================================

        # head별 p_real: [B,H,N]
        p_real = alpha_real.sum(dim=-1).clamp(0.0, 1.0)
        # head 평균: [B,N]
        gate_q = p_real.mean(dim=1)
        gate_q = gate_q.unsqueeze(-1)                  # [B,N,1]

        # -------- 좌표 업데이트 (기존 EGNN-like) --------
        alpha_s = alpha_real.mean(dim=1)  # [B,N,M]
        qh_new = self.norm_q(h_out)       # [B,N,D]
        rh_use = self.norm_r(h_r) if pre_rh is None else pre_rh  # [B,M,D]

        coord_fc1 = self.coord_edge_mlp[0]
        coord_fc2 = self.coord_edge_mlp[2]
        coord_act1 = self.coord_edge_mlp[1]
        coord_act2 = self.coord_edge_mlp[3]
        w_coord = coord_fc1.weight  # [D, 2D+1]
        w_q = w_coord[:, :D]
        w_r = w_coord[:, D:2 * D]
        w_rad = w_coord[:, -1].view(1, 1, 1, D)
        b_coord = (
            coord_fc1.bias.view(1, 1, 1, D)
            if coord_fc1.bias is not None
            else None
        )

        q_proj = F.linear(qh_new, w_q, bias=None)   # [B,N,D]
        mask_q3 = mask_q[:, :, None]                # [B,N,1]

        dx = torch.zeros_like(x_q)        # [B,N,3]
        chunk = max(1, int(coord_chunk_M))
        for m0 in range(0, M, chunk):
            m1 = min(M, m0 + chunk)
            mr_chunk = mask_r[:, m0:m1]               # [B,m]
            if not populated_chunks and not torch.any(mr_chunk):
                continue

            # [B,N,m,3]
            diff = x_q[:, :, None, :] - x_r[:, None, m0:m1, :]
            radial = (diff * diff).sum(dim=-1, keepdim=True)          # [B,N,m,1]
            dirn = diff * torch.rsqrt(radial + 1e-8)                  # [B,N,m,3]

            # avoid explicit cat/expand on [B,N,m,2D+1]
            r_proj = F.linear(rh_use[:, m0:m1, :], w_r, bias=None)           # [B,m,D]
            edge_hidden = q_proj[:, :, None, :] + r_proj[:, None, :, :]      # [B,N,m,D]
            edge_hidden = edge_hidden + radial * w_rad
            if b_coord is not None:
                edge_hidden = edge_hidden + b_coord

            edge_hidden = coord_act1(edge_hidden)
            edge_hidden = coord_act2(coord_fc2(edge_hidden))
            s = self.coord_scalar(edge_hidden).squeeze(-1)                    # [B,N,m]

            valid = (mask_q3 & mr_chunk[:, None, :])                          # [B,N,m]
            valid_f = valid.to(dtype=alpha_s.dtype)
            w = alpha_s[:, :, m0:m1] * valid_f
            s = s * valid_f

            dx += (dirn * (s * w).unsqueeze(-1)).sum(dim=2)

        # ---- atom-wise gate 적용 ----
        dx = dx * gate_q  # [B,N,3]

        x_out = x_q + dx
        return h_out, x_out

    # --- 기존 시그니처 유지 (CrossGraphAligner에서 호출) ---
    def forward(self, h_q, x_q, h_r, x_r, q2r_edge_index=None, k_train: int = None):
        """
        기존 코드와의 호환을 위해 남겨둔 인터페이스.
        - q2r_edge_index는 무시하고 dense 경로로 수행.
        - 배치는 CrossGraphAligner에서 패킹해 넘겨준다.
        """
        # 패딩된 토큰들은 0으로 채웠다는 가정하에 isfinite로 마스크 생성
        mask_q = torch.any(torch.isfinite(h_q), dim=-1)  # [B,N]
        mask_r = torch.any(torch.isfinite(h_r), dim=-1)  # [B,M]
        return self.forward_dense(h_q, x_q, h_r, x_r, mask_q, mask_r)


class CrossGraphAligner(nn.Module):
    """
    Masked dense cross-attn용 알라이너 (drop-in).
    - 시그니처/필드 이름 유지
    - 내부에서 (Q,R) 페어별로 패킹(N_max, M_max), 레이어마다 R측 pre-proj 1회
    - recompute_each 파라미터 유지(현재 dense에서는 효과 없음; 호환성용)
    """
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0,
                 coord_update: bool = True,
                 num_layers: int = 6, recompute_each: int = 1,
                 coord_chunk_M: int = 256):
        super().__init__()
        self.layers = nn.ModuleList([
            CrossAttention(dim=dim, heads=heads, dropout=dropout, coord_update=coord_update)
            for _ in range(num_layers)
        ])
        self.recompute_each = int(recompute_each)
        self.coord_chunk_M = int(coord_chunk_M)

    # (호환성 유지용; 사용하지 않음)
    @staticmethod
    @torch.no_grad()
    def knn_q2r_edges(*args, **kwargs):
        return torch.empty((2, 0), dtype=torch.long, device=kwargs.get('x_q', torch.tensor((), device='cpu')).device if isinstance(kwargs, dict) and 'x_q' in kwargs else 'cpu')

    @staticmethod
    def _pack_by_pair(h, x, batch, graph_idx):
        """
        [수정14-5] Vectorized version: scatter-based padding (no Python for-loop).
        merged 배치에서 (짝수=Q, 홀수=R) 기준으로 페어별 Q/R를 추출하여
        [B,N,D], [B,M,D]로 패딩하고, 마스크/인덱스 테이블을 만든다.
        """
        device = h.device
        qmask = ((graph_idx & 1) == 0)
        rmask = ~qmask
        idx_q_all = torch.nonzero(qmask, as_tuple=False).view(-1)
        idx_r_all = torch.nonzero(rmask, as_tuple=False).view(-1)
        if idx_q_all.numel() == 0 or idx_r_all.numel() == 0:
            return None

        B = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        if B == 0:
            return None

        q_batch = batch.index_select(0, idx_q_all)
        r_batch = batch.index_select(0, idx_r_all)
        q_counts = torch.bincount(q_batch, minlength=B)
        r_counts = torch.bincount(r_batch, minlength=B)

        maxN = int(q_counts.max().item()) if q_counts.numel() > 0 else 0
        maxM = int(r_counts.max().item()) if r_counts.numel() > 0 else 0

        D = h.size(-1)
        h_q = torch.zeros((B, maxN, D), device=device, dtype=h.dtype)
        x_q = torch.zeros((B, maxN, 3), device=device, dtype=x.dtype)
        h_r = torch.zeros((B, maxM, D), device=device, dtype=h.dtype)
        x_r = torch.zeros((B, maxM, 3), device=device, dtype=x.dtype)
        mask_q = torch.zeros((B, maxN), device=device, dtype=torch.bool)
        mask_r = torch.zeros((B, maxM), device=device, dtype=torch.bool)

        # Vectorized scatter-based padding for Q
        if idx_q_all.numel() > 0:
            offsets_q = torch.zeros(B + 1, dtype=torch.long, device=device)
            offsets_q[1:] = q_counts.cumsum(0)
            local_idx_q = torch.arange(idx_q_all.numel(), device=device) - offsets_q[q_batch]
            h_q[q_batch, local_idx_q] = h[idx_q_all]
            x_q[q_batch, local_idx_q] = x[idx_q_all]
            mask_q[q_batch, local_idx_q] = True

        # Vectorized scatter-based padding for R
        if idx_r_all.numel() > 0:
            offsets_r = torch.zeros(B + 1, dtype=torch.long, device=device)
            offsets_r[1:] = r_counts.cumsum(0)
            local_idx_r = torch.arange(idx_r_all.numel(), device=device) - offsets_r[r_batch]
            h_r[r_batch, local_idx_r] = h[idx_r_all]
            x_r[r_batch, local_idx_r] = x[idx_r_all]
            mask_r[r_batch, local_idx_r] = True

        return {
            "idx_q_all": idx_q_all,
            "h_q": h_q, "x_q": x_q, "mask_q": mask_q,
            "h_r": h_r, "x_r": x_r, "mask_r": mask_r,
        }

    @staticmethod
    def _unpack_Q(h_q_new, x_q_new, pack, h_global, x_global):
        """packed Q 결과를 글로벌 텐서에 되써넣기 (non-inplace to preserve autograd)."""
        idx_q_all = pack["idx_q_all"]
        mask_q = pack["mask_q"]
        if idx_q_all.numel() == 0:
            return h_global, x_global
        h_out = h_global.clone()
        x_out = x_global.clone()
        h_out[idx_q_all] = h_q_new[mask_q]
        x_out[idx_q_all] = x_q_new[mask_q]
        return h_out, x_out

    def forward(self, h, x, batch, graph_idx, pair_layout=None):
        if pair_layout is None:
            pack = self._pack_by_pair(h, x, batch, graph_idx)
        else:
            p = pair_layout
            B, nq, nr = p['B'], p['nq'], p['nr']
            if nq == 0 or nr == 0:
                return h, x
            def pad(values, slots, width):
                padded = values.new_zeros((B * width, values.size(-1)))
                return padded.index_copy(0, slots, values).view(B, width, -1)
            pack = dict(h_q=pad(h[:nq], p['qslot'], p['max_q']),
                        x_q=pad(x[:nq], p['qslot'], p['max_q']),
                        h_r=pad(h[nq:], p['rslot'], p['max_r']),
                        x_r=pad(x[nq:], p['rslot'], p['max_r']),
                        mask_q=p['mask_q'], mask_r=p['mask_r'])
        if pack is None:
            return h, x

        h_q = pack["h_q"]; x_q = pack["x_q"]; mask_q = pack["mask_q"]
        h_r = pack["h_r"]; x_r = pack["x_r"]; mask_r = pack["mask_r"]

        # 레이어 스택 (dense path)
        for layer in self.layers:
            rh, k_r, v_r = layer.preproject_R(h_r)
            h_q, x_q = layer.forward_dense(
                h_q, x_q, h_r, x_r, mask_q, mask_r,
                pre_k=k_r, pre_v=v_r, pre_rh=rh,
                coord_chunk_M=self.coord_chunk_M,
                populated_chunks=(pair_layout is not None),
            )

        # 글로벌 Q로 언팩
        if pair_layout is None:
            h, x = self._unpack_Q(h_q, x_q, pack, h, x)
        else:
            h = torch.cat((h_q.flatten(0, 1).index_select(0, p['qslot']), h[nq:]))
            x = torch.cat((x_q.flatten(0, 1).index_select(0, p['qslot']), x[nq:]))
        return h, x


# ---------------- Batch merge ----------------

def _pick_device(*objs) -> torch.device:
    """
    Pick a common device from a list of tensors/Batches.
    Priority: first CUDA device encountered; else CPU.
    """
    for o in objs:
        if isinstance(o, torch.Tensor):
            if o.is_cuda:
                return o.device
        elif isinstance(o, Batch):
            # Try representative attribute
            for attr in ("pos", "x", "atom_type", "edge_index"):
                if hasattr(o, attr) and getattr(o, attr) is not None:
                    t = getattr(o, attr)
                    if isinstance(t, torch.Tensor) and t.is_cuda:
                        return t.device
    return torch.device("cpu")

def merge_graphs_in_batch(batch1: Batch, batch2: Batch, device: Optional[torch.device] = None) -> Batch:
    """
    Fast tensor merge for paired batches.
    Layout is [all query nodes, all reference nodes].
    graph_idx keeps parity semantics for query/reference:
      - query graph id:    2 * pair_id
      - reference graph id: 2 * pair_id + 1
    """
    if device is None:
        device = _pick_device(batch1, batch2)

    if batch1.num_graphs != batch2.num_graphs:
        raise ValueError(
            "query_batch and reference_batch must have the same number of graphs "
            f"(got {batch1.num_graphs} and {batch2.num_graphs})."
        )

    if batch1.num_nodes == 0 and batch2.num_nodes == 0:
        empty = Batch()
        empty.atom_type = torch.empty((0,), dtype=torch.long, device=device)
        empty.pos = torch.empty((0, 3), dtype=torch.float32, device=device)
        empty.edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        empty.edge_type = torch.empty((0,), dtype=torch.long, device=device)
        empty.batch = torch.empty((0,), dtype=torch.long, device=device)
        empty.graph_idx = torch.empty((0,), dtype=torch.long, device=device)
        empty.num_nodes = 0
        empty.num_graphs = 0
        return empty

    if getattr(batch1, "pos", None) is not None and batch1.pos.device != device:
        batch1 = batch1.to(device)
    if getattr(batch2, "pos", None) is not None and batch2.pos.device != device:
        batch2 = batch2.to(device)

    q_nodes = int(batch1.num_nodes)

    merge_batch = Batch()
    merge_batch.atom_type = torch.cat([batch1.atom_type, batch2.atom_type], dim=0)
    merge_batch.pos = torch.cat([batch1.pos, batch2.pos], dim=0)
    merge_batch.edge_index = torch.cat(
        [batch1.edge_index, batch2.edge_index + q_nodes],
        dim=1,
    )
    merge_batch.edge_type = torch.cat([batch1.edge_type, batch2.edge_type], dim=0)
    merge_batch.batch = torch.cat([batch1.batch, batch2.batch], dim=0)
    merge_batch.graph_idx = torch.cat(
        [batch1.batch * 2, batch2.batch * 2 + 1],
        dim=0,
    )
    merge_batch.num_nodes = int(merge_batch.pos.size(0))
    merge_batch.num_graphs = int(batch1.num_graphs * 2)
    return merge_batch


def _query_node_indices_from_ptr(query_ptr: torch.Tensor, reference_ptr: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Build indices that select query nodes from merged layout [Q_all, R_all].
    """
    query_ptr = query_ptr.to(device=device, dtype=torch.long)
    reference_ptr = reference_ptr.to(device=device, dtype=torch.long)

    q_counts = query_ptr[1:] - query_ptr[:-1]
    r_counts = reference_ptr[1:] - reference_ptr[:-1]
    if q_counts.numel() != r_counts.numel():
        raise ValueError(
            "query_batch and reference_batch must have the same number of graphs "
            f"(got {q_counts.numel()} and {r_counts.numel()})."
        )

    total_q = int(q_counts.sum().item())
    if total_q == 0:
        return torch.empty((0,), dtype=torch.long, device=device)

    return torch.arange(total_q, dtype=torch.long, device=device)


# ---------------- [수정13] Harmonic Prior ----------------

class HarmonicPrior:
    """
    분자 bond graph 기반 harmonic potential에서 x_T 초기 좌표 샘플링.
    Langevin dynamics로 bond 길이 제약을 근사적으로 만족하는 구조적 초기 분포 생성.
    """
    IDEAL_BOND_LENGTHS = {
        (6, 6, 1): 1.54,   # C-C single
        (6, 6, 2): 1.34,   # C=C double
        (6, 6, 3): 1.20,   # C≡C triple
        (6, 6, 12): 1.40,  # C-C aromatic
        (6, 7, 1): 1.47,   # C-N single
        (6, 7, 2): 1.29,   # C=N double
        (6, 7, 12): 1.34,  # C-N aromatic
        (6, 8, 1): 1.43,   # C-O single
        (6, 8, 2): 1.23,   # C=O double
        (6, 16, 1): 1.82,  # C-S single
        (7, 7, 1): 1.45,   # N-N
        (8, 8, 1): 1.48,   # O-O
    }
    DEFAULT_BOND_LENGTH = 1.50

    def __init__(self, spring_constant: float = 10.0, langevin_steps: int = 50,
                 step_size: float = 0.01, noise_scale: float = 0.1):
        self.k = spring_constant
        self.langevin_steps = langevin_steps
        self.step_size = step_size
        self.noise_scale = noise_scale

    def _get_ideal_length(self, z_i: int, z_j: int, bond_type: int) -> float:
        key = (min(z_i, z_j), max(z_i, z_j), bond_type)
        return self.IDEAL_BOND_LENGTHS.get(key, self.DEFAULT_BOND_LENGTH)

    @torch.no_grad()
    def sample(self, num_nodes: int, edge_index: torch.Tensor,
               edge_type: torch.Tensor, atom_type: torch.Tensor,
               batch: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Langevin dynamics로 harmonic potential 하에서 좌표 샘플링."""
        # 1. Random initialization
        x = torch.randn(num_nodes, 3, device=device) * 2.0

        # 2. Per-bond ideal lengths
        row, col = edge_index
        Z = torch.clamp(atom_type.long(), 1, 118).cpu().tolist()
        row_cpu, col_cpu = edge_index.cpu().tolist()
        types_cpu = edge_type.cpu().tolist()
        d_ideal = torch.tensor([
            self._get_ideal_length(Z[r], Z[c], bond_type)
            for r, c, bond_type in zip(row_cpu, col_cpu, types_cpu)
        ], device=device, dtype=torch.float32)

        # 3. Langevin dynamics
        batch_cpu = batch.cpu()
        counts = torch.bincount(batch_cpu)
        num_graphs = counts.numel()
        # Small, equally sized molecules use the same mean reduction kernel in
        # batched form. Larger/unequal/unsorted graphs keep the indexed path.
        uniform_nodes = int(counts[0]) if num_graphs else 0
        use_batched_center = (
            0 < uniform_nodes <= 128
            and bool((counts == uniform_nodes).all())
            and torch.equal(batch_cpu, torch.arange(num_graphs).repeat_interleave(uniform_nodes))
        )
        # Reuse integer indices: boolean indexing synchronizes the GPU each time.
        graph_indices = ([] if use_batched_center else
                         [(batch == g).nonzero(as_tuple=True)[0] for g in range(num_graphs)])
        for step in range(self.langevin_steps):
            diff = x[row] - x[col]                                          # [E, 3]
            dist = torch.linalg.norm(diff, dim=-1, keepdim=True) + 1e-8     # [E, 1]
            direction = diff / dist                                         # [E, 3]

            # Harmonic force: F = -k * (d - d_ideal) * direction
            force_mag = -self.k * (dist.squeeze(-1) - d_ideal)              # [E]
            force = force_mag.unsqueeze(-1) * direction                     # [E, 3]

            # Aggregate forces per atom
            force_per_atom = torch.zeros_like(x)
            force_per_atom.scatter_add_(0, row.unsqueeze(-1).expand_as(force), force)

            # Remove per-graph center-of-mass force
            if use_batched_center:
                grouped = force_per_atom.view(num_graphs, uniform_nodes, 3)
                grouped.sub_(grouped.mean(dim=1, keepdim=True))
            else:
                for indices in graph_indices:
                    values = force_per_atom.index_select(0, indices)
                    force_per_atom.index_copy_(0, indices, values - values.mean(dim=0))

            # Langevin update
            x = x + self.step_size * force_per_atom
            if step < self.langevin_steps - 1:
                x = x + self.noise_scale * self.step_size * torch.randn_like(x)

        # 4. Remove per-graph center of mass
        if use_batched_center:
            grouped = x.view(num_graphs, uniform_nodes, 3)
            grouped.sub_(grouped.mean(dim=1, keepdim=True))
        else:
            for indices in graph_indices:
                values = x.index_select(0, indices)
                x.index_copy_(0, indices, values - values.mean(dim=0))

        return x


# ---------------- Main (Isotropic DiffAlign) ----------------

class DiffAlign(nn.Module):
    """
    Isotropic Gaussian Diffusion (residual-output backbone; configurable prediction target)
    - 백본: EGNN + CrossGraphAligner (Query만 좌표 업데이트)
    - 출력: merged(Q,R) 순서의 residual prediction
    - 학습: delta(x0-x_t) 또는 v supervision + repulsion(옵션)
    """
    def __init__(
        self,
        node_feature_dim: int = 64,
        time_embed_dim: int = 32,
        query_embed_dim: int = 32,
        edge_encoder_dim: int = 64,
        gnn_hidden_dim: int = 128,
        gnn_layers_intra: int = 12,
        gnn_layers_intra_2: int = 6,       # [수정12] 4 → 6 (Stage 2 refinement 강화)
        gnn_layers_inter: int = 8,
        max_atom_types: int = 100,
        self_condition_prob: float = 0.5,
        self_condition_time_power: float = 1.0,
        self_condition_time_floor: float = 0.05,
        sc_input_gate_init_bias: float = 0.0,
        sc_coord_gate_init_bias: float = -3.0,

        # Diffusion
        num_timesteps: int = 32,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule_type: str = 'cosine',

        # Repulsion
        repulsion_weight: float = 1e-2,
        repulsion_margin: float = 1.2,
        repulsion_exclude_hops: int = 3,

        # [수정2] Min-SNR timestep weighting
        min_snr_gamma: float = 5.0,
        prediction_target: str = 'delta',
    ):
        super().__init__()

        if prediction_target not in ('x0', 'delta', 'v'):
            raise ValueError(f"Unknown prediction_target: {prediction_target}")
        self.prediction_target = prediction_target

        # ---- Diffusion buffers (isotropic) ----
        self.num_timesteps = int(num_timesteps)
        if schedule_type == 'linear':
            betas = linear_beta_schedule(self.num_timesteps, beta_start, beta_end)
        elif schedule_type == 'cosine':
            betas = cosine_beta_schedule(self.num_timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {schedule_type}")

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas', torch.sqrt(alphas))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('posterior_variance', betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod + 1e-12))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod + 1e-12))
        self.register_buffer('posterior_mean_coef2', torch.sqrt(alphas) * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod + 1e-12))

        # Min-SNR is defined in x0 error space. Delta errors are identical to
        # x0 errors; velocity errors require division by SNR+1.
        snr = alphas_cumprod / (1.0 - alphas_cumprod + 1e-12)
        snr_weights = torch.clamp(snr, max=min_snr_gamma)
        if self.prediction_target == 'v':
            snr_weights = snr_weights / (snr + 1.0)
        self.register_buffer('snr_weights', snr_weights)

        vdw = torch.full((119,), 1.70, dtype=torch.float32)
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
        self.register_buffer('vdw_radii', vdw, persistent=False)

        # ---- Encoders ----
        self.edge_encoder = MLPEdgeEncoder(edge_encoder_dim, "relu")
        self.edge_encoder2 = MLPEdgeEncoder(edge_encoder_dim, "relu")

        self.node_encoder = nn.Sequential(
            nn.Embedding(max_atom_types, node_feature_dim),
            nn.SiLU(),
            nn.Linear(node_feature_dim, node_feature_dim),
        )
        self.time_encoder = DDPMTimeEncoder(time_embed_dim, activation=nn.SiLU)
        self.query_encoder = nn.Sequential(
            nn.Embedding(2, query_embed_dim),  # 0=ref, 1=query
            nn.SiLU(),
            nn.Linear(query_embed_dim, query_embed_dim),
        )
        # Node-level SC: displacement norm → node feature (no gate/shift)
        self.sc_node_encoder = nn.Sequential(
            nn.Linear(2, query_embed_dim),   # input: [||disp||, ||disp||^2]
            nn.SiLU(),
            nn.Linear(query_embed_dim, query_embed_dim),
        )
        # [수정3B] Edge-level SC: 6 invariant features → edge feature
        self.sc_edge_encoder = nn.Sequential(
            nn.Linear(6, edge_encoder_dim),  # [d_pred, delta_d, sc_cos, sc_parallel, sc_perp_norm, sc_rel_norm]
            nn.SiLU(),
            nn.Linear(edge_encoder_dim, edge_encoder_dim),
        )
        # Soft gate for self-conditioning: blend x_t and x_self_cond instead of hard on/off injection.
        self.sc_input_gate = nn.Sequential(
            nn.Linear(time_embed_dim + 2, query_embed_dim),
            nn.SiLU(),
            nn.Linear(query_embed_dim, 1),
            nn.Sigmoid(),
        )

        gnn_in_node_dim = node_feature_dim + time_embed_dim + query_embed_dim

        self.intra_encoder = EGNN(
            in_node_nf=gnn_in_node_dim, in_edge_nf=edge_encoder_dim, hidden_nf=gnn_hidden_dim,
            n_layers=gnn_layers_intra, attention=True
        )
        self.cross_aligner = CrossGraphAligner(
            dim=gnn_hidden_dim,
            heads=4,
            dropout=0.1,
            coord_update=True,
            num_layers=gnn_layers_inter,
            recompute_each=1,
        )
        self.intra_encoder_2 = EGNN(
            in_node_nf=gnn_hidden_dim, in_edge_nf=edge_encoder_dim, hidden_nf=gnn_hidden_dim,
            n_layers=gnn_layers_intra_2, attention=True
        )

        # [수정3A] Equivariant SC coordinate gates (stage 1, stage 2)
        self.sc_coord_gate_1 = nn.Sequential(
            nn.Linear(gnn_hidden_dim, gnn_hidden_dim),
            nn.SiLU(),
            nn.Linear(gnn_hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.sc_coord_gate_2 = nn.Sequential(
            nn.Linear(gnn_hidden_dim, gnn_hidden_dim),
            nn.SiLU(),
            nn.Linear(gnn_hidden_dim, 1),
            nn.Sigmoid(),
        )

        # [수정4] Skip connection: stage 1 → stage 2
        self.skip_proj = nn.Linear(gnn_hidden_dim, gnn_hidden_dim)

        # Repulsion hyperparams
        self.repulsion_weight = float(repulsion_weight)
        self.repulsion_margin = float(repulsion_margin)
        self.repulsion_exclude_hops = int(repulsion_exclude_hops)
        self.self_condition_prob = float(self_condition_prob)
        if not 0.0 <= self.self_condition_prob <= 1.0:
            raise ValueError('self_condition_prob must be between 0 and 1')
        self.self_condition_time_power = float(self_condition_time_power)
        self.self_condition_time_floor = float(self_condition_time_floor)
        self.sc_input_gate_init_bias = float(sc_input_gate_init_bias)
        self.sc_coord_gate_init_bias = float(sc_coord_gate_init_bias)
        self._last_sc_debug = None
        self.reset_self_condition_gate_heads()

    def reset_self_condition_gate_heads(self):
        # Reinitialize only the final calibration heads so self-conditioning
        # starts conservative and can be recalibrated when fine-tuning.
        nn.init.zeros_(self.sc_input_gate[-2].weight)
        nn.init.constant_(self.sc_input_gate[-2].bias, self.sc_input_gate_init_bias)

        nn.init.zeros_(self.sc_coord_gate_1[-2].weight)
        nn.init.constant_(self.sc_coord_gate_1[-2].bias, self.sc_coord_gate_init_bias)

        nn.init.zeros_(self.sc_coord_gate_2[-2].weight)
        nn.init.constant_(self.sc_coord_gate_2[-2].bias, self.sc_coord_gate_init_bias)

    def _self_condition_time_scale(self, t_nodes: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if t_nodes.numel() == 0:
            return torch.empty((0, 1), dtype=dtype, device=t_nodes.device)

        scale = self.sqrt_alphas_cumprod.index_select(0, t_nodes.long()).unsqueeze(-1)
        power = float(self.self_condition_time_power)
        if power != 1.0:
            scale = scale.pow(power)

        floor = float(self.self_condition_time_floor)
        if floor > 0.0:
            scale = scale.clamp_min(floor)

        return scale.to(dtype=dtype)

    # -------------- [수정14-1,14-2] Inference Cache Methods --------------

    def _prepare_inference_cache(self, query_batch: Batch, reference_batch: Batch):
        """
        샘플링 시작 전 1회 호출. Reference 관련 불변 텐서와 topology edges를 캐시.
        """
        # reset stale cache first (safe when called repeatedly)
        self._clear_inference_cache()

        if query_batch.num_nodes == 0 and reference_batch.num_nodes == 0:
            return

        q_nodes = int(query_batch.num_nodes)
        r_nodes = int(reference_batch.num_nodes)

        merged_atom_type = torch.cat([query_batch.atom_type, reference_batch.atom_type], dim=0)
        merged_pos = torch.cat([query_batch.pos, reference_batch.pos], dim=0)
        merged_edge_index = torch.cat(
            [query_batch.edge_index, reference_batch.edge_index + q_nodes],
            dim=1,
        )
        merged_edge_type = torch.cat([query_batch.edge_type, reference_batch.edge_type], dim=0)
        merged_batch_idx = torch.cat([query_batch.batch, reference_batch.batch], dim=0)
        merged_graph_idx = torch.cat([query_batch.batch * 2, reference_batch.batch * 2 + 1], dim=0)

        # Cache static merged tensors for inference forward path
        self._cached_merge_atom_type = merged_atom_type
        self._cached_merge_edge_index = merged_edge_index
        self._cached_merge_edge_type = merged_edge_type
        self._cached_merge_batch = merged_batch_idx
        self._cached_merge_graph_idx = merged_graph_idx
        self._cached_ref_pos = reference_batch.pos
        self._cached_query_nodes = q_nodes
        self._cached_ref_nodes = r_nodes
        self._cached_num_graphs = int(query_batch.num_graphs)
        self._cached_num_nodes = int(q_nodes + r_nodes)
        self._cached_qmask_bool = ((merged_graph_idx & 1) == 0)
        self._cached_coord_mask = self._cached_qmask_bool.float().unsqueeze(-1)
        self._cached_merge_pos_buf = merged_pos.clone()

        # Cache reference embeddings
        self._cached_node_feat = self.node_encoder(merged_atom_type)
        is_query = self._cached_qmask_bool.long()
        self._cached_query_emb = self.query_encoder(is_query)

        # Cache topology edges (order extension — depends only on bond graph, not coords)
        num_nodes = merged_atom_type.size(0)
        graph_batch = merged_graph_idx
        self._cached_graph_context = prepare_graph_context(query_batch, reference_batch, self.repulsion_exclude_hops)
        self._topo_edge_cache = self._cached_graph_context['topology']

    def _clear_inference_cache(self):
        """Clear all inference caches."""
        for attr in (
            '_cached_node_feat', '_cached_query_emb', '_topo_edge_cache',
            '_cached_merge_atom_type', '_cached_merge_edge_index', '_cached_merge_edge_type',
            '_cached_merge_batch', '_cached_merge_graph_idx',
            '_cached_ref_pos', '_cached_query_nodes', '_cached_ref_nodes',
            '_cached_num_graphs', '_cached_num_nodes',
            '_cached_qmask_bool', '_cached_coord_mask',
            '_cached_merge_pos_buf',
            '_cached_graph_context',
        ):
            if hasattr(self, attr):
                delattr(self, attr)

    def _prediction_to_x0(
        self,
        x_t: torch.Tensor,
        prediction: torch.Tensor,
        abar,
        sig,
    ) -> torch.Tensor:
        if self.prediction_target == 'x0':
            return prediction
        if self.prediction_target == 'delta':
            return x_t + prediction
        return abar * x_t - sig * prediction

    def _target_from_clean(
        self,
        x0: torch.Tensor,
        x_t: torch.Tensor,
        abar,
        sig,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        if self.prediction_target == 'x0':
            return x0
        if self.prediction_target == 'delta':
            return x0 - x_t
        return abar * eps - sig * x0

    def vpsde(
        self,
        t,
        *,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Map a discrete or normalized time input to VP SDE coefficients.

        Returns:
          - beta: instantaneous beta(t) scaled for dt ~= 1 / T
          - alpha: sqrt(alpha_bar_t)
          - sigma: sqrt(1 - alpha_bar_t)
        """
        if not torch.is_tensor(t):
            t = torch.as_tensor(t, device=self.betas.device)

        t_in = t.to(device=self.betas.device)
        if t_in.dtype.is_floating_point:
            if t_in.numel() > 0 and torch.max(t_in) <= 1.0 + 1e-6:
                idx = torch.round(t_in.clamp(0.0, 1.0) * float(self.num_timesteps - 1)).long()
            else:
                idx = torch.round(t_in).long()
        else:
            idx = t_in.long()

        idx = idx.clamp_(0, self.num_timesteps - 1)
        flat_idx = idx.reshape(-1)

        out_device = device if device is not None else t.device
        out_dtype = dtype if dtype is not None else self.betas.dtype

        beta = self.betas.index_select(0, flat_idx).reshape(idx.shape) * float(self.num_timesteps)
        alpha = self.sqrt_alphas_cumprod.index_select(0, flat_idx).reshape(idx.shape)
        sigma = self.sqrt_one_minus_alphas_cumprod.index_select(0, flat_idx).reshape(idx.shape)
        return {
            "beta": beta.to(device=out_device, dtype=out_dtype),
            "alpha": alpha.to(device=out_device, dtype=out_dtype),
            "sigma": sigma.to(device=out_device, dtype=out_dtype),
        }

    def _x0_to_score(
        self,
        x_t: torch.Tensor,
        x0: torch.Tensor,
        abar,
        sig,
        eps: float = 1e-12,
    ) -> torch.Tensor:
        if not torch.is_tensor(abar):
            abar = torch.as_tensor(abar, device=x_t.device, dtype=x_t.dtype)
        else:
            abar = abar.to(device=x_t.device, dtype=x_t.dtype)

        if not torch.is_tensor(sig):
            sig = torch.as_tensor(sig, device=x_t.device, dtype=x_t.dtype)
        else:
            sig = sig.to(device=x_t.device, dtype=x_t.dtype)

        while abar.ndim < x_t.ndim:
            abar = abar.unsqueeze(-1)
        while sig.ndim < x_t.ndim:
            sig = sig.unsqueeze(-1)

        var = sig.square().clamp_min(eps)
        return (abar * x0 - x_t) / var

    # -------------- Forward: predict residual target --------------

    def forward(
        self,
        query_batch: Batch,
        reference_batch: Batch,
        t: torch.Tensor,
        condition: bool = True,
        x_self_cond: Optional[torch.Tensor] = None,
        return_sc_debug: bool = False,
        debug_sc_graph_index: int = 0,
        self_condition_scale: float = 1.0,
        sc_coord_gate_1_scale: float = 1.0,
        sc_coord_gate_2_scale: float = 1.0,
        _graph_context=None,
        _stage1_cache=None,
    ) -> torch.Tensor:
        """
        입력:
          - query_batch, reference_batch: torch_geometric.data.Batch
          - t: [G] (그래프별 타임스텝, 0..T-1)
          - x_self_cond: [N_query, 3] 이전 스텝 x0 예측치(선택)
        출력:
          - prediction_hat (merged(Q,R) 순서의 [N_total, 3])
        """
        if return_sc_debug:
            if debug_sc_graph_index < 0 or debug_sc_graph_index >= query_batch.num_graphs:
                raise ValueError(
                    f"debug_sc_graph_index must satisfy 0 <= idx < {query_batch.num_graphs}, "
                    f"but got {debug_sc_graph_index}"
                )
            self._last_sc_debug = None

        use_cached_merge = (
            (not self.training)
            and (not torch.is_grad_enabled())
            and hasattr(self, '_cached_merge_atom_type')
            and self._cached_merge_atom_type is not None
            and query_batch.num_nodes == getattr(self, '_cached_query_nodes', -1)
            and reference_batch.num_nodes == getattr(self, '_cached_ref_nodes', -1)
            and query_batch.num_graphs == getattr(self, '_cached_num_graphs', -1)
            and hasattr(self, '_cached_ref_pos')
            and self._cached_ref_pos is not None
            and query_batch.pos.device == self._cached_ref_pos.device
            and reference_batch.pos.data_ptr() == self._cached_ref_pos.data_ptr()
        )

        if use_cached_merge:
            atom_type = self._cached_merge_atom_type
            base_edge_index = self._cached_merge_edge_index
            base_edge_type = self._cached_merge_edge_type
            graph_batch = self._cached_merge_graph_idx
            node_batch = self._cached_merge_batch
            q_nodes = int(self._cached_query_nodes)
            x_base = self._cached_merge_pos_buf
            x_base[:q_nodes].copy_(query_batch.pos)
            num_nodes = int(self._cached_num_nodes)
            qmask_bool = self._cached_qmask_bool
            coord_mask = self._cached_coord_mask
        else:
            merged_batch = merge_graphs_in_batch(query_batch, reference_batch)
            if merged_batch.num_nodes == 0:
                device_to_use = query_batch.pos.device if hasattr(query_batch, 'pos') else 'cpu'
                return torch.zeros((0, 3), device=device_to_use)

            atom_type = merged_batch.atom_type
            base_edge_index = merged_batch.edge_index
            base_edge_type = merged_batch.edge_type
            graph_batch = merged_batch.graph_idx
            node_batch = merged_batch.batch
            x_base = merged_batch.pos
            num_nodes = int(merged_batch.num_nodes)
            qmask_bool = ((graph_batch & 1) == 0)
            coord_mask = qmask_bool.float().unsqueeze(-1)

        if num_nodes == 0:
            device_to_use = query_batch.pos.device if hasattr(query_batch, 'pos') else 'cpu'
            return torch.zeros((0, 3), device=device_to_use)

        if use_cached_merge:
            _graph_context = self._cached_graph_context
        elif _graph_context is None:
            _graph_context = prepare_graph_context(query_batch, reference_batch, self.repulsion_exclude_hops)

        device = x_base.device
        x_in = x_base

        # (B) 임베딩 — [수정14-1] use cache if available (inference)
        if use_cached_merge and self._cached_node_feat is not None:
            node_feat = self._cached_node_feat
            query_emb = self._cached_query_emb
        else:
            node_feat = self.node_encoder(atom_type)
            is_query = qmask_bool.long()
            query_emb = self.query_encoder(is_query)
        t_nodes = t[node_batch]
        time_emb = self.time_encoder(t_nodes)

        if use_cached_merge and hasattr(self, '_cached_query_nodes'):
            num_query_nodes = int(self._cached_query_nodes)
        else:
            num_query_nodes = int(query_batch.num_nodes)
        debug_query_mask = None
        debug_merge_query_mask = None
        if return_sc_debug:
            debug_query_mask = (query_batch.batch == int(debug_sc_graph_index))
            debug_merge_query_mask = qmask_bool & (graph_batch == int(debug_sc_graph_index) * 2)
        x_pred_full = None
        sc_residual_full = None
        sc_gate_full = None
        sc_time_scale_full = None
        sc_gate_query = None
        sc_time_scale_query = None
        gate1 = None
        gate2 = None
        query_with_sc = query_emb
        if x_self_cond is not None:
            x_self_cond = x_self_cond.to(device=device, dtype=x_in.dtype)
            if x_self_cond.ndim != 2 or x_self_cond.size(0) != num_query_nodes or x_self_cond.size(1) != 3:
                raise ValueError(
                    f"x_self_cond must be [N_query, 3], but got {tuple(x_self_cond.shape)} "
                    f"(expected [{num_query_nodes}, 3])."
                )

            if use_cached_merge:
                query_pos = x_base[:num_query_nodes]
                query_time_emb = time_emb[:num_query_nodes]
                query_t = t[query_batch.batch[:num_query_nodes]]
            else:
                query_pos = x_base[:num_query_nodes]
                query_time_emb = time_emb[:num_query_nodes]
                query_t = t[query_batch.batch]

            disp_query = (x_self_cond - query_pos) * float(self_condition_scale)
            disp_norm_raw = torch.linalg.norm(disp_query, dim=-1, keepdim=True)
            sc_gate_input = torch.cat([query_time_emb, disp_norm_raw, disp_norm_raw * disp_norm_raw], dim=-1)
            sc_gate_query = self.sc_input_gate(sc_gate_input).to(dtype=x_in.dtype)
            sc_time_scale_query = self._self_condition_time_scale(query_t, dtype=x_in.dtype)
            sc_gate_query = sc_gate_query * sc_time_scale_query

            x_self_cond_used = query_pos + sc_gate_query * disp_query

            # Full predicted positions: query=x_self_cond_used, ref=x_base
            x_pred_full = x_base.clone()
            if use_cached_merge:
                x_pred_full[:num_query_nodes] = x_self_cond_used
            else:
                x_pred_full[:num_query_nodes] = x_self_cond_used

            sc_residual_full = x_pred_full - x_base

            # Node-level SC: displacement norm features (query only)
            disp_norm = torch.linalg.norm(x_self_cond_used - query_pos, dim=-1, keepdim=True)
            sc_node_input = torch.cat([disp_norm, disp_norm * disp_norm], dim=-1)  # [Nq, 2]
            self_cond_emb = torch.zeros(
                (num_nodes, query_emb.size(-1)),
                device=device, dtype=query_emb.dtype,
            )
            sc_gate_full = torch.zeros((num_nodes, 1), device=device, dtype=x_in.dtype)
            sc_time_scale_full = torch.zeros((num_nodes, 1), device=device, dtype=x_in.dtype)
            self_cond_query_emb = self.sc_node_encoder(sc_node_input) * sc_gate_query.to(query_emb.dtype)
            if use_cached_merge:
                self_cond_emb[:num_query_nodes] = self_cond_query_emb
                sc_gate_full[:num_query_nodes] = sc_gate_query
                sc_time_scale_full[:num_query_nodes] = sc_time_scale_query
            else:
                self_cond_emb[:num_query_nodes] = self_cond_query_emb
                sc_gate_full[:num_query_nodes] = sc_gate_query
                sc_time_scale_full[:num_query_nodes] = sc_time_scale_query
            query_with_sc = query_emb + self_cond_emb

        h = torch.cat([node_feat, time_emb, query_with_sc], dim=-1)

        # (C) [수정14-2] Topology edge caching: use cache if available (inference)
        ordered_edge_index, ordered_edge_type = _graph_context['topology']
        edge_index, edge_type = extend_graph_order_radius(
            num_nodes=num_nodes,
            pos=x_in,
            edge_index=ordered_edge_index,
            edge_type=ordered_edge_type,
            batch=graph_batch,
            order=3,
            cutoff=8,
            extend_order=False,
            extend_radius=True,
        )
        edge_length = get_distance(x_in, edge_index).unsqueeze(-1)
        e = self.edge_encoder(edge_length=edge_length, edge_type=edge_type)

        # [수정3B] Edge-level SC injection (stage 1) — use d_i - d_j geometry.
        if x_pred_full is not None:
            sc_feat = get_sc_edge_features(
                pos_for_edge=x_in,
                x_pred_full=x_pred_full,
                x_t_full=x_base,
                edge_index=edge_index,
            )
            sc_edge_emb = self.sc_edge_encoder(sc_feat)
            if sc_gate_full is not None:
                row, col = edge_index
                edge_gate = torch.maximum(sc_gate_full[row], sc_gate_full[col]).to(sc_edge_emb.dtype)
                sc_edge_emb = sc_edge_emb * edge_gate
            e = e + sc_edge_emb

        # CFG's unconditional/conditional passes have identical stage 1. The
        # sampler supplies a fresh cache for exactly those two no-grad calls.
        if _stage1_cache is not None and 'result' in _stage1_cache:
            h1, x1, gate1 = _stage1_cache['result']
        else:
            h1, x1 = self.intra_encoder(
                h=h, x=x_in, edges=edge_index, edge_attr=e,
                coord_mask=coord_mask,
            )

            # Equivariant SC residual update using d = x_self_cond - x_t.
            if sc_residual_full is not None:
                gate1 = self.sc_coord_gate_1(h1)
                if sc_time_scale_full is not None:
                    gate1 = gate1 * sc_time_scale_full.to(gate1.dtype)
                gate1 = gate1 * float(sc_coord_gate_1_scale)
                x1 = x1 + gate1 * sc_residual_full * coord_mask
            if _stage1_cache is not None:
                if torch.is_grad_enabled() or self.training:
                    raise ValueError('Stage-1 reuse requires eval mode without gradients')
                _stage1_cache['result'] = (h1, x1, gate1)

        # [수정4] Keep stage-1 features for stage-2 skip connection.
        h1_skip = h1

        # (D) Cross (Q만 이동)
        if condition:
            h_cross, x_cross = self.cross_aligner(h1, x1, batch=node_batch, graph_idx=graph_batch,
                                                 pair_layout=_graph_context['layout'])
        else:
            h_cross, x_cross = h1, x1

        # [수정4] Skip connection: stage 1 features → stage 2
        h_skip = h_cross + self.skip_proj(h1_skip)

        # (E) Intra-graph (stage 2)
        edge_index2, edge_type2 = extend_graph_order_radius(
            num_nodes=num_nodes,
            pos=x_cross,
            edge_index=ordered_edge_index,
            edge_type=ordered_edge_type,
            batch=graph_batch,
            order=3,
            cutoff=8,
            extend_order=False,
            extend_radius=True,
        )
        edge_length2 = get_distance(x_cross, edge_index2).unsqueeze(-1)
        e2 = self.edge_encoder2(edge_length=edge_length2, edge_type=edge_type2)

        # [수정3B] Edge-level SC injection (stage 2) — reuse d_i - d_j geometry.
        if x_pred_full is not None:
            sc_feat2 = get_sc_edge_features(
                pos_for_edge=x_cross,
                x_pred_full=x_pred_full,
                x_t_full=x_base,
                edge_index=edge_index2,
            )
            sc_edge_emb2 = self.sc_edge_encoder(sc_feat2)
            if sc_gate_full is not None:
                row2, col2 = edge_index2
                edge_gate2 = torch.maximum(sc_gate_full[row2], sc_gate_full[col2]).to(sc_edge_emb2.dtype)
                sc_edge_emb2 = sc_edge_emb2 * edge_gate2
            e2 = e2 + sc_edge_emb2

        h, x = self.intra_encoder_2(
            h=h_skip, x=x_cross, edges=edge_index2, edge_attr=e2,
            coord_mask=coord_mask,
        )

        # [수정3A] Equivariant SC residual update (stage 2).
        if sc_residual_full is not None:
            gate2 = self.sc_coord_gate_2(h)
            gate2 = gate2 * float(sc_coord_gate_2_scale)
            x = x + gate2 * sc_residual_full * coord_mask

        # (F) 출력: residual prediction w.r.t. the original noisy input coordinates.
        if return_sc_debug:
            def _cpu_debug_slice(value, mask):
                if value is None or mask is None:
                    return None
                return value[mask].detach().cpu()

            self._last_sc_debug = {
                "debug_sc_graph_index": int(debug_sc_graph_index),
                "self_condition_active": bool(x_self_cond is not None),
                "sc_input_gate": _cpu_debug_slice(sc_gate_query, debug_query_mask),
                "sc_time_scale": _cpu_debug_slice(sc_time_scale_query, debug_query_mask),
                "sc_coord_gate_1": _cpu_debug_slice(gate1, debug_merge_query_mask),
                "sc_coord_gate_2": _cpu_debug_slice(gate2, debug_merge_query_mask),
            }

        # EGNN's coordinates are the direct clean-coordinate prediction in x0
        # mode. Keep the historical residual interface for delta/v checkpoints.
        prediction_hat = x if self.prediction_target == 'x0' else x - x_base
        return prediction_hat

    # -------------- Training loss --------------

    def get_loss(self, query_batch: Batch, reference_batch: Batch, clamp: float = 1e-10,
                 _graph_context=None):
        """
        Configurable supervision on residual target + repulsion(옵션)
        - Isotropic: 그래프별 스텝 t에 대해 ᾱ_t, (1-ᾱ_t)를 스칼라로 사용
        """
        if query_batch.num_nodes == 0:
            device = reference_batch.pos.device if hasattr(reference_batch, 'pos') and reference_batch.num_nodes > 0 else 'cpu'
            return torch.tensor(0.0, device=device, requires_grad=True)

        device = query_batch.pos.device
        x0 = query_batch.pos
        num_graphs = query_batch.num_graphs
        T = self.num_timesteps

        # 그래프별 랜덤 타임스텝
        t_graph = torch.randint(0, T, (num_graphs,), device=device).long()

        # 그래프별 스칼라 ᾱ, σ
        abar_g = self.sqrt_alphas_cumprod[t_graph]                              # [G]
        sig_g  = self.sqrt_one_minus_alphas_cumprod[t_graph]                    # [G]

        # 노드로 브로드캐스트
        abar_n = abar_g[query_batch.batch].unsqueeze(1)                         # [Nq,1]
        sig_n  = sig_g[query_batch.batch].unsqueeze(1)                          # [Nq,1]

        eps = torch.randn_like(x0)
        x_t = abar_n * x0 + sig_n * eps                                         # [Nq,3]
        pred_target = self._target_from_clean(x0=x0, x_t=x_t, abar=abar_n, sig=sig_n, eps=eps)

        noisy_query = copy.copy(query_batch); noisy_query.pos = x_t
        # The GPU-resident loader can supply immutable topology/padding/pair
        # metadata for this exact batch. Coordinates and radius edges stay live.
        graph_context = (_graph_context if _graph_context is not None else
                         prepare_graph_context(query_batch, reference_batch, self.repulsion_exclude_hops))

        # Always use conditioning during training/inference for loss computation.
        use_condition = True

        # self-conditioning: detached x0_hat from a no-grad pass
        x_self_cond = None
        if self.training and (torch.rand(1, device=device) < self.self_condition_prob):
            # Keep the caller's AMP dtype, but prevent the no-grad bootstrap
            # from caching detached weight casts for the main gradient pass.
            sc_amp_enabled = (
                torch.is_autocast_enabled() if device.type == 'cuda'
                else torch.is_autocast_cpu_enabled()
            )
            with torch.no_grad(), torch.autocast(
                device_type=device.type, enabled=sc_amp_enabled, cache_enabled=False
            ):
                pred_sc_merged = self(
                    noisy_query, reference_batch, t_graph,
                    condition=use_condition, x_self_cond=None, _graph_context=graph_context
                )
                pred_sc = pred_sc_merged[:query_batch.num_nodes]
                x_self_cond = self._prediction_to_x0(
                    x_t=x_t,
                    prediction=pred_sc,
                    abar=abar_n,
                    sig=sig_n,
                ).detach()

        self._last_training_sc = (x_self_cond is not None)

        pred_merged = self(
            noisy_query, reference_batch, t_graph,
            condition=use_condition, x_self_cond=x_self_cond, _graph_context=graph_context
        )

        pred = pred_merged[:query_batch.num_nodes]                              # [Nq,3]

        # [수정2] Min-SNR timestep weighting
        snr_w_g = self.snr_weights[t_graph]                                    # [G]
        snr_w_n = snr_w_g[query_batch.batch].unsqueeze(1)                      # [Nq,1]

        pred_loss_per_node = ((pred - pred_target) ** 2).mean(dim=-1, keepdim=True)
        pred_loss = (snr_w_n * pred_loss_per_node).mean()

        x0_hat = self._prediction_to_x0(
            x_t=x_t,
            prediction=pred,
            abar=abar_n,
            sig=sig_n,
        )

        w_pred = float(getattr(self, 'prediction_loss_weight', 1.0))
        w_rep = float(getattr(self, 'repulsion_weight', self.repulsion_weight))
        if w_rep != 0.0:
            rep_loss = self._repulsion_loss(query_batch, x0_hat, graph_context=graph_context)
        else:
            rep_loss = x0_hat.new_zeros(())
        loss = w_pred * pred_loss + w_rep * rep_loss
        return loss

    def _repulsion_loss(self, qb: Batch, x0_hat: torch.Tensor, graph_context=None) -> torch.Tensor:
        """
        [수정1+11] k-hop(≤repulsion_exclude_hops) 쌍 제외 후 마진 기반 충돌 페널티.
        Bug fix: @torch.no_grad() 제거 → gradient가 x0_hat으로 흐름.
        Vectorized: 배치 전체를 한번에 처리 (Python for-loop 제거).
        """
        device = x0_hat.device
        n_total = qb.num_nodes
        if n_total == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        if graph_context is not None:
            # Pairwise operations are independent across graphs. Compute them
            # once, then preserve the original per-graph means and ordered sum.
            counts = graph_context['repulsion_counts']
            pairs = graph_context['repulsion_pairs']
            total = x0_hat.new_zeros(())
            if pairs.numel() == 0:
                return total
            vdw = self.vdw_radii.to(device=device, dtype=x0_hat.dtype)
            Z = qb.Z.long() if getattr(qb, 'Z', None) is not None else qb.atom_type.long().clamp(1, 118)
            i, j = pairs
            margin = ((vdw[Z[i].clamp(0, 118)] + vdw[Z[j].clamp(0, 118)]) * 0.85 - 0.10).clamp_min(max(0.50, self.repulsion_margin))
            d = torch.linalg.norm(x0_hat[i] - x0_hat[j], dim=-1)
            penalties = F.relu(margin - d) ** 2
            count = 0
            for penalty in penalties.split(counts):
                if penalty.numel():
                    total = total + penalty.mean()
                    count += 1
            return total / max(1, count)

        upto = int(self.repulsion_exclude_hops)

        # Topology mask 계산은 no_grad (grad 불필요)
        with torch.no_grad():
            vdw = self.vdw_radii.to(device=device, dtype=x0_hat.dtype)
            margin_floor = max(0.50, float(self.repulsion_margin))

            if hasattr(qb, 'Z') and qb.Z is not None:
                Z_all = qb.Z.long()
            else:
                Z_all = torch.clamp(qb.atom_type.long(), 1, 118)

        # Vectorized: process all graphs at once
        total = x0_hat.new_zeros(())
        count = x0_hat.new_zeros(())

        for g in range(qb.num_graphs):
            with torch.no_grad():
                idx = (qb.batch == g).nonzero(as_tuple=False).squeeze(-1)
                n = idx.numel()
                if n < 2:
                    continue

                # Local edge_index
                g2l = torch.full((qb.pos.size(0),), -1, dtype=torch.long, device=device)
                g2l[idx] = torch.arange(n, device=device)
                ei = qb.edge_index
                mask_e = (g2l[ei[0]] >= 0) & (g2l[ei[1]] >= 0)
                li = g2l[ei[0][mask_e]]; lj = g2l[ei[1][mask_e]]
                local_ei = torch.stack([li, lj], dim=0) if li.numel() > 0 else None

                # Exclusion mask (k-hop)
                excl = self._exclude_mask_hops(local_ei, n, upto=upto, device=device)
                iu = torch.triu(torch.ones((n, n), dtype=torch.bool, device=device), diagonal=1)
                pair_mask = iu & (~excl)
                if not torch.any(pair_mask):
                    continue
                I, J = pair_mask.nonzero(as_tuple=True)

                # Margin (VDW-based, no grad needed)
                Zi, Zj = Z_all[idx][I].clamp_(0, 118), Z_all[idx][J].clamp_(0, 118)
                margin = torch.clamp((vdw[Zi] + vdw[Zj]) * 0.85 - 0.10, min=margin_floor)

            # Distance computation WITH gradient flow through x0_hat
            d = torch.linalg.norm(x0_hat[idx[I]] - x0_hat[idx[J]], dim=-1)
            rep = (F.relu(margin - d) ** 2).mean()
            total = total + rep
            count = count + 1.0

        return (total / torch.clamp(count, min=1.0))

    @staticmethod
    def _exclude_mask_hops(local_edge_index: Optional[torch.Tensor], n: int, upto: int = 3, device='cpu'):
        adj = torch.zeros((n, n), dtype=torch.bool, device=device)
        if local_edge_index is not None and local_edge_index.numel() > 0:
            i, j = local_edge_index[0], local_edge_index[1]
            adj[i, j] = True; adj[j, i] = True
        excl = adj.clone()
        float_adj = adj.float()
        A2 = None
        if upto >= 2:
            A2 = (float_adj @ float_adj) > 0
            A2.fill_diagonal_(False)
            excl |= A2
        if upto >= 3:
            if A2 is None:
                A2 = (float_adj @ float_adj) > 0
                A2.fill_diagonal_(False)
            A3 = (A2.float() @ float_adj) > 0
            A3.fill_diagonal_(False)
            excl |= A3
        iu = torch.triu(torch.ones((n, n), dtype=torch.bool, device=device), diagonal=1)
        return iu & excl

    # -------------- Samplers --------------

    @torch.no_grad()
    def DDPM_Sampling_Heun_UFF_vina_wo_scheduling(
        self,
        query_batch: Batch,
        reference_batch: Batch,
        *,
        cfg_scale: float = 1.0,
        use_self_condition: bool = True,
        self_condition_use_steered_x0: bool = False,
        self_condition_scale: float = 1.0,
        # ---- UFF(PyTorch) 옵션 ----
        query_mols=None,                      # RDKit Mol 리스트
        pocket_mols=None,                     # RDKit Mol 리스트
        uff_guidance_scale: float = 0.0,      # 0 → UFF 비활성
        uff_inner_steps: int = 8,
        uff_inner_step_momentum: float = 0.0,
        uff_update_mode: str = "legacy",
        uff_scope: str = "complex",
        uff_armijo_trust_radius: float = 0.02,
        uff_armijo_shrink: float = 0.5,
        uff_armijo_c1: float = 1e-4,
        uff_armijo_max_trials: int = 16,
        uff_armijo_trace: bool = False,
        uff_clamp: float = 1.0,
        uff_start_ratio: float = 0.0,         # (t/(T-1)) < ratio 이면 UFF/Vina skip
        snr_gate_gamma: float = 1.0,          # gate(t) = (1 - σ_t)^γ
        x0_fuse_corrector_weight: float = 0.5,# x0_fused = (1-w)*x0_pred + w*x0_corr
        # ---- Temperature 옵션 ----
        noise_temperature: float = 0.3,       # posterior 노이즈 온도
        # ---- UFF 동적 nonbonded 파라미터 ----
        uff_vdw_multiplier: float = 10.0,
        debug_log: bool = False,
        # ---- VinaSF 옵션 ----
        vina_guidance_scale: float = 0.0,     # 0 → Vina 비활성
        vina_inner_steps: int = 1,
        vina_clamp: float = 1.0,
        vina_perm_qb2rd=None,                 # (Nq,) permutation
        vina_update_mode: str = "cartesian",  # isolated geometry pilot; default path unchanged
        # ---- Shape/Color Gaussian-overlap Tanimoto 옵션 ----
        shape_tani_guidance_scale: float = 0.0,
        color_tani_guidance_scale: float = 0.0,
        shape_tani_inner_steps: int = 1,
        color_tani_inner_steps: int = 1,
        tani_clamp: float = 1.0,
        tani_sigma_scale: float = 1.0,
        # ---- [수정13] Harmonic Prior ----
        use_harmonic_prior: bool = True,
        harmonic_spring_k: float = 10.0,
        harmonic_langevin_steps: int = 50,
        # ---- [수정14-3] Selective Corrector ----
        corrector_interval: int = 1,          # 1=매 step, 2=격 step, 0=비활성
        transition_mode: str = "ddpm",        # ddpm | vpsde
        return_debug_trajectory: bool = False,
        debug_traj_graph_index: int = 0,
        # ---- Batch-level diversity repulsion ----
        batch_repulsion_scale: float = 0.0,
        batch_repulsion_inner_steps: int = 1,
        batch_repulsion_clamp: float = 1.0,
        batch_repulsion_bandwidth: float = 0.0,  # 0 -> median heuristic
        # ---- Per-sample rigid perturbation on initial x_T ----
        init_rigid_rotate: bool = False,
        init_rigid_trans_std: float = 0.0,
        guidance_order: str = "vina_tani_uff",
        # Optional S1 search extensions. The default retains the original path.
        steering_strategy: str = "sequential",
        guidance_progress_start: float = 0.0,
        guidance_progress_end: float = 1.0,
        guidance_ramp: bool = False,
        # ---- Warm-start (SDEdit-style) ----
        x_init: torch.Tensor = None,   # [num_nodes, 3] or None
        t_start: int = -1,              # -1 -> start from T-1 (default)
    ):
        """
        Fixed DDPM/Heun sampler + Vina/ShapeColor/UFF Steering.
        
        Flow:
        1. Predictor: x_t -> x0_pred (via model prediction target)
        2. Euler Step: x0_pred -> x_{t-1}_euler
        3. Corrector(Heun only): x_{t-1}_euler -> x0_corr
        4. Fusion: x0_fused = Mix(x0_pred, x0_corr)
        5. Physics Guidance: x0_fused -> Optimize via Vina/ShapeColor/UFF -> x0_star
        6. Final Transition:
           - ddpm: Compute μ(x_t, x0_star) -> x_{t-1}
           - vpsde: Reverse VP SDE Euler-Maruyama step using score(x_t | x0_star)

        Self-conditioning:
        - 기본: x0_pred를 self-condition으로 사용
        - self_condition_use_steered_x0=True: guidance가 적용된 x0_star를 다음 스텝 self-condition으로 사용
        """

        device = self.betas.device
        uff_scope = str(uff_scope).lower()
        if uff_scope not in {"complex", "ligand"}:
            raise ValueError("uff_scope must be 'complex' or 'ligand'")
        uff_update_mode = str(uff_update_mode).lower()
        if uff_update_mode not in {"armijo", "legacy"}:
            raise ValueError("uff_update_mode must be 'armijo' or 'legacy'")
        if uff_update_mode == "armijo" and float(uff_inner_step_momentum) != 0.0:
            raise ValueError("Armijo UFF requires zero momentum; use legacy for the historical update")
        self._last_uff_optimizer_trace = []
        vina_update_mode = str(vina_update_mode).lower().strip()
        if vina_update_mode not in {"cartesian", "se3_torsion"}:
            raise ValueError("vina_update_mode must be cartesian or se3_torsion")
        self._last_vina_optimizer_trace = []
        self._last_vina_torsion_plan = None
        qb = query_batch.to(device)
        rb = reference_batch.to(device)
        T = self.num_timesteps

        steering_strategy = str(steering_strategy).lower().strip()
        if steering_strategy not in {"sequential", "interleaved", "joint", "pcgrad", "norm_balanced", "post_only"}:
            raise ValueError("Unknown steering_strategy: " + steering_strategy)
        progress_start = float(guidance_progress_start)
        progress_end = float(guidance_progress_end)
        if not (math.isfinite(progress_start) and math.isfinite(progress_end)
                and 0.0 <= progress_start < progress_end <= 1.0):
            raise ValueError("Guidance progress must satisfy 0 <= start < end <= 1")
        advanced_guidance = (steering_strategy != "sequential" or progress_start != 0.0
                             or progress_end != 1.0 or bool(guidance_ramp))
        if uff_update_mode == "armijo" and advanced_guidance and uff_guidance_scale > 0.0:
            raise ValueError("Armijo pilot supports default sequential guidance only")
        if advanced_guidance and (shape_tani_guidance_scale > 0.0 or color_tani_guidance_scale > 0.0):
            raise ValueError("Advanced steering supports VinaSF/UFF only; Tanimoto requires the default sequential path")
        if vina_update_mode == "se3_torsion":
            if advanced_guidance or guidance_order != "vina_tani_uff":
                raise ValueError("SE3/torsion Vina pilot requires default sequential Vina-before-UFF")
            if shape_tani_guidance_scale > 0.0 or color_tani_guidance_scale > 0.0:
                raise ValueError("SE3/torsion Vina pilot excludes Tanimoto experts")

        if transition_mode not in ("ddpm", "vpsde"):
            raise ValueError(f"Unknown transition_mode: {transition_mode}")

        if qb.num_nodes == 0:
            return (torch.zeros((0, 3), device=device), None)

        # ---------- 공통: query 노드 인덱스 ----------
        B = qb.num_graphs
        q_counts = qb.ptr[1:] - qb.ptr[:-1]
        if q_counts.numel() == 0:
            return (torch.zeros((0, 3), device=device), None)
        Nq = int(q_counts[0].item())
        if not torch.all(q_counts == Nq):
            raise ValueError("현재 구현은 모든 query 그래프에 동일한 Nq를 가정합니다.")
        num_query_total = int(qb.num_nodes)

        # ---------- [수정14-1,14-2] Prepare inference cache ----------
        self._prepare_inference_cache(qb, rb)

        # ---------- UFFTorch 세팅 ----------
        use_uff = (
            uff_guidance_scale > 0.0
            and (query_mols is not None)
            and (uff_scope == "ligand" or pocket_mols is not None)
        )

        if use_uff:
            assert len(query_mols) == qb.num_graphs

            q_inputs = build_uff_inputs(
                query_mols,
                device=device,
                dtype=torch.float32,
                vdw_distance_multiplier=uff_vdw_multiplier,
                ignore_interfragment_interactions=False,
            )

            if uff_scope == "ligand":
                # Do not inspect, type, or evaluate receptor atoms in this scope.
                uff_model = UFFTorch(q_inputs).to(device).eval()
                pocket_coords_fixed = q_inputs.coordinates.new_empty((B, 0, 3))
            else:
                assert len(pocket_mols) == qb.num_graphs
                p_inputs = build_uff_inputs(
                    pocket_mols,
                    device=device,
                    dtype=torch.float32,
                    vdw_distance_multiplier=uff_vdw_multiplier,
                    ignore_interfragment_interactions=False,
                )

                qp_inputs = merge_uff_inputs(
                    q_inputs,
                    p_inputs,
                    ignore_interfragment_interactions=False,
                    vdw_distance_multiplier=float(uff_vdw_multiplier),
                )

                uff_model = UFFTorch(qp_inputs).to(device).eval()

                # The complex scope retains the original preparation/math.
                pocket_coords_fixed = (
                    p_inputs.batch_coordinates
                    if p_inputs.batch_coordinates is not None
                    else p_inputs.coordinates.unsqueeze(0)
                ).detach()  # [B,Np,3]
            uff_model._vdw_distance_multiplier = float(uff_vdw_multiplier)
        else:
            uff_model = None
            pocket_coords_fixed = None

        # ---------- VinaSF 세팅 ----------
        use_vina = (vina_guidance_scale > 0.0)
        if use_vina:
            vina_model = VinaSFTorch.from_rdkit(pocket_mols[0], query_mols[0]).to(device).eval()
            if vina_perm_qb2rd is not None:
                vina_perm_qb2rd = vina_perm_qb2rd.to(device)
            if vina_update_mode == "se3_torsion":
                from uff_torch.se3_torsion_vina import build_torsion_plan, topology_signature, se3_torsion_vina_update
                if len(query_mols) != B or any(mol.GetNumAtoms() != Nq for mol in query_mols):
                    raise ValueError("SE3/torsion Vina requires the same query topology/atom count in every candidate")
                vina_torsion_plan = build_torsion_plan(query_mols[0])
                if any(topology_signature(mol) != vina_torsion_plan['topology'] for mol in query_mols[1:]):
                    raise ValueError("SE3/torsion Vina requires identical RDKit atom ordering/topology across candidates")
                if vina_perm_qb2rd is not None and not torch.equal(
                        vina_perm_qb2rd.sort().values, torch.arange(Nq, device=device)):
                    raise ValueError("vina_perm_qb2rd must be a bijection of query atom indices")
                self._last_vina_torsion_plan = vina_torsion_plan
        else:
            vina_model = None

        # ---------- Shape/Color Tanimoto 세팅 ----------
        use_shape_tani = (shape_tani_guidance_scale > 0.0)
        use_color_tani = (color_tani_guidance_scale > 0.0)
        use_tanimoto = use_shape_tani or use_color_tani
        guidance_order = str(guidance_order).lower().strip()
        if guidance_order not in {"vina_tani_uff", "uff_vina"}:
            raise ValueError("guidance_order must be 'vina_tani_uff' or 'uff_vina'")
        if use_tanimoto:
            r_counts = rb.ptr[1:] - rb.ptr[:-1]
            if r_counts.numel() == 0:
                use_tanimoto = False
                ref_coords_fixed = None
                ref_atomic_numbers = None
                query_atomic_numbers = None
            else:
                Nr = int(r_counts[0].item())
                if not torch.all(r_counts == Nr):
                    raise ValueError("모든 reference 그래프에 동일한 Nr를 가정합니다.")
                ref_coords_fixed = rb.pos.reshape(B, Nr, 3).contiguous().detach()
                ref_atomic_numbers = rb.atom_type.reshape(B, Nr).long().contiguous()
                query_atomic_numbers = qb.atom_type.reshape(B, Nq).long().contiguous()
        else:
            ref_coords_fixed = None
            ref_atomic_numbers = None
            query_atomic_numbers = None

        # ---------- [수정13] x_T 초기화 (Harmonic Prior) ----------
        warm_start = (x_init is not None) and (t_start is not None) and (int(t_start) >= 0) and (int(t_start) < T)
        if warm_start:
            x_init_dev = x_init.to(device=device, dtype=torch.float32)
            if x_init_dev.shape != (qb.num_nodes, 3):
                raise ValueError(
                    f"x_init shape {tuple(x_init_dev.shape)} does not match "
                    f"query_batch.num_nodes={qb.num_nodes}"
                )
            ts = int(t_start)
            abar_ts = self.sqrt_alphas_cumprod[ts]
            sig_ts = self.sqrt_one_minus_alphas_cumprod[ts]
            x_t = abar_ts * x_init_dev + sig_ts * torch.randn_like(x_init_dev)
            _t_loop_start = ts
        elif use_harmonic_prior and hasattr(qb, 'edge_index') and qb.edge_index is not None and qb.edge_index.numel() > 0:
            prior = HarmonicPrior(
                spring_constant=harmonic_spring_k,
                langevin_steps=harmonic_langevin_steps,
            )
            x_t = prior.sample(
                num_nodes=qb.num_nodes,
                edge_index=qb.edge_index,
                edge_type=qb.edge_type,
                atom_type=qb.atom_type,
                batch=qb.batch,
                device=device,
            )
            x_t = self.sqrt_alphas_cumprod[-1] * x_t + self.sqrt_one_minus_alphas_cumprod[-1] * torch.randn_like(x_t)
            _t_loop_start = T - 1
        else:
            x_t = torch.randn((qb.num_nodes, 3), device=device, dtype=torch.float32)
            _t_loop_start = T - 1

        # ---- [new] Per-sample rigid perturbation on initial x_T ----
        # Applies a random SO(3) rotation around each sample's centre-of-mass
        # and/or a Gaussian centre-of-mass translation, once at t=T.
        # Skipped when warm-starting, to preserve the warm pose structure.
        if (bool(init_rigid_rotate) or float(init_rigid_trans_std) > 0.0) and B >= 1 and (not warm_start):
            x_t_bnq = x_t.view(B, Nq, 3)
            coms = x_t_bnq.mean(dim=1, keepdim=True)          # (B, 1, 3)
            x_centered = x_t_bnq - coms                         # (B, Nq, 3)
            if bool(init_rigid_rotate):
                # Uniform random SO(3) via normalized Gaussian quaternion.
                q = torch.randn(B, 4, device=device, dtype=x_t.dtype)
                q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                qw, qx, qy, qz = q.unbind(-1)
                r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
                r01 = 2.0 * (qx * qy - qw * qz)
                r02 = 2.0 * (qx * qz + qw * qy)
                r10 = 2.0 * (qx * qy + qw * qz)
                r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
                r12 = 2.0 * (qy * qz - qw * qx)
                r20 = 2.0 * (qx * qz - qw * qy)
                r21 = 2.0 * (qy * qz + qw * qx)
                r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
                R = torch.stack(
                    [
                        torch.stack([r00, r01, r02], dim=-1),
                        torch.stack([r10, r11, r12], dim=-1),
                        torch.stack([r20, r21, r22], dim=-1),
                    ],
                    dim=-2,
                )  # (B, 3, 3)
                x_centered = torch.bmm(x_centered, R.transpose(-1, -2))
            x_perturbed = x_centered + coms
            if float(init_rigid_trans_std) > 0.0:
                trans = torch.randn(B, 1, 3, device=device, dtype=x_t.dtype) * float(init_rigid_trans_std)
                x_perturbed = x_perturbed + trans
            x_t = x_perturbed.reshape(-1, 3).contiguous()

        # Align inference with train-time self-conditioning distribution:
        # first step uses no self-cond (None), then bootstrap from x0_pred.
        x0_self_cond = None
        t_graph = torch.empty((B,), device=device, dtype=torch.long)
        t_graph2 = torch.empty((B,), device=device, dtype=torch.long)
        trajectory_steps = [] if return_debug_trajectory else None

        if return_debug_trajectory:
            if debug_traj_graph_index < 0 or debug_traj_graph_index >= B:
                raise ValueError(
                    f"debug_traj_graph_index must satisfy 0 <= idx < {B}, "
                    f"but got {debug_traj_graph_index}"
                )
            traj_q_start = debug_traj_graph_index * Nq
            traj_q_end = traj_q_start + Nq
        else:
            traj_q_start = 0
            traj_q_end = 0

        # [수정14-6] Pre-allocate cur_q once, reuse by updating pos only
        cur_q = copy.copy(qb)
        # Transfer schedule scalars once, instead of synchronizing CUDA at
        # every reverse step. Preserve the original float32 multiplication and
        # Python sqrt used for posterior noise.
        sigma_values = self.sqrt_one_minus_alphas_cumprod.detach().cpu().tolist()
        noise_variance = self.posterior_variance
        if noise_temperature != 1.0:
            noise_variance = (noise_temperature ** 2) * noise_variance
        variance_values = noise_variance.detach().cpu().tolist()

        # Counts refer to batched force evaluations, not individual poses or
        # denoiser forwards. A force call evaluates every candidate in parallel.
        steering_metadata = dict(
            strategy=steering_strategy, progress_start=progress_start,
            progress_end=progress_end, ramp=bool(guidance_ramp),
            progress_definition="(initial_reverse_t - t) / max(1, initial_reverse_t)",
            window_inclusive=True, initial_reverse_t=int(_t_loop_start),
            requested_vina_inner_steps=int(vina_inner_steps),
            requested_uff_inner_steps=int(uff_inner_steps),
            vina_gradient_evaluations=0, uff_gradient_evaluations=0,
            uff_candidate_refreshes=0, active_reverse_steps=[], per_step=[],
            force_clamp="each expert elementwise; projected Vina uniformly bounded per pose; normalized forces re-clamped",
            pcgrad_rule="project conflicting Vina force orthogonal to UFF per pose, uniformly bound Vina, preserve UFF",
            norm_balanced_rule="per-pose expert RMS normalization then original elementwise clamp",
        )
        self._last_steering_metadata = steering_metadata

        def extended_steering(coordinates, multiplier):
            """Explicit expert budgets, reusing the original force definitions.

            Interleaved V4/U8 is four V1->U2 blocks. Joint variants perform
            min(V,U) simultaneous updates from common coordinates, followed by
            the remaining single-expert updates. No force evaluation is reused
            after a coordinate update. UFF candidates refresh immediately before
            the first UFF force call, once per active reverse step as before.
            """
            v_steps = max(1, int(vina_inner_steps)) if use_vina else 0
            u_steps = max(1, int(uff_inner_steps)) if use_uff else 0
            state = {"uff_refreshed": False, "velocity": None}
            momentum = float(uff_inner_step_momentum)

            def vina_force(coords):
                coords_req = coords.clone()
                coords_in = coords_req[:, vina_perm_qb2rd, :] if vina_perm_qb2rd is not None else coords_req
                with torch.enable_grad():
                    _, grad = vina_model.score_and_gradient(coords_in)
                if not isinstance(grad, torch.Tensor):
                    grad = torch.as_tensor(grad, device=device, dtype=coords_in.dtype)
                if grad.ndim == 2:
                    grad = grad.unsqueeze(0)
                if vina_perm_qb2rd is not None:
                    grad_query = torch.zeros_like(coords_req)
                    grad_query[:, vina_perm_qb2rd, :] = grad
                else:
                    grad_query = grad
                steering_metadata["vina_gradient_evaluations"] += 1
                return (-grad_query).detach().clamp_(-vina_clamp, vina_clamp)

            def uff_force(coords):
                if not state["uff_refreshed"]:
                    with torch.no_grad():
                        uff_model._refresh_nonbond_candidates(torch.cat([coords, pocket_coords_fixed], dim=1))
                    state["uff_refreshed"] = True
                    steering_metadata["uff_candidate_refreshes"] += 1
                with torch.enable_grad():
                    coords_req = coords.clone().detach().requires_grad_(True)
                    energy = uff_model(torch.cat([coords_req, pocket_coords_fixed], dim=1))
                    gradient, = torch.autograd.grad(energy.sum(), coords_req)
                steering_metadata["uff_gradient_evaluations"] += 1
                return (-gradient).detach().clamp_(-uff_clamp, uff_clamp)

            def uff_update(force):
                if momentum > 0.0:
                    if state["velocity"] is None:
                        state["velocity"] = torch.zeros_like(force)
                    state["velocity"] = momentum * state["velocity"] + force
                    return state["velocity"]
                return force

            v_scale = float(vina_guidance_scale) * multiplier
            u_scale = float(uff_guidance_scale) * multiplier

            def do_vina(coords, count):
                for _ in range(count):
                    coords = (coords + v_scale * vina_force(coords)).detach()
                return coords

            def do_uff(coords, count):
                for _ in range(count):
                    coords = (coords + u_scale * uff_update(uff_force(coords))).detach()
                return coords

            coords = coordinates.reshape(B, Nq, 3).contiguous().detach()
            strategy = "sequential" if steering_strategy == "post_only" else steering_strategy
            if strategy == "sequential":
                if guidance_order == "uff_vina":
                    coords = do_vina(do_uff(coords, u_steps), v_steps)
                else:
                    coords = do_uff(do_vina(coords, v_steps), u_steps)
            elif strategy == "interleaved":
                if v_steps == 0:
                    coords = do_uff(coords, u_steps)
                else:
                    for index in range(v_steps):
                        u_count = ((index + 1) * u_steps // v_steps) - (index * u_steps // v_steps)
                        if guidance_order == "uff_vina":
                            coords = do_vina(do_uff(coords, u_count), 1)
                        else:
                            coords = do_uff(do_vina(coords, 1), u_count)
            else:
                simultaneous = min(v_steps, u_steps)
                for _ in range(simultaneous):
                    force_v, force_u = vina_force(coords), uff_force(coords)
                    if strategy == "pcgrad":
                        dot = (force_v * force_u).sum(dim=(1, 2), keepdim=True)
                        norm_u = force_u.square().sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
                        conflicting = torch.minimum(dot, torch.zeros_like(dot)) / norm_u
                        force_v = force_v - conflicting * force_u
                        # Uniform bounding preserves the projected direction;
                        # componentwise clipping could reintroduce conflict.
                        largest_v = force_v.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
                        force_v = force_v * (float(vina_clamp) / largest_v).clamp_max(1.0)
                    elif strategy == "norm_balanced":
                        rms_v = force_v.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
                        rms_u = force_u.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
                        force_v = (force_v / rms_v).clamp(-vina_clamp, vina_clamp)
                        force_u = (force_u / rms_u).clamp(-uff_clamp, uff_clamp)
                    coords = (coords + v_scale * force_v + u_scale * uff_update(force_u)).detach()
                coords = do_vina(coords, v_steps - simultaneous)
                coords = do_uff(coords, u_steps - simultaneous)
            return coords.reshape(B * Nq, 3)

        # ---------- 메인 역과정 루프 ----------
        for t in reversed(range(_t_loop_start + 1)):
            t_graph.fill_(t)
            x0_self_cond_in = None if x0_self_cond is None else x0_self_cond.detach()
            uff_energy_step = None

            # 1) Predictor: x_t -> prediction -> x0_pred
            cur_q.pos = x_t

            if cfg_scale == 1.0:
                pred_hat_merged = self(
                    cur_q,
                    rb,
                    t_graph,
                    condition=True,
                    x_self_cond=x0_self_cond,
                    return_sc_debug=(trajectory_steps is not None),
                    debug_sc_graph_index=debug_traj_graph_index,
                    self_condition_scale=self_condition_scale,
                )
            else:
                stage1_cache = {} if not self.training else None
                pred_u = self(
                    cur_q,
                    rb,
                    t_graph,
                    condition=False,
                    x_self_cond=x0_self_cond,
                    return_sc_debug=False,
                    self_condition_scale=self_condition_scale,
                    _stage1_cache=stage1_cache,
                )
                pred_c = self(
                    cur_q,
                    rb,
                    t_graph,
                    condition=True,
                    x_self_cond=x0_self_cond,
                    return_sc_debug=(trajectory_steps is not None),
                    debug_sc_graph_index=debug_traj_graph_index,
                    self_condition_scale=self_condition_scale,
                    _stage1_cache=stage1_cache,
                )
                pred_hat_merged = pred_u + cfg_scale * (pred_c - pred_u)

            pred_hat = pred_hat_merged[:num_query_total]

            abar_t = self.sqrt_alphas_cumprod[t]
            sig_t  = self.sqrt_one_minus_alphas_cumprod[t]

            x0_pred = self._prediction_to_x0(
                x_t=x_t,
                prediction=pred_hat,
                abar=abar_t,
                sig=sig_t,
            )
            if use_self_condition:
                x0_self_cond = x0_pred.detach()

            # 2) Tentative Euler Step for Corrector: x0_pred -> x_{t-1}^{euler}
            c1_t = self.posterior_mean_coef1[t]
            c2_t = self.posterior_mean_coef2[t]
            x_tm1_euler = c1_t * x0_pred + c2_t * x_t

            # 3) [수정14-3] Selective Corrector
            x0_corr = None
            use_corrector = (t > 0) and (corrector_interval > 0) and (t % corrector_interval == 0)
            if use_corrector:
                t_graph2.fill_(t - 1)
                cur_q.pos = x_tm1_euler  # [수정14-6] reuse cur_q

                if cfg_scale == 1.0:
                    pred_hat2_merged = self(
                        cur_q,
                        rb,
                        t_graph2,
                        condition=True,
                        x_self_cond=x0_self_cond,
                        self_condition_scale=self_condition_scale,
                    )
                else:
                    stage1_cache = {} if not self.training else None
                    pred_u2 = self(
                        cur_q,
                        rb,
                        t_graph2,
                        condition=False,
                        x_self_cond=x0_self_cond,
                        self_condition_scale=self_condition_scale,
                        _stage1_cache=stage1_cache,
                    )
                    pred_c2 = self(
                        cur_q,
                        rb,
                        t_graph2,
                        condition=True,
                        x_self_cond=x0_self_cond,
                        self_condition_scale=self_condition_scale,
                        _stage1_cache=stage1_cache,
                    )
                    pred_hat2_merged = pred_u2 + cfg_scale * (pred_c2 - pred_u2)

                pred_hat2 = pred_hat2_merged[:num_query_total]

                abar_t1 = self.sqrt_alphas_cumprod[t - 1]
                sig_t1  = self.sqrt_one_minus_alphas_cumprod[t - 1]

                x0_corr = self._prediction_to_x0(
                    x_t=x_tm1_euler,
                    prediction=pred_hat2,
                    abar=abar_t1,
                    sig=sig_t1,
                )

            # 4) [수정10] Adaptive Fusion: x0_fused
            if x0_corr is not None:
                # 높은 t → corrector 더 신뢰, 낮은 t → predictor 더 신뢰
                t_ratio = t / max(1, T - 1)
                w = float(x0_fuse_corrector_weight) * (0.5 + 0.5 * t_ratio)
                x0_fused = (1.0 - w) * x0_pred + w * x0_corr
            else:
                x0_fused = x0_pred

            # 5) Physics Guidance (Steering on x0_fused)
            sigma_t = sigma_values[t]
            gate_t = (max(0.0, min(1.0, 1.0 - sigma_t))) ** float(snr_gate_gamma)

            x0_star = x0_fused

            # 5-0) Batch-level diversity repulsion (applied first: repulsion -> vina -> uff)
            if (
                batch_repulsion_scale > 0.0
                and B >= 2
                and (t / max(1, T - 1)) >= uff_start_ratio
                and gate_t > 0.0
            ):
                coords_br = x0_star.reshape(B, Nq, 3).contiguous().detach()
                inner_br = max(1, int(batch_repulsion_inner_steps))
                for _ in range(inner_br):
                    diff = coords_br.unsqueeze(1) - coords_br.unsqueeze(0)  # (B,B,Nq,3)
                    d2 = (diff ** 2).sum(dim=-1).mean(dim=-1)  # (B,B)
                    if batch_repulsion_bandwidth > 0.0:
                        h2 = torch.tensor(
                            float(batch_repulsion_bandwidth) ** 2,
                            device=device,
                            dtype=d2.dtype,
                        )
                    else:
                        mask_off = ~torch.eye(B, device=device, dtype=torch.bool)
                        h2 = d2[mask_off].median().clamp_min(1e-6)
                    w = torch.exp(-d2 / h2)
                    w = w - torch.diag(torch.diag(w))
                    w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-8)  # (B,1)
                    force = (w.unsqueeze(-1).unsqueeze(-1) * diff / h2).sum(dim=1)  # (B,Nq,3)
                    force = force / w_sum.view(B, 1, 1)
                    force = force.clamp_(-batch_repulsion_clamp, batch_repulsion_clamp)
                    coords_br = (
                        coords_br + batch_repulsion_scale * gate_t * force
                    ).detach()
                x0_star = coords_br.reshape(B * Nq, 3)

                if debug_log:
                    print(
                        f"[Rep] t={t} ForceNorm={force.norm(dim=-1).mean():.3f} "
                        f"h={float(h2.sqrt()):.3f}"
                    )

            # Extended controls use reverse-loop progress (0 noisy -> 1 clean).
            # Default sequential/window/ramp values take the untouched legacy
            # physics path below; no extra floating-point operation touches it.
            progress = (_t_loop_start - t) / max(1, _t_loop_start)
            legacy_active = ((t / max(1, T - 1)) >= uff_start_ratio and gate_t > 0.0)
            in_window = progress_start <= progress <= progress_end
            multiplier = (max(0.0, min(1.0, (progress - progress_start) / (progress_end - progress_start)))
                          if bool(guidance_ramp) else 1.0)
            extended_active = (legacy_active and in_window and multiplier > 0.0
                               and (steering_strategy != "post_only" or t == 0))
            before_vina = steering_metadata["vina_gradient_evaluations"]
            before_uff = steering_metadata["uff_gradient_evaluations"]
            if advanced_guidance:
                if extended_active and (use_vina or use_uff):
                    x0_star = extended_steering(x0_star, multiplier)
                    if return_debug_trajectory and use_uff:
                        with torch.no_grad():
                            uff_energy_step = uff_model(torch.cat([
                                x0_star.reshape(B, Nq, 3), pocket_coords_fixed], dim=1)).reshape(-1).detach()
            else:
                # 5-1) Vina Steering
                if (
                    use_vina
                    and guidance_order != "uff_vina"
                    and (t / max(1, T - 1)) >= uff_start_ratio
                    and gate_t > 0.0
                ):
                    coords_q0_v = x0_star.reshape(B, Nq, 3).contiguous().detach()
                    coords_q_v = coords_q0_v.clone()

                    inner_v = max(1, int(vina_inner_steps))
                    # step_v = (float(vina_guidance_scale) * gate_t) / float(inner_v)

                    for vina_inner_iteration in range(inner_v):
                        coords_req = coords_q_v.clone()
                        coords_in = coords_req[:, vina_perm_qb2rd, :] if vina_perm_qb2rd is not None else coords_req
                    
                        with torch.enable_grad():
                            score, grad = vina_model.score_and_gradient(coords_in)

                        if not isinstance(grad, torch.Tensor):
                            grad = torch.as_tensor(grad, device=device, dtype=coords_in.dtype)
                        if grad.ndim == 2: grad = grad.unsqueeze(0)

                        if vina_perm_qb2rd is not None:
                            grad_q_v = torch.zeros_like(coords_req)
                            grad_q_v[:, vina_perm_qb2rd, :] = grad
                        else:
                            grad_q_v = grad

                        if vina_update_mode == "se3_torsion":
                            updated_rdkit, vina_info = se3_torsion_vina_update(
                                coords_in, grad, vina_torsion_plan, float(vina_guidance_scale), trace=True)
                            if vina_perm_qb2rd is not None:
                                coords_q_v = coords_req.clone()
                                coords_q_v[:, vina_perm_qb2rd, :] = updated_rdkit
                            else:
                                coords_q_v = updated_rdkit
                            vina_info.update(reverse_t=int(t), inner_iteration=vina_inner_iteration)
                            self._last_vina_optimizer_trace.append(vina_info)
                            if debug_log:
                                forces_v = (coords_q_v-coords_req)/float(vina_guidance_scale)
                        else:
                            forces_v = (-grad_q_v).detach().clamp_(-vina_clamp, vina_clamp)
                            coords_q_v = (coords_q_v + vina_guidance_scale * forces_v).detach()

                    # Apply Vina result
                    x0_star = coords_q_v.reshape(B * Nq, 3)

                    if debug_log:
                        print(f"[Vina] t={t} ForceNorm={forces_v.norm(dim=-1).mean():.3f}")

                # 5-2) Shape/Color Gaussian-overlap Tanimoto Steering
                if use_tanimoto and (t / max(1, T - 1)) >= uff_start_ratio and gate_t > 0.0:
                    coords_q_sc = x0_star.reshape(B, Nq, 3).contiguous().detach()

                    if use_shape_tani:
                        inner_shape = max(1, int(shape_tani_inner_steps))
                        for _ in range(inner_shape):
                            with torch.enable_grad():
                                coords_req = coords_q_sc.clone().detach().requires_grad_(True)
                                tani_out = gaussian_shape_color_tanimoto(
                                    query_pos=coords_req,
                                    ref_pos=ref_coords_fixed,
                                    query_atomic_numbers=query_atomic_numbers,
                                    ref_atomic_numbers=ref_atomic_numbers,
                                    sigma_scale=float(tani_sigma_scale),
                                )
                                shape_t = tani_out["shape_tanimoto"]
                                grad_shape, = torch.autograd.grad(shape_t.sum(), coords_req)

                            forces_shape = grad_shape.detach().clamp_(-tani_clamp, tani_clamp)
                            coords_q_sc = (coords_q_sc + float(shape_tani_guidance_scale) * forces_shape).detach()

                        if debug_log:
                            print(f"[ShapeTani] t={t} ForceNorm={forces_shape.norm(dim=-1).mean():.3f}")

                    if use_color_tani:
                        inner_color = max(1, int(color_tani_inner_steps))
                        for _ in range(inner_color):
                            with torch.enable_grad():
                                coords_req = coords_q_sc.clone().detach().requires_grad_(True)
                                tani_out = gaussian_shape_color_tanimoto(
                                    query_pos=coords_req,
                                    ref_pos=ref_coords_fixed,
                                    query_atomic_numbers=query_atomic_numbers,
                                    ref_atomic_numbers=ref_atomic_numbers,
                                    sigma_scale=float(tani_sigma_scale),
                                )
                                color_t = tani_out["color_tanimoto"]
                                grad_color, = torch.autograd.grad(color_t.sum(), coords_req)

                            forces_color = grad_color.detach().clamp_(-tani_clamp, tani_clamp)
                            coords_q_sc = (coords_q_sc + float(color_tani_guidance_scale) * forces_color).detach()

                        if debug_log:
                            print(f"[ColorTani] t={t} ForceNorm={forces_color.norm(dim=-1).mean():.3f}")

                    x0_star = coords_q_sc.reshape(B * Nq, 3)

                # 5-3) UFF Steering (마지막 단계)
                if use_uff and (t / max(1, T - 1)) >= uff_start_ratio and gate_t > 0.0:
                    coords_q0 = x0_star.reshape(B, Nq, 3).contiguous().detach()
                    coords_0 = torch.cat([coords_q0, pocket_coords_fixed], dim=1)

                    with torch.no_grad():
                        uff_model._refresh_nonbond_candidates(coords_0)

                    coords_q = coords_q0.clone()
                    inner = max(1, int(uff_inner_steps))
                    momentum = float(uff_inner_step_momentum)
                    uff_velocity = torch.zeros_like(coords_q) if momentum > 0.0 else None

                    if uff_update_mode == "armijo":
                        block = dict(reverse_t=int(t), mode="armijo", scope=uff_scope, iterations=[],
                                     requested_inner_steps=inner, coordinate_dtype=str(coords_q.dtype),
                                     energy_dtype="torch.float64", pocket_fixed=True,
                                     receptor_uff_atoms=int(pocket_coords_fixed.shape[1]),
                                     potential=("direct ligand-internal UFF only; no receptor parameters or interactions"
                                                if uff_scope == "ligand" else
                                                "direct UFF query-internal plus query-pocket; no pocket constant"))
                        for iteration in range(inner):
                            coords_q, info = armijo_uff_update(
                                uff_model, coords_q, pocket_coords_fixed,
                                initial_alpha=float(uff_guidance_scale), force_clip=float(uff_clamp),
                                trust_radius=float(uff_armijo_trust_radius), shrink=float(uff_armijo_shrink),
                                c1=float(uff_armijo_c1), max_trials=int(uff_armijo_max_trials),
                                trace=bool(uff_armijo_trace))
                            info['inner_iteration'] = iteration
                            block['iterations'].append(info)
                        self._last_uff_optimizer_trace.append(block)
                    else:
                        # Preserve the historical floating-point operations exactly.
                        for _ in range(inner):
                            with torch.enable_grad():
                                coords_q_req = coords_q.clone().detach().requires_grad_(True)
                                coords_cat = torch.cat([coords_q_req, pocket_coords_fixed], dim=1)
                                E_b = uff_model(coords_cat)
                                if E_b.ndim == 0: E_b = E_b.unsqueeze(0)
                                grad_q, = torch.autograd.grad(E_b.sum(), coords_q_req)

                            forces_q = (-grad_q).detach().clamp_(-uff_clamp, uff_clamp)
                            if uff_velocity is not None:
                                uff_velocity = momentum * uff_velocity + forces_q
                                step_update = uff_velocity
                            else:
                                step_update = forces_q
                            coords_q = (coords_q + uff_guidance_scale * step_update).detach()

                    # Apply UFF result
                    if return_debug_trajectory:
                        with torch.no_grad():
                            coords_cat_final = torch.cat([coords_q, pocket_coords_fixed], dim=1)
                            uff_energy_step = uff_model(coords_cat_final)
                            if uff_energy_step.ndim == 0:
                                uff_energy_step = uff_energy_step.unsqueeze(0)
                            uff_energy_step = uff_energy_step.reshape(-1).detach()
                    x0_star = coords_q.reshape(B * Nq, 3)

                    if debug_log:
                        if uff_update_mode == "legacy":
                            print(f"[UFF] t={t} ForceNorm={forces_q.norm(dim=-1).mean():.3f}")
                        else:
                            print(f"[UFF Armijo] t={t} accepted={sum(i['accepted'] for i in block['iterations'])}")

                # Optional order ablation: apply UFF before VinaSF.
                if (
                    use_vina
                    and guidance_order == "uff_vina"
                    and (t / max(1, T - 1)) >= uff_start_ratio
                    and gate_t > 0.0
                ):
                    coords_q0_v = x0_star.reshape(B, Nq, 3).contiguous().detach()
                    coords_q_v = coords_q0_v.clone()

                    inner_v = max(1, int(vina_inner_steps))
                    for _ in range(inner_v):
                        coords_req = coords_q_v.clone()
                        coords_in = coords_req[:, vina_perm_qb2rd, :] if vina_perm_qb2rd is not None else coords_req

                        with torch.enable_grad():
                            score, grad = vina_model.score_and_gradient(coords_in)

                        if not isinstance(grad, torch.Tensor):
                            grad = torch.as_tensor(grad, device=device, dtype=coords_in.dtype)
                        if grad.ndim == 2:
                            grad = grad.unsqueeze(0)

                        if vina_perm_qb2rd is not None:
                            grad_q_v = torch.zeros_like(coords_req)
                            grad_q_v[:, vina_perm_qb2rd, :] = grad
                        else:
                            grad_q_v = grad

                        forces_v = (-grad_q_v).detach().clamp_(-vina_clamp, vina_clamp)
                        coords_q_v = (coords_q_v + vina_guidance_scale * forces_v).detach()

                    x0_star = coords_q_v.reshape(B * Nq, 3)

                    if debug_log:
                        print(f"[Vina-after-UFF] t={t} ForceNorm={forces_v.norm(dim=-1).mean():.3f}")

                if legacy_active:
                    if use_vina:
                        steering_metadata["vina_gradient_evaluations"] += max(1, int(vina_inner_steps))
                    if use_uff:
                        steering_metadata["uff_gradient_evaluations"] += max(1, int(uff_inner_steps))
                        steering_metadata["uff_candidate_refreshes"] += 1
            calls_vina = steering_metadata["vina_gradient_evaluations"] - before_vina
            calls_uff = steering_metadata["uff_gradient_evaluations"] - before_uff
            if calls_vina or calls_uff:
                steering_metadata["active_reverse_steps"].append(int(t))
            steering_metadata["per_step"].append(dict(
                t=int(t), progress=progress,
                scale_multiplier=(multiplier if extended_active else 0.0) if advanced_guidance else 1.0,
                vina_gradient_evaluations=calls_vina, uff_gradient_evaluations=calls_uff))

            if use_self_condition and bool(self_condition_use_steered_x0):
                x0_self_cond = x0_star.detach()

            if trajectory_steps is not None:
                sc_debug_step = getattr(self, "_last_sc_debug", None)
                trajectory_steps.append(
                    {
                        "step_index": len(trajectory_steps),
                        "t": int(t),
                        "self_condition_active": bool(x0_self_cond_in is not None),
                        "sc_input_gate": (
                            None if sc_debug_step is None else sc_debug_step.get("sc_input_gate")
                        ),
                        "sc_time_scale": (
                            None if sc_debug_step is None else sc_debug_step.get("sc_time_scale")
                        ),
                        "sc_coord_gate_1": (
                            None if sc_debug_step is None else sc_debug_step.get("sc_coord_gate_1")
                        ),
                        "sc_coord_gate_2": (
                            None if sc_debug_step is None else sc_debug_step.get("sc_coord_gate_2")
                        ),
                        "x_t_in": x_t[traj_q_start:traj_q_end].detach().cpu(),
                        "x0_self_cond_in": (
                            None
                            if x0_self_cond_in is None
                            else x0_self_cond_in[traj_q_start:traj_q_end].detach().cpu()
                        ),
                        "x0_pred": x0_pred[traj_q_start:traj_q_end].detach().cpu(),
                        "x0_corr": (
                            None
                            if x0_corr is None
                            else x0_corr[traj_q_start:traj_q_end].detach().cpu()
                        ),
                        "x0_fused": x0_fused[traj_q_start:traj_q_end].detach().cpu(),
                        "x0_star": x0_star[traj_q_start:traj_q_end].detach().cpu(),
                        "uff_energy": (
                            None
                            if uff_energy_step is None
                            else float(uff_energy_step[debug_traj_graph_index].cpu().item())
                        ),
                    }
                )

            # 6) Final Transition
            if transition_mode == "vpsde":
                if t > 0:
                    sde_stats = self.vpsde(t_graph, dtype=x_t.dtype, device=device)
                    beta_nodes = sde_stats["beta"][qb.batch].unsqueeze(-1)
                    score_hat = self._x0_to_score(
                        x_t=x_t,
                        x0=x0_star,
                        abar=abar_t,
                        sig=sig_t,
                    )
                    drift = (-0.5 * beta_nodes * x_t) - (beta_nodes * score_hat)
                    dt = -1.0 / float(max(1, T))
                    x_mean = x_t + drift * dt
                    diffusion = beta_nodes.clamp_min(1e-12).sqrt()
                    noise_scale = diffusion * math.sqrt(-dt)
                    if noise_temperature != 1.0:
                        noise_scale = noise_scale * float(noise_temperature)

                    noise = torch.randn_like(x_t)
                    x_t = x_mean + noise_scale * noise
                else:
                    x_t = x0_star
            else:
                # [수정됨] Final Transition: Compute μ_t using x0_star
                # 이전 코드의 잘못된 평균화 로직(t -> t-1, t-1 -> t-2 혼용)을 삭제함.
                # 대신 물리적으로 보정된 x0_star를 이용해 DDPM Posterior Mean을 계산.
                # μ_t = c1_t * x0_recon + c2_t * x_t
                x_mean = c1_t * x0_star + c2_t * x_t

                # 7) Noise Addition (Langevin Dynamics / Standard DDPM sampling)
                if t > 0:
                    var_t = max(variance_values[t], 1e-20)

                    noise = torch.randn_like(x_t)
                    x_t = x_mean + math.sqrt(var_t) * noise
                else:
                    x_t = x_mean

        # [수정14-1,14-2] Clear inference cache
        self._clear_inference_cache()

        debug_info = None
        if trajectory_steps is not None:
            debug_info = {
                "trajectory_steps": trajectory_steps,
                "debug_traj_graph_index": int(debug_traj_graph_index),
            }

        return (x_t, debug_info)

    @torch.no_grad()
    def DDPM_Sampling_Heun_UFF_vina_shape_color_wo_scheduling(
        self,
        query_batch: Batch,
        reference_batch: Batch,
        *,
        cfg_scale: float = 1.0,
        use_self_condition: bool = True,
        self_condition_use_steered_x0: bool = False,
        self_condition_scale: float = 1.0,
        query_mols=None,
        pocket_mols=None,
        uff_guidance_scale: float = 0.0,
        uff_inner_steps: int = 8,
        uff_update_mode: str = "legacy",
        uff_scope: str = "complex",
        uff_armijo_trust_radius: float = 0.02,
        uff_armijo_shrink: float = 0.5,
        uff_armijo_c1: float = 1e-4,
        uff_armijo_max_trials: int = 16,
        uff_armijo_trace: bool = False,
        uff_clamp: float = 1.0,
        uff_start_ratio: float = 0.0,
        snr_gate_gamma: float = 1.0,
        x0_fuse_corrector_weight: float = 0.5,
        noise_temperature: float = 0.3,
        uff_vdw_multiplier: float = 10.0,
        debug_log: bool = False,
        vina_guidance_scale: float = 0.0,
        vina_inner_steps: int = 1,
        vina_clamp: float = 1.0,
        vina_perm_qb2rd=None,
        vina_update_mode: str = "cartesian",
        shape_tani_guidance_scale: float = 0.0,
        color_tani_guidance_scale: float = 0.0,
        shape_tani_inner_steps: int = 1,
        color_tani_inner_steps: int = 1,
        tani_clamp: float = 1.0,
        tani_sigma_scale: float = 1.0,
        use_harmonic_prior: bool = True,
        harmonic_spring_k: float = 10.0,
        harmonic_langevin_steps: int = 50,
        corrector_interval: int = 1,
    ):
        """Shape/Color steering을 포함한 샘플링 엔트리포인트 (UFF는 마지막에 적용)."""
        return self.DDPM_Sampling_Heun_UFF_vina_wo_scheduling(
            query_batch=query_batch,
            reference_batch=reference_batch,
            cfg_scale=cfg_scale,
            use_self_condition=use_self_condition,
            self_condition_use_steered_x0=self_condition_use_steered_x0,
            self_condition_scale=self_condition_scale,
            query_mols=query_mols,
            pocket_mols=pocket_mols,
            uff_guidance_scale=uff_guidance_scale,
            uff_inner_steps=uff_inner_steps,
            uff_update_mode=uff_update_mode,
            uff_scope=uff_scope,
            uff_armijo_trust_radius=uff_armijo_trust_radius,
            uff_armijo_shrink=uff_armijo_shrink,
            uff_armijo_c1=uff_armijo_c1,
            uff_armijo_max_trials=uff_armijo_max_trials,
            uff_armijo_trace=uff_armijo_trace,
            uff_clamp=uff_clamp,
            uff_start_ratio=uff_start_ratio,
            snr_gate_gamma=snr_gate_gamma,
            x0_fuse_corrector_weight=x0_fuse_corrector_weight,
            noise_temperature=noise_temperature,
            uff_vdw_multiplier=uff_vdw_multiplier,
            debug_log=debug_log,
            vina_guidance_scale=vina_guidance_scale,
            vina_inner_steps=vina_inner_steps,
            vina_clamp=vina_clamp,
            vina_perm_qb2rd=vina_perm_qb2rd,
            vina_update_mode=vina_update_mode,
            shape_tani_guidance_scale=shape_tani_guidance_scale,
            color_tani_guidance_scale=color_tani_guidance_scale,
            shape_tani_inner_steps=shape_tani_inner_steps,
            color_tani_inner_steps=color_tani_inner_steps,
            tani_clamp=tani_clamp,
            tani_sigma_scale=tani_sigma_scale,
            use_harmonic_prior=use_harmonic_prior,
            harmonic_spring_k=harmonic_spring_k,
            harmonic_langevin_steps=harmonic_langevin_steps,
            corrector_interval=corrector_interval,
        )
