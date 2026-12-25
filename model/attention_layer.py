import math
import sys
import typing
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import HeteroConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.typing import (
    Adj,
    NoneType,
    OptTensor,
    PairTensor,
    SparseTensor,
)
from torch_geometric.utils import softmax, scatter

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload

from model.sub_layers import RMSNorm, SwiGLU


class MultiheadSelfAttention_for_OP_withRoPE(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1,
                 use_rope: bool = True, rope_base: float = 10000.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.use_rope = use_rope

        # RoPE is defined on the per-head dimension (d_k)
        if self.use_rope:
            assert self.d_k % 2 == 0, "For RoPE, d_k must be even"
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_k, 2).float() / self.d_k))
            # [d_k/2]
            self.register_buffer("inv_freq", inv_freq)

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def _apply_rope(self, Q, K):
        BJ, h, O, d_k = Q.shape
        device = Q.device

        # [O]
        pos = torch.arange(O, device=device, dtype=torch.float32)

        # freqs: [O, d_k/2]
        freqs = torch.einsum("i,j->ij", pos, self.inv_freq)

        # cos, sin: broadcast to [1,1,O,d_k/2]
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]

        # split Q, K into even / odd dimensions
        q1 = Q[..., 0::2]   # [BJ,h,O,d_k/2]
        q2 = Q[..., 1::2]
        k1 = K[..., 0::2]
        k2 = K[..., 1::2]

        # rotation: (x1, x2) -> (x1 cos - x2 sin, x2 cos + x1 sin)
        q_rot_1 = q1 * cos - q2 * sin
        q_rot_2 = q2 * cos + q1 * sin
        k_rot_1 = k1 * cos - k2 * sin
        k_rot_2 = k2 * cos + k1 * sin

        Q_rot = torch.stack([q_rot_1, q_rot_2], dim=-1).reshape(BJ, h, O, d_k)
        K_rot = torch.stack([k_rot_1, k_rot_2], dim=-1).reshape(BJ, h, O, d_k)
        return Q_rot, K_rot

    def forward(self, op_feature: torch.Tensor, deleted_op_nodes: torch.Tensor) -> torch.Tensor:
        B, J, O, d = op_feature.shape
        assert d == self.d_model
        device = op_feature.device

        BJ = B * J
        if deleted_op_nodes.dtype is not torch.bool:
            deleted_op_nodes = deleted_op_nodes.bool()
        del_mask = deleted_op_nodes.view(B, J, O).reshape(BJ, O)
        x = op_feature.reshape(BJ, O, d)

        # Projections
        Q = self.W_q(x)  # [BJ,O,d]
        K = self.W_k(x)
        V = self.W_v(x)

        # To multi-head: [BJ,h,O,d_k]
        Q = Q.view(BJ, O, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(BJ, O, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(BJ, O, self.num_heads, self.d_k).transpose(1, 2)

        if self.use_rope:
            Q, K = self._apply_rope(Q, K)

        # Scores: [BJ,h,O,O]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)

        base = (~del_mask).unsqueeze(1).expand(BJ, O, O)
        self_mask = torch.eye(O, dtype=torch.bool, device=device).unsqueeze(0).expand(BJ, O, O)
        mask = base | self_mask
        mask = mask.unsqueeze(1)        # [BJ,1,O,O]
        scores = scores.masked_fill(~mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)

        out = torch.matmul(attn, V)  # [BJ,h,O,d_k]
        out = out.transpose(1, 2).contiguous().view(BJ, O, self.d_model)  # [BJ,O,d]

        out = self.W_o(out)
        return out.view(B, J, O, d)


class MultiheadSelfAttention_for_MC(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_residual: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_residual = use_residual

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _shape(x, n_heads):
        B, L, D = x.shape
        d_head = D // n_heads
        return x.view(B, L, n_heads, d_head).permute(0, 2, 1, 3).contiguous()

    def forward(self, fea_m: torch.Tensor, mc_mask: torch.Tensor):
        B, M, d = fea_m.shape
        assert d == self.n_heads * self.d_head
        assert mc_mask.shape == (B, M) and mc_mask.dtype == torch.bool

        device = fea_m.device
        eye = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)   # [1,M,M]
        alive_ij = (mc_mask.unsqueeze(-1) & mc_mask.unsqueeze(-2))         # [B,M,M]
        allowed = alive_ij | eye                                           # [B,M,M]
        mask = allowed.unsqueeze(1)                                        # [B,1,M,M] (True=allowed)

        # Q/K/V
        Q = self._shape(self.W_q(fea_m), self.n_heads)  # [B,h,M,d_h]
        K = self._shape(self.W_k(fea_m), self.n_heads)  # [B,h,M,d_h]
        V = self._shape(self.W_v(fea_m), self.n_heads)  # [B,h,M,d_h]
        scale = self.d_head ** 0.5

        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale          # [B,h,M,M]
        scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        updated_embed = torch.matmul(attn, V)                          # [B,h,M,d_h]

        updated_embed = updated_embed.permute(0, 2, 1, 3).contiguous().view(B, M, d)  # [B,M,d]
        out = self.W_o(updated_embed)
        return out


class MixedCrossAttention(nn.Module):
    def __init__(self, d_op, d_mch, d_edge, d_hidden, heads=4, dropout=0.1, eps=1e-8):
        super().__init__()
        assert d_hidden % heads == 0
        self.d_hidden = d_hidden
        self.per_head = d_hidden // heads
        self.eps = eps

        self.proj = nn.ModuleDict({
            'op': nn.Linear(d_op, d_hidden),
            'mch': nn.Linear(d_mch, d_hidden),
        })

        self.CrossAttn = HeteroConv({
            ('op', 'assign', 'mch'): TransformerConv2(
                in_channels=(d_hidden, d_hidden),
                out_channels=self.per_head,
                heads=heads,
                concat=True,
                edge_dim=d_edge,
                dropout=dropout,
                beta=False
            ),
            ('mch', 'recruit', 'op'): TransformerConv2(
                in_channels=(d_hidden, d_hidden),
                out_channels=self.per_head,
                heads=heads,
                concat=True,
                edge_dim=d_edge,
                dropout=dropout,
                beta=False
            ),
        }, aggr='sum')

        self.mix = nn.ModuleDict({
            'op': nn.Linear(d_hidden, d_hidden),
            'mch': nn.Linear(d_hidden, d_hidden),
        })

    def forward(self, hetero_batch: Batch):
        x_dict = {'op': hetero_batch['op'].x,
                  'mch': hetero_batch['mch'].x}

        edge_attr_dict = {}
        for et in [('op', 'assign', 'mch'), ('mch', 'recruit', 'op')]:
            edge_attr_dict[et] = getattr(hetero_batch[et], 'edge_attr', None)

        out = self.CrossAttn(
            x_dict,
            hetero_batch.edge_index_dict,
            edge_attr_dict=edge_attr_dict
        )

        out_op = out.get('op', torch.zeros_like(x_dict['op']))
        out_mch = out.get('mch', torch.zeros_like(x_dict['mch']))

        out_op = self.mix['op'](out_op)    # [N_op, d_hidden]
        out_mch = self.mix['mch'](out_mch)  # [N_mch, d_hidden]

        return out_op, out_mch


class EdgeUpdater(nn.Module):
    def __init__(self, d):
        super().__init__()

        self.W3 = nn.Linear(d, d, bias=False)
        self.W4 = nn.Linear(d, d, bias=False)
        self.W5 = nn.Linear(d, d, bias=False)

        self.norm = RMSNorm(d)

    def forward(self, e_attr, x_src, y_dst):
        """
        e_attr: [E, d]
        x_src : [E, d]  (source node embedding of the edge)
        y_dst : [E, d]  (target node embedding of the edge)
        """
        fused = self.W3(self.norm(e_attr)) + self.W4(x_src) + self.W5(y_dst)
        fused = F.silu(fused)

        return e_attr + fused


class TransformerConv2(MessagePassing):
    """
    A variant of PyG's TransformerConv in which the edge attributes are projected
    separately into the key, the value and the query streams.
    """
    _alpha: OptTensor

    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        beta: bool = False,
        dropout: float = 0.0,
        edge_dim: Optional[int] = None,
        bias: bool = True,
        root_weight: bool = False,
        **kwargs,
    ):
        kwargs.setdefault('aggr', 'add')
        super().__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.beta = beta and root_weight
        self.root_weight = root_weight
        self.concat = concat
        self.dropout = dropout
        self.edge_dim = edge_dim
        self._alpha = None

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        self.lin_key = Linear(in_channels[0], heads * out_channels)
        self.lin_query = Linear(in_channels[1], heads * out_channels)
        self.lin_value = Linear(in_channels[0], heads * out_channels)

        # separate edge projections for the key / value / query streams
        if edge_dim is not None:
            self.lin_edge_k = Linear(edge_dim, heads * out_channels, bias=False)
            self.lin_edge_v = Linear(edge_dim, heads * out_channels, bias=False)
            self.lin_edge_q = Linear(edge_dim, heads * out_channels, bias=False)
            self.norm = RMSNorm(edge_dim)
        else:
            self.lin_edge_k = self.register_parameter('lin_edge_k', None)
            self.lin_edge_v = self.register_parameter('lin_edge_v', None)
            self.lin_edge_q = self.register_parameter('lin_edge_q', None)
            self.norm = self.register_parameter('norm', None)

        if concat:
            self.lin_skip = Linear(in_channels[1], heads * out_channels,
                                   bias=bias)
            if self.beta:
                self.lin_beta = Linear(3 * heads * out_channels, 1, bias=False)
            else:
                self.lin_beta = self.register_parameter('lin_beta', None)
        else:
            self.lin_skip = Linear(in_channels[1], out_channels, bias=bias)
            if self.beta:
                self.lin_beta = Linear(3 * out_channels, 1, bias=False)
            else:
                self.lin_beta = self.register_parameter('lin_beta', None)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin_key.reset_parameters()
        self.lin_query.reset_parameters()
        self.lin_value.reset_parameters()
        if self.edge_dim:
            self.lin_edge_k.reset_parameters()
            self.lin_edge_v.reset_parameters()
            self.lin_edge_q.reset_parameters()
        self.lin_skip.reset_parameters()
        if self.beta:
            self.lin_beta.reset_parameters()

    @overload
    def forward(
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        return_attention_weights: NoneType = None,
    ) -> Tensor:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: SparseTensor,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, SparseTensor]:
        pass

    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        return_attention_weights: Optional[bool] = None,
    ) -> Union[
            Tensor,
            Tuple[Tensor, Tuple[Tensor, Tensor]],
            Tuple[Tensor, SparseTensor],
    ]:
        r"""Runs the forward pass of the module."""
        H, C = self.heads, self.out_channels

        if isinstance(x, Tensor):
            x = (x, x)

        query = self.lin_query(x[1]).view(-1, H, C)
        key = self.lin_key(x[0]).view(-1, H, C)
        value = self.lin_value(x[0]).view(-1, H, C)

        # propagate_type: (query: Tensor, key:Tensor, value: Tensor,
        #                  edge_attr: OptTensor)
        out = self.propagate(edge_index, query=query, key=key, value=value,
                             edge_attr=edge_attr)

        alpha = self._alpha
        self._alpha = None

        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        if self.root_weight:
            x_r = self.lin_skip(x[1])
            if self.lin_beta is not None:
                beta = self.lin_beta(torch.cat([out, x_r, out - x_r], dim=-1))
                beta = beta.sigmoid()
                out = beta * x_r + (1 - beta) * out
            else:
                out = out + x_r

        if isinstance(return_attention_weights, bool):
            assert alpha is not None
            if isinstance(edge_index, Tensor):
                return out, (edge_index, alpha)
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout='coo')
        else:
            return out

    def message(self, query_i: Tensor, key_j: Tensor, value_j: Tensor,
                edge_attr: OptTensor, index: Tensor, ptr: OptTensor,
                size_i: Optional[int]) -> Tensor:
        H, C = self.heads, self.out_channels

        if edge_attr is not None:
            edge_attr = self.norm(edge_attr)

        if self.lin_edge_k is not None:
            key_j = key_j + self.lin_edge_k(edge_attr).view(-1, H, C)

        if self.lin_edge_v is not None:
            value_j = value_j + self.lin_edge_v(edge_attr).view(-1, H, C)

        if self.lin_edge_q is not None:
            query_i = query_i + self.lin_edge_q(edge_attr).view(-1, H, C)

        # attention score
        alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(C)
        alpha = softmax(alpha, index, ptr, size_i)
        self._alpha = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        out = value_j
        out = out * alpha.view(-1, H, 1)
        return out

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads})')


# ==============================================================================
# TropicalSched: Soft-Tropical Disjunctive Attention (TDA) & MHTA Baseline
# ==============================================================================

def make_head_polarity(heads: int, polarity_mode: str = 'both') -> torch.Tensor:
    """Return [H] tensor with +1 (max-plus) or -1 (min-plus)."""
    if polarity_mode == 'max':
        return torch.ones(heads, dtype=torch.float32)
    half = heads // 2
    pol = torch.ones(heads, dtype=torch.float32)
    pol[half:] = -1.0
    return pol


def make_head_tau_mult(heads: int) -> torch.Tensor:
    """Return [H] per-head temperature multipliers cycling through [0.5, 1, 2, 4]."""
    base = [0.5, 1.0, 2.0, 4.0]
    return torch.tensor([base[i % len(base)] for i in range(heads)], dtype=torch.float32)


def _lse_fp32_eager(x: Tensor, tau: Tensor, dim: int) -> Tensor:
    orig_dtype = x.dtype
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x32 = x.float()
        tau32 = tau.float().clamp_min(1e-6)
        out32 = (tau32 * torch.logsumexp(x32 / tau32, dim=dim, keepdim=True)).squeeze(dim)
    return out32.to(orig_dtype)


if sys.platform != 'win32' and hasattr(torch, 'compile'):
    try:
        _lse_fp32_compiled = torch.compile(_lse_fp32_eager, dynamic=True)
    except Exception:
        _lse_fp32_compiled = _lse_fp32_eager
else:
    _lse_fp32_compiled = _lse_fp32_eager


def lse_fp32(x: Tensor, tau: Tensor, dim: int) -> Tensor:
    """
    Numerically stable soft-max: tau * logsumexp(x / tau, dim=dim),
    forced to float32 with autocast disabled to prevent fp16 overflow at small tau.
    """
    return _lse_fp32_compiled(x, tau, dim)


def scatter_lse(src: Tensor, index: Tensor, dim_size: int, tau: Tensor) -> Tensor:
    """
    Sparse soft-max aggregation over destination index [E]:
        src: [E, H, dh], index: [E], tau: [1, H, 1]
    Nodes with zero incoming edges return 0.
    """
    orig_dtype = src.dtype
    with torch.amp.autocast(device_type=src.device.type, enabled=False):
        src32 = src.float()
        tau32 = tau.float().clamp_min(1e-6)
        m = scatter(src32, index, dim=0, dim_size=dim_size, reduce='max')  # [N, H, dh]
        z = torch.exp((src32 - m[index]) / tau32)
        s = scatter(z, index, dim=0, dim_size=dim_size, reduce='sum')
        out32 = m + tau32 * torch.log(s.clamp_min(1e-30))
        ones = torch.ones((index.size(0),), dtype=torch.float32, device=src.device)
        cnt = scatter(ones, index, dim=0, dim_size=dim_size, reduce='sum')
        out32 = torch.where(cnt[:, None, None] > 0, out32, torch.zeros_like(out32))
    return out32.to(orig_dtype)


class TropConv(MessagePassing):
    """
    Bipolar soft-tropical graph convolution with edge features entering additively
    (tropical multiplication), matching TransformerConv2's (x, edge_index, edge_attr) signature.
    """
    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        heads: int = 8,
        edge_dim: Optional[int] = None,
        polarity: str = 'both',
        mhta_mode: bool = False,
        use_edge_q: bool = False,
        **kwargs,
    ):
        kwargs.setdefault('aggr', 'add')
        super().__init__(node_dim=0, **kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.edge_dim = edge_dim
        self.mhta_mode = mhta_mode

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        self.lin_key = Linear(in_channels[0], heads * out_channels)
        self.lin_query = Linear(in_channels[1], heads * out_channels)
        self.lin_value = Linear(in_channels[0], heads * out_channels)

        if edge_dim is not None:
            self.lin_edge_k = Linear(edge_dim, heads * out_channels, bias=False)
            self.lin_edge_v = Linear(edge_dim, heads * out_channels, bias=False)
            self.lin_edge_q = Linear(edge_dim, heads * out_channels, bias=False) if use_edge_q else None
            self.norm = RMSNorm(edge_dim)
        else:
            self.lin_edge_k = None
            self.lin_edge_v = None
            self.lin_edge_q = None
            self.norm = None

        pol = make_head_polarity(heads, 'max' if mhta_mode else polarity)
        self.register_buffer('pol', pol.view(1, heads, 1))
        self.register_buffer('tau_mult', make_head_tau_mult(heads).view(1, heads, 1))
        self.register_buffer('base_tau', torch.tensor(1.0, dtype=torch.float32))
        self.last_entropy = None

    def set_tau(self, tau: float):
        self.base_tau.fill_(float(tau))

    def _effective_tau(self, device: torch.device) -> Tensor:
        return (self.base_tau.to(device) * self.tau_mult.to(device)).clamp_min(1e-6)

    def forward(
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
    ) -> Tensor:
        H, C = self.heads, self.out_channels
        if isinstance(x, Tensor):
            x = (x, x)
        x_src, x_dst = x
        num_dst = x_dst.size(0)

        if isinstance(edge_index, SparseTensor):
            row, col, _ = edge_index.coo()
            src_idx, dst_idx = row, col
        else:
            src_idx, dst_idx = edge_index[0], edge_index[1]

        if src_idx.numel() == 0:
            return torch.zeros((num_dst, H * C), dtype=x_dst.dtype, device=x_dst.device)

        q = self.lin_query(x_dst)[dst_idx].view(-1, H, C)
        k = self.lin_key(x_src)[src_idx].view(-1, H, C)
        v = self.lin_value(x_src)[src_idx].view(-1, H, C)

        if edge_attr is not None and self.lin_edge_k is not None:
            e = self.norm(edge_attr)
            k = k + self.lin_edge_k(e).view(-1, H, C)
            v = v + self.lin_edge_v(e).view(-1, H, C)
            if self.lin_edge_q is not None:
                q = q + self.lin_edge_q(e).view(-1, H, C)

        tau = self._effective_tau(x_dst.device)
        if self.mhta_mode:
            # Hashemi et al. MHTA adaptation: positive mapping + Hilbert projective score
            q_pos = torch.log(F.softplus(q).clamp_min(1e-6))
            k_pos = torch.log(F.softplus(k).clamp_min(1e-6))
            diff = q_pos - k_pos
            d_hilbert = diff.max(dim=-1).values - diff.min(dim=-1).values
            s = (-d_hilbert).unsqueeze(-1)  # [E, H, 1]
        else:
            s = lse_fp32(q + k, tau, dim=-1).unsqueeze(-1)  # [E, H, 1]

        z = s + v  # [E, H, C]
        pol = self.pol.to(z.device)
        o = pol * scatter_lse(pol * z, dst_idx, num_dst, tau)
        return o.reshape(num_dst, H * C)


class TropCrossAttention(nn.Module):
    """
    Drop-in replacement for MixedCrossAttention using HeteroConv(TropConv) + self.mix.
    """
    def __init__(self, d_op, d_mch, d_edge, d_hidden, heads=8, dropout=0.0,
                 polarity='both', mhta_mode=False, use_edge_q=False):
        super().__init__()
        assert d_hidden % heads == 0
        self.d_hidden = d_hidden
        self.per_head = d_hidden // heads

        self.proj = nn.ModuleDict({
            'op': nn.Linear(d_op, d_hidden),
            'mch': nn.Linear(d_mch, d_hidden),
        })

        self.CrossAttn = HeteroConv({
            ('op', 'assign', 'mch'): TropConv(
                in_channels=(d_hidden, d_hidden),
                out_channels=self.per_head,
                heads=heads,
                edge_dim=d_edge,
                polarity=polarity,
                mhta_mode=mhta_mode,
                use_edge_q=use_edge_q,
            ),
            ('mch', 'recruit', 'op'): TropConv(
                in_channels=(d_hidden, d_hidden),
                out_channels=self.per_head,
                heads=heads,
                edge_dim=d_edge,
                polarity=polarity,
                mhta_mode=mhta_mode,
                use_edge_q=use_edge_q,
            ),
        }, aggr='sum')

        self.mix = nn.ModuleDict({
            'op': nn.Linear(d_hidden, d_hidden),
            'mch': nn.Linear(d_hidden, d_hidden),
        })

    def set_tau(self, tau: float):
        for conv in self.CrossAttn.convs.values():
            conv.set_tau(tau)

    def forward(self, hetero_batch: Batch):
        x_dict = {'op': hetero_batch['op'].x, 'mch': hetero_batch['mch'].x}
        edge_attr_dict = {
            et: getattr(hetero_batch[et], 'edge_attr', None)
            for et in [('op', 'assign', 'mch'), ('mch', 'recruit', 'op')]
        }
        out = self.CrossAttn(x_dict, hetero_batch.edge_index_dict, edge_attr_dict=edge_attr_dict)
        out_op = self.mix['op'](out.get('op', torch.zeros_like(x_dict['op'])))
        out_mch = self.mix['mch'](out.get('mch', torch.zeros_like(x_dict['mch'])))
        return out_op, out_mch


class TropSelfAttention_OP(nn.Module):
    """
    Soft-tropical self-attention for G_O2O (max-plus polarity=+1) with optional
    relational bias: 'chain', 'rope', 'hilbert', or 'none'.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0,
                 bias_type: str = 'chain', rope_base: float = 10000.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.bias_type = bias_type

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.register_buffer('tau_mult', make_head_tau_mult(num_heads).view(1, num_heads, 1))
        self.register_buffer('base_tau', torch.tensor(1.0, dtype=torch.float32))

        if bias_type in ('rope', 'rope_chain'):
            assert self.d_k % 2 == 0
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_k, 2).float() / self.d_k))
            self.register_buffer("inv_freq", inv_freq)
        if bias_type in ('chain', 'rope_chain'):
            # MLP over [normalized_step_cost_dist, slack_i, slack_j] -> [num_heads]
            self.chain_mlp = nn.Sequential(
                nn.Linear(3, 32),
                nn.SiLU(),
                nn.Linear(32, num_heads),
            )
        if bias_type == 'hilbert':
            self.hilbert_scale = nn.Parameter(torch.ones(1, num_heads, 1, 1))

    def set_tau(self, tau: float):
        self.base_tau.fill_(float(tau))

    def _apply_rope(self, Q: Tensor, K: Tensor) -> Tuple[Tensor, Tensor]:
        BJ, h, O, d_k = Q.shape
        pos = torch.arange(O, device=Q.device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", pos, self.inv_freq)
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]
        q1, q2 = Q[..., 0::2], Q[..., 1::2]
        k1, k2 = K[..., 0::2], K[..., 1::2]
        Q_rot = torch.stack([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).reshape(BJ, h, O, d_k)
        K_rot = torch.stack([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).reshape(BJ, h, O, d_k)
        return Q_rot, K_rot

    def forward(self, op_feature: Tensor, deleted_op_nodes: Tensor,
                raw_fea_j: OptTensor = None) -> Tensor:
        B, J, O, d = op_feature.shape
        BJ = B * J
        del_mask = deleted_op_nodes.bool().view(B, J, O).reshape(BJ, O)
        x = op_feature.reshape(BJ, O, d)

        Q = self.W_q(x).view(BJ, O, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(BJ, O, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(BJ, O, self.num_heads, self.d_k).transpose(1, 2)

        if self.bias_type in ('rope', 'rope_chain'):
            Q, K = self._apply_rope(Q, K)

        tau = (self.base_tau.to(x.device) * self.tau_mult.to(x.device)).clamp_min(1e-6)
        tau_s = tau.view(1, self.num_heads, 1, 1)  # [1, H, 1, 1]

        # Tropical score: LSE_tau(q_i + k_j) -> [BJ, H, O, O]
        s = lse_fp32(Q[:, :, :, None, :] + K[:, :, None, :, :], tau_s.unsqueeze(-1), dim=-1)

        if self.bias_type in ('chain', 'rope_chain') and raw_fea_j is not None and raw_fea_j.size(-1) >= 5:
            # raw_fea_j: [B, J*O, 5] -> r_rel at idx 2, slack_rel at idx 4
            rf = raw_fea_j.view(BJ, O, -1)
            r_rel = rf[:, :, 2]      # [BJ, O]
            slack = rf[:, :, 4]      # [BJ, O]
            dist = r_rel[:, None, :] - r_rel[:, :, None]  # [BJ, O, O]
            si = slack[:, :, None].expand(BJ, O, O)
            sj = slack[:, None, :].expand(BJ, O, O)
            b_in = torch.stack([dist, si, sj], dim=-1)    # [BJ, O, O, 3]
            bias = self.chain_mlp(b_in).permute(0, 3, 1, 2)  # [BJ, H, O, O]
            s = s + bias
        elif self.bias_type == 'hilbert':
            diff = Q[:, :, :, None, :] - K[:, :, None, :, :]
            d_trop = diff.max(dim=-1).values - diff.min(dim=-1).values
            s = s - self.hilbert_scale.abs() * d_trop

        base = (~del_mask).unsqueeze(1).expand(BJ, O, O)
        self_mask = torch.eye(O, dtype=torch.bool, device=x.device).unsqueeze(0).expand(BJ, O, O)
        allowed = base | self_mask  # [BJ, O, O], at least self-loop is True

        z = s.unsqueeze(-1) + V[:, :, None, :, :]  # [BJ, H, O, O, dh]
        z = z.masked_fill(~allowed[:, None, :, :, None], float('-inf'))
        out = lse_fp32(z, tau_s.unsqueeze(-1), dim=3)  # [BJ, H, O, dh]
        out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
        out = out.transpose(1, 2).contiguous().view(BJ, O, d)
        return self.W_o(out).view(B, J, O, d)


class TropSelfAttention_MC(nn.Module):
    """
    Bipolar soft-tropical self-attention for G_M2M (no positional bias).
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, polarity: str = 'both'):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        pol = make_head_polarity(n_heads, polarity)
        self.register_buffer('pol', pol.view(1, n_heads, 1, 1, 1))
        self.register_buffer('tau_mult', make_head_tau_mult(n_heads).view(1, n_heads, 1, 1))
        self.register_buffer('base_tau', torch.tensor(1.0, dtype=torch.float32))

    def set_tau(self, tau: float):
        self.base_tau.fill_(float(tau))

    def forward(self, fea_m: Tensor, mc_mask: Tensor) -> Tensor:
        B, M, d = fea_m.shape
        device = fea_m.device
        eye = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)
        allowed = (mc_mask.unsqueeze(-1) & mc_mask.unsqueeze(-2)) | eye  # [B, M, M]

        Q = self.W_q(fea_m).view(B, M, self.n_heads, self.d_head).permute(0, 2, 1, 3).contiguous()
        K = self.W_k(fea_m).view(B, M, self.n_heads, self.d_head).permute(0, 2, 1, 3).contiguous()
        V = self.W_v(fea_m).view(B, M, self.n_heads, self.d_head).permute(0, 2, 1, 3).contiguous()

        tau = (self.base_tau.to(device) * self.tau_mult.to(device)).clamp_min(1e-6)
        s = lse_fp32(Q[:, :, :, None, :] + K[:, :, None, :, :], tau.unsqueeze(-1), dim=-1)  # [B, H, M, M]

        pol = self.pol.to(device)
        z = pol * (s.unsqueeze(-1) + V[:, :, None, :, :])
        z = z.masked_fill(~allowed[:, None, :, :, None], float('-inf'))
        o = pol.squeeze(-1) * lse_fp32(z, tau.unsqueeze(-1), dim=3)  # [B, H, M, dh]
        o = torch.where(torch.isfinite(o), o, torch.zeros_like(o))
        o = o.permute(0, 2, 1, 3).contiguous().view(B, M, d)
        return self.W_o(o)


def trop_self_attn(
    h: Tensor,
    mask_2d: Tensor,
    tau: Tensor,
    pol: Tensor,
    W_q: nn.Module,
    W_k: nn.Module,
    W_v: nn.Module,
    W_o: nn.Module,
    bias: OptTensor = None,
) -> Tensor:
    """
    Dense bipolar soft-tropical self-attention (fp32 LSE) with all-masked row guard.
        h:       [B_seq, n, d]
        mask_2d: [B_seq, n, n] bool (True = forbidden)
        tau:     [1, H, 1, 1]
        pol:     [1, H, 1, 1] (+1 for max-plus, -1 for min-plus)
    Returns attention delta [B_seq, n, d] (0 on completely masked query rows).
    """
    B_seq, n, d = h.shape
    H = pol.size(1)
    d_h = d // H

    Q = W_q(h).view(B_seq, n, H, d_h).permute(0, 2, 1, 3).contiguous()
    K = W_k(h).view(B_seq, n, H, d_h).permute(0, 2, 1, 3).contiguous()
    V = W_v(h).view(B_seq, n, H, d_h).permute(0, 2, 1, 3).contiguous()

    s = lse_fp32(Q[:, :, :, None, :] + K[:, :, None, :, :], tau.unsqueeze(-1), dim=-1)  # [B_seq, H, n, n]
    if bias is not None:
        s = s + bias

    row_all_masked = mask_2d.all(dim=-1)  # [B_seq, n]
    safe_mask = mask_2d & (~row_all_masked.unsqueeze(-1))

    pol5 = pol.unsqueeze(-1)
    z = pol5 * (s.unsqueeze(-1) + V[:, :, None, :, :])  # [B_seq, H, n, n, d_h]
    z = z.masked_fill(safe_mask[:, None, :, :, None], float('-inf'))

    o = pol * lse_fp32(z, tau.unsqueeze(-1), dim=3)  # [B_seq, H, n, d_h]
    o = o.masked_fill(row_all_masked[:, None, :, None], 0.0)
    out = W_o(o.permute(0, 2, 1, 3).contiguous().view(B_seq, n, d))
    return out.masked_fill(row_all_masked.unsqueeze(-1), 0.0)


def softmax_self_attn_masked(
    h: Tensor,
    mask_2d: Tensor,
    n_heads: int,
    W_q: nn.Module,
    W_k: nn.Module,
    W_v: nn.Module,
    W_o: nn.Module,
) -> Tensor:
    """Standard multi-head softmax self-attention with all-masked row guard."""
    B_seq, n, d = h.shape
    d_h = d // n_heads

    Q = W_q(h).view(B_seq, n, n_heads, d_h).permute(0, 2, 1, 3).contiguous()
    K = W_k(h).view(B_seq, n, n_heads, d_h).permute(0, 2, 1, 3).contiguous()
    V = W_v(h).view(B_seq, n, n_heads, d_h).permute(0, 2, 1, 3).contiguous()

    row_all_masked = mask_2d.all(dim=-1)  # [B_seq, n]
    safe_mask = mask_2d & (~row_all_masked.unsqueeze(-1))

    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_h)
    scores = scores.masked_fill(safe_mask[:, None, :, :], float('-inf'))
    attn = F.softmax(scores, dim=-1)
    attn = attn.masked_fill(row_all_masked[:, None, :, None], 0.0)

    o = torch.matmul(attn, V)
    out = W_o(o.permute(0, 2, 1, 3).contiguous().view(B_seq, n, d))
    return out.masked_fill(row_all_masked.unsqueeze(-1), 0.0)


class _AxialAxisAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, attn_type: str = 'trop'):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.attn_type = attn_type

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        pol = make_head_polarity(n_heads, 'both')
        self.register_buffer('pol', pol.view(1, n_heads, 1, 1))
        self.register_buffer('tau_mult', make_head_tau_mult(n_heads).view(1, n_heads, 1, 1))
        self.register_buffer('base_tau', torch.tensor(1.0, dtype=torch.float32))

    def set_tau(self, tau: float):
        self.base_tau.fill_(float(tau))

    def forward(self, h: Tensor, mask_1d: Tensor) -> Tensor:
        # mask_1d: [B_seq, n] bool (True = infeasible pair)
        mask_2d = mask_1d[:, :, None] | mask_1d[:, None, :]
        if self.attn_type == 'trop':
            tau = (self.base_tau.to(h.device) * self.tau_mult.to(h.device)).clamp_min(1e-6)
            pol = self.pol.to(h.device)
            return trop_self_attn(h, mask_2d, tau, pol, self.W_q, self.W_k, self.W_v, self.W_o)
        return softmax_self_attn_masked(h, mask_2d, self.n_heads, self.W_q, self.W_k, self.W_v, self.W_o)


def _run_axial_stage(
    z: Tensor,
    mask: Tensor,
    norm_row_attn: RMSNorm,
    row_attn: _AxialAxisAttn,
    norm_row_ffn: RMSNorm,
    row_ffn: SwiGLU,
    norm_col_attn: RMSNorm,
    col_attn: _AxialAxisAttn,
    norm_col_ffn: RMSNorm,
    col_ffn: SwiGLU,
) -> Tensor:
    """Execute one Row (machine) + Col (job) axial attention pass on z [B, J, M, dc]."""
    B, J, M, dc = z.shape

    z_row = z.reshape(B * J, M, dc)
    m_row = mask.reshape(B * J, M)
    z_row = z_row + row_attn(norm_row_attn(z_row), m_row)
    z_row = z_row + row_ffn(norm_row_ffn(z_row))
    z = z_row.reshape(B, J, M, dc)

    z_col = z.permute(0, 2, 1, 3).contiguous().reshape(B * M, J, dc)
    m_col = mask.permute(0, 2, 1).contiguous().reshape(B * M, J)
    z_col = z_col + col_attn(norm_col_attn(z_col), m_col)
    z_col = z_col + col_ffn(norm_col_ffn(z_col))
    return z_col.reshape(B, M, J, dc).permute(0, 2, 1, 3).contiguous()


class _AxialStage(nn.Module):
    """Additional Row -> Col axial attention pass for axial_layers > 1."""

    def __init__(self, axial_dim: int, n_heads: int = 4, axial_type: str = 'trop'):
        super().__init__()
        self.norm_row_attn = RMSNorm(axial_dim)
        self.row_attn = _AxialAxisAttn(axial_dim, n_heads=n_heads, attn_type=axial_type)
        self.norm_row_ffn = RMSNorm(axial_dim)
        self.row_ffn = SwiGLU(axial_dim, ff_mult=2)

        self.norm_col_attn = RMSNorm(axial_dim)
        self.col_attn = _AxialAxisAttn(axial_dim, n_heads=n_heads, attn_type=axial_type)
        self.norm_col_ffn = RMSNorm(axial_dim)
        self.col_ffn = SwiGLU(axial_dim, ff_mult=2)

    def set_tau(self, tau: float):
        self.row_attn.set_tau(tau)
        self.col_attn.set_tau(tau)

    def forward(self, z: Tensor, mask: Tensor) -> Tensor:
        return _run_axial_stage(
            z, mask,
            self.norm_row_attn, self.row_attn, self.norm_row_ffn, self.row_ffn,
            self.norm_col_attn, self.col_attn, self.norm_col_ffn, self.col_ffn,
        )


class AxialPairBlock(nn.Module):
    """
    F4: Axial pair attention over [B, J, M, d_c] before decision head:
        Z = in_proj(pair_input)
        Repeat axial_layers times:
          Row axis [B*J, M, d_c]: Pre-RMSNorm -> Attn(H=4) -> residual -> Pre-RMSNorm -> SwiGLU(2) -> residual
          Col axis [B*M, J, d_c]: Pre-RMSNorm -> Attn(H=4) -> residual -> Pre-RMSNorm -> SwiGLU(2) -> residual
        Returns RMSNorm(Z') of shape [B, J, M, d_c].
    """
    def __init__(self, in_dim: int, axial_dim: int = 32, n_heads: int = 4,
                 axial_type: str = 'trop', axial_layers: int = 1):
        super().__init__()
        assert axial_dim % n_heads == 0, "axial_dim must be divisible by 4"
        assert axial_layers >= 1, "axial_layers must be >= 1"
        self.axial_dim = axial_dim
        self.axial_layers = axial_layers
        self.in_proj = nn.Linear(in_dim, axial_dim)

        self.norm_row_attn = RMSNorm(axial_dim)
        self.row_attn = _AxialAxisAttn(axial_dim, n_heads=n_heads, attn_type=axial_type)
        self.norm_row_ffn = RMSNorm(axial_dim)
        self.row_ffn = SwiGLU(axial_dim, ff_mult=2)

        self.norm_col_attn = RMSNorm(axial_dim)
        self.col_attn = _AxialAxisAttn(axial_dim, n_heads=n_heads, attn_type=axial_type)
        self.norm_col_ffn = RMSNorm(axial_dim)
        self.col_ffn = SwiGLU(axial_dim, ff_mult=2)

        self.extra_layers = nn.ModuleList(
            [_AxialStage(axial_dim, n_heads=n_heads, axial_type=axial_type)
             for _ in range(axial_layers - 1)]
        )

        self.norm_out = RMSNorm(axial_dim)

    def set_tau(self, tau: float):
        self.row_attn.set_tau(tau)
        self.col_attn.set_tau(tau)
        for stage in self.extra_layers:
            stage.set_tau(tau)

    def forward(self, pair_feat: Tensor, dynamic_pair_mask: Tensor) -> Tensor:
        # pair_feat: [B, J, M, in_dim], dynamic_pair_mask: [B, J, M] (True = invalid)
        mask = dynamic_pair_mask.bool()
        z = self.in_proj(pair_feat)  # [B, J, M, dc]

        z = _run_axial_stage(
            z, mask,
            self.norm_row_attn, self.row_attn, self.norm_row_ffn, self.row_ffn,
            self.norm_col_attn, self.col_attn, self.norm_col_ffn, self.col_ffn,
        )
        for stage in self.extra_layers:
            z = stage(z, mask)

        return self.norm_out(z)
