import torch
import torch.nn as nn
import torch.nn.functional as F

from common_utils import graph_generator
from model.attention_layer import MixedCrossAttention, EdgeUpdater, \
    MultiheadSelfAttention_for_OP_withRoPE, MultiheadSelfAttention_for_MC, \
    TropCrossAttention, TropSelfAttention_OP, TropSelfAttention_MC, AxialPairBlock, lse_fp32
from model.sub_layers import MLP, RMSNorm, SwiGLU


def compute_pair_regret(fea_pairs: torch.Tensor, dynamic_pair_mask: torch.Tensor,
                        big: float = 1e4) -> torch.Tensor:
    """
    F2: Row and column EFT regret over feasible (candidate op, machine) pairs.
        fea_pairs: [B, J, M, pair_dim] where index 2 is EET (normalized EFT).
        dynamic_pair_mask: [B, J, M] bool (True = infeasible pair).
    Returns [B, J, M, 2] containing [row_regret, col_regret], zeroed on infeasible pairs
    and on completely masked rows/columns.
    """
    eet = fea_pairs[..., 2]
    mask = dynamic_pair_mask.bool()
    valid = ~mask

    eet_m = torch.where(mask, torch.full_like(eet, big), eet)
    min_row = eet_m.min(dim=2, keepdim=True).values  # [B, J, 1]
    min_col = eet_m.min(dim=1, keepdim=True).values  # [B, 1, M]

    row_has_valid = valid.any(dim=2, keepdim=True)
    col_has_valid = valid.any(dim=1, keepdim=True)

    row_regret = torch.where(valid & row_has_valid, eet - min_row, torch.zeros_like(eet))
    col_regret = torch.where(valid & col_has_valid, eet - min_col, torch.zeros_like(eet))
    return torch.stack([row_regret, col_regret], dim=-1)


class RationalTropHead(nn.Module):
    """
    Tropical rational decision head: u = lse_tau(W^+ + z) - lse_tau(W^- + z).
    """
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.W_pos = nn.Parameter(torch.randn(hidden_dim, in_dim) * 0.02)
        self.b_pos = nn.Parameter(torch.zeros(hidden_dim))
        self.W_neg = nn.Parameter(torch.randn(hidden_dim, in_dim) * 0.02)
        self.b_neg = nn.Parameter(torch.zeros(hidden_dim))
        self.out = nn.Linear(hidden_dim, 1)
        self.register_buffer('tau', torch.tensor(1.0, dtype=torch.float32))

    def set_tau(self, tau: float):
        self.tau.fill_(float(tau))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        tau = self.tau.to(z.device).clamp_min(1e-6)
        u_pos = lse_fp32(z.unsqueeze(-2) + self.W_pos, tau, dim=-1) + self.b_pos
        u_neg = lse_fp32(z.unsqueeze(-2) + self.W_neg, tau, dim=-1) + self.b_neg
        return self.out(u_pos - u_neg)


class ScheduleFormerLayer(nn.Module):
    def __init__(self, config):
        super(ScheduleFormerLayer, self).__init__()

        use_tsr = getattr(config, 'use_tsr', False)
        use_waste = getattr(config, 'use_waste', False)
        use_pressure = getattr(config, 'use_pressure', False)
        self.fea_j_input_dim = 5 if (use_tsr and config.fea_j_input_dim == 2) else config.fea_j_input_dim
        self.fea_m_input_dim = 5 if (use_pressure and config.fea_m_input_dim == 4) else config.fea_m_input_dim
        if config.fea_e_input_dim == 3:
            self.fea_e_input_dim = 3 + int(bool(use_tsr)) + int(bool(use_waste))
        else:
            self.fea_e_input_dim = config.fea_e_input_dim

        self.num_layers = config.num_layer
        self.hidden_dim = config.hidden_dim
        self.num_head = config.multi_head
        self.dropout_prob = config.dropout_prob
        self.attn_type = getattr(config, 'attn_type', 'softmax')
        self.polarity = getattr(config, 'polarity', 'both')
        self.bias_type = getattr(config, 'bias_type', 'chain')
        self.use_edge_q = getattr(config, 'use_edge_q', False)

        self.op_self_attention_blocks = torch.nn.ModuleList()
        self.mc_self_attention_blocks = torch.nn.ModuleList()
        self.Cross_attention_blocks = torch.nn.ModuleList()

        self.Projection_O = torch.nn.Linear(self.fea_j_input_dim, self.hidden_dim)
        self.Projection_M = torch.nn.Linear(self.fea_m_input_dim, self.hidden_dim)
        self.Projection_E = nn.Linear(self.fea_e_input_dim, self.hidden_dim)

        use_trop = self.attn_type in ('tda', 'mhta')
        for _ in range(self.num_layers):
            if use_trop:
                self.op_self_attention_blocks.append(
                    TropSelfAttention_OP(self.hidden_dim, self.num_head, self.dropout_prob,
                                         bias_type=self.bias_type))
            else:
                self.op_self_attention_blocks.append(
                    MultiheadSelfAttention_for_OP_withRoPE(self.hidden_dim, self.num_head, self.dropout_prob))

        for _ in range(self.num_layers):
            if use_trop:
                self.mc_self_attention_blocks.append(
                    TropSelfAttention_MC(self.hidden_dim, self.num_head, self.dropout_prob,
                                         polarity=self.polarity))
            else:
                self.mc_self_attention_blocks.append(
                    MultiheadSelfAttention_for_MC(self.hidden_dim, self.num_head, self.dropout_prob))

        for _ in range(self.num_layers):
            if use_trop:
                self.Cross_attention_blocks.append(TropCrossAttention(
                    d_op=self.hidden_dim,
                    d_mch=self.hidden_dim,
                    d_edge=self.hidden_dim,
                    d_hidden=self.hidden_dim,
                    heads=self.num_head,
                    dropout=self.dropout_prob,
                    polarity=self.polarity,
                    mhta_mode=(self.attn_type == 'mhta'),
                    use_edge_q=self.use_edge_q))
            else:
                self.Cross_attention_blocks.append(MixedCrossAttention(
                    d_op=self.hidden_dim,
                    d_mch=self.hidden_dim,
                    d_edge=self.hidden_dim,
                    d_hidden=self.hidden_dim,
                    heads=self.num_head,
                    dropout=self.dropout_prob))

        self.edge_updaters = nn.ModuleList([EdgeUpdater(self.hidden_dim) for _ in range(self.num_layers)])

        self.RMSNorm_cross_op = nn.ModuleList([RMSNorm(self.hidden_dim) for _ in range(self.num_layers)])
        self.RMSNorm_cross_mc = nn.ModuleList([RMSNorm(self.hidden_dim) for _ in range(self.num_layers)])
        self.RMSNorm_self_op = nn.ModuleList([RMSNorm(self.hidden_dim) for _ in range(self.num_layers)])
        self.RMSNorm_self_mc = nn.ModuleList([RMSNorm(self.hidden_dim) for _ in range(self.num_layers)])

        self.RMSNorm_op1 = nn.ModuleList([RMSNorm(self.hidden_dim) for _ in range(self.num_layers)])
        self.RMSNorm_mc1 = nn.ModuleList([RMSNorm(self.hidden_dim) for _ in range(self.num_layers)])

        self.SwiGLU_op1 = nn.ModuleList([SwiGLU(self.hidden_dim, ff_mult=2) for _ in range(self.num_layers)])
        self.SwiGLU_mc1 = nn.ModuleList([SwiGLU(self.hidden_dim, ff_mult=2) for _ in range(self.num_layers)])

        self.RMSNorm_op = nn.ModuleList([RMSNorm(self.hidden_dim) for _ in range(self.num_layers)])
        self.RMSNorm_mc = nn.ModuleList([RMSNorm(self.hidden_dim) for _ in range(self.num_layers)])

        self.SwiGLU_op = nn.ModuleList([SwiGLU(self.hidden_dim, ff_mult=2) for _ in range(self.num_layers)])
        self.SwiGLU_mc = nn.ModuleList([SwiGLU(self.hidden_dim, ff_mult=2) for _ in range(self.num_layers)])

    def _update_edges_in_graph(self, graph_data, layer, op_x_flat, mch_x_flat):
        e_key = ('op', 'assign', 'mch')
        edge_index = graph_data[e_key].edge_index      # [2, E]
        e_attr = graph_data[e_key].edge_attr           # [E, d]

        src = edge_index[0]  # op global idx
        dst = edge_index[1]  # mch global idx

        x_src = op_x_flat[src]    # [E, d]
        y_dst = mch_x_flat[dst]   # [E, d]

        e_new = self.edge_updaters[layer](e_attr, x_src, y_dst)  # [E, d]

        graph_data[e_key].edge_attr = e_new
        graph_data[('mch', 'recruit', 'op')].edge_attr = e_new

    def forward(self, fea_j, op_full_mask, mc_full_mask, op_mc_relation, fea_all_pairs, fea_m, n_jobs):
        sz_b, M, _ = fea_m.size()
        J = n_jobs
        O = int(fea_j.size(1) / J)

        raw_fea_j = fea_j
        fea_j = self.Projection_O(fea_j)
        fea_m = self.Projection_M(fea_m)
        fea_e = self.Projection_E(fea_all_pairs)

        for layer in range(self.num_layers):
            ######## pre-stage
            fea_j_norm = self.RMSNorm_cross_op[layer](fea_j)
            fea_m_norm = self.RMSNorm_cross_mc[layer](fea_m)

            if layer != 0:
                graph_data['op'].x = fea_j_norm.contiguous().view(-1, fea_j.size(-1))   # [ΣN, d_hidden]
                graph_data['mch'].x = fea_m_norm.contiguous().view(-1, fea_j.size(-1))

            if layer == 0:
                graph_data = graph_generator(fea_j_norm, fea_m_norm, op_mc_relation, fea_e, False)

            ######## Edge updater
            op_x_flat = fea_j_norm.contiguous().view(-1, self.hidden_dim)   # [B*N, d], N=J*O
            mch_x_flat = fea_m_norm.contiguous().view(-1, self.hidden_dim)  # [B*M, d]
            self._update_edges_in_graph(graph_data, layer, op_x_flat, mch_x_flat)

            ######## Cross-attention Blocks
            out_op, out_mp = self.Cross_attention_blocks[layer](graph_data)

            fea_j = fea_j.view(sz_b, J, O, self.hidden_dim) + out_op.view(sz_b, J, O, self.hidden_dim)
            fea_m = fea_m.view(sz_b, M, self.hidden_dim) + out_mp.view(sz_b, M, self.hidden_dim)

            fea_j = fea_j + self.SwiGLU_op1[layer](self.RMSNorm_op1[layer](fea_j))
            fea_m = fea_m + self.SwiGLU_mc1[layer](self.RMSNorm_mc1[layer](fea_m))

            ######## Self-Attention Blocks
            if self.attn_type in ('tda', 'mhta'):
                fea_j = fea_j + self.op_self_attention_blocks[layer](
                    self.RMSNorm_self_op[layer](fea_j), op_full_mask, raw_fea_j=raw_fea_j)
            else:
                fea_j = fea_j + self.op_self_attention_blocks[layer](
                    self.RMSNorm_self_op[layer](fea_j), op_full_mask)
            fea_m = fea_m + self.mc_self_attention_blocks[layer](self.RMSNorm_self_mc[layer](fea_m), mc_full_mask)

            fea_j = fea_j + self.SwiGLU_op[layer](self.RMSNorm_op[layer](fea_j))
            fea_m = fea_m + self.SwiGLU_mc[layer](self.RMSNorm_mc[layer](fea_m))  # [ΣM, d_hidden]

        fea_j = fea_j.view(sz_b, J * O, self.hidden_dim)
        return fea_j, fea_m


class ScheduleFormer(nn.Module):
    def __init__(self, config):
        super(ScheduleFormer, self).__init__()
        device = torch.device(config.device)
        self.hidden_dim = config.hidden_dim
        use_tsr = getattr(config, 'use_tsr', False)
        use_waste = getattr(config, 'use_waste', False)
        # raw dimension of the op-machine pair features
        if config.fea_e_input_dim == 3:
            self.pair_input_dim = 3 + int(bool(use_tsr)) + int(bool(use_waste))
        else:
            self.pair_input_dim = config.fea_e_input_dim

        self.feature_exact = ScheduleFormerLayer(config).to(device)
        self.proj_pair = nn.Linear(self.pair_input_dim, self.hidden_dim)

        self.op_norm = RMSNorm(self.hidden_dim)
        self.mc_norm = RMSNorm(self.hidden_dim)

        self.use_regret = bool(getattr(config, 'use_regret', False))
        self.use_axial = bool(getattr(config, 'use_axial', False))
        self.axial_type = getattr(config, 'axial_type', 'trop')
        self.axial_dim = int(getattr(config, 'axial_dim', 32))
        self.axial_layers = int(getattr(config, 'axial_layers', 1))

        base_head_dim = self.hidden_dim * 2 + self.pair_input_dim + (2 if self.use_regret else 0)
        if self.use_axial:
            self.axial_block = AxialPairBlock(
                in_dim=base_head_dim,
                axial_dim=self.axial_dim,
                n_heads=4,
                axial_type=self.axial_type,
                axial_layers=self.axial_layers,
            ).to(device)
            actor_in_dim = base_head_dim + self.axial_dim
        else:
            self.axial_block = None
            actor_in_dim = base_head_dim

        self.head_type = getattr(config, 'head_type', 'mlp')
        if self.head_type == 'rational':
            self.actor = RationalTropHead(actor_in_dim, config.hidden_dim_actor).to(device)
        else:
            self.actor = MLP(config.num_mlp_layers_actor, actor_in_dim,
                             config.hidden_dim_actor, 1).to(device)

    def set_tau(self, tau: float):
        for blk in self.feature_exact.Cross_attention_blocks:
            if hasattr(blk, 'set_tau'):
                blk.set_tau(tau)
        for blk in self.feature_exact.op_self_attention_blocks:
            if hasattr(blk, 'set_tau'):
                blk.set_tau(tau)
        for blk in self.feature_exact.mc_self_attention_blocks:
            if hasattr(blk, 'set_tau'):
                blk.set_tau(tau)
        if self.axial_block is not None:
            self.axial_block.set_tau(tau)
        if hasattr(self.actor, 'set_tau'):
            self.actor.set_tau(tau)

    def forward(self, fea_j, op_full_mask, mc_full_mask, op_mc_relation, fea_all_pairs,
                candidate, fea_m, dynamic_pair_mask, fea_pairs, return_logits: bool = False):
        sz_b, M = fea_m.size(0), fea_m.size(1)
        J = candidate.size(1)

        fea_j, fea_m = self.feature_exact(fea_j, op_full_mask, mc_full_mask, op_mc_relation,
                                          fea_all_pairs, fea_m, J)

        d = fea_j.size(-1)

        # collect the input of decision-making network
        candidate_idx = candidate.unsqueeze(-1).repeat(1, 1, d)
        candidate_idx = candidate_idx.type(torch.int64)

        Fea_j_JC = torch.gather(fea_j, 1, candidate_idx)

        Fea_j_JC_serialized = Fea_j_JC.unsqueeze(2).repeat(1, 1, M, 1).reshape(sz_b, M * J, d)
        Fea_m_serialized = fea_m.unsqueeze(1).repeat(1, J, 1, 1).reshape(sz_b, M * J, d)

        Fea_e_serialized = fea_pairs.reshape(sz_b, -1, self.pair_input_dim)
        Fea_j_JC_serialized = self.op_norm(Fea_j_JC_serialized)
        Fea_m_serialized = self.mc_norm(Fea_m_serialized)

        if self.use_regret:
            regret = compute_pair_regret(fea_pairs, dynamic_pair_mask)
            regret_serialized = regret.reshape(sz_b, M * J, 2)
            candidate_feature = torch.cat(
                (Fea_j_JC_serialized, Fea_m_serialized, Fea_e_serialized, regret_serialized), dim=-1
            )
        else:
            candidate_feature = torch.cat((Fea_j_JC_serialized, Fea_m_serialized, Fea_e_serialized), dim=-1)

        if self.axial_block is not None:
            pair_grid = candidate_feature.view(sz_b, J, M, -1)
            z_axial = self.axial_block(pair_grid, dynamic_pair_mask).reshape(sz_b, M * J, self.axial_dim)
            candidate_feature = torch.cat((candidate_feature, z_axial), dim=-1)

        candidate_scores = self.actor(candidate_feature)
        candidate_scores = candidate_scores.squeeze(-1)
        # masking incompatible op-mch pairs
        candidate_scores[dynamic_pair_mask.reshape(sz_b, -1)] = float('-inf')
        pi = F.softmax(candidate_scores, dim=1)

        if return_logits:
            return pi, candidate_scores
        return pi
