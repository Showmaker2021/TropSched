from types import SimpleNamespace
import math
import numpy as np
import torch
import torch.nn as nn

from data_utils import instance_generator
from SFEnv import MultiFJSSPEnv
from model.attention_layer import (
    TropConv,
    TropCrossAttention,
    TropSelfAttention_OP,
    TropSelfAttention_MC,
    lse_fp32,
    scatter_lse,
)
from model.SchedFormer import ScheduleFormer


def test_Tf_proposition2b_exact_max_plus_propagation():
    """T-f: With tau=1e-4, q=k=0, e_ij=A_ij, pol=+1, D steps of TropConv recover DAG longest-path."""
    rng = np.random.default_rng(123)
    N = 10
    C = 1
    edges_src, edges_dst, weights = [], [], []
    for i in range(N):
        for j in range(i + 1, N):
            if rng.random() < 0.45:
                edges_src.append(i)
                edges_dst.append(j)
                weights.append(float(rng.uniform(0.1, 5.0)))
    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float32).unsqueeze(-1)

    conv = TropConv(in_channels=C, out_channels=C, heads=1, edge_dim=1, polarity='max')
    with torch.no_grad():
        conv.lin_query.weight.zero_()
        conv.lin_query.bias.zero_()
        conv.lin_key.weight.zero_()
        conv.lin_key.bias.zero_()
        conv.lin_edge_k.weight.zero_()
        conv.lin_value.weight.fill_(1.0)
        conv.lin_value.bias.zero_()
        conv.lin_edge_v.weight.fill_(1.0)
        # Bypass RMSNorm on 1D edge_attr by setting norm weight to 1 and scaling?
        # RMSNorm(1) divides x by |x| -> sign(x)! So for T-f we set norm.weight=1 and test direct edge_dim=None
        # OR test with edge_dim=1 where norm is Identity for unit test of Proposition 2b.
    conv.norm = nn.Identity()
    conv.set_tau(1e-4)

    b = torch.tensor(rng.uniform(0.0, 2.0, size=(N, 1)), dtype=torch.float32)

    # Exact DP longest path
    dp = b.clone()
    for _ in range(N):
        nxt = b.clone()
        for u, v, w in zip(edges_src, edges_dst, weights):
            nxt[v] = torch.maximum(nxt[v], dp[u] + w)
        dp = nxt

    h = b.clone()
    with torch.no_grad():
        for _ in range(N):
            msg = conv(h, edge_index, edge_attr)
            # Nodes with no incoming edges return 0 from scatter_lse; take max(b, msg)
            has_in = torch.zeros(N, 1, dtype=torch.bool)
            has_in[edges_dst] = True
            msg = torch.where(has_in, msg, torch.full_like(msg, float('-inf')))
            h = torch.maximum(b, msg)

    assert torch.allclose(h, dp, atol=1e-3), f"Max diff: {(h - dp).abs().max().item()}"


def test_Tg_proposition4_dequantization_bounds():
    """T-g: max z <= lse_tau(z) <= max z + tau * log(n), and L-layer bound L * tau * log(n_max)."""
    torch.manual_seed(0)
    B, n = 32, 17
    z = torch.randn(B, n) * 5.0
    for tau_val in [1.0, 0.2, 0.05, 0.01]:
        tau = torch.tensor(tau_val)
        soft = lse_fp32(z, tau, dim=-1)
        hard = z.max(dim=-1).values
        assert (soft >= hard - 1e-6).all()
        assert (soft <= hard + tau_val * math.log(n) + 1e-5).all()

    # L=3 stacked tropical-linear layers: h^{l} = lse_tau(W_l + h^{l-1})
    L = 3
    tau_val = 0.05
    tau = torch.tensor(tau_val)
    h_soft = torch.randn(16, n)
    h_hard = h_soft.clone()
    for _ in range(L):
        W = torch.randn(n, n)
        h_soft = lse_fp32(W.unsqueeze(0) + h_soft.unsqueeze(1), tau, dim=-1)
        h_hard = (W.unsqueeze(0) + h_hard.unsqueeze(1)).max(dim=-1).values
    max_diff = (h_soft - h_hard).abs().max().item()
    assert max_diff <= L * tau_val * math.log(n) + 1e-4


def test_Th_finite_gradients_small_tau_and_all_masked():
    """T-h: Gradients are finite (no NaN/Inf) for tau from 1.0 down to 0.01, including all-masked job."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, J, O, M = 2, 3, 4, 3
    N = J * O
    cfg = SimpleNamespace(
        device=device,
        fea_j_input_dim=5,
        fea_m_input_dim=4,
        fea_e_input_dim=4,
        num_layer=2,
        hidden_dim=32,
        multi_head=4,
        dropout_prob=0.0,
        num_mlp_layers_actor=2,
        hidden_dim_actor=64,
        use_tsr=True,
        attn_type='tda',
        polarity='both',
        bias_type='chain',
        head_type='mlp',
    )
    model = ScheduleFormer(cfg).to(device)

    fea_j = torch.randn(B, N, 5, device=device)
    fea_m = torch.randn(B, M, 4, device=device)
    fea_all = torch.randn(B, N, M, 4, device=device)
    fea_pairs = torch.randn(B, J, M, 4, device=device)
    op_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
    op_mask[:, :O] = True  # entire first job finished / masked
    mc_mask = torch.ones(B, M, dtype=torch.bool, device=device)
    mc_mask[:, -1] = False  # last machine has no work left
    rel = torch.ones(B, N, M, dtype=torch.bool, device=device)
    rel[:, :O, :] = False
    cand = torch.tensor([[0, O, 2 * O], [0, O, 2 * O]], dtype=torch.long, device=device)
    dyn_mask = torch.zeros(B, J, M, dtype=torch.bool, device=device)
    dyn_mask[:, 0, :] = True  # first job completely infeasible

    for tau_val in [1.0, 0.05, 0.01]:
        model.zero_grad()
        model.set_tau(tau_val)
        with torch.amp.autocast(device_type=device, enabled=(device == 'cuda')):
            pi = model(fea_j, op_mask, mc_mask, rel, fea_all, cand, fea_m, dyn_mask, fea_pairs)
            loss = -torch.log(pi[:, M].clamp_min(1e-8)).mean()
        loss.backward()
        assert torch.isfinite(pi).all(), f"Non-finite pi at tau={tau_val}"
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} at tau={tau_val}"


def test_Ti_edge_permutation_invariance():
    """T-i: TropConv output is invariant to permuting edge order."""
    torch.manual_seed(42)
    N_src, N_dst, E = 6, 5, 14
    src = torch.randint(0, N_src, (E,))
    dst = torch.randint(0, N_dst, (E,))
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.randn(E, 16)
    x_src = torch.randn(N_src, 16)
    x_dst = torch.randn(N_dst, 16)

    conv = TropConv((16, 16), out_channels=4, heads=4, edge_dim=16, polarity='both')
    conv.eval()
    conv.set_tau(0.1)

    perm = torch.randperm(E)
    with torch.no_grad():
        o1 = conv((x_src, x_dst), edge_index, edge_attr)
        o2 = conv((x_src, x_dst), edge_index[:, perm], edge_attr[perm])

    assert torch.allclose(o1, o2, atol=1e-5)


def test_Tj_variants_and_E3_rules():
    """T-j & E3: Verify mhta, rational head, bias_type variants, and E3 rules (lag, eq12, eq13)."""
    device = 'cpu'
    B, J, O, M = 2, 3, 3, 3
    N = J * O
    for attn_type, bias_type, head_type, use_edge_q in [
        ('tda', 'rope', 'rational', False),
        ('tda', 'rope_chain', 'mlp', True),
        ('tda', 'hilbert', 'mlp', False),
        ('tda', 'none', 'mlp', False),
        ('mhta', 'none', 'mlp', False),
    ]:
        cfg = SimpleNamespace(
            device=device, fea_j_input_dim=5, fea_m_input_dim=4, fea_e_input_dim=4,
            num_layer=1, hidden_dim=16, multi_head=4, dropout_prob=0.0,
            num_mlp_layers_actor=2, hidden_dim_actor=32,
            use_tsr=True, attn_type=attn_type, polarity='both',
            bias_type=bias_type, head_type=head_type, use_edge_q=use_edge_q,
        )
        m = ScheduleFormer(cfg)
        m.set_tau(0.05)
        pi = m(
            torch.randn(B, N, 5), torch.zeros(B, N, dtype=torch.bool),
            torch.ones(B, M, dtype=torch.bool), torch.ones(B, N, M, dtype=torch.bool),
            torch.randn(B, N, M, 4), torch.tensor([[0, 3, 6], [0, 3, 6]]),
            torch.randn(B, M, 4), torch.zeros(B, J, M, dtype=torch.bool),
            torch.randn(B, J, M, 4),
        )
        assert pi.shape == (B, J * M) and torch.isfinite(pi).all()

    # E3 rules smoke check
    np.random.seed(5)
    gen_cfg = SimpleNamespace(op_per_job=0, low=1, high=20, data_suffix='mix', op_per_mch_min=1, op_per_mch_max=M)
    jl, op_pt, _, rt, tt, st, mk, mt = instance_generator(gen_cfg, J, M, True, True, True, True)
    lag = [np.ones(J * M, dtype=float) * 3.0]
    for kwargs in [
        dict(use_tsr=True, use_lag=True),
        dict(use_tsr=True, rule_eq12=True),
        dict(use_tsr=True, rule_eq13=True),
    ]:
        env = MultiFJSSPEnv(J, M, **kwargs)
        env.set_initial_data([jl], [op_pt], [rt], [tt], [st], [mk], [mt], lag_list=lag if kwargs.get('use_lag') else None)
        while not env.done().all():
            act = int(np.flatnonzero(~env.dynamic_pair_mask[0].reshape(-1))[0])
            env.step(np.array([act]))
        assert env.current_makespan[0] > 0


if __name__ == '__main__':
    test_Tf_proposition2b_exact_max_plus_propagation()
    print("T-f PASSED")
    test_Tg_proposition4_dequantization_bounds()
    print("T-g PASSED")
    test_Th_finite_gradients_small_tau_and_all_masked()
    print("T-h PASSED")
    test_Ti_edge_permutation_invariance()
    print("T-i PASSED")
    test_Tj_variants_and_E3_rules()
    print("T-j & E3 PASSED")
