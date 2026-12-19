from types import SimpleNamespace
import numpy as np
import torch

from data_utils import instance_generator
from SFEnv import MultiFJSSPEnv
from model.attention_layer import AxialPairBlock, _AxialAxisAttn
from model.SchedFormer import ScheduleFormer


def _permute_jobs_and_machines(fea_j, fea_m, op_mask, mc_mask, rel, fea_all, cand, dyn_mask, fea_pairs,
                               perm_j, perm_m, O):
    B = fea_j.size(0)
    J = perm_j.numel()
    M = perm_m.numel()

    fea_j_p = fea_j.view(B, J, O, -1)[:, perm_j].reshape(B, J * O, -1)
    op_mask_p = op_mask.view(B, J, O)[:, perm_j].reshape(B, J * O)
    fea_m_p = fea_m[:, perm_m, :]
    mc_mask_p = mc_mask[:, perm_m]

    rel_p = rel.view(B, J, O, M)[:, perm_j][:, :, :, perm_m].reshape(B, J * O, M)
    fea_all_p = fea_all.view(B, J, O, M, -1)[:, perm_j][:, :, :, perm_m].reshape(B, J * O, M, -1)

    orig_j = torch.arange(J, device=cand.device).unsqueeze(0)
    local_off = cand - orig_j * O
    cand_p = local_off[:, perm_j] + orig_j * O

    dyn_mask_p = dyn_mask[:, perm_j][:, :, perm_m]
    fea_pairs_p = fea_pairs[:, perm_j][:, :, perm_m]
    return fea_j_p, fea_m_p, op_mask_p, mc_mask_p, rel_p, fea_all_p, cand_p, dyn_mask_p, fea_pairs_p


def test_f4_job_and_machine_equivariance():
    torch.manual_seed(2026)
    B, J, O, M = 2, 5, 4, 4
    N = J * O

    fea_j = torch.rand(B, N, 5)
    fea_m = torch.rand(B, M, 5)
    fea_all = torch.rand(B, N, M, 5)
    fea_pairs = torch.rand(B, J, M, 5)
    op_mask = torch.zeros(B, N, dtype=torch.bool)
    op_mask[:, :O] = True
    mc_mask = torch.ones(B, M, dtype=torch.bool)
    mc_mask[:, -1] = False

    rel = (torch.rand(B, N, M) > 0.3)
    rel[:, :O, :] = False
    rel[:, :, -1] = False
    rel[:, O, 0] = True  # ensure feasible actions exist

    cand = torch.tensor([[j * O + (j % O) for j in range(J)] for _ in range(B)], dtype=torch.long)
    dyn_mask = torch.zeros(B, J, M, dtype=torch.bool)
    for b in range(B):
        for j in range(J):
            dyn_mask[b, j] = ~rel[b, cand[b, j]]
    dyn_mask[:, 0, :] = True
    dyn_mask[:, :, -1] = True

    perm_j = torch.tensor([2, 4, 0, 3, 1], dtype=torch.long)
    perm_m = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    for ax_type in ['trop', 'softmax']:
        cfg = SimpleNamespace(
            device='cpu', fea_j_input_dim=2, fea_m_input_dim=4, fea_e_input_dim=3,
            num_layer=2, hidden_dim=32, multi_head=4, dropout_prob=0.0,
            num_mlp_layers_actor=3, hidden_dim_actor=64,
            use_tsr=True, use_waste=True, use_regret=True, use_pressure=True,
            use_axial=True, axial_type=ax_type, axial_dim=32,
            attn_type='tda', polarity='both', bias_type='chain',
            use_edge_q=True, head_type='mlp',
        )
        model = ScheduleFormer(cfg)
        model.eval()
        model.set_tau(0.08)

        p_in = _permute_jobs_and_machines(
            fea_j, fea_m, op_mask, mc_mask, rel, fea_all, cand, dyn_mask, fea_pairs,
            perm_j, perm_m, O
        )
        with torch.no_grad():
            _, log1 = model(fea_j, op_mask, mc_mask, rel, fea_all, cand, fea_m, dyn_mask, fea_pairs, return_logits=True)
            _, log2 = model(p_in[0], p_in[2], p_in[3], p_in[4], p_in[5], p_in[6], p_in[1], p_in[7], p_in[8], return_logits=True)

        l1_perm = log1.view(B, J, M)[:, perm_j][:, :, perm_m]
        l2_grid = log2.view(B, J, M)
        valid_p = ~p_in[7]
        assert torch.allclose(l1_perm[valid_p], l2_grid[valid_p], atol=1e-5), (
            f"[{ax_type}] Max equivariance diff: {(l1_perm[valid_p] - l2_grid[valid_p]).abs().max().item()}"
        )
        assert (l2_grid[~valid_p] == float('-inf')).all()


def test_f4_masking_no_leakage_and_fp32_autocast():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for ax_type in ['trop', 'softmax']:
        # 1. All-masked row/col outputs exact 0 from _AxialAxisAttn
        attn = _AxialAxisAttn(32, n_heads=4, attn_type=ax_type).to(device)
        attn.set_tau(0.01)
        h = torch.randn(3, 5, 32, device=device, requires_grad=True)
        m1d = torch.zeros(3, 5, dtype=torch.bool, device=device)
        m1d[0, :] = True   # completely masked sequence
        m1d[1, 2] = True   # single masked item
        out = attn(h, m1d)
        assert (out[0] == 0.0).all(), f"[{ax_type}] All-masked sequence must output exact 0!"
        assert (out[1, 2] == 0.0).all(), f"[{ax_type}] Masked position must output exact 0!"

        # 2. Zero leakage from masked pairs into valid pairs + fp16 autocast stability (fp32 LSE)
        blk = AxialPairBlock(in_dim=64, axial_dim=32, n_heads=4, axial_type=ax_type).to(device)
        blk.set_tau(0.01)  # extreme small tau that would overflow fp16 without fp32 LSE!

        pair_feat1 = (torch.randn(2, 4, 3, 64, device=device) * 8.0).detach().requires_grad_(True)
        mask = torch.zeros(2, 4, 3, dtype=torch.bool, device=device)
        mask[0, 1, :] = True   # entire job row masked
        mask[0, :, 2] = True   # entire machine col masked
        mask[1, 0, 1] = True   # individual pair masked

        pair_feat2 = pair_feat1.detach().clone()
        # Corrupt masked entries with huge values -> valid outputs must not change at all!
        pair_feat2[mask] = 9999.0

        with torch.amp.autocast(device_type=device, enabled=(device == 'cuda')):
            z1 = blk(pair_feat1, mask)
            z2 = blk(pair_feat2, mask)
            loss = z1[~mask].sum()
        loss.backward()

        assert torch.isfinite(z1).all(), f"[{ax_type}] Non-finite forward under autocast & tau=0.01!"
        assert torch.isfinite(pair_feat1.grad).all(), f"[{ax_type}] Non-finite grad under autocast & tau=0.01!"
        assert (pair_feat1.grad[mask] == 0.0).all(), f"[{ax_type}] Masked pairs leaked gradient!"
        assert torch.allclose(z1[~mask], z2[~mask], atol=1e-5), (
            f"[{ax_type}] Masked pairs leaked into valid outputs!"
        )


def test_bit_exact_with_ts_v2_on_100_instances():
    """When all 4 new flags are False, logits on 100 instances are bit-exact (atol=1e-6) with TS_v2."""
    n_j, n_m, E = 10, 5, 100
    gen_cfg = SimpleNamespace(
        op_per_job=0, low=1, high=99, data_suffix='mix',
        op_per_mch_min=1, op_per_mch_max=n_m
    )
    np.random.seed(1234)
    jls, pts, rts, tts, sts, mks, mts = [], [], [], [], [], [], []
    for i in range(E):
        vmask = i % 16
        jl, pt, _, rt, tt, st, mk, mt = instance_generator(
            gen_cfg, n_j, n_m,
            flag_ready=bool(vmask & 1), flag_setup=bool(vmask & 2),
            flag_main=bool(vmask & 4), flag_trans=bool(vmask & 8),
        )
        jls.append(jl); pts.append(pt); rts.append(rt); tts.append(tt)
        sts.append(st); mks.append(mk); mts.append(mt)

    env_ref = MultiFJSSPEnv(n_j, n_m, use_tsr=True)
    env_off = MultiFJSSPEnv(n_j, n_m, use_tsr=True, use_waste=False, use_pressure=False)
    s_ref = env_ref.set_initial_data(jls, pts, rts, tts, sts, mks, mts)
    s_off = env_off.set_initial_data(jls, pts, rts, tts, sts, mks, mts)

    assert torch.equal(s_ref.fea_j_tensor, s_off.fea_j_tensor)
    assert torch.equal(s_ref.fea_m_tensor, s_off.fea_m_tensor)
    assert torch.equal(s_ref.fea_pairs_tensor, s_off.fea_pairs_tensor)
    assert torch.equal(s_ref.fea_all_pairs_tensor, s_off.fea_all_pairs_tensor)

    cfg_v2_legacy = SimpleNamespace(
        device='cpu', fea_j_input_dim=2, fea_m_input_dim=4, fea_e_input_dim=3,
        num_layer=2, hidden_dim=128, multi_head=8, dropout_prob=0.0,
        num_mlp_layers_actor=3, hidden_dim_actor=256,
        use_tsr=True, attn_type='tda', polarity='both',
        bias_type='chain', use_edge_q=True, head_type='mlp',
    )
    cfg_flags_off = SimpleNamespace(
        **vars(cfg_v2_legacy),
        use_waste=False, use_regret=False, use_pressure=False,
        use_axial=False, axial_type='trop', axial_dim=32,
    )

    torch.manual_seed(777)
    m_ref = ScheduleFormer(cfg_v2_legacy).eval()
    m_ref.set_tau(0.08)

    torch.manual_seed(777)
    m_off = ScheduleFormer(cfg_flags_off).eval()
    m_off.set_tau(0.08)

    assert list(m_ref.state_dict().keys()) == list(m_off.state_dict().keys())
    for k in m_ref.state_dict():
        assert torch.equal(m_ref.state_dict()[k], m_off.state_dict()[k])

    with torch.no_grad():
        pi1, log1 = m_ref(
            s_ref.fea_j_tensor.cpu(), s_ref.op_full_mask_tensor.cpu(), s_ref.mc_full_mask_tensor.cpu(),
            s_ref.process_relation_tensor.cpu(), s_ref.fea_all_pairs_tensor.cpu(),
            s_ref.candidate_tensor.cpu(), s_ref.fea_m_tensor.cpu(),
            s_ref.dynamic_pair_mask_tensor.cpu(), s_ref.fea_pairs_tensor.cpu(),
            return_logits=True,
        )
        pi2, log2 = m_off(
            s_off.fea_j_tensor.cpu(), s_off.op_full_mask_tensor.cpu(), s_off.mc_full_mask_tensor.cpu(),
            s_off.process_relation_tensor.cpu(), s_off.fea_all_pairs_tensor.cpu(),
            s_off.candidate_tensor.cpu(), s_off.fea_m_tensor.cpu(),
            s_off.dynamic_pair_mask_tensor.cpu(), s_off.fea_pairs_tensor.cpu(),
            return_logits=True,
        )
    valid = ~s_ref.dynamic_pair_mask_tensor.cpu().reshape(E, -1)
    max_diff = (log1[valid] - log2[valid]).abs().max().item()
    assert max_diff <= 1e-6, f"Bit-exact check failed: max_diff={max_diff}"
    assert torch.equal(pi1, pi2)
    print(f"Bit-exact check on 100 instances PASSED (max logit diff = {max_diff:.2e})")


def test_parameter_budget_report():
    base_sf = dict(
        device='cpu', fea_j_input_dim=2, fea_m_input_dim=4, fea_e_input_dim=3,
        num_layer=2, hidden_dim=128, multi_head=8, dropout_prob=0.0,
        num_mlp_layers_actor=3, hidden_dim_actor=256,
    )
    ts_v2 = dict(
        **base_sf, use_tsr=True, attn_type='tda', polarity='both',
        bias_type='chain', use_edge_q=True, head_type='mlp',
    )

    configs_to_check = [
        ("SchedFormer (original)", dict(**base_sf, use_tsr=False, attn_type='softmax')),
        ("TS_v2_noRoPE (baseline)", dict(**ts_v2)),
        ("TS_v2 + F1 (waste)", dict(**ts_v2, use_waste=True)),
        ("TS_v2 + F2 (regret)", dict(**ts_v2, use_regret=True)),
        ("TS_v2 + F3 (pressure)", dict(**ts_v2, use_pressure=True)),
        ("Stage A: TS_v2 + F1+F2+F3", dict(**ts_v2, use_waste=True, use_regret=True, use_pressure=True)),
        ("TS_v2 + F4 (axial=32, trop)", dict(**ts_v2, use_axial=True, axial_type='trop', axial_dim=32)),
        ("Stage B (Full, trop, d=32)", dict(**ts_v2, use_waste=True, use_regret=True, use_pressure=True,
                                            use_axial=True, axial_type='trop', axial_dim=32)),
        ("Stage B (Full, softmax, d=32)", dict(**ts_v2, use_waste=True, use_regret=True, use_pressure=True,
                                               use_axial=True, axial_type='softmax', axial_dim=32)),
    ]

    counts = {}
    print("\n=== PARAMETER BUDGET REPORT ===")
    for name, kw in configs_to_check:
        m = ScheduleFormer(SimpleNamespace(**kw))
        cnt = sum(p.numel() for p in m.parameters())
        counts[name] = cnt
        print(f"  {name:<32}: {cnt:>10,d} ({cnt/1e6:.4f}M)")

    sf_params = counts["SchedFormer (original)"]
    full_params = counts["Stage B (Full, trop, d=32)"]
    assert full_params <= sf_params, f"BUDGET EXCEEDED: {full_params} > {sf_params}"
    assert full_params <= 1_874_000, f"BUDGET EXCEEDED 1.874M: {full_params}"


if __name__ == '__main__':
    test_f4_job_and_machine_equivariance()
    test_f4_masking_no_leakage_and_fp32_autocast()
    test_bit_exact_with_ts_v2_on_100_instances()
    test_parameter_budget_report()
    print("F4 (--use_axial) + BIT-EXACT + BUDGET ALL TESTS PASSED")
