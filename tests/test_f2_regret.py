from types import SimpleNamespace
import torch

from model.SchedFormer import ScheduleFormer, compute_pair_regret


def _permute_jobs_inputs(fea_j, op_mask, rel, fea_all, cand, dyn_mask, fea_pairs, perm_j, O):
    """Permute J jobs (each of length O operations) consistently across all state tensors."""
    B = fea_j.size(0)
    J = perm_j.numel()
    M = rel.size(-1)

    fea_j_p = fea_j.view(B, J, O, -1)[:, perm_j].reshape(B, J * O, -1)
    op_mask_p = op_mask.view(B, J, O)[:, perm_j].reshape(B, J * O)
    rel_p = rel.view(B, J, O, M)[:, perm_j].reshape(B, J * O, M)
    fea_all_p = fea_all.view(B, J, O, M, -1)[:, perm_j].reshape(B, J * O, M, -1)

    # Remap candidate global operation indices: within job j, local offset is cand[:, j] - j*O
    orig_j_ids = torch.arange(J, device=cand.device).unsqueeze(0)
    local_offset = cand - orig_j_ids * O
    local_offset_p = local_offset[:, perm_j]
    cand_p = local_offset_p + orig_j_ids * O

    dyn_mask_p = dyn_mask[:, perm_j, :]
    fea_pairs_p = fea_pairs[:, perm_j, :, :]
    return fea_j_p, op_mask_p, rel_p, fea_all_p, cand_p, dyn_mask_p, fea_pairs_p


def test_f2_regret_values_and_no_nan_edge_cases():
    torch.manual_seed(2026)
    B, J, M = 3, 5, 4
    fea_pairs = torch.rand(B, J, M, 4) * 10.0
    mask = torch.zeros(B, J, M, dtype=torch.bool)
    # Mask an entire job row, an entire machine column, and an entire batch element
    mask[0, 1, :] = True
    mask[0, :, 2] = True
    mask[1, :, :] = True
    mask[2, 0, 1] = True
    fea_pairs[mask] = -1.0
    fea_pairs[..., 0][mask] = 0.0

    fea_pairs.requires_grad_(True)
    regret = compute_pair_regret(fea_pairs, mask)
    assert regret.shape == (B, J, M, 2)
    assert torch.isfinite(regret).all(), "NaN/Inf in regret!"
    assert (regret >= -1e-7).all(), "Negative regret found!"
    assert (regret[mask] == 0.0).all(), "Infeasible pairs must have regret == 0!"
    assert (regret[0, 1, :, :] == 0.0).all(), "All-masked row must have regret == 0!"
    assert (regret[0, :, 2, :] == 0.0).all(), "All-masked col must have regret == 0!"
    assert (regret[1] == 0.0).all(), "All-masked batch must have regret == 0!"

    # Gradient finiteness check
    loss = regret.sum()
    loss.backward()
    assert torch.isfinite(fea_pairs.grad).all(), "NaN/Inf in regret gradient!"


def test_f2_job_permutation_equivariance():
    torch.manual_seed(99)
    B, J, O, M = 2, 5, 4, 3
    N = J * O

    fea_j = torch.rand(B, N, 5)
    fea_m = torch.rand(B, M, 4)
    fea_all = torch.rand(B, N, M, 5)
    fea_pairs = torch.rand(B, J, M, 5)
    op_mask = torch.zeros(B, N, dtype=torch.bool)
    op_mask[:, :O] = True  # Job 0 finished
    mc_mask = torch.ones(B, M, dtype=torch.bool)
    rel = (torch.rand(B, N, M) > 0.25)
    rel[:, :O, :] = False
    # Ensure at least one valid pair overall
    rel[:, O, 0] = True

    cand = torch.tensor([[j * O + (j % O) for j in range(J)] for _ in range(B)], dtype=torch.long)
    dyn_mask = torch.zeros(B, J, M, dtype=torch.bool)
    for b in range(B):
        for j in range(J):
            dyn_mask[b, j] = ~rel[b, cand[b, j]]
    dyn_mask[:, 0, :] = True

    perm_j = torch.tensor([3, 0, 4, 1, 2], dtype=torch.long)

    # 1. Direct regret equivariance
    reg1 = compute_pair_regret(fea_pairs, dyn_mask)
    reg2 = compute_pair_regret(fea_pairs[:, perm_j], dyn_mask[:, perm_j])
    assert torch.allclose(reg1[:, perm_j], reg2, atol=1e-6), "Regret not equivariant to job permutation!"

    # 2. End-to-end model logit equivariance under job permutation
    cfg = SimpleNamespace(
        device='cpu', fea_j_input_dim=2, fea_m_input_dim=4, fea_e_input_dim=3,
        num_layer=2, hidden_dim=32, multi_head=4, dropout_prob=0.0,
        num_mlp_layers_actor=3, hidden_dim_actor=64,
        use_tsr=True, use_waste=True, use_regret=True,
        attn_type='tda', polarity='both', bias_type='chain',
        use_edge_q=True, head_type='mlp',
    )
    model = ScheduleFormer(cfg)
    model.eval()
    model.set_tau(0.08)

    inputs_p = _permute_jobs_inputs(fea_j, op_mask, rel, fea_all, cand, dyn_mask, fea_pairs, perm_j, O)
    with torch.no_grad():
        pi1, logits1 = model(fea_j, op_mask, mc_mask, rel, fea_all, cand, fea_m, dyn_mask, fea_pairs, return_logits=True)
        pi2, logits2 = model(
            inputs_p[0], inputs_p[1], mc_mask, inputs_p[2], inputs_p[3],
            inputs_p[4], fea_m, inputs_p[5], inputs_p[6], return_logits=True
        )

    l1_jm = logits1.view(B, J, M)[:, perm_j, :]
    l2_jm = logits2.view(B, J, M)
    valid_p = ~inputs_p[5]
    assert torch.allclose(l1_jm[valid_p], l2_jm[valid_p], atol=1e-5), (
        f"Max logit diff under job perm: {(l1_jm[valid_p] - l2_jm[valid_p]).abs().max().item()}"
    )
    assert (l2_jm[~valid_p] == float('-inf')).all()


if __name__ == '__main__':
    test_f2_regret_values_and_no_nan_edge_cases()
    test_f2_job_permutation_equivariance()
    print("F2 (--use_regret) ALL TESTS PASSED")
