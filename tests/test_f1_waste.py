import copy
from types import SimpleNamespace
import numpy as np
import torch

from data_utils import instance_generator
from SFEnv import MultiFJSSPEnv
from model.SchedFormer import ScheduleFormer


def _sample_batch(E, n_j, n_m, fR, fS, fM, fT, seed=0):
    np.random.seed(seed)
    gen_cfg = SimpleNamespace(
        op_per_job=0, low=1, high=99, data_suffix='mix',
        op_per_mch_min=1, op_per_mch_max=n_m
    )
    jls, pts, rts, tts, sts, mks, mts = [], [], [], [], [], [], []
    for _ in range(E):
        jl, pt, _, rt, tt, st, mk, mt = instance_generator(
            gen_cfg, n_j, n_m, flag_ready=fR, flag_setup=fS, flag_main=fM, flag_trans=fT
        )
        jls.append(jl)
        pts.append(pt)
        rts.append(rt)
        tts.append(tt)
        sts.append(st)
        mks.append(mk)
        mts.append(mt)
    return jls, pts, rts, tts, sts, mks, mts


def _compute_lavg(env, e):
    at_sum = float(np.sum(env.true_mch_free_time[e]))
    unsched_mask = (env.op_scheduled_flag[e] == 0)
    min_pt_sum = float(np.sum(env.true_op_min_pt[e][unsched_mask]))
    return (at_sum + min_pt_sum) / env.number_of_machines


def test_f1_lavg_invariant_and_nonnegative_16variants_1000steps():
    """
    F1 Unit Test:
    - Run across all 16 variants, >1000 random steps total (16 variants * 3 envs * 25 steps = 1200 steps).
    - Verify due_after matches _maintenance_due_mask after incrementing cnt.
    - Verify waste >= 0 for every feasible pair (stop immediately if violated).
    - Verify Lavg_{t+1} - Lavg_t == true_waste_ijm / M upon actual dispatch.
    - Verify infeasible & non-candidate conventions (-1.0).
    """
    rng = np.random.default_rng(20261219)
    n_j, n_m, E = 5, 5, 3  # 25 steps per env * 3 envs * 16 variants = 1200 steps
    total_steps_checked = 0

    for vmask in range(16):
        fR = bool(vmask & 1)
        fS = bool(vmask & 2)
        fM = bool(vmask & 4)
        fT = bool(vmask & 8)
        data = _sample_batch(E, n_j, n_m, fR, fS, fM, fT, seed=500 + vmask)
        env = MultiFJSSPEnv(n_j, n_m, use_tsr=True, use_waste=True)
        state = env.set_initial_data(*data)

        assert state.fea_pairs_tensor.shape == (E, n_j, n_m, 5)
        assert state.fea_all_pairs_tensor.shape == (E, env.number_of_ops, n_m, 5)

        while not env.done().all():
            # 1. Verify due_after formula vs _maintenance_due_mask
            k = env.true_maint_k
            due_formula = (env.mch_ops_since_maint + 1 == k) & (k > 0)
            saved_cnt = env.mch_ops_since_maint.copy()
            env.mch_ops_since_maint = saved_cnt + 1
            e_grid, m_grid = np.indices((E, n_m))
            due_method = env._maintenance_due_mask(e_grid, m_grid)
            env.mch_ops_since_maint = saved_cnt
            assert np.array_equal(due_formula, due_method), (
                f"due_after mismatch on variant {vmask}: {due_formula} vs {due_method}"
            )

            # 2. Check waste >= 0 on valid pairs and -1.0 on invalid / non-candidate pairs
            valid_mask = ~env.dynamic_pair_mask
            valid_wastes = env.fea_pairs[..., 4][valid_mask]
            assert np.all(valid_wastes >= -1e-12), (
                f"VIOLATION: negative waste {valid_wastes.min()} on variant {vmask}"
            )
            assert np.all(env.fea_pairs[..., 4][env.dynamic_pair_mask] == -1.0)
            assert np.all(env.fea_pairs[..., 0][env.dynamic_pair_mask] == 0.0)

            cand_set_per_env = [set(env.candidate[e, ~env.mask[e]].tolist()) for e in range(E)]
            for e in range(E):
                for op in range(env.number_of_ops):
                    if op not in cand_set_per_env[e]:
                        assert np.all(env.fea_all_pairs[e, op, :, 4] == -1.0)

            # 3. Record Lavg before step and pick random feasible action per env
            lavg_before = [_compute_lavg(env, e) for e in range(E)]
            actions = np.zeros(E, dtype=int)
            chosen_wastes = np.zeros(E, dtype=float)
            for e in range(E):
                valid_acts = np.flatnonzero(~env.dynamic_pair_mask[e].reshape(-1))
                act = int(rng.choice(valid_acts))
                actions[e] = act
                j, m = act // n_m, act % n_m
                chosen_wastes[e] = float(env.fea_pairs[e, j, m, 4]) * env.pt_upper_bound

            env.step(actions)

            for e in range(E):
                lavg_after = _compute_lavg(env, e)
                diff = lavg_after - lavg_before[e]
                expected = chosen_wastes[e] / n_m
                assert np.isclose(diff, expected, atol=1e-7), (
                    f"Variant {vmask} env {e}: dLavg={diff} != waste/M={expected}"
                )
                total_steps_checked += 1

    assert total_steps_checked >= 1000, f"Expected >=1000 steps, got {total_steps_checked}"
    print(f"Checked {total_steps_checked} random dispatch steps across all 16 variants.")


def test_f1_model_forward_and_off_flag_shapes():
    n_j, n_m, E = 4, 3, 2
    data = _sample_batch(E, n_j, n_m, True, True, True, True, seed=11)
    env_on = MultiFJSSPEnv(n_j, n_m, use_tsr=True, use_waste=True)
    s_on = env_on.set_initial_data(*data)

    cfg = SimpleNamespace(
        device='cpu', fea_j_input_dim=2, fea_m_input_dim=4, fea_e_input_dim=3,
        num_layer=2, hidden_dim=32, multi_head=4, dropout_prob=0.0,
        num_mlp_layers_actor=3, hidden_dim_actor=64,
        use_tsr=True, attn_type='tda', polarity='both',
        bias_type='chain', use_edge_q=True, head_type='mlp',
        use_waste=True,
    )
    model = ScheduleFormer(cfg)
    model.set_tau(0.08)
    pi, logits = model(
        s_on.fea_j_tensor.cpu(), s_on.op_full_mask_tensor.cpu(), s_on.mc_full_mask_tensor.cpu(),
        s_on.process_relation_tensor.cpu(), s_on.fea_all_pairs_tensor.cpu(),
        s_on.candidate_tensor.cpu(), s_on.fea_m_tensor.cpu(),
        s_on.dynamic_pair_mask_tensor.cpu(), s_on.fea_pairs_tensor.cpu(),
        return_logits=True,
    )
    assert pi.shape == (E, n_j * n_m)
    assert torch.isfinite(pi).all()


if __name__ == '__main__':
    test_f1_lavg_invariant_and_nonnegative_16variants_1000steps()
    test_f1_model_forward_and_off_flag_shapes()
    print("F1 (--use_waste) ALL TESTS PASSED")
