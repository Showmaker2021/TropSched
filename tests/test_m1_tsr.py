import copy
from types import SimpleNamespace
import numpy as np
import torch

from data_utils import instance_generator
from params import configs
from SFEnv import MultiFJSSPEnv
from model.SchedFormer import ScheduleFormer


def _sample_batch(E, n_j, n_m, flag_ready, flag_setup, flag_maint, flag_trans, seed=0):
    np.random.seed(seed)
    gen_cfg = SimpleNamespace(op_per_job=0, low=1, high=99, data_suffix='mix', op_per_mch_min=1, op_per_mch_max=n_m)
    job_lengths, op_pts, rts, tts, sts, mks, mts = [], [], [], [], [], [], []
    for _ in range(E):
        jl, op_pt, _, rt, tt, st, mk, mt = instance_generator(
            gen_cfg, n_j, n_m,
            flag_ready=flag_ready, flag_setup=flag_setup,
            flag_main=flag_maint, flag_trans=flag_trans,
        )
        job_lengths.append(jl)
        op_pts.append(op_pt)
        rts.append(rt)
        tts.append(tt)
        sts.append(st)
        mks.append(mk)
        mts.append(mt)
    return job_lengths, op_pts, rts, tts, sts, mks, mts


def _longest_path_makespan(n_ops, job_length, op_pt, rt, tt, st, mk, mt, seq):
    """
    Build explicit constraint DAG G_sigma per §3.2 and compute longest path s -> t.
    seq: list of (op, mch) in execution order (a valid topological order).
    """
    first_op = np.concatenate([[0], np.cumsum(job_length)[:-1]])
    op_to_job = np.repeat(np.arange(len(job_length)), job_length)
    assigned_mch = {}
    mch_seq = {}
    for op, mch in seq:
        assigned_mch[op] = mch
        mch_seq.setdefault(mch, []).append(op)

    # Predecessors for each op: list of (pred_op_or_-1_for_source, weight)
    preds = {op: [] for op in range(n_ops)}
    for j, fop in enumerate(first_op):
        preds[fop].append((-1, float(rt[j])))
        for k in range(1, job_length[j]):
            p = int(fop + k - 1)
            o = int(fop + k)
            w = float(op_pt[p, assigned_mch[p]]) + float(tt[assigned_mch[p], assigned_mch[o]])
            preds[o].append((p, w))

    for mch, ops_on_m in mch_seq.items():
        if ops_on_m:
            preds[ops_on_m[0]].append((-1, 0.0))
        for idx in range(1, len(ops_on_m)):
            p = ops_on_m[idx - 1]
            o = ops_on_m[idx]
            pos_p = idx  # 1-indexed position in pi_m
            maint = float(mt[mch]) if (mk[mch] > 0 and pos_p % int(mk[mch]) == 0) else 0.0
            w = float(op_pt[p, mch]) + maint + float(st[p, o, mch])
            preds[o].append((p, w))

    S = {}
    cmax = 0.0
    for op, mch in seq:
        s_val = 0.0
        for p, w in preds[op]:
            base = 0.0 if p == -1 else S[p]
            s_val = max(s_val, base + w)
        S[op] = s_val
        cmax = max(cmax, s_val + float(op_pt[op, mch]))
    return cmax


def test_Ta_theorem1_longest_path_matches_simulator():
    """T-a: G_sigma longest-path equals simulator makespan across all 16 variants."""
    rng = np.random.default_rng(42)
    n_j, n_m = 5, 4
    E = 8  # 8 * 16 = 128 random schedules across all 16 variants
    for mask_bits in range(16):
        fR = bool(mask_bits & 1)
        fS = bool(mask_bits & 2)
        fM = bool(mask_bits & 4)
        fT = bool(mask_bits & 8)
        data = _sample_batch(E, n_j, n_m, fR, fS, fM, fT, seed=100 + mask_bits)
        env = MultiFJSSPEnv(n_j, n_m, use_tsr=True)
        env.set_initial_data(*data)
        seqs = [[] for _ in range(E)]

        while not env.done().all():
            actions = np.zeros(E, dtype=int)
            for e in range(E):
                valid = np.flatnonzero(~env.dynamic_pair_mask[e].reshape(-1))
                act = int(rng.choice(valid))
                actions[e] = act
                j = act // n_m
                m = act % n_m
                op = int(env.candidate[e, j])
                seqs[e].append((op, m))
            env.step(actions)

        for e in range(E):
            lp_cmax = _longest_path_makespan(
                env.number_of_ops, data[0][e], data[1][e],
                data[2][e], data[3][e], data[4][e], data[5][e], data[6][e],
                seqs[e]
            )
            assert np.isclose(lp_cmax, env.current_makespan[e], atol=1e-6), (
                f"Variant {mask_bits} env {e}: G_sigma={lp_cmax} vs sim={env.current_makespan[e]}"
            )


def test_Tb_closed_form_tsr_matches_bruteforce_dag():
    """T-b: Closed-form r, q, LB0, slack match explicit brute-force DAG computation at every step."""
    rng = np.random.default_rng(7)
    n_j, n_m, E = 5, 4, 10
    data = _sample_batch(E, n_j, n_m, True, True, True, True, seed=2026)
    env = MultiFJSSPEnv(n_j, n_m, use_tsr=True)
    state = env.set_initial_data(*data)

    assert state.fea_j_tensor.shape == (E, env.number_of_ops, 5)
    assert state.fea_pairs_tensor.shape == (E, n_j, n_m, 4)
    assert state.fea_all_pairs_tensor.shape == (E, env.number_of_ops, n_m, 4)

    while not env.done().all():
        for e in range(E):
            # Brute-force r, q, LB0 on partial graph G_t (no machine arcs for unscheduled ops)
            bf_r = np.zeros(env.number_of_ops)
            bf_q = np.zeros(env.number_of_ops)
            bf_lb0 = float(np.max(env.true_op_ct[e]))
            for j in range(n_j):
                fop = int(env.job_first_op_id[e, j])
                lop = int(env.job_last_op_id[e, j])
                cand = int(env.candidate[e, j])
                if not env.mask[e, j]:
                    cur_r = float(env.true_candidate_free_time[e, j])
                    for k in range(cand, lop + 1):
                        bf_r[k] = cur_r
                        p_k = float(np.min(data[1][e][k][data[1][e][k] > 0]))
                        bf_q[k] = sum(
                            float(np.min(data[1][e][m][data[1][e][m] > 0]))
                            for m in range(k + 1, lop + 1)
                        )
                        bf_lb0 = max(bf_lb0, bf_r[k] + p_k + bf_q[k])
                        cur_r += p_k

            assert np.isclose(env.true_LB0[e], bf_lb0, atol=1e-6)
            for k in range(env.number_of_ops):
                if env.op_scheduled_flag[e, k] == 0:
                    assert np.isclose(env.true_r[e, k], bf_r[k], atol=1e-6)
                    assert np.isclose(env.true_q[e, k], bf_q[k], atol=1e-6)
                    p_k = float(env.true_op_min_pt[e, k])
                    j = int(env.op_to_job[e, k])
                    assert np.isclose(env.true_slack_job[e, j], bf_lb0 - (bf_r[k] + p_k + bf_q[k]), atol=1e-6)
                else:
                    assert env.fea_j[e, k, 2] == 0.0
                    assert env.fea_j[e, k, 3] == 0.0
                    assert env.fea_j[e, k, 4] == 0.0

        actions = np.array([
            int(rng.choice(np.flatnonzero(~env.dynamic_pair_mask[e].reshape(-1))))
            for e in range(E)
        ])
        env.step(actions)


def test_Tc_proposition5_exact_delta_lb0():
    """T-c: Stepping candidate (j, m) yields LB0_{t+1} == max(LB0_t, EFT_jm + q_cand)."""
    n_j, n_m, E = 4, 3, 4
    data = _sample_batch(E, n_j, n_m, True, True, True, True, seed=333)
    env = MultiFJSSPEnv(n_j, n_m, use_tsr=True)
    env.set_initial_data(*data)

    # Advance a few steps first so maintenance/setup/transport are active
    rng = np.random.default_rng(99)
    for _ in range(5):
        actions = np.array([
            int(rng.choice(np.flatnonzero(~env.dynamic_pair_mask[e].reshape(-1))))
            for e in range(E)
        ])
        env.step(actions)

    for e in range(E):
        lb0_t = float(env.true_LB0[e])
        valid = np.flatnonzero(~env.dynamic_pair_mask[e].reshape(-1))
        for act in valid:
            j, m = int(act // n_m), int(act % n_m)
            cand = int(env.candidate[e, j])
            q_cand = float(env.true_q[e, cand])
            true_eft = (env.pair_free_after_const_time[e, j, m] + env.candidate_pt[e, j, m]) * env.pt_upper_bound

            env_copy = copy.deepcopy(env)
            actions = np.array([
                int(np.flatnonzero(~env.dynamic_pair_mask[k].reshape(-1))[0])
                for k in range(E)
            ])
            actions[e] = act
            env_copy.step(actions)

            expected_lb0 = max(lb0_t, true_eft + q_cand)
            assert np.isclose(env_copy.true_LB0[e], expected_lb0, atol=1e-6)

            expected_dlb = max(0.0, true_eft + q_cand - lb0_t) / env.pt_upper_bound
            assert np.isclose(env.fea_pairs[e, j, m, 3], expected_dlb, atol=1e-6)


def test_Te_bit_exact_when_tsr_disabled():
    """T-e: With use_tsr=False, ScheduleFormer output is bit-exact and shapes match original (2/4/3)."""
    n_j, n_m, E = 5, 4, 4
    data = _sample_batch(E, n_j, n_m, True, True, True, True, seed=777)

    env_default = MultiFJSSPEnv(n_j, n_m)  # default configs.use_tsr=False
    env_off = MultiFJSSPEnv(n_j, n_m, use_tsr=False)
    s1 = env_default.set_initial_data(*data)
    s2 = env_off.set_initial_data(*data)

    assert s1.fea_j_tensor.shape[-1] == 2
    assert s1.fea_pairs_tensor.shape[-1] == 3
    assert s1.fea_all_pairs_tensor.shape[-1] == 3
    assert torch.equal(s1.fea_j_tensor, s2.fea_j_tensor)
    assert torch.equal(s1.fea_pairs_tensor, s2.fea_pairs_tensor)

    cfg = SimpleNamespace(
        device='cpu',
        fea_j_input_dim=2,
        fea_m_input_dim=4,
        fea_e_input_dim=3,
        num_layer=2,
        hidden_dim=64,
        multi_head=4,
        dropout_prob=0.0,
        num_mlp_layers_actor=3,
        hidden_dim_actor=128,
        use_tsr=False,
    )
    torch.manual_seed(0)
    model = ScheduleFormer(cfg)
    model.eval()
    with torch.no_grad():
        pi1 = model(
            s1.fea_j_tensor.cpu(), s1.op_full_mask_tensor.cpu(), s1.mc_full_mask_tensor.cpu(),
            s1.process_relation_tensor.cpu(), s1.fea_all_pairs_tensor.cpu(),
            s1.candidate_tensor.cpu(), s1.fea_m_tensor.cpu(),
            s1.dynamic_pair_mask_tensor.cpu(), s1.fea_pairs_tensor.cpu(),
        )
        pi2 = model(
            s2.fea_j_tensor.cpu(), s2.op_full_mask_tensor.cpu(), s2.mc_full_mask_tensor.cpu(),
            s2.process_relation_tensor.cpu(), s2.fea_all_pairs_tensor.cpu(),
            s2.candidate_tensor.cpu(), s2.fea_m_tensor.cpu(),
            s2.dynamic_pair_mask_tensor.cpu(), s2.fea_pairs_tensor.cpu(),
        )
    assert torch.allclose(pi1, pi2, atol=1e-6)

    # Also verify ScheduleFormer forward with use_tsr=True
    env_tsr = MultiFJSSPEnv(n_j, n_m, use_tsr=True)
    s_tsr = env_tsr.set_initial_data(*data)
    cfg_tsr = copy.copy(cfg)
    cfg_tsr.use_tsr = True
    model_tsr = ScheduleFormer(cfg_tsr)
    model_tsr.eval()
    with torch.no_grad():
        pi_tsr = model_tsr(
            s_tsr.fea_j_tensor.cpu(), s_tsr.op_full_mask_tensor.cpu(), s_tsr.mc_full_mask_tensor.cpu(),
            s_tsr.process_relation_tensor.cpu(), s_tsr.fea_all_pairs_tensor.cpu(),
            s_tsr.candidate_tensor.cpu(), s_tsr.fea_m_tensor.cpu(),
            s_tsr.dynamic_pair_mask_tensor.cpu(), s_tsr.fea_pairs_tensor.cpu(),
        )
    assert pi_tsr.shape == (E, n_j * n_m)
    assert torch.isfinite(pi_tsr).all()


if __name__ == '__main__':
    test_Ta_theorem1_longest_path_matches_simulator()
    print("T-a PASSED")
    test_Tb_closed_form_tsr_matches_bruteforce_dag()
    print("T-b PASSED")
    test_Tc_proposition5_exact_delta_lb0()
    print("T-c PASSED")
    test_Te_bit_exact_when_tsr_disabled()
    print("T-e PASSED")
