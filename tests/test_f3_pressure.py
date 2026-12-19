import json
import os
import subprocess
import sys
from types import SimpleNamespace
import numpy as np

from data_utils import instance_generator
from SFEnv import MultiFJSSPEnv


CPSAT_WORKER_CODE = r"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from ortools.sat.python import cp_model


def solve_completion_cpsat(args):
    item, time_limit = args
    job_length = item['job_length']
    op_pt = item['op_pt']
    rt = item['rt']
    tt = item['tt']
    st = item['st']
    mk = item['mk']
    mt = item['mt']
    scheduled = item['scheduled']
    at_m = item['at_m']
    mch_last_op = item['mch_last_op']
    cnt0 = item['cnt0']
    cand_ft = item['cand_ft']
    job_last_mch = item['job_last_mch']
    max_done_c = item['max_done_c']
    horizon = int(item['greedy_ub']) + 50

    J = len(job_length)
    N = len(op_pt)
    M = len(op_pt[0])

    unsched = [o for o in range(N) if not scheduled[o]]
    if not unsched:
        return max_done_c, max_done_c, "OPTIMAL"

    has_S = any(st[u][v][m] > 0 for u in range(N) for v in range(N) for m in range(M))
    has_M = any(k > 0 and d > 0 for k, d in zip(mk, mt))
    has_T = any(tt[m1][m2] > 0 for m1 in range(M) for m2 in range(M))

    model = cp_model.CpModel()
    start = {}
    end = {}
    x = {}
    opt_iv = {m: [] for m in range(M)}

    for o in unsched:
        start[o] = model.NewIntVar(0, horizon, f"s_{o}")
        end[o] = model.NewIntVar(0, horizon, f"e_{o}")
        elig = [m for m in range(M) if op_pt[o][m] > 0]
        lits = []
        for m in elig:
            lit = model.NewBoolVar(f"x_{o}_{m}")
            x[(o, m)] = lit
            lits.append(lit)
            dur = int(op_pt[o][m])
            model.Add(start[o] >= int(at_m[m])).OnlyEnforceIf(lit)
            iv = model.NewOptionalIntervalVar(start[o], dur, end[o], lit, f"iv_{o}_{m}")
            opt_iv[m].append(iv)
        model.AddExactlyOne(lits)

    fop = 0
    for j in range(J):
        j_ops = [o for o in range(fop, fop + job_length[j]) if not scheduled[o]]
        fop += job_length[j]
        if not j_ops:
            continue
        first_u = j_ops[0]
        prev_m = job_last_mch[j]
        if prev_m == -1:
            model.Add(start[first_u] >= int(rt[j]))
        else:
            for m in range(M):
                if (first_u, m) in x:
                    delay = int(tt[prev_m][m]) if has_T else 0
                    model.Add(start[first_u] >= int(cand_ft[j]) + delay).OnlyEnforceIf(x[(first_u, m)])

        for idx in range(len(j_ops) - 1):
            u, v = j_ops[idx], j_ops[idx + 1]
            if not has_T:
                model.Add(start[v] >= end[u])
            else:
                for m1 in range(M):
                    if (u, m1) not in x:
                        continue
                    for m2 in range(M):
                        if (v, m2) not in x:
                            continue
                        model.Add(start[v] >= end[u] + int(tt[m1][m2])).OnlyEnforceIf([x[(u, m1)], x[(v, m2)]])

    for m in range(M):
        u_m = [o for o in unsched if (o, m) in x]
        if not u_m:
            continue
        # Always add NoOverlap for strong energetic/time-tabling propagation
        model.AddNoOverlap(opt_iv[m])
        if has_S or has_M:
            arcs = []
            d_loop = model.NewBoolVar(f"dloop_{m}")
            arcs.append((0, 0, d_loop))
            for o in u_m:
                model.AddImplication(x[(o, m)], d_loop.Not())

            k_m = int(mk[m])
            md_m = int(mt[m])
            m_has_maint = (k_m > 0 and md_m > 0)
            max_rank = int(cnt0[m]) + len(u_m) + 1
            rank = {}
            is_maint = {}

            for idx_u, u in enumerate(u_m, start=1):
                arcs.append((idx_u, idx_u, x[(u, m)].Not()))
                if m_has_maint:
                    rank[u] = model.NewIntVar(0, max_rank, f"rk_{u}_{m}")
                    model.Add(rank[u] == 0).OnlyEnforceIf(x[(u, m)].Not())
                    rem = model.NewIntVar(0, k_m - 1, f"rem_{u}_{m}")
                    model.AddModuloEquality(rem, rank[u], k_m)
                    im = model.NewBoolVar(f"im_{u}_{m}")
                    is_maint[u] = im
                    rem_zero = model.NewBoolVar(f"rz_{u}_{m}")
                    model.Add(rem == 0).OnlyEnforceIf(rem_zero)
                    model.Add(rem >= 1).OnlyEnforceIf(rem_zero.Not())
                    model.AddBoolAnd([x[(u, m)], rem_zero]).OnlyEnforceIf(im)
                    model.AddBoolOr([x[(u, m)].Not(), rem_zero.Not()]).OnlyEnforceIf(im.Not())

                a0u = model.NewBoolVar(f"a0_{u}_{m}")
                arcs.append((0, idx_u, a0u))
                init_st = int(st[mch_last_op[m]][u][m]) if (has_S and mch_last_op[m] != -1) else 0
                model.Add(start[u] >= int(at_m[m]) + init_st).OnlyEnforceIf(a0u)
                if m_has_maint:
                    model.Add(rank[u] == int(cnt0[m]) + 1).OnlyEnforceIf(a0u)

                au0 = model.NewBoolVar(f"a_{u}_0_{m}")
                arcs.append((idx_u, 0, au0))

            for idx_u, u in enumerate(u_m, start=1):
                for idx_v, v in enumerate(u_m, start=1):
                    if u == v:
                        continue
                    auv = model.NewBoolVar(f"a_{u}_{v}_{m}")
                    arcs.append((idx_u, idx_v, auv))
                    st_uv = int(st[u][v][m]) if has_S else 0
                    if m_has_maint:
                        model.Add(rank[v] == rank[u] + 1).OnlyEnforceIf(auv)
                        model.Add(start[v] >= end[u] + st_uv + md_m * is_maint[u]).OnlyEnforceIf(auv)
                    else:
                        model.Add(start[v] >= end[u] + st_uv).OnlyEnforceIf(auv)

            model.AddCircuit(arcs)

    cmax = model.NewIntVar(int(max_done_c), horizon, "cmax")
    for o in unsched:
        model.Add(cmax >= end[o])
    if 'hint_mch' in item:
        for o_str, m_h in item['hint_mch'].items():
            o_i = int(o_str)
            for m in range(M):
                if (o_i, m) in x:
                    model.AddHint(x[(o_i, m)], 1 if m == m_h else 0)
        for o_str, s_h in item['hint_start'].items():
            o_i = int(o_str)
            if o_i in start:
                model.AddHint(start[o_i], int(s_h))
                model.AddHint(end[o_i], int(item['hint_end'][o_str]))
        model.AddHint(cmax, int(item['greedy_ub']))
    model.Minimize(cmax)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = 2
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), f"CP-SAT failed: {status_name}"
    return int(round(solver.ObjectiveValue())), int(round(solver.BestObjectiveBound())), status_name


if __name__ == '__main__':
    payload = json.loads(sys.stdin.read())
    tl = float(payload.get('time_limit', 60.0))
    tasks = [(it, tl) for it in payload['items']]
    with ThreadPoolExecutor(max_workers=6) as ex:
        out = list(ex.map(solve_completion_cpsat, tasks))
    print(json.dumps(out))
"""


def _find_ortools_python():
    try:
        import ortools  # noqa: F401
        return sys.executable
    except ImportError:
        for p in [r"C:\Program Files\Python312\python.exe", "python3", "python"]:
            if os.path.exists(p) or ("/" not in p and "\\" not in p):
                res = subprocess.run([p, "-c", "import ortools"], capture_output=True)
                if res.returncode == 0:
                    return p
    raise RuntimeError("No Python interpreter with ortools found for F3 CP-SAT unit test!")


def _greedy_eft_completion_ub(env):
    import copy
    ec = copy.deepcopy(env)
    hint_mch, hint_start, hint_end = {}, {}, {}
    while not ec.done().all():
        eet = ec.fea_pairs[0, :, :, 2].copy()
        eet[ec.dynamic_pair_mask[0]] = 1e12
        act = int(np.argmin(eet.reshape(-1)))
        j, m = act // ec.number_of_machines, act % ec.number_of_machines
        op = int(ec.candidate[0, j])
        ec.step(np.array([act]))
        c_end = int(round(ec.true_op_ct[0, op]))
        c_st = c_end - int(round(ec.true_op_pt[0, op, m]))
        hint_mch[str(op)] = int(m)
        hint_start[str(op)] = c_st
        hint_end[str(op)] = c_end
    return int(round(ec.current_makespan[0])), hint_mch, hint_start, hint_end


def test_f3_bm_bound_against_cpsat_20instances_5steps():
    """
    F3 Unit Test:
    - 20 instances of size 10x5 (covering classic FJSSP, R, T, RT, S, M, and RSMT).
    - At 5 random steps per instance (100 states total):
      1) Verify _compute_machine_pressure() matches explicit loop definition of S_m, B_m, pressure_m.
      2) Solve CP-SAT (60s limit) for optimal completion makespan C_opt from that state and verify
         B_m <= C_opt for ALL machines m!
    """
    rng = np.random.default_rng(202612)
    n_j, n_m = 10, 5
    num_instances = 20
    gen_cfg = SimpleNamespace(
        op_per_job=0, low=1, high=99, data_suffix='mix',
        op_per_mch_min=1, op_per_mch_max=n_m
    )

    # 20 instances covering classic FJSSP (8), R/T/RT (6), S (2), M (2), RSMT (2)
    variant_list = [0]*8 + [1, 1, 8, 8, 9, 9] + [2, 2, 4, 4, 15, 15]
    cpsat_items = []
    recorded_bm = []

    for idx, vmask in enumerate(variant_list):
        fR = bool(vmask & 1)
        fS = bool(vmask & 2)
        fM = bool(vmask & 4)
        fT = bool(vmask & 8)
        np.random.seed(900 + idx)
        jl, pt, _, rt, tt, st, mk, mt = instance_generator(
            gen_cfg, n_j, n_m, flag_ready=fR, flag_setup=fS, flag_main=fM, flag_trans=fT
        )
        env = MultiFJSSPEnv(n_j, n_m, use_tsr=True, use_pressure=True)
        env.set_initial_data([jl], [pt], [rt], [tt], [st], [mk], [mt])

        total_ops = env.number_of_ops
        chosen_steps = set(rng.choice(total_ops, size=5, replace=False).tolist())

        for step_t in range(total_ops):
            assert env.fea_m.shape == (1, n_m, 5)
            for m in range(n_m):
                s_m = [
                    i for i in range(total_ops)
                    if env.op_scheduled_flag[0, i] == 0
                    and pt[i, m] > 0
                    and np.sum(pt[i] > 0) == 1
                ]
                if not s_m:
                    assert env.fea_m[0, m, 4] == 0.0
                    assert env.true_B_m[0, m] == 0.0
                else:
                    exp_bm = (
                        max(float(env.true_mch_free_time[0, m]), min(float(env.true_r[0, i]) for i in s_m))
                        + sum(float(pt[i, m]) for i in s_m)
                        + min(float(env.true_q[0, i]) for i in s_m)
                    )
                    exp_press = max(0.0, exp_bm - float(env.true_LB0[0])) / env.pt_upper_bound
                    assert np.isclose(env.true_B_m[0, m], exp_bm, atol=1e-6)
                    assert np.isclose(env.fea_m[0, m, 4], exp_press, atol=1e-6)

            if step_t in chosen_steps:
                g_ub, h_mch, h_st, h_end = _greedy_eft_completion_ub(env)
                cpsat_items.append({
                    'inst': idx,
                    'variant': vmask,
                    'step': step_t,
                    'job_length': jl.tolist(),
                    'op_pt': pt.tolist(),
                    'rt': rt.tolist(),
                    'tt': tt.tolist(),
                    'st': st.tolist(),
                    'mk': mk.tolist(),
                    'mt': mt.tolist(),
                    'scheduled': (env.op_scheduled_flag[0] > 0).tolist(),
                    'at_m': [int(round(x)) for x in env.true_mch_free_time[0]],
                    'mch_last_op': env.mch_last_op[0].tolist(),
                    'cnt0': env.mch_ops_since_maint[0].tolist(),
                    'cand_ft': [int(round(x)) for x in env.true_candidate_free_time[0]],
                    'job_last_mch': env.job_last_mch[0].tolist(),
                    'max_done_c': int(round(np.max(env.true_op_ct[0]))),
                    'greedy_ub': g_ub,
                    'hint_mch': h_mch,
                    'hint_start': h_st,
                    'hint_end': h_end,
                })
                recorded_bm.append(env.true_B_m[0].copy())

            valid_acts = np.flatnonzero(~env.dynamic_pair_mask[0].reshape(-1))
            act = int(rng.choice(valid_acts))
            env.step(np.array([act]))

    assert len(cpsat_items) == 100
    py_ortools = _find_ortools_python()
    proc = subprocess.run(
        [py_ortools, "-c", CPSAT_WORKER_CODE],
        input=json.dumps({'time_limit': 60.0, 'items': cpsat_items}),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CP-SAT subprocess failed:\n{proc.stderr}\n{proc.stdout}")
    results = json.loads(proc.stdout.strip().splitlines()[-1])

    opt_count = 0
    for item, bm_vec, (cmax_ub, cmax_lb, status_name) in zip(cpsat_items, recorded_bm, results):
        if status_name == "OPTIMAL":
            opt_count += 1
        for m, bm_val in enumerate(bm_vec):
            assert bm_val <= cmax_ub + 1e-6, (
                f"VIOLATION on inst={item['inst']} var={item['variant']} step={item['step']} "
                f"m={m}: B_m={bm_val} > CP-SAT C_opt={cmax_ub} ({status_name})"
            )
            if status_name == "OPTIMAL":
                assert bm_val <= cmax_lb + 1e-6
    print(f"Checked 100 random states (20 instances x 5 steps) against CP-SAT 60s ({opt_count}/100 proven OPTIMAL): 0 violations!")


def test_f3_model_forward():
    import torch
    from model.SchedFormer import ScheduleFormer

    n_j, n_m = 4, 3
    gen_cfg = SimpleNamespace(op_per_job=0, low=1, high=30, data_suffix='mix', op_per_mch_min=1, op_per_mch_max=n_m)
    np.random.seed(12)
    jl, pt, _, rt, tt, st, mk, mt = instance_generator(gen_cfg, n_j, n_m, True, True, True, True)
    env = MultiFJSSPEnv(n_j, n_m, use_tsr=True, use_waste=True, use_pressure=True)
    s = env.set_initial_data([jl], [pt], [rt], [tt], [st], [mk], [mt])
    assert s.fea_m_tensor.shape == (1, n_m, 5)

    cfg = SimpleNamespace(
        device='cpu', fea_j_input_dim=2, fea_m_input_dim=4, fea_e_input_dim=3,
        num_layer=2, hidden_dim=32, multi_head=4, dropout_prob=0.0,
        num_mlp_layers_actor=3, hidden_dim_actor=64,
        use_tsr=True, use_waste=True, use_regret=True, use_pressure=True,
        attn_type='tda', polarity='both', bias_type='chain',
        use_edge_q=True, head_type='mlp',
    )
    model = ScheduleFormer(cfg)
    model.set_tau(0.08)
    pi = model(
        s.fea_j_tensor.cpu(), s.op_full_mask_tensor.cpu(), s.mc_full_mask_tensor.cpu(),
        s.process_relation_tensor.cpu(), s.fea_all_pairs_tensor.cpu(),
        s.candidate_tensor.cpu(), s.fea_m_tensor.cpu(),
        s.dynamic_pair_mask_tensor.cpu(), s.fea_pairs_tensor.cpu(),
    )
    assert pi.shape == (1, n_j * n_m) and torch.isfinite(pi).all()


if __name__ == '__main__':
    test_f3_bm_bound_against_cpsat_20instances_5steps()
    test_f3_model_forward()
    print("F3 (--use_pressure) ALL TESTS PASSED")
