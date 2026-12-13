# SchedFormer Codebase Verification Notes (V1–V7)

Verified against actual source files in `d:\SchedFormer` (V8 skipped per user instruction — already tested on server).

## V1: Tensor Shapes
- `fea_j_tensor`: `[E, N, 2]` (`SFEnv.py:16, 412-414`), `fea_j_input_dim = 2` (`params.py:61`).
- `fea_m_tensor`: `[E, M, 4]` (`SFEnv.py:17, 431-435`), `fea_m_input_dim = 4` (`params.py:62`).
- `fea_pairs_tensor`: `[E, J, M, 3]` for `(candidate op, machine)` pairs (`SFEnv.py:18, 450`), `fea_e_input_dim = 3` (`params.py:63`).
- `fea_all_pairs_tensor`: `[E, N, M, 3]` for all `(op, machine)` pairs (`SFEnv.py:19, 478`).

## V2: Definition of `next_schedule_time` ($T^t$)
- At `reset()` (`initial_vars`, `SFEnv.py:161`): initialized to `np.zeros(self.number_of_envs)`.
- At `step()` (`SFEnv.py:349-355`):
  - `pair_free_after_const_time = np.maximum(candidateFT + tt_pairs, mchFT + st_pairs)`
  - `pair_free_time = np.maximum(candidateFT, mchFT)`
  - `next_schedule_time = np.min(ma.array(pair_free_time, mask=candidate_process_relation).reshape(E, -1), axis=1).data`
- **Important detail**: $T^t$ is the minimum of `pair_free_time` (without `tt_pairs` and `st_pairs`), **not** `pair_free_after_const_time`. Because `pair_free_after_const_time >= pair_free_time >= next_schedule_time`, `est = pair_free_after_const_time - next_schedule_time` in `construct_pair_features` (`SFEnv.py:442`) is always non-negative.

## V3: Machine Maintenance Logic
- Verified in `SFEnv.py:315-325`:
  - `mch_ops_since_maint[env_idxs, chosen_mch] += 1`
  - `due_mask = self._maintenance_due_mask(env_idxs, chosen_mch)`
  - When `due_mask.any()`, `maint_time` (normalized) and `true_maint_time` are added to `mch_free_time` and `true_mch_free_time` respectively, and `mch_ops_since_maint` is reset to `0`.
- `_mch_maint_ops_left()` (`SFEnv.py:416-426`) returns `-1` when `true_maint_k <= 0`, `k_eff` when `cnt == 0`, else `k_eff - (cnt % k_eff)`.

## V4: Candidate Selection & `dynamic_pair_mask`
- `candidate` (`[E, J]`) starts at `job_first_op_id` (`SFEnv.py:169`).
- On `step()`, if the job still has unscheduled operations (`candidate_add_flag`), `candidate_pt` and `candidate_process_relation` advance to `chosen_op + 1`; if the job is finished (`~mask_temp`), `candidate_process_relation[~mask_temp, chosen_job[~mask_temp]] = 1` (`SFEnv.py:335-339`).
- `dynamic_pair_mask = np.copy(candidate_process_relation)` (`SFEnv.py:383`), where `True` marks infeasible pairs and is used to mask logits to `-inf` in `SchedFormer.py:174`.

## V5: Graph Node/Edge Handling for Completed Ops & Finished Machines
- **Nodes are NOT removed** from `HeteroData` tensors (`hd['op'].x` remains `[B*N, d]`, `hd['mch'].x` remains `[B*M, d]`, `common_utils.py:66-67`).
- **Edges ARE removed**:
  - In `SFEnv.py:364-369`, a scheduled op keeps only its assigned `(chosen_op, chosen_mch)` edge in `alive_process_relation`; once `op_ct <= next_schedule_time` (`deleted_op_nodes = True`), all its edges in `alive_process_relation` are set to `False`.
  - In `common_utils.py:31-35`, `graph_generator` filters edges via `edge_mask = relation_bool & op_has_connection.unsqueeze(2) & mch_has_connection.unsqueeze(1)`.
- **Mask polarity note**: `op_full_mask_tensor` (`deleted_op_nodes`) is `True` for removed/finished ops (`SFEnv.py:20`), whereas `mc_full_mask_tensor` is `True` for machines that *still have work left* (`mch_current_available_op_nums > 0`, `SFEnv.py:21, 389`).

## V6: `TransformerConv2` and `EdgeUpdater` Signatures
- `TransformerConv2` (`model/attention_layer.py:254-410`):
  - `__init__(in_channels, out_channels, heads=1, concat=True, beta=False, dropout=0.0, edge_dim=None, bias=True, root_weight=False, **kwargs)`
  - `forward(x: Union[Tensor, PairTensor], edge_index: Adj, edge_attr: OptTensor = None, return_attention_weights: Optional[bool] = None)`
  - Called inside `MixedCrossAttention` (`model/attention_layer.py:183-229`) via `HeteroConv` for `('op', 'assign', 'mch')` and `('mch', 'recruit', 'op')` with `edge_dim=d_edge, beta=False` (and `root_weight=False` default), followed by `self.mix['op']` and `self.mix['mch']`.
- `EdgeUpdater` (`model/attention_layer.py:232-251`):
  - `__init__(self, d)` with `W3, W4, W5 = nn.Linear(d, d, bias=False)` and `norm = RMSNorm(d)`.
  - `forward(self, e_attr, x_src, y_dst)` returns `e_attr + F.silu(W3(norm(e_attr)) + W4(x_src) + W5(y_dst))`.

## V7: Constraint Flags & Multi-Task Flags
- `params.py:50-57`: `--flag_ready`, `--flag_setup`, `--flag_maintenance`, `--flag_trans`, `--flag_multi`, `--flag_full` (all `str2bool`, default `False`).
- `data_utils.py:104-116`: disabled constraints zero out `ready_time`, `trans_time`, `setup_time`, and set `maint_k = np.zeros_like(maint_k) * -1` (evaluates to `0`, which disables maintenance since `_mch_maint_ops_left` checks `k > 0`).
