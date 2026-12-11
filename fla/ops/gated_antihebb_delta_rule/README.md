## Gated AntiHebb Delta Rule

The delta-rule augmentation of the gated anti-Hebbian rule. The model form and the two
stages it keeps are described in
[`fla/ops/gated_antihebb_rule/README.md`](../gated_antihebb_rule/README.md); this package
implements the variant in which the second stage is the delta rule.

### Mathematical Formulation

Input gating and the anti-Hebbian state are unchanged:

$$
\tilde{\mathbf{k}}_t=\mathbf{\beta^K_t}\odot \mathbf{k}_t,\quad \tilde{\mathbf{v}}_t=\mathbf{\beta^V_t}\odot \mathbf{v}_t,
\qquad
H_t = H_{t-1}\text{Diag}(\mathbf{\gamma_{t}})+\tilde{\mathbf{k}}_t\tilde{\mathbf{k}}_t^T.
$$

The anti-Hebbian state is read with the raw query, and the residual is pushed through the
low-rank GELU bottleneck before it reads the second state:

$$
d_t=\hat{\mathbf{q}}_t-H_t\hat{\mathbf{q}}_t,\qquad
q^*_t=\mathbf{\lambda}_t\odot \hat{\mathbf{q}}_t+U\text{GeLU}(Vd_t),\qquad
\tilde{\mathbf{q}}_t=\alpha_t\hat{\mathbf{q}}_t+(1-\alpha_t)q^*_t .
$$

The Hebbian state keeps the same decay and write as the base variant, but it is read
*before* the write, so the write is decorrelated by the current state:

$$
S_t=S_{t-1}\text{Diag}(\mathbf{\gamma_{t}})+\mathbf{w}_t\tilde{\mathbf{k}}_t^T,
\qquad
\mathbf{w}_t=\tilde{\mathbf{v}}_t-S_{t-1}\text{Diag}(\mathbf{\gamma_{t}})\tilde{\mathbf{k}}_t,
\qquad
\mathbf{o}_t=S_t\tilde{\mathbf{q}}_t .
$$

Equivalently, and matching the form written in the base README,

$$
\mathbf{o}_t=\left(S_{t-1}\text{Diag}(\mathbf{\gamma_{t}})(I-\tilde{\mathbf{k}}_t\tilde{\mathbf{k}}_t^T)
+\tilde{\mathbf{v}}_t\tilde{\mathbf{k}}_t^T\right)\tilde{\mathbf{q}}_t .
$$

### Chunk Implementation

The delta rule leaves the first state untouched, so only the second loop changes. With
`beta = 1` the KDA recurrence is exactly the delta rule above for key `k_tilde`, which is
how `chunk_gahd` in `chunk.py` reuses the shared kernels unchanged:

1. `gate.py` expands `q` to the value heads (`HV`), scales it with `scale`, and applies the
   fine-grained gates `beta^K_t`, `beta^V_t` to build `q_hat`, `k_tilde` and `v_tilde`.
2. The anti-Hebbian state `H` is built by `chunk_fwd_h` with `state_v_first=True`, so that
   `H_t q_hat_t` is the value-first GLA readout, and read with `chunk_gla_fwd_o_gk` into `o_A`.
3. `chunk_modulation.py` forms `d = q_hat - o_A`, pushes it through `V`, the exact-erf GELU
   and `U`, and mixes with `lamb`, `alpha` to produce `q_tilde`. Only `d` is kept for the
   backward pass.
4. The delta-rule state `S` is built from the KDA intra-chunk factors
   (`chunk_kda_fwd_intra` with a unit write weight) and the gated delta rule recurrence
   `chunk_gated_delta_rule_fwd_h`, then read with `q_tilde` through `chunk_gla_fwd_o_gk`.

The backward pass runs the same chain in reverse. The delta-rule loop uses the KDA backward
chain (`chunk_kda_bwd_dAv`, `chunk_gated_delta_rule_bwd_dhu`,
`chunk_kda_bwd_wy_dqkg_fused`, `chunk_kda_bwd_intra`); the anti-Hebbian loop is the GLA one.
The two states share the gated key: it is the key of both and the value of the anti-Hebbian
state as well, so `dk_tilde` merges three contributions before the prep kernel reduces
`q_hat` back to the query heads. The KDA chain reports its gate gradient in cumsum space,
so it is mapped back with a reverse `chunk_local_cumsum` before the two loops are summed.
`dU`/`dV` are accumulated across tokens with float32 atomics.

Supported domain: `K <= 256`, `V <= 256`, `HV % H == 0`, `chunk_size` in `{32, 64}`, float32
`initial_state`, optional `cu_seqlens` for variable-length inputs.

### Recurrent Implementation

`fused_recurrent_gahd` in `fla/ops/gated_antihebb_delta_rule/fused_recurrent.py` is the
inference counterpart: it replays the same two states token by token and returns the same final
states, so a chunk forward and a recurrent forward chain over one sequence. It is forward only.

The two loops do not share a program. The modulated query contracts the whole key dimension, so a
program that owns only a row block of `H` — the only way to keep a `K x K` state resident at
`K <= 256` — cannot finish the modulation on its own. A decode step is therefore three launches:
the anti-Hebbian loop (which also writes the gated query and key the later stages read), the
per-token modulation kernel from `chunk_modulation.py`, and the delta-rule loop (which folds the
value gate into its streaming load).

The delta rule costs no extra launch. The decorrelation
`v_new_t = \tilde{v}_t - S_{t-1}\text{Diag}(\gamma_t)\tilde{k}_t` contracts the key axis, which
the loop already holds in full so that it can read `S_t`; every column of `S` therefore evolves
inside the program that owns it, and the readout after the write needs no cross-program
reduction either.
