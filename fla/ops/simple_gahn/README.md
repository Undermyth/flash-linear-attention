## Simple Gated Anti-Hebbian Rule

This is a simplified version of the Gated Anti-Hebbian Rule (GAHN). We provide a self-contained description of the algorithm and its implementation details here.

### Mathematical Formulation

For each attention head, given $\mathbf{q}_t, \mathbf{k}_t \in \mathbb{R}^{d_k}$ and $\mathbf{v}_t \in \mathbb{R}^{d_v}$, the algorithm runs in two stages (with scaled query $\hat{\mathbf{q}}_t = s \cdot \mathbf{q}_t$; see the note on query scaling in Implementation Details):

1. **Update and readout of the anti-Hebbian state** ($H_t \in \mathbb{R}^{d_k \times d_k}$):

$$
H_t = H_{t-1}\operatorname{Diag}(\boldsymbol{\gamma}^H_t) + \beta^H_t \mathbf{k}_t \mathbf{k}_t^T,
$$

where $\boldsymbol{\gamma}^H_t \in \mathbb{R}^{d_k}$ is the per-dimension decay gate and $\beta^H_t \in \mathbb{R}$ is the scalar input gate.

The state is read out and used to modulate the query as

$$
\mathbf{q}_t^* = \boldsymbol{\lambda}_t \odot \hat{\mathbf{q}}_t + U \operatorname{GeLU}\bigl(V(\hat{\mathbf{q}}_t - H_t \hat{\mathbf{q}}_t)\bigr).
$$

This is a nonlinearly augmented version of two-step gradient descent (from $\mathbf{x}_0 = \mathbf{0}$ with step size $\eta$) on the quadratic objective $\mathcal{L}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T H_t \mathbf{x} - \hat{\mathbf{q}}_t^T \mathbf{x}$, which (for symmetric $H_t$) yields $\mathbf{x} = \eta \hat{\mathbf{q}}_t + \eta(\hat{\mathbf{q}}_t - \eta H_t \hat{\mathbf{q}}_t)$. Note that because $\operatorname{Diag}(\boldsymbol{\gamma}^H_t)$ acts on the right (key/query-facing) side, $H_t$ is generally asymmetric under per-dimension decay; this right-side convention is kept so that $H_t \hat{\mathbf{q}}_t$ maps directly to GLA.

The modulated query is then mixed with the scaled query:

$$
\tilde{\mathbf{q}}_t = \alpha_t \hat{\mathbf{q}}_t + (1 - \alpha_t)\mathbf{q}_t^*,
$$

where $\boldsymbol{\lambda}_t \in \mathbb{R}^{d_k}$ is a per-dimension gating vector, $V \in \mathbb{R}^{r \times d_k}$ and $U \in \mathbb{R}^{d_k \times r}$ are per-head low-rank parameters, and $\alpha_t \in \mathbb{R}$ is a per-head scalar gating weight.

2. **Update and readout of the Hebbian memory** ($S_t \in \mathbb{R}^{d_v \times d_k}$):

$$
S_t = S_{t-1}\operatorname{Diag}(\boldsymbol{\gamma}^S_t) + \beta^S_t \mathbf{v}_t \mathbf{k}_t^T,
$$

where $\boldsymbol{\gamma}^S_t \in \mathbb{R}^{d_k}$ is the per-dimension decay gate and $\beta^S_t \in \mathbb{R}$ is the scalar input gate.

The output is read out as

$$
\mathbf{o}_t = S_t \tilde{\mathbf{q}}_t \in \mathbb{R}^{d_v}.
$$

Compared to [`gated_antihebb_rule`](../gated_antihebb_rule/README.md), there are two changes (mirroring [`simple_gahd`](../simple_gahd/README.md)):
1. The vector input gates ($\boldsymbol{\beta}^K_t, \boldsymbol{\beta}^V_t$) are replaced by per-stage scalar gates ($\beta^H_t, \beta^S_t$) so that neither stage requires a square-root or coupled key/value vector parameterization.
2. Forget gates and input gates are no longer shared between the two stages; each stage uses its own independent gates $(\boldsymbol{\gamma}^H_t, \beta^H_t)$ and $(\boldsymbol{\gamma}^S_t, \beta^S_t)$.

### Implementation Details

#### Mapping to GLA

Both stages reduce directly to standard Gated Linear Attention (GLA) primitives:

- **Stage 1 (GLA)**: By outer-product bilinearity ($\beta^H_t \mathbf{k}_t \mathbf{k}_t^T = \mathbf{k}_t (\beta^H_t \mathbf{k}_t)^T$),
  $$H_t \hat{\mathbf{q}}_t = \operatorname{GLA}\bigl(\hat{\mathbf{q}}_t,\ \mathbf{k}_t,\ \beta^H_t \mathbf{k}_t,\ \log \boldsymbol{\gamma}^H_t\bigr)$$
  with `scale = 1.0`. Folding $\beta^H_t$ into the value side avoids taking $\sqrt{\beta^H_t}$.
- **Stage 2 (GLA)**: Similarly, folding the scalar $\beta^S_t$ into the value side gives
  $$\mathbf{o}_t = \operatorname{GLA}\bigl(\tilde{\mathbf{q}}_t,\ \mathbf{k}_t,\ \beta^S_t \mathbf{v}_t,\ \log \boldsymbol{\gamma}^S_t\bigr)$$
  with `scale = 1.0`.

Both stages use `scale = 1.0` because query scaling is applied before Stage 1. Both stages share the unscaled key $\mathbf{k}_t$ (expanded to `HV` heads when `HV > H`), with independent value-side scalar gating ($\beta^H_t \mathbf{k}_t$ and $\beta^S_t \mathbf{v}_t$) and independent decay gates ($\log \boldsymbol{\gamma}^H_t$ and $\log \boldsymbol{\gamma}^S_t$).

#### Tensor Shapes and GVA Convention

Grouped Value Attention (GVA) is supported with `HV % H == 0`:

- `q`, `k`: `[B, T, H, K]` (expanded to `HV` value heads internally)
- `v`, `o`: `[B, T, HV, V]`
- `g_h`, `g_s`: `[B, T, HV, K]`
- `beta_h`, `beta_s`: `[B, T, HV]`
- `lamb`: `[B, T, HV, K]`, `alpha`: `[B, T, HV]`
- `u_`: `[HV, K, R]`, `v_`: `[HV, R, K]`
- Optional gate parameters when `use_gate_in_kernel=True`: `A_log_h`, `A_log_s` of shape `[HV]`; `dt_bias_h`, `dt_bias_s` of shape `[HV * K]`

#### State Layout (`state_v_first`)

Following `simple_gahd` and KDA, both states `(H, S)` obey a single `state_v_first` flag (default: `False`), eliminating the mixed layout in `gated_antihebb_rule` (where `H` was value-first and `S` was key-first):

- `state_v_first=False` (default, key-first): `H` has shape `[N, HV, K, K]` (storing $H_t^T$, decay along axis `-2`) and `S` has shape `[N, HV, K, V]` (storing $S_t^T$, decay along axis `-2`).
- `state_v_first=True` (value-first): `H` has shape `[N, HV, K, K]` (storing $H_t$, decay along axis `-1`) and `S` has shape `[N, HV, V, K]` (storing $S_t$, decay along axis `-1`).

Here `N` is `B` for fixed-length inputs or `len(cu_seqlens) - 1` for variable-length inputs. `initial_state = (H_0, S_0)` must be in `float32` and defaults to zeros when `None`.

#### Normalization, Gate Activations, and Kernel Options

- **Q/K L2 normalization (`use_qk_l2norm_in_kernel`)**: $\mathbf{q}_t$ and $\mathbf{k}_t$ are expected to be L2-normalized before entering the two recurrences, supported inside the kernel via `use_qk_l2norm_in_kernel`.
- **Forget gates (`use_gate_in_kernel`, `lower_bound`)**:
  - When `use_gate_in_kernel=False`, `g_h` and `g_s` are pre-computed log-space decays ($\log \boldsymbol{\gamma}^H_t, \log \boldsymbol{\gamma}^S_t$).
  - When `use_gate_in_kernel=True`, Mamba2-style activation $g = -\exp(A_{\log})\cdot\operatorname{softplus}(x + \text{dt\_bias})$ is fused into the kernel using independent parameter pairs `(A_log_h, dt_bias_h)` and `(A_log_s, dt_bias_s)`. When `lower_bound` is set (e.g. `-5`), both stages use the bounded form $g = \text{lower\_bound} \cdot \sigma(\exp(A_{\log})(x + \text{dt\_bias})) \in [\text{lower\_bound}, 0)$, matching KDA.
  - Because Stage 2 is a plain GLA pass rather than KDA, there is no KDA `safe_gate` intra-chunk TensorCore toggle at the operator level; `lower_bound` alone governs the bounded gate activation in both stages.
- **Scalar input gates (`use_beta_sigmoid_in_kernel`)**: When `True`, `beta_h` and `beta_s` are raw logits activated inside the kernel via `sigmoid` (fused into the preparation / recurrent loads); when `False`, they are expected to be post-activation.
- **Query modulation**: Uses the exact erf GeLU (`torch.nn.functional.gelu(..., approximate='none')`). `lamb` and `alpha` are passed to the operator already activated.
- **Query scaling (`scale`, tentative)**: Applies $\hat{\mathbf{q}}_t = s \cdot \mathbf{q}_t$ (default $s = d_k^{-1/2}$) before Stage 1 and uses `scale = 1.0` in Stage 2, matching `gated_antihebb_rule` and `simple_gahd`. Because $\operatorname{GeLU}$ is nonlinear, applying `scale` before Stage 1 vs. inside Stage 2 is not mathematically equivalent; this placement is kept for now and may be revisited later.

#### Entry Points and Supported Domain

- **Entry points**: `naive` (`naive_recurrent_simple_gahn`, reference), `chunk` (`chunk_simple_gahn`, training and prefill, supporting `disable_recompute` and `return_intermediate_states`), and `fused_recurrent` (`fused_recurrent_simple_gahn`, inference, forward-only, returning identical final states so chunk prefill and recurrent decode chain over one sequence).
- **Supported domain**: `K <= 256`, `V <= 256`, `HV % H == 0`, `chunk_size` in `{32, 64}`, `float32` `initial_state`, and optional `cu_seqlens` (`B == 1`) for variable-length inputs.
