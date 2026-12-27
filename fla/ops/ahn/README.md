## Anti-Hebbian Network (AHN)

**AHN** (`GLA + AH-1`) equips Gated Linear Attention (GLA) with a clean, stability-guaranteed, non-iterative 1-step **trace-normalized symmetric anti-Hebbian** pattern separator (`AH-1`, Candidate A) on the read side. There is no low-rank MLP/GeLU modulation, no per-dimension decay inside $H_t$, and no mean subtraction.

This document specifies the exact mathematical definition, kernel mapping, state/cache layout, and layer parameterization for `fla/ops/ahn` and `fla/layers/ahn.py` (no model-level integration is included for now).

---

### Mathematical Formulation

For each attention head, given $\mathbf{q}_t, \mathbf{k}_t \in \mathbb{R}^{d_k}$ and $\mathbf{v}_t \in \mathbb{R}^{d_v}$, AHN runs in two stages:

#### 0. Q/K L2 Normalization (Stability Precondition)

Before entering Stage 1, queries and keys are L2-normalized per head:

$$
\hat{\mathbf{q}}_t = \operatorname{L2Norm}(\mathbf{q}_t) = \frac{\mathbf{q}_t}{\sqrt{\|\mathbf{q}_t\|_2^2 + \epsilon}}, \qquad
\hat{\mathbf{k}}_t = \operatorname{L2Norm}(\mathbf{k}_t) = \frac{\mathbf{k}_t}{\sqrt{\|\mathbf{k}_t\|_2^2 + \epsilon}}, \qquad \epsilon = 10^{-6}.
$$

Because $\|\hat{\mathbf{k}}_t\|_2 = 1$, every rank-1 update has unit trace $\operatorname{Tr}(\hat{\mathbf{k}}_t \hat{\mathbf{k}}_t^\top) = 1$, so the scalar normalizer $Z_t$ tracks $\operatorname{Tr}(H_t)$ exactly at every token $t$.

#### 1. Stage 1 — Trace-Normalized Symmetric Anti-Hebbian Readout (`AH-1`)

Maintain a **strictly symmetric PSD** second-moment state $H_t \in \mathbb{R}^{d_k \times d_k}$ and a matching scalar trace normalizer $Z_t \in \mathbb{R}_{\ge 0}$:

$$
H_t = \gamma_t^H H_{t-1} + \beta_t^H \hat{\mathbf{k}}_t \hat{\mathbf{k}}_t^\top, \qquad
Z_t = \gamma_t^H Z_{t-1} + \beta_t^H,
$$

where:
- $\gamma_t^H = \exp(g_t^H) \in (0, 1]$ is a **scalar per-head** forget gate (`g_h: [B, T, HV]`), or $\gamma_t^H \equiv 1$ when `g_h=None` (undecayed). Because $\gamma_t^H$ is scalar per head rather than per-dimension, $H_t = H_t^\top \succeq 0$ holds identically at all steps.
- $\beta_t^H \in \mathbb{R}_{>0}$ is an optional scalar per-head write weight. **Default is fixed $\beta_t^H \equiv 1$** (`beta_h=None` at op level; `use_beta_h=False` in layer), matching CCQ (which has no $\beta_t^H$): constant rescaling cancels in $H_t / Z_t$, recency weighting is already governed by $\gamma_t^H$, and suppression strength is already governed by $\eta_t$. Optional `beta_h: [B, T, HV]` is kept at the op level for ablations.

Define the trace-normalized operator $\bar{H}_t$ and apply one anti-Hebbian query separation step:

$$
\bar{H}_t = \frac{H_t}{Z_t + \lambda_0}, \qquad
\mathbf{p}_t = H_t \hat{\mathbf{q}}_t, \qquad
\tilde{\mathbf{q}}_t = \hat{\mathbf{q}}_t - \eta_t \frac{\mathbf{p}_t}{Z_t + \lambda_0} = \bigl(I - \eta_t \bar{H}_t\bigr)\hat{\mathbf{q}}_t,
$$

with:
- **Stabilizing ridge $\lambda_0 > 0$** (default `1.0`): prevents over-subtraction at $t=1$ (where $Z_1 = 1 \implies \frac{1}{Z_1 + \lambda_0} = 0.5$) and guarantees
  $$0 \preceq \bar{H}_t \preceq \frac{Z_t}{Z_t + \lambda_0} I \prec I \qquad \forall t \ge 1.$$
- **Learned step size $\eta_t \in (0, \eta_{\max})$**:
  $$\eta_t = \eta_{\max} \cdot \sigma\bigl(W_\eta \mathbf{x}_t + b_\eta\bigr), \qquad \eta_{\max} = 2.0.$$
  Because $\lambda_{\max}(\bar{H}_t) < 1$, the discrete stability bound $0 < \eta_t < 2 / \lambda_{\max}(\bar{H}_t)$ holds **unconditionally** for all $\eta_t \in (0, 2)$ and any sequence length $t \to \infty$, enforcing spectral contraction $\|I - \eta_t \bar{H}_t\|_2 \le 1$ and preventing the repetitive-haystack overshoot observed in unnormalized anti-Hebbian states. Allowing $\eta_{\max} = 2.0$ (vs. CCQ's $(0, 1)$) enables full 1-step suppression of dominant mean spikes with $\lambda_1 \approx 0.5$.
- **Warm-start initialization**: `eta_proj.weight ~ N(0, 0.02)` and `eta_proj.bias = logit(eta_init / eta_max)` with `eta_init = 0.1` (`bias ≈ -2.944`), starting smoothly near vanilla GLA.

#### 2. Stage 2 — Gated Hebbian Memory (`GLA`)

The separated query $\tilde{\mathbf{q}}_t$ reads from a standard GLA memory with **full per-dimension vector gating** $\boldsymbol{\gamma}_t^S = \exp(\mathbf{g}_t^S) \in (0, 1)^{d_k}$:

$$
S_t = S_{t-1}\operatorname{Diag}(\boldsymbol{\gamma}_t^S) + \mathbf{v}_t \hat{\mathbf{k}}_t^\top, \qquad
\mathbf{o}_t = s \cdot S_t \tilde{\mathbf{q}}_t \in \mathbb{R}^{d_v},
$$

where $s = d_k^{-1/2}$ is the standard attention scale (or user-provided `scale`).

#### Contrast with CCQ (`CCQGLA`)

| Property | `CCQGLA` | `AHN` (`GLA + AH-1`) |
|---|---|---|
| Second-moment matrix | Centered $\frac{1}{t} H_t - \boldsymbol{\mu}_t \boldsymbol{\mu}_t^\top$ | Uncentered $\frac{H_t}{Z_t + \lambda_0}$ |
| Running mean state $\boldsymbol{\mu}_t$ | Maintained (cannot suppress $\boldsymbol{\mu}_t$ crosstalk) | **None** (directly suppresses dominant $\boldsymbol{\mu}_t$ spike) |
| Decay in $H_t$ | Undecayed ($\gamma_t^H \equiv 1$) | Optional scalar per-head decay $\gamma_t^H$ (`use_h_decay=True` default; `False` for exact undecayed mirror) |
| Write gate $\beta_t^H$ | None ($\equiv 1$) | Default None ($\equiv 1$); optional at op level |
| Step-size range $\eta_t$ | $(0, 1)$ | $(0, 2)$ ($\eta_{\max} = 2.0$, guaranteed contraction) |
| Recurrent cache | `(S, cov, mean, int pos_offset)` | Pure tensors `(H, Z, S)` (CUDA-graph safe) |

---

### Implementation Details

#### Reuse of Existing FLA Kernels (Zero Custom Triton Kernels)

Stage 1 lives in a shared helper module `fla/ops/ahn/antihebb.py` and is imported verbatim by `fla/ops/ahdn/` so both models share bit-for-bit identical Stage 1 logic:

1. **Q/K L2 Normalization**:
   - `fla.modules.norm.l2norm.l2norm(q, eps=1e-6)` and `l2norm(k, eps=1e-6)`.
2. **Stage 1 Readout $\mathbf{p}_t = H_t \hat{\mathbf{q}}_t$**:
   - If `HV > H` (GVA), repeat `q_hat` and `k_hat` from `H` to `HV` heads; set `v_h = k_hv` if `beta_h is None` else `beta_h[..., None] * k_hv`.
   - `chunk` mode:
     ```python
     p, ht = chunk_simple_gla(
         q=q_hv, k=k_hv, v=v_h, g=g_h,
         scale=1.0,
         initial_state=h0,
         output_final_state=output_final_state,
         state_v_first=state_v_first,
         cu_seqlens=cu_seqlens,
     )
     ```
   - `fused_recurrent` mode: `fused_recurrent_simple_gla` with the exact same arguments (`scale=1.0`).
   - Both kernels natively accept `g=None`, `g=[B, T, HV]`, `initial_state`, `output_final_state`, `state_v_first`, and `cu_seqlens`, with full autograd support. Because $H_t$ is symmetric, $H_t$ and $H_t^\top$ are numerically identical.
3. **Scalar Trace Normalizer $Z_t$ (`float32` pure PyTorch scan)**:
   - When `g_h is None`: exact `cumsum` (`z0 + beta_h.cumsum(dim=1)`, or `z0 + arange(1, T + 1)` when `beta_h is None`), supporting `cu_seqlens` per segment.
   - When `g_h is not None` in `chunk` mode: exact chunkwise parallel scan in `float32` (chunk size $C = 64$):
     - Within each chunk $c$, compute cumulative log-decay $G_{c,i} = \sum_{u=0}^{i} g_{c,u}^H$ and the lower-triangular weight matrix $M_{i,j} = \exp(G_{c,i} - G_{c,j})$ for $j \le i$ (clamped safely to avoid overflow/underflow).
     - Intra-chunk contribution: $z_{c}^{\text{intra}} = M \beta_c^H$.
     - Inter-chunk carry: propagate the scalar end-of-chunk state across only $\lceil T / 64 \rceil$ chunks: $z_{c,i} = z_{c,i}^{\text{intra}} + \exp(G_{c,i}) z_{c-1}^{\text{end}}$ and $z_{c}^{\text{end}} = z_{c, C-1}$.
     - Supports both fixed-length `[B, T, HV]` and varlen `cu_seqlens` (`B == 1`), with exact autograd and `<0.05 ms` overhead.
   - When `g_h is not None` in `fused_recurrent` mode: step-by-step `float32` recurrence $z_t = \exp(g_t^H) z_{t-1} + \beta_t^H$, matching the chunkwise scan to `~1e-6` so chunk prefill and recurrent decode chain seamlessly.
4. **Query Update (in `float32`)**:
   ```python
   denom = (z.float() + lam0).unsqueeze(-1)
   q_tilde = (q_hv.float() - (eta.float().unsqueeze(-1) / denom) * p.float()).to(q.dtype)
   ```
5. **Stage 2 — GLA Memory**:
   - `chunk` mode:
     ```python
     o, st = chunk_gla(
         q=q_tilde, k=k_hv, v=v, g=g_s,
         scale=scale,
         initial_state=s0,
         output_final_state=output_final_state,
         state_v_first=state_v_first,
         cu_seqlens=cu_seqlens,
     )
     ```
   - `fused_recurrent` mode:
     ```python
     o, st = fused_recurrent_gla(
         q=q_tilde, k=k_hv, v=v, gk=g_s,
         scale=scale,
         initial_state=s0,
         output_final_state=output_final_state,
         state_v_first=state_v_first,
         cu_seqlens=cu_seqlens,
     )
     ```
     (Note: `chunk_gla` names the decay argument `g`, whereas `fused_recurrent_gla` names it `gk`.)
   - `naive` mode: `naive_ah1_query` followed by `fla.ops.gla.naive.naive_recurrent_gla` (scaling `q_tilde` appropriately since `naive_recurrent_gla(q, k, v, gk, initial_state=None, output_final_state=False)` has no `scale` parameter).

#### Query Scaling (`scale`) Placement

Because Stage 1 is strictly linear in $\hat{\mathbf{q}}_t$, scaling before Stage 1 vs. inside Stage 2 is mathematically equivalent. We **always** run Stage 1 with `scale = 1.0` (keeping $\hat{\mathbf{q}}_t, \mathbf{p}_t, \tilde{\mathbf{q}}_t$ at $O(1)$ magnitude for optimal `bfloat16` precision) and apply `scale = d_k^{-1/2}` (or user-provided `scale`) only in Stage 2.

#### Tensor Shapes and GVA Convention

- `q`, `k`: `[B, T, H, K]` (expanded internally to `HV` heads when `HV > H`, requiring `HV % H == 0`)
- `v`, `o`: `[B, T, HV, V]`
- `g_s`: `[B, T, HV, K]` (log-space per-dim forget gate for $S_t$)
- `eta`: `[B, T, HV]` (activated step size in $(0, \eta_{\max})$)
- `g_h`: `[B, T, HV]` or `None` (log-space scalar forget gate for $H_t$)
- `beta_h`: `[B, T, HV]` or `None` (optional positive write weight for $H_t$; default `None` $\implies 1$)
- `lam0`: `float` (default `1.0`)

#### State & Cache Layout (Pure-Tensor 3-Tuple, CUDA-Graph Safe)

The recurrent state is a pure-tensor 3-tuple `initial_state = (H, Z, S)` with all tensors in `float32` (no Python `int` position offset, fully compatible with `StaticDecodeCache` CUDA-graph replay):

- `H`: `[N, HV, K, K]` (`float32`, symmetric PSD; `state_v_first=False` and `True` store identical values)
- `Z`: `[N, HV]` (`float32`, scalar trace normalizer)
- `S`: `[N, HV, K, V]` when `state_v_first=False`, or `[N, HV, V, K]` when `state_v_first=True` (`float32`)

Here `N = B` for fixed-length inputs or `len(cu_seqlens) - 1` for varlen (`B == 1`). When `initial_state=None`, all three states default to zeros. When `output_final_state=False`, the returned `final_state` is `None`.

---

### Entry Points and Supported Domain

- **Op entry points** (exported from `fla.ops.ahn`):
  - `naive_recurrent_ahn`: pure PyTorch reference implementation
  - `chunk_ahn`: chunkwise training and prefill
  - `fused_recurrent_ahn`: short-sequence and autoregressive decode
- **Shared Stage 1 helper** (`fla/ops/ahn/antihebb.py`, reused by `fla/ops/ahdn`):
  - `scan_trace_normalizer_chunk`, `scan_trace_normalizer_recurrent`, `naive_ah1_query`, `chunk_ah1_query`, `fused_recurrent_ah1_query`
- **Supported domain**: `K <= 256`, `V <= 256`, `HV % H == 0`, `float32` recurrent states `(H, Z, S)`, optional `cu_seqlens` (`B == 1`), `g_h` in `(-inf, 0]` or `None`, `beta_h > 0` or `None`, `lam0 > 0`.

---

### Layer Specification (`fla/layers/ahn.py` — `AntiHebbAttention`)

Mirrors `fla.layers.gla.GatedLinearAttention` and `fla.layers.ccq_gla.CCQGLA` 1-to-1:
- Same backbone projections and defaults: `hidden_size`, `expand_k`, `expand_v`, `num_heads`, `num_kv_heads`, `use_short_conv`, `conv_size=4`, `conv_bias=False`, `gk_proj` (`gate_low_rank_dim=16`, `F.logsigmoid / gate_logit_normalizer` with `gate_logit_normalizer=16`), `g_proj`, `FusedRMSNormGated(swish)`, `o_proj`, `state_v_first=True`.
- **AH-1 additions only**:
  - `eta_proj = nn.Linear(hidden_size, num_heads, bias=True)` with `eta_max=2.0`, `eta_init=0.1` (`weight ~ N(0, 0.02)`, `bias = logit(0.1 / 2.0) ≈ -2.944`).
  - `use_h_decay: bool = True`: when `True`, adds Mamba2-style scalar per-head decay:
    - `ah_a_proj = nn.Linear(hidden_size, num_heads, bias=False)`
    - `A_log_h = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))` (`_no_weight_decay = True`, so $\exp(A_{\log}^H) = 1$)
    - `dt_bias_h`: `[num_heads]`, initialized via inverse-softplus of log-uniform `dt ∈ [0.001, 0.05]` (`_no_weight_decay = True`, giving slow initial decay $\gamma_t^H \in [0.95, 0.999]$).
    - Computed as `g_h = -A_log_h.float().exp() * F.softplus(ah_a_proj(hidden_states).float() + dt_bias_h)`.
    - When `use_h_decay=False`, passes `g_h=None` (exact undecayed 1-to-1 mirror of `CCQGLA` without mean subtraction).
  - `use_beta_h: bool = False`: when `False`, passes `beta_h=None` ($\beta_t^H \equiv 1$); when `True`, adds `ah_b_proj = nn.Linear(hidden_size, num_heads, bias=False)` with `beta_h = sigmoid(ah_b_proj(hidden_states))`.
  - `lam0: float = 1.0`.
- **Parameter overhead at 400M** (`dim=1024, num_heads=8, head_dim=128`, `use_beta_h=False`):
  - vs. `GLA`: ~16.4K params/layer (~0.39M across 24 layers, `<0.1%`).
  - vs. `CCQGLA`: +8.2K params/layer (`ah_a_proj`) when `use_h_decay=True`, or **0 extra params** when `use_h_decay=False`.
