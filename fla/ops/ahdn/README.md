## Anti-Hebbian Delta Network (AHDN)

**AHDN** (`KDA + AH-1`) equips Kimi Delta Attention (KDA) with the exact same clean, stability-guaranteed, non-iterative 1-step **trace-normalized symmetric anti-Hebbian** pattern separator (`AH-1`, Candidate A) as [`ahn`](../ahn/README.md). There is no low-rank MLP/GeLU modulation, no per-dimension decay inside $H_t$, and no mean subtraction.

This document specifies the exact mathematical definition, kernel mapping, state/cache layout, and layer parameterization for `fla/ops/ahdn` and `fla/layers/ahdn.py` (no model-level integration is included for now).

---

### Mathematical Formulation

For each attention head, given $\mathbf{q}_t, \mathbf{k}_t \in \mathbb{R}^{d_k}$ and $\mathbf{v}_t \in \mathbb{R}^{d_v}$, AHDN runs in two stages:

#### 0. Q/K L2 Normalization (Stability Precondition)

Before entering Stage 1, queries and keys are L2-normalized per head:

$$
\hat{\mathbf{q}}_t = \operatorname{L2Norm}(\mathbf{q}_t) = \frac{\mathbf{q}_t}{\sqrt{\|\mathbf{q}_t\|_2^2 + \epsilon}}, \qquad
\hat{\mathbf{k}}_t = \operatorname{L2Norm}(\mathbf{k}_t) = \frac{\mathbf{k}_t}{\sqrt{\|\mathbf{k}_t\|_2^2 + \epsilon}}, \qquad \epsilon = 10^{-6}.
$$

Because $\|\hat{\mathbf{k}}_t\|_2 = 1$, every rank-1 update has unit trace $\operatorname{Tr}(\hat{\mathbf{k}}_t \hat{\mathbf{k}}_t^\top) = 1$, so the scalar normalizer $Z_t$ tracks $\operatorname{Tr}(H_t)$ exactly at every token $t$.

#### 1. Stage 1 — Trace-Normalized Symmetric Anti-Hebbian Readout (`AH-1`)

Identical to [`ahn`](../ahn/README.md). Maintain a **strictly symmetric PSD** second-moment state $H_t \in \mathbb{R}^{d_k \times d_k}$ and scalar trace normalizer $Z_t \in \mathbb{R}_{\ge 0}$:

$$
H_t = \gamma_t^H H_{t-1} + \beta_t^H \hat{\mathbf{k}}_t \hat{\mathbf{k}}_t^\top, \qquad
Z_t = \gamma_t^H Z_{t-1} + \beta_t^H,
$$

$$
\bar{H}_t = \frac{H_t}{Z_t + \lambda_0}, \qquad
\mathbf{p}_t = H_t \hat{\mathbf{q}}_t, \qquad
\tilde{\mathbf{q}}_t = \hat{\mathbf{q}}_t - \eta_t \frac{\mathbf{p}_t}{Z_t + \lambda_0} = \bigl(I - \eta_t \bar{H}_t\bigr)\hat{\mathbf{q}}_t,
$$

where:
- $\gamma_t^H = \exp(g_t^H) \in (0, 1]$ is a **scalar per-value-head** forget gate (`g_h: [B, T, HV]`), or $\gamma_t^H \equiv 1$ when `g_h=None` (undecayed). Because $\gamma_t^H$ is scalar per head, $H_t = H_t^\top \succeq 0$ holds identically.
- $\beta_t^H \in \mathbb{R}_{>0}$ defaults to fixed $\beta_t^H \equiv 1$ (`beta_h=None` at op level; `use_beta_h=False` in layer), matching CCQ and avoiding redundant degrees of freedom since constant rescaling cancels in $H_t / Z_t$, recency is controlled by $\gamma_t^H$, and suppression strength is controlled by $\eta_t$. Optional `beta_h: [B, T, HV]` is supported at the op level for ablations.
- **Stabilizing ridge $\lambda_0 > 0$** (default `1.0`) ensures $0 \preceq \bar{H}_t \preceq \frac{Z_t}{Z_t + \lambda_0} I \prec I$ strictly for all $t \ge 1$.
- **Learned step size $\eta_t = \eta_{\max} \cdot \sigma(W_\eta \mathbf{x}_t + b_\eta) \in (0, \eta_{\max})$** with $\eta_{\max} = 2.0$, giving unconditional spectral contraction $\|I - \eta_t \bar{H}_t\|_2 \le 1$ at any length $t \to \infty$ (eliminating repetitive-haystack overshoot). Warm-started with `weight ~ N(0, 0.02)` and `bias = logit(0.1 / 2.0) ≈ -2.944` ($\eta_t \approx 0.1$ at step 0).

#### 2. Stage 2 — Vector-Gated Delta Memory (`KDA`)

The separated query $\tilde{\mathbf{q}}_t$ reads from a standard KDA write-side delta memory with **full per-dimension vector forget gate** $\boldsymbol{\gamma}_t^S = \exp(\mathbf{g}_t^S) \in (0, 1)^{d_k}$ and scalar delta write gate $\beta_t^S \in (0, 1)$ (or $(0, 2)$ when `allow_neg_eigval=True`):

$$
S_t = S_{t-1}\operatorname{Diag}(\boldsymbol{\gamma}_t^S)\bigl(I - \beta_t^S \hat{\mathbf{k}}_t \hat{\mathbf{k}}_t^\top\bigr) + \beta_t^S \mathbf{v}_t \hat{\mathbf{k}}_t^\top, \qquad
\mathbf{o}_t = s \cdot S_t \tilde{\mathbf{q}}_t \in \mathbb{R}^{d_v},
$$

where $s = d_k^{-1/2}$ is the standard attention scale (or user-provided `scale`). Thus AHDN cleanly composes **read-side retroactive anti-Hebbian separation** (Stage 1) with **write-side forward delta orthogonalization** (Stage 2).

---

### Implementation Details

#### Reuse of Existing FLA Kernels (Zero Custom Triton Kernels)

Stage 1 imports the shared helper module `fla/ops/ahn/antihebb.py` verbatim so `ahn` and `ahdn` execute bit-for-bit identical anti-Hebbian query separation:

1. **Q/K L2 Normalization**:
   - `fla.modules.norm.l2norm.l2norm(q, eps=1e-6)` and `l2norm(k, eps=1e-6)`.
2. **Stage 1 Readout $\mathbf{p}_t = H_t \hat{\mathbf{q}}_t$ & Trace Normalizer $Z_t$**:
   - Calls `chunk_ah1_query` / `fused_recurrent_ah1_query` / `naive_ah1_query` from `fla.ops.ahn.antihebb`, which internally dispatch to `chunk_simple_gla` / `fused_recurrent_simple_gla` with `scale = 1.0` and the `float32` chunkwise ($C=64$) / step-by-step trace scan for $Z_t$.
   - Computes $\tilde{\mathbf{q}}_t = \hat{\mathbf{q}}_t - \frac{\eta_t}{Z_t + \lambda_0} \mathbf{p}_t$ in `float32`, then casts back to `q.dtype` before Stage 2.
   - See [`fla/ops/ahn/README.md`](../ahn/README.md) for the exact chunkwise $Z_t$ scan equations.
3. **Stage 2 — KDA Delta Memory**:
   - `chunk` mode:
     ```python
     o, st = chunk_kda(
         q=q_tilde,
         k=k_hv,
         v=v,
         g=g_s,
         beta=beta_s,
         A_log=A_log_s,
         dt_bias=dt_bias_s,
         scale=scale,
         initial_state=s0,
         output_final_state=output_final_state,
         use_qk_l2norm_in_kernel=False,
         use_gate_in_kernel=use_gate_in_kernel,
         use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
         allow_neg_eigval=allow_neg_eigval,
         safe_gate=safe_gate,
         lower_bound=lower_bound,
         state_v_first=state_v_first,
         cu_seqlens=cu_seqlens,
         disable_recompute=disable_recompute,
     )
     ```
   - `fused_recurrent` mode:
     ```python
     o, st = fused_recurrent_kda(
         q=q_tilde,
         k=k_hv,
         v=v,
         g=g_s,
         beta=beta_s,
         A_log=A_log_s,
         dt_bias=dt_bias_s,
         scale=scale,
         initial_state=s0,
         output_final_state=output_final_state,
         use_qk_l2norm_in_kernel=False,
         use_gate_in_kernel=use_gate_in_kernel,
         use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
         allow_neg_eigval=allow_neg_eigval,
         lower_bound=lower_bound,
         state_v_first=state_v_first,
         cu_seqlens=cu_seqlens,
     )
     ```
   - `naive` mode: `naive_ah1_query` (respecting `use_qk_l2norm_in_kernel=True` by default) followed by optional Stage 2 gate/beta activations (`naive_kda_gate` / `naive_kda_lowerbound_gate` when `use_gate_in_kernel=True`, `sigmoid` × `{1, 2}` when `use_beta_sigmoid_in_kernel=True`) and `fla.ops.kda.naive.naive_recurrent_kda(q=q_tilde, k=k_hv, v=v, g=g_s_act, beta=beta_s_act, scale=scale, initial_state=s0_kf, output_final_state=output_final_state)` with `state_v_first` state transposes and per-segment `cu_seqlens` iteration.

> **CRITICAL — `use_qk_l2norm_in_kernel=False` in Stage 2**:
> Both $\mathbf{q}_t$ and $\mathbf{k}_t$ are already L2-normalized before Stage 1. Stage 2 **must** pass `use_qk_l2norm_in_kernel=False` into `chunk_kda` / `fused_recurrent_kda`. Re-normalizing $\tilde{\mathbf{q}}_t$ inside KDA would undo the amplitude attenuation along high-interference eigendirections (e.g., repetitive filler keys) and break mathematical equivalence with $(I - \eta_t \bar{H}_t)\hat{\mathbf{q}}_t$.

#### Query Scaling (`scale`) Placement

Because Stage 1 is strictly linear in $\hat{\mathbf{q}}_t$, scaling before Stage 1 vs. inside Stage 2 is mathematically identical. Stage 1 **always** uses `scale = 1.0` (preserving $O(1)$ dynamic range in `bfloat16`), and Stage 2 applies `scale = d_k^{-1/2}` (or user-provided `scale`).

#### Tensor Shapes and GVA Convention

- `q`, `k`: `[B, T, H, K]` (expanded internally to `HV` heads when `HV > H`, requiring `HV % H == 0`)
- `v`, `o`: `[B, T, HV, V]`
- `g_s`: `[B, T, HV, K]` (raw logits when `use_gate_in_kernel=True`, or pre-computed log-space decay when `False`)
- `beta_s`: `[B, T, HV]` (raw logits when `use_beta_sigmoid_in_kernel=True`, or post-activation when `False`)
- `A_log_s`: `[HV]` or `None`; `dt_bias_s`: `[HV * K]` or `None` (used when `use_gate_in_kernel=True`)
- `eta`: `[B, T, HV]` (activated step size in $(0, \eta_{\max})$)
- `g_h`: `[B, T, HV]` or `None` (log-space scalar forget gate for $H_t$)
- `beta_h`: `[B, T, HV]` or `None` (optional positive write weight for $H_t$; default `None` $\implies 1$)
- `lam0`: `float` (default `1.0`)

#### State & Cache Layout (Pure-Tensor 3-Tuple, CUDA-Graph Safe)

The recurrent state is a pure-tensor 3-tuple `initial_state = (H, Z, S)` with all tensors in `float32` (no Python `int` position offset, fully compatible with `StaticDecodeCache` CUDA-graph replay):

- `H`: `[N, HV, K, K]` (`float32`, symmetric PSD)
- `Z`: `[N, HV]` (`float32`, scalar trace normalizer)
- `S`: `[N, HV, K, V]` when `state_v_first=False`, or `[N, HV, V, K]` when `state_v_first=True` (`float32`)

Here `N = B` for fixed-length inputs or `len(cu_seqlens) - 1` for varlen (`B == 1`). When `initial_state=None`, all three states default to zeros. When `output_final_state=False`, the returned `final_state` is `None`.

---

### Entry Points and Supported Domain

- **Op entry points** (exported from `fla.ops.ahdn`):
  - `naive_recurrent_ahdn`: pure PyTorch reference implementation
  - `chunk_ahdn`: chunkwise training and prefill (supports `disable_recompute`, `safe_gate`, `lower_bound`)
  - `fused_recurrent_ahdn`: short-sequence and autoregressive decode
- **Supported domain**: `K <= 256`, `V <= 256`, `HV % H == 0`, `float32` recurrent states `(H, Z, S)`, optional `cu_seqlens` (`B == 1`), `g_h` in `(-inf, 0]` or `None`, `beta_h > 0` or `None`, `lam0 > 0`.

---

### Layer Specification (`fla/layers/ahdn.py` — `AntiHebbDeltaAttention`)

Mirrors `fla.layers.kda.KimiDeltaAttention` 1-to-1:
- Same backbone projections and defaults: `hidden_size`, `expand_v`, `head_dim`, `num_heads`, `num_v_heads` (GVA), `use_short_conv=True`, `conv_size=4`, `conv_bias=False`, `f_proj`, `b_proj`, `A_log`, `dt_bias`, `allow_neg_eigval`, `safe_gate`, `lower_bound`, `g_proj`, `FusedRMSNormGated(sigmoid)`, `o_proj`, `state_v_first=True`.
- **AH-1 additions only** (at value-head count `HV = num_v_heads`):
  - `eta_proj = nn.Linear(hidden_size, num_v_heads, bias=True)` with `eta_max=2.0`, `eta_init=0.1` (`weight ~ N(0, 0.02)`, `bias = logit(0.1 / 2.0) ≈ -2.944`).
  - `use_h_decay: bool = True`: when `True`, adds Mamba2-style scalar per-value-head decay:
    - `ah_a_proj = nn.Linear(hidden_size, num_v_heads, bias=False)`
    - `A_log_h = nn.Parameter(torch.zeros(num_v_heads, dtype=torch.float32))` (`_no_weight_decay = True`, so $\exp(A_{\log}^H) = 1$)
    - `dt_bias_h`: `[num_v_heads]`, initialized via inverse-softplus of log-uniform `dt ∈ [0.001, 0.05]` (`_no_weight_decay = True`, giving slow initial decay $\gamma_t^H \in [0.95, 0.999]$).
    - Computed as `g_h = -A_log_h.float().exp() * F.softplus(ah_a_proj(hidden_states).float() + dt_bias_h)`.
    - When `use_h_decay=False`, passes `g_h=None` (undecayed $H_t$).
  - `use_beta_h: bool = False`: when `False`, passes `beta_h=None` ($\beta_t^H \equiv 1$); when `True`, adds `ah_b_proj = nn.Linear(hidden_size, num_v_heads, bias=False)` with `beta_h = sigmoid(ah_b_proj(hidden_states))`.
  - `lam0: float = 1.0`.
- **Parameter overhead at 400M** (`dim=1024, num_heads=8, head_dim=128`, `use_beta_h=False`):
  - vs. `KDA`: ~16.4K params/layer (~0.39M across 24 layers, `<0.1%`).
