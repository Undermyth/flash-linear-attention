## Gated AntiHebb Rules

### Mathematical Formulation

For each attention head, the AntiHebb rules consist of two stages:

0. The keys and values are gated as

$$
\tilde{\mathbf{k}}_t=\mathbf{\beta^K_t}\odot \mathbf{k}_t,\quad \tilde{\mathbf{v}}_t=\mathbf{\beta^V_t}\odot \mathbf{v}_t.
$$

where $\mathbf{\beta^K_t}, \mathbf{\beta^V_t}\in \mathbb{R}^{d_h}$ are fine-grained gating.

1. Update of a self-correlation state, which is used for decorrelation.

$$
H_t = H_{t-1}\text{Diag}(\mathbf{\gamma_{t}})+\tilde{\mathbf{k}}_t\tilde{\mathbf{k}}_t^T.
$$

where $\mathbf{\gamma_{t}}\in \mathbb{R}^{d_h}$ is fine-grained gating. The state is read as

$$
\mathbf{q}_t^*=\mathbf{\lambda}_t \odot \mathbf{q}_t+U\text{GeLU}(V(\mathbf{q}_t-H_t\mathbf{q}_t)).
$$

The formula is a nonlinearly augmented version of two-step gradient descent on the objective $\mathcal{L}(\mathbf{x})=\frac{1}{2}\mathbf{x}^TH_t\mathbf{x}-\mathbf{q}_t^T\mathbf{x}$, which yields $\mathbf{x}=\mathbf{\eta}\mathbf{q}_t+\mathbf{\eta}(\mathbf{q}_t-\mathbf{\eta}H_t)\mathbf{q}_t$. The readout is again mixed with the original query as

$$
\tilde{\mathbf{q}}_t=\alpha_t\mathbf{q}_t+(1-\alpha_t)\mathbf{q}_t^*.
$$

$\mathbf{\lambda}_t \in \mathbb{R}^{d_h}$ is a fine-grained gating, $V\in \mathbb{R}^{r\times h_d}, U\in \mathbb{R}^{h_d\times r}$ is a pair of per-head, lowrank parameter. $\alpha_t\in \mathbb{R}$ is a per-head scalar gating.

Note: the decay gates act on the key (query-facing) side of $H$, i.e. the same convention as the value state below; with per-dimension $\mathbf{\gamma}_t$, a left-gated update $\text{Diag}(\mathbf{\gamma}_t)H_{t-1}$ would *not* be reproducible by the GLA identity above.

TODO: the design of nonlinear readout and mixing is not yet ablated by experiments

2. Update a following Hebbian memory as

$$
S_t=S_{t-1}\text{Diag}(\mathbf{\gamma_{t}})+\tilde{\mathbf{v}}_t\tilde{\mathbf{k}}_t^T.
$$

The readout is

$$
\mathbf{o}_t=S_t\tilde{\mathbf{q}_t}.
$$

### Hardware-Efficient Implementation

Both states in the AntiHebb rule follows can be reformulated as Gated Linear Attention:

$$
H_t\mathbf{q}_t=GLA(\mathbf{q}_t, \tilde{\mathbf{k}}_t, \tilde{\mathbf{k}}_t, \mathbf{\gamma_{t}}).
$$

$$
\mathbf{o}_t=GLA(\tilde{\mathbf{q}}_t, \tilde{\mathbf{k}}_t, \tilde{\mathbf{v}}_t, \mathbf{\gamma_{t}}).
$$

So the parallel and chunk implementation directly follows.

### Other Surrounding Operations in the Attention Block

$\mathbf{q}, \mathbf{k}$ are expected to be L2 normalized before entering the kernel and applying the beta ($\mathbf{\beta^K_t}$) gating.

The forgetting gate is parametrized as the Mamba2 style, just like in KDA. The gating operation is expected to be fused into kernel (`use_gate_in_kernel=True`).

### Delta-Rule Augmentation

At the second step, the Hebbian step can be further augmented by the delta rule:

$$
\mathbf{o}_t=S_{t-1}\text{Diag}(\mathbf{\gamma_{t}})(I-\tilde{\mathbf{k}}_t\tilde{\mathbf{k}}_t^T)+\tilde{\mathbf{v}}_t\tilde{\mathbf{k}}_t^T.
$$

The form follows directly as Kimi Delta Attention, and so the chunk implementation.
