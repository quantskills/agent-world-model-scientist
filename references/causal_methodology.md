# Mathematical & Algorithmic Methodology

## 1. Executable Market Causal World Model (SCM)

A versioned world model $\mathcal{M}_v = (\mathcal{V}, \mathcal{E}_v, \Theta_v)$ consists of:
- **Observable Cross-Market State Nodes** $\mathcal{V}_{\text{obs}}$ (US liquidity, commodity ratios, A-share internal structure).
- **Target Tradeable Return Nodes** $\mathcal{V}_{\text{target}}$ (e.g., `CSI300`, `CSI1000`, `DIVIDEND`, `GOLD`, `COPPER`).
- **Regime State** $R_t \in \{\text{low\_vol}, \text{normal}, \text{stress}\}$ computed causally from cross-market realized volatility percentiles.
- **Directed Causal Edges** $e = (u \to j, \ell, g, \mu_e, P_e, s_e) \in \mathcal{E}_v$, where:
  - $u \in \mathcal{V}_{\text{obs}}$ is the cause node, $j \in \mathcal{V}_{\text{target}}$ is the target asset,
  - $\ell \in \{0, 1, 2, 5\}$ is the additional lag (on top of the strict pre-open availability shift),
  - $g \in \{\text{all}, \text{low\_vol}, \text{high\_vol}, \text{pos\_only}, \text{neg\_only}\}$ is an optional nonlinear regime/sign gate,
  - $(\mu_e, P_e)$ is the online Bayesian / Recursive Least Squares posterior mean and variance of edge strength,
  - $s_e \in \{\text{active}, \text{probation}, \text{falsified}\}$ is the hypothesis lifecycle status.

## 2. Falsifiable Daily Probabilistic Prediction

Before day $T$ market open, for each target asset $j$, active edges produce the structural mean prediction and predictive variance:

$$\hat{\mu}_{j,T} = b_{j,T} + \sum_{e \in \mathcal{E}_v^{\text{active}}(j)} \mu_e \cdot \phi_e(x_{u, T-1-\ell}, R_{T-1})$$

$$\hat{\sigma}_{j,T}^2 = \sigma_{\text{aleatoric}, j, T}^2 + \sigma_{\text{epistemic}, j, T}^2$$

where $\sigma_{\text{aleatoric}}^2$ is the EWMA residual variance and $\sigma_{\text{epistemic}}^2 = \sum_e P_e \phi_e^2$ captures parameter uncertainty.
Under a Student-t / Gaussian predictive distribution, the model emits a calibrated directional probability:

$$p_{j,T} = P(r_{j,T} > 0 \mid \mathcal{M}_v, \mathcal{F}_{T-1}) = \Phi\!\left(\frac{\hat{\mu}_{j,T}}{\hat{\sigma}_{j,T}}\right)$$

## 3. Dual Surprise Metrics & Edge Credit Assignment

After day $T$ closes with realized return $r_{j,T}$ and direction $y_{j,T} = \mathbb{I}(r_{j,T} > 0)$:

1. **Directional Information Surprise (Log-Loss / Free Energy proxy)**:
   $$S^{\text{info}}_{j,T} = -\left[y_{j,T}\log(\text{clip}(p_{j,T})) + (1-y_{j,T})\log(1-\text{clip}(p_{j,T}))\right]$$
2. **Strictly Proper Distributional Surprise (Normalized Gaussian CRPS)**:
   To prevent bad models from gaming standardized residuals by inflating their own predicted variance, continuous distributional error is scored via the **strictly proper Continuous Ranked Probability Score (CRPS)** (Gneiting & Raftery 2007), normalized by a model-independent causal EWMA market volatility $\hat{\sigma}_{\text{mkt},j,T}$:
   $$\text{CRPS}(\hat{\mu}, \hat{\sigma}; r) = \hat{\sigma}\left[z(2\Phi(z)-1) + 2\phi(z) - \frac{1}{\sqrt{\pi}}\right], \quad z = \frac{r - \hat{\mu}}{\hat{\sigma}}$$
   $$S^{\text{struct}}_{j,T} = \frac{\sqrt{2} \cdot \text{CRPS}(\hat{\mu}_{j,T}, \hat{\sigma}_{j,T}; r_{j,T})}{\hat{\sigma}_{\text{mkt}, j, T}}$$
3. **Composite Rolling Surprise Index**:
   $$\bar{S}_{j,T} = \text{EMA}_\alpha\!\left(0.5 \cdot S^{\text{info}}_{j,T} + 0.5 \cdot \min(S^{\text{struct}}_{j,T}, 4.0)\right)$$
4. **Causal Edge Credit Assignment & Bounded Kalman Belief Update**:
   Each active edge $e$ receives a leave-one-edge-out counterfactual contribution score:
   $$\Delta L_e(T) = \frac{\left(r_{j,T} - (\hat{\mu}_{j,T} - c_{e,T})\right)^2 - \left(r_{j,T} - \hat{\mu}_{j,T}\right)^2}{\hat{\sigma}_{j,T}^2}$$
   Positive $\Delta L_e(T)$ means edge $e$ *reduced* squared error today; consistently negative $\Delta L_e$ accumulates falsification evidence against edge $e$. Posterior weights are updated online via a bounded Kalman filter whose process-noise covariance is capped at the Bayesian Ridge prior variance $\sigma^2/\alpha$ so dormant regime-gated edges never diverge.

## 4. Recursive Self-Improvement (RSI) & MDL Truth Court

When rolling surprise $\bar{S}_{j,T}$ exceeds its adaptive quantile/floor trigger after the cooldown window, the Scientist enters **Theory Reconstruction Mode**:

1. **Anomaly Autopsy**: Extract the recent rolling window of unexplained residuals $\varepsilon_{j, t} = r_{j, t} - \hat{\mu}_{j, t}$.
2. **Hypothesis Generation (4 Atomic Structural Mutations)**:
   - `PRUNE_FALSIFIED_EDGE`: Remove edges with persistently negative counterfactual credit.
   - `ADD_CAUSAL_EDGE`: Scan unmodeled cross-market nodes $(u, \ell, g)$ against residuals $\varepsilon_{j,t}$ and propose statistically significant causal links ($|t| \ge 2.25$).
   - `SPLIT_REGIME_GATE`: Convert an unconditionally unstable `all` edge into a regime/sign-gated edge (`high_vol`, `low_vol`, `pos_only`, `neg_only`).
   - `REPLACE_FALSIFIED_EDGE`: Atomically prune the worst-credit edge and substitute the strongest residual-explaining candidate.
3. **Truth Court Acceptance Gate (Anti-Overfitting)**:
   Every candidate world model $\mathcal{M}'$ is evaluated on a strictly chronological **Purged Walk-Forward Validation Split** (`lookback=220d` train fold → `purge_gap=5d` embargo → `val_window=60d` OOS fold, all strictly $\le T$).
   Acceptance requires **both** strict OOS surprise reduction ($\text{OOS\_Surprise}(\mathcal{M}') \le \text{OOS\_Surprise}(\mathcal{M}_{\text{curr}}) - 0.008$) **and** improvement in the **MDL-penalized Free Energy Objective**:
   $$J(\mathcal{M}) = \underbrace{\text{OOS\_NLL}(\mathcal{M}) + 0.35 \cdot \text{OOS\_CRPS}(\mathcal{M})}_{\text{Strictly Proper Surprise (Lower is Better)}} - \underbrace{\lambda_{\text{sharpe}} \cdot \text{OOS\_Sharpe}(\mathcal{M})}_{\text{Economic Utility}} + \underbrace{\lambda_{\text{mdl}} \cdot \frac{|\mathcal{E}| \log N_{\text{val}}}{2 N_{\text{val}}}}_{\text{Occam / MDL Complexity Penalty}}$$
   Only if $J(\mathcal{M}') < J(\mathcal{M}_{\text{curr}}) - \delta_{\text{min}}$ is the new theory promoted to `world_model_v(N+1)`.

## 5. Epistemic Humility Position Sizing

Position size combines signal-to-noise ratio with an explicit **Epistemic Humility Throttle**:

$$w_{j,T} = \text{clip}\!\left(\kappa \cdot \frac{\hat{\mu}_{j,T}}{\hat{\sigma}_{j,T}^2} \cdot \underbrace{\exp\!\left(-\gamma \cdot \max(0, \bar{S}_{j,T} - S_{\text{baseline}})\right)}_{\text{Epistemic Humility Throttle}}, -w_{\max}, w_{\max}\right)$$

When surprise spikes (the world model is temporarily bewildered by a regime break), the throttle automatically shrinks gross exposure to protect capital until the Truth Court validates a reconstructed causal theory.
