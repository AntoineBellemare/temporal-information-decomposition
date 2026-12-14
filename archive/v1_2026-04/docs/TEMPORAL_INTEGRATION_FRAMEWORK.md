# Temporal Integration Index (TII): A Framework for Multi-Scale Information Decomposition

## 1. Motivation

Neural systems process information across multiple timescales simultaneously. A slow cortical oscillation (seconds) and a fast spindle (milliseconds) carry different information, but how do they relate? Are the information dynamics at one timescale a scaled copy of another, or do fundamentally different processes operate at different temporal scales?

The **Temporal Integration Index (TII)** answers this by combining two ideas:

1. **Integrated Information Decomposition (PhiID)** — which decomposes the mutual information between past and future states into 16 mechanistically distinct "atoms" (redundancy, synergy, unique contributions, and their combinations)
2. **Takens delay embedding** — which reconstructs the dynamics of a system at a chosen temporal scale using time-delayed copies of a single signal

By computing PhiID at many temporal scales and measuring how much the decomposition changes, TII quantifies whether information dynamics are **scale-invariant** (unified across timescales) or **scale-specific** (fragmented into different processes at different timescales).

---

## 2. Building Blocks

### 2.1 PhiID: Decomposing Information Flow

PhiID (Mediano et al., 2021) takes four random variables — two "past" and two "future" — and decomposes the total mutual information between past and future into **16 non-negative atoms**. Each atom captures a distinct mode of information processing:

| Notation | Source → Target | Interpretation |
|----------|----------------|----------------|
| **rtr** | Redundancy → Redundancy | Information that both sources share and both targets receive |
| **rtx** | Redundancy → Unique X | Shared past information that only X's future receives |
| **rty** | Redundancy → Unique Y | Shared past information that only Y's future receives |
| **rts** | Redundancy → Synergy | Shared past information that becomes emergent in the future |
| **xtr** | Unique X → Redundancy | X-specific past info that both futures receive |
| **xtx** | Unique X → Unique X | X-specific past info preserved in X's future |
| **xty** | Unique X → Unique Y | X-specific past info transferred to Y's future |
| **xts** | Unique X → Synergy | X-specific past info that becomes emergent |
| **ytr** | Unique Y → Redundancy | Y-specific past info that both futures receive |
| **ytx** | Unique Y → Unique X | Y-specific past info transferred to X's future |
| **yty** | Unique Y → Unique Y | Y-specific past info preserved in Y's future |
| **yts** | Unique Y → Synergy | Y-specific past info that becomes emergent |
| **str** | Synergy → Redundancy | Emergent past info that becomes shared |
| **stx** | Synergy → Unique X | Emergent past info received only by X |
| **sty** | Synergy → Unique Y | Emergent past info received only by Y |
| **sts** | Synergy → Synergy | Emergent past info that remains emergent |

The source labels (**r**edundancy, unique **x**, unique **y**, **s**ynergy) describe where information resides in the past; the target labels describe where it ends up in the future. Total MI equals the sum of all 16 atoms.

### 2.2 Takens Delay Embedding: Creating the Four Variables

Standard PhiID requires two distinct source variables and two distinct target variables. In multi-channel settings, these come naturally from two sensors. For **single-channel temporal analysis**, we use Takens delay embedding to reconstruct the system's dynamics from one signal:

$$\mathbf{X}(t, \tau) = \big[\, x(t),\; x(t+\tau),\; x(t+2\tau),\; x(t+3\tau) \,\big]$$

This creates four time-delayed copies with perfectly regular spacing:

```
x(t)      x(t+τ)      x(t+2τ)      x(t+3τ)
 p₁         p₂          t₁           t₂
  ├───τ───┤├───τ───┤├───τ───┤
         past              future
```

- **p₁, p₂** — the "past pair" (source variables for PhiID)
- **t₁, t₂** — the "future pair" (target variables for PhiID)

**Why this works.** Takens' embedding theorem (1981) guarantees that delay-coordinate vectors of a single observed variable can reconstruct the attractor of the full dynamical system, provided the embedding dimension is sufficient and the delay is chosen appropriately. With dimension 4 and a single delay parameter τ, we obtain a diffeomorphic image of the original state space for generic dynamical systems.

**What τ controls.** Each value of τ probes a different temporal scale. Small τ captures fast dynamics (high-frequency oscillations); large τ captures slow dynamics (low-frequency trends). By sweeping τ across a range of values, we build a multi-scale picture of information dynamics.

**Previous approach (two-lag problem).** An earlier version used `calc_PhiID(src, tgt, tau)` which introduced two separate lag parameters — the internal PhiID lag and an additional shift between source and target — creating irregular temporal spacing and ambiguous interpretation. The Takens construction eliminates this by using a single parameter with uniform spacing.

### 2.3 Computing the 16 Atoms

Given the four vectors (p₁, p₂, t₁, t₂), the atoms are computed via a sequence of information-theoretic operations under a Gaussian copula assumption:

1. **Joint and marginal entropies** — 15 quantities: all singles $h(p_1)$, all pairs $h(p_1, t_1)$, all triples, and the full quadruple $h(p_1, p_2, t_1, t_2)$. Computed from the log-determinant of the covariance matrix.

2. **Mutual informations and co-informations** — 9 quantities derived from the entropies (e.g., $I(p_1; t_1) = h(p_1) + h(t_1) - h(p_1, t_1)$).

3. **Redundancies** — 6 quantities via the MMI (Minimum Mutual Information) measure: $R(p_1, p_2 \to t_1) = \min\{I(p_1; t_1),\; I(p_2; t_1),\; I(p_1, p_2; t_1)\}$.

4. **Double redundancy** — $rtr = \min\{I(p_1; t_1),\; I(p_1; t_2),\; I(p_2; t_1),\; I(p_2; t_2)\}$: redundancy common to all four source–target pairs.

5. **16-atom linear system** — A 16×16 binary matrix **A** encodes how the 16 atoms sum to produce the 16 known quantities (rtr, six redundancies, nine MI/co-info values). Solving **Ax** = **b** yields the atom values.

Each atom is reduced to a scalar per window by averaging over timepoints within the segment $\big[\, \text{mean over } t \text{ for fixed τ and window} \,\big]$.

---

## 3. Grouped Metrics

The 16 atoms are aggregated into higher-level metrics that correspond to interpretable information-processing modes.

### 3.1 Information Dynamics (6 metrics)

| Metric | Atoms | Meaning |
|--------|-------|---------|
| **Storage** | rtr + xtx + yty + sts | Information maintained from past to future |
| **Copy** | xtx + yty | Information faithfully replicated in each variable |
| **Transfer** | xty + ytx | Information that moves between the two temporal positions |
| **Erasure** | rtx + rty | Shared past information lost to only one future variable |
| **Upward causation** | xts + yts + rts | Micro-to-macro: individual past states producing emergent futures |
| **Downward causation** | stx + sty + str | Macro-to-micro: emergent past states constraining individual futures |

### 3.2 IIT-Inspired Metrics (4 metrics)

| Metric | Atoms | Meaning |
|--------|-------|---------|
| **Information storage** | xtx + yty + rtr + sts | Total information preserved over time |
| **Transfer entropy** | xty + xtr + str + sty | Total information flowing between variables |
| **Causal density** | xtr + ytr + sty + str + str + xty + ytx + stx | Complexity of directed causal interactions |
| **Integrated information** | rts + xts + sts + sty + str + yts + ytx + stx + xty − rtr | Synergistic integration minus double redundancy; approximates Φ |

---

## 4. The Temporal Integration Index

### 4.1 Definition

TII quantifies how consistently a metric's information-theoretic profile behaves across temporal scales. The computation proceeds in four steps:

**Step 1: Raw metric matrix.** For a given metric $m$ (e.g., Storage), collect its value at each τ and each window. This yields a matrix $R^{(m)}$ of shape $(n_\tau \times n_\text{windows})$.

**Step 2: Z-normalize across windows within each τ.** Each row (one τ) is independently standardized:

$$z_{i,w} = \frac{R^{(m)}_{i,w} - \mu_i}{\sigma_i}$$

where $\mu_i$ and $\sigma_i$ are the mean and standard deviation of τ-row $i$ across its valid windows. This removes differences in absolute magnitude between temporal scales so that only the **relative pattern** across windows matters—i.e., windows are ranked within each τ.

**Step 3: Cross-τ divergence.** For each window $w$, compute the standard deviation across the z-scored τ values:

$$D_w = \text{std}\big(\{z_{i,w}\}_{i=1}^{n_\tau}\big)$$

If all τ values agree on the ranking of window $w$, the z-scores are identical and $D_w = 0$. If different τ values disagree (window ranks high at one scale but low at another), $D_w$ is large.

**Step 4: TII.**

$$\text{TII}_w = \frac{1}{1 + D_w}$$

| TII value | Interpretation |
|-----------|----------------|
| **≈ 1** | Scale-invariant — all temporal scales assign this window the same relative rank |
| **≈ 0.5** | Moderate divergence — some scale-specific behaviour |
| **→ 0** | Scale-specific — the metric behaves completely differently at different τ |

A minimum of 2 valid τ values per window is required; otherwise TII is undefined (NaN).

### 4.2 What TII Measures, and What It Does Not

**TII measures temporal scale invariance.** A TII of 1.0 means that, for example, Storage at τ = 30s and Storage at τ = 450s rank this particular window identically relative to all other windows. The absolute magnitude can differ — it is the relative pattern that must agree.

**TII does not measure the magnitude of information.** Two windows can have identical TII but very different amounts of Storage in bits. TII is about consistency of structure across scales, not about how much information is present.

**TII does not differentiate metrics.** Because all 10 grouped metrics are derived from overlapping subsets of the same 16 atoms, and the z-normalization is per-metric, the common component of "overall signal quality" dominates. In practice, all metrics show nearly identical TII distributions per sleep stage. This is why complementary views — MI-proportion and relative TII — are needed (see §6).

### 4.3 Pre-processing: Per-Window Z-Scoring

Before Takens embedding, each signal segment is optionally z-scored to zero mean and unit variance:

$$\tilde{x}_w(t) = \frac{x_w(t) - \bar{x}_w}{\sigma_w}$$

This removes amplitude and power differences between windows (and thus between sleep stages), so that TII reflects the temporal *structure* of information dynamics rather than the signal *power*. If disabled, stages with high EEG amplitude (e.g., N3 slow waves) would dominate the raw atom values.

### 4.4 Surrogate Baseline

To determine whether observed TII reflects genuine temporal structure (rather than spectral properties), the signal is compared against phase-shuffled surrogates:

1. **FFT** the original signal
2. **Randomize phases** uniformly on $[-\pi, \pi]$, preserving conjugate symmetry and power spectrum
3. **Inverse FFT** to produce a surrogate signal with identical autocorrelation but destroyed temporal structure
4. Repeat $N$ times (default: 3)

For each surrogate, the full pipeline is re-run and divergence values collected. The real divergence is then z-scored against the surrogate distribution:

$$z_w^\text{surr} = \frac{D_w^\text{real} - \bar{D}_w^\text{surr}}{\sigma_w^\text{surr}}$$

- $z < -2$: **Significantly more integrated** than chance — real temporal structure promotes scale invariance
- $z > 2$: **Significantly more fragmented** — real structure promotes scale divergence
- $|z| < 2$: Not significantly different from the spectral null

---

## 5. Multi-Scale Analysis Pipeline

### 5.1 Parameters (Current Configuration)

| Parameter | Value | Purpose |
|-----------|-------|---------|
| τ values | 30, 60, 90, …, 450 s (15 values) | Temporal scales probed |
| Window | 30 s (= 1 sleep epoch) | Non-overlapping analysis windows |
| Channels | C3, F3, O1 | EEG electrodes |
| Surrogates | 3 | Phase-shuffled null models |
| Same-stage filter | Yes | Drop windows where the Takens span crosses a stage boundary |
| Per-window z-score | Yes | Remove amplitude differences between windows |
| Autocorrelation boundary | 30 s | Split τ into within/above-autocorrelation regimes |
| PhiID estimator | Gaussian copula, MMI redundancy | Standard PhiID assumptions |

### 5.2 Same-Stage Filtering

For sleep analysis, the Takens embedding span is $3\tau$ samples beyond the window start. At large τ (e.g., τ = 450s = 7.5 minutes), this extends across multiple 30-second sleep epochs. The same-stage filter checks that all epochs spanned by the embedding carry the same sleep-stage label. If not, the window is dropped for that τ. This ensures that each PhiID computation reflects within-stage dynamics, not stage transitions.

Consequence: longer τ values have fewer valid windows — especially for short-duration stages like REM. At τ = 300s, REM may have only 1 valid window out of 60.

### 5.3 Dense vs. Strict-Common Window Sets

- **Dense approach** (used for TII): each window gets TII computed from whatever subset of τ values are available. This maximizes coverage (e.g., 514 windows).
- **Strict-common set** (used for surrogates): only windows valid at all τ values are included. This ensures fair comparison but dramatically reduces sample size (e.g., 59 windows).

---

## 6. Complementary Perspectives

TII alone shows identical stage patterns across all metrics due to shared atoms. Three complementary views reveal different aspects of the data:

### 6.1 MI-Proportion

**Definition.** For each atom $a$, at each (τ, window):

$$p_a = \frac{a}{\sum_{j=1}^{16} a_j}$$

A grouped metric's MI-proportion is the sum of its constituent atoms' proportions. This answers: **"What fraction of total information does this metric account for?"**

MI-proportion removes the total-MI confound (N3 has much higher absolute MI than Wake) and reveals the **compositional** structure of information processing. It shows, for example, that Storage ≈ 25% of MI, Integrated information ≈ 55%, while Copy ≈ 2% — and that these proportions are remarkably stable across sleep stages.

### 6.2 Raw TII Violins

The standard TII (0–1) per window, plotted by sleep stage. Shows the common stage-driven signal: N3 lowest (most scale-specific), REM highest (most scale-invariant), with large effect sizes (ε² > 0.4). This pattern is identical across all 10 metrics because TII measures a shared "overall signal quality" factor.

### 6.3 MI-Proportion Spectrum (Across τ)

MI-proportion plotted as a function of τ (log-scaled x-axis), one line per sleep stage. Shows how the composition of information changes across temporal scales. Uses median with IQR (interquartile range) for robustness, and requires ≥ 10 valid windows per (τ, stage) point to suppress noise from sparse data at high τ.

---

## 7. Implementation

### File Structure

```
scripts/phiid/
├── TII_eeg_sleep_compute.py     # Core pipeline: data loading, embedding,
│                                 #   PhiID atoms, TII, surrogates
├── TII_eeg_sleep_plot.py         # Per-channel plots: 12-panel detail,
│                                 #   violins, spectra, hypnogram, etc.
└── TII_eeg_sleep_cross_channel.py # Cross-electrode comparison plots
```

### Data Flow

```
Raw EEG  →  Bandpass (0.5–60 Hz)  →  30s windows  →  z-score each window
         →  For each τ:
              Takens embed (4 vectors)  →  PhiID atoms (16)  →  Grouped metrics (10)
         →  Z-normalize across windows per τ
         →  Divergence (std across τ per window)  →  TII = 1/(1+D)
         →  Surrogate z-score
```

### Output Files

For each channel and band:
- `metrics_by_tau_{hash}.npz` — Raw metric matrices + individual atom matrices (shape: n_τ × n_windows)
- `tii_per_window_{hash}.csv` — Per-window TII, divergence, z-score, stage labels, timestamps
- `plots/{hash}/` — All generated figures

---

## 8. Key Findings from Sleep EEG

1. **TII is strongly stage-dependent** — N3 (deep sleep) shows the lowest TII (~0.5), indicating scale-specific dynamics; N2 and REM show higher TII (~0.85), indicating more scale-invariant processing.

2. **The stage effect is shared across all metrics** — All 10 grouped metrics show nearly identical TII distributions per stage, because TII captures a common factor (likely related to how slow-wave activity interacts with the embedding).

3. **Information composition is stage-independent** — MI-proportion analysis reveals that the *fraction* of total MI allocated to each metric (Storage, Transfer, etc.) is remarkably stable across sleep stages. The stages differ in *how much* total information there is, not in *what kind*.

4. **Transfer entropy is the exception** — Among MI-proportion comparisons, Transfer entropy shows a modest but significant stage effect (KW p ≈ 0.008), suggesting the relative importance of information transfer changes with sleep depth.

5. **High τ degrades gracefully** — At τ > 150s, REM and other short stages lose valid windows due to the same-stage filter. The current pipeline handles this via minimum-window thresholds (≥ 10) for plotting and NaN propagation for statistics.

### 8.6 Cross-Channel Spatial Analysis
TII synchrony and PLV across channels reveal whether temporal integration is a global brain state or channel-specific.

### 8.7 Surrogate-Validated Significance
Phase-shuffled surrogates ensure that observed integration/fragmentation is not an artifact of the signal's power spectrum.

---

## 9. Theoretical Considerations & Caveats

### 9.1 Why Takens Embedding Works for PhiID

**Rationale**: Takens' theorem guarantees that a delay embedding of a single scalar time series reconstructs the topology of the underlying dynamical system's attractor. PhiID then decomposes the information relationships within this reconstructed state space.

**Key advantage over v2**: The regular spacing (`τ, τ, τ`) ensures that the "past" and "future" partitions of the 4-vector have identical temporal resolution, eliminating the asymmetry that arose from the two-lag approach.

**Interpretation**:
- Standard PhiID: "How do X and Y share information?"
- Takens PhiID: "What is the information structure of the signal's delay-embedded attractor at scale τ?"

### 9.2 What the 4 Vectors Represent

| Vector | Constructed As | Role in PhiID |
|--------|---------------|---------------|
| p1 = x(t) | signal[0:N] | Past of process 1 |
| p2 = x(t+τ) | signal[τ:N+τ] | Past of process 2 |
| t1 = x(t+2τ) | signal[2τ:N+2τ] | Future of process 1 |
| t2 = x(t+3τ) | signal[3τ:N+3τ] | Future of process 2 |

The "past" (p1, p2) and "future" (t1, t2) partition occurs at the midpoint of the embedding, with each half spanning one τ step.

### 9.3 Known Limitations

1. **Gaussian assumption**: We use `kind='gaussian'`, assuming linear relationships. Non-linear dynamics may be missed.

2. **Stationarity**: PhiID assumes stationary statistics within each window. Fast transients may violate this.

3. **Single variable**: Takens embedding uses one channel at a time. Cross-channel PhiID (bivariate) is a different analysis.

4. **Minimum samples**: Each window needs `window_samples + 3 × τ_embed` data points. Large τ values (e.g., 180) consume 540 samples for embedding alone, requiring sufficiently long windows.

5. **Normalization**: Each of the 4 vectors is divided by its own standard deviation before computing information quantities. Near-constant segments (std ≈ 0) are clamped.

### 9.4 Alternative Approaches

| Alternative | Pros | Cons |
|-------------|------|------|
| **v2 (calc_PhiID + extra_lag)** | Uses library API directly | Two-lag ambiguity, irregular spacing |
| **Bandpass then PhiID** | Clean frequency separation | Loses transients |
| **Wavelet + PhiID** | Time-frequency resolution | Computationally expensive |
| **Bivariate (cross-channel)** | Standard interpretation | Doesn't capture temporal self-structure |

### 9.5 When This Approach Works Best

✅ **Good for**:
- Signals with rich temporal autocorrelation (EEG, heartbeat)
- Questions about scale-invariance vs multi-scale structure
- Comparing integration across conditions/channels/τ values

⚠️ **Caution with**:
- White noise or near-random signals (no structure to decompose)
- Very short recordings (< 10 seconds)
- Highly non-stationary signals (use shorter windows)

---

## 10. Interpretation Guide

### High TII + High Coupling + Negative Z-score
→ **Integrated dynamics**: The signal maintains consistent information structure across timescales, more than expected by chance.

### Low TII + Low Coupling + Positive Z-score
→ **Fragmented dynamics**: Different timescales process information independently.

### Asymmetric Granger + Non-zero Phase Difference
→ **Hierarchical processing**: One timescale drives the other, suggesting top-down or bottom-up causation.

### Storage high TII, Transfer low TII
→ **Memory is scale-invariant, flow is scale-specific**: The system maintains memory across timescales but processes information transfers at each scale independently.

### High Cross-Channel TII Sync + High Global PLV
→ **Spatially coordinated temporal integration**: Multiple brain regions integrate across timescales in synchrony.

---

## 11. References

- Mediano, P.A.M., et al. (2021). *Integrated information decomposition*
- Takens, F. (1981). *Detecting strange attractors in turbulence*
- Lizier, J.T. (2014). *JIDT: An information-theoretic toolkit*
- Schreiber, T. (2000). *Measuring information transfer*
- Lachaux, J.P., et al. (1999). *Measuring phase synchrony in brain signals*
- Williams, P.L. & Beer, R.D. (2010). *Nonnegative decomposition of multivariate information*

---

## 12. Citation

If you use this framework, please cite:
```
Temporal Integration Framework for PhiID Analysis (Takens Embedding v3)
https://github.com/[your-repo]/temporal-phiid
```

---

*Document updated: April 2026*
*Framework version: 3.0 (Takens Embedding)*
