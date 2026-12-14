# tpid: temporal partial information decomposition

Decomposes the information that two past samples of a signal carry about its present,
`I(X[t-l1], X[t-l2] ; X[t]) = R + U1 + U2 + S`, over a grid of lag pairs (lags in samples, `l1 < l2`).

```python
import sys; sys.path.insert(0, r"<repo root>")
import tpid

res = tpid.tpid_gaussian(x, lags=[1, 2, 4, 8, 16, 32, 64, 128])   # Gaussian-copula, all lag pairs, bits
df  = tpid.to_frame(res, fs=256)                                   # columns: l1, l2, I1, I2, total, R, U1, U2, S, coinfo, S_frac, *_share
```

| Function | Purpose |
|---|---|
| `tpid_gaussian`, `tpid_from_acf` | Closed-form MMI atoms from the (copula) autocorrelation function. Works on arrays of epochs (last axis = time). |
| `ksg_tpid`, `ksg_mi` | Model-free nearest-neighbour estimate (Kraskov et al. 2004), one lag pair at a time. |
| `discrete_tpid`, `binned_tpid` | Plug-in estimate for symbol sequences / quantile-binned signals, optional Miller-Madow correction. |
| `multilag_info` | PID-free measures for more than two lags: predictive information, TC, DTC, O-information. |
| `far_window_floor` | Estimator bias when no dependence is possible (sources from distant epochs). Also flags clock-locked artefacts. |
| `gaussianized_surrogate`, `iaaft`, `phase_randomize`, `ar_surrogate` | Null models. Use `gaussianized_surrogate` with copula-based estimators. |
| `GaussianNuMIT` | Null-model normalisation of R and S at matched total information (Liardi et al. 2025). |
| `gaussian_mi_bias`, `plugin_bias_iid`, `effective_n` | Analytic bias formulas. |
| `metrics.*` | Autocorrelation timescales, Lempel-Ziv complexity, aperiodic exponent, band power, Gaussian predictive information / entropy rate. |
| `theory.*` | Closed-form autocorrelation functions of AR(p) processes and noisy sinusoids. |

Measures that do not depend on the choice of PID: `total` (= I12) and `coinfo` (= I1 + I2 - I12 = R - S).

Tests: `tpid/tests/test_tpid.py` (10 tests against analytic ground truth).

Known limits: `ksg_mi` has no Theiler window and is biased upwards for strongly autocorrelated samples; the Gaussian-copula estimator is biased downwards for short, strongly structured segments; surrogate tests should use the difference statistic described in `gaussianized_surrogate`.
