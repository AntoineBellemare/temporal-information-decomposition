"""PhiID assessment, step 3: estimator floor of the Gaussian single-tau Takens PhiID when past and future are independent.

 white        Gaussian white noise, 4x4 sample covariance of the embedding (the user's route; tau = 1)
 white_acf    Gaussian white noise, Toeplitz matrix from the biased sample ACF of the series (route used in the EEG pilot)
 indep_ar     past pair (x(t), x(t+tau)) from one autocorrelated series, future pair from an independent series with
              the same ACF: sources are unrelated to targets but samples are autocorrelated (AR(1) phi = 0.9, 0.99;
              AR(2) oscillator period 20, pole modulus 0.95; tau = 1 and 8)
Sample sizes N = 250 ... 30,000 (including 7,680 = one 30-s epoch at 256 Hz); 1,000 repetitions per cell for white noise,
500 for the autocorrelated cases; seed sequence base 11. Units: bits and nats.
Analytic reference: E[total] = tpid.gaussian_mi_bias(N, 2, 2) (about 2/(N ln 2) bits = 2/N nats for independent samples).
Outputs: results/paper_v2/phiid/floor_by_n.csv (long), floor_summary_n7680.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phiid_assess_common as PC
import tpid

NS = [250, 500, 1000, 2000, 4000, 7680, 30000]
AR = {"ar1_0.9": [0.9], "ar1_0.99": [0.99], "ar2_osc": list(tpid.theory.ar2_from_oscillation(20, 0.95))}


def summarise(at, I, label, n, tau, n_rep, rows):
    tot = I["I_xytab"]; m = PC.metrics(at)
    q = dict(list(at.items()) + [("total", tot)] + list(m.items()))
    for k, v in q.items():
        v = np.asarray(v)
        rows.append(dict(case=label, tau=tau, n_samples=n, n_rep=n_rep, quantity=k, mean_bits=v.mean(), sd_bits=v.std(ddof=1),
                         p95_bits=np.percentile(v, 95), p05_bits=np.percentile(v, 5), mean_nats=v.mean() * PC.LN2, p95_nats=np.percentile(v, 95) * PC.LN2,
                         frac_negative=float(np.mean(v < 0)), analytic_total_bias_bits_iid=tpid.gaussian_mi_bias(n, 2, 2)))


def main():
    ss = np.random.SeedSequence(11); rows = []
    for n in NS:
        rng = np.random.default_rng(ss.spawn(1)[0]); n_rep = 1000
        C = np.empty((n_rep, 4, 4)); abc = np.empty((n_rep, 3))
        for r in range(n_rep):
            x = rng.standard_normal(n + 3)
            C[r] = np.cov(PC.embed(x, 1)); rho = tpid.acf(x[:n], 3); abc[r] = rho[1:4]
        I = PC.gaussian_mis_from_cov(C); summarise(PC.mmi_lattice(I), I, "white", n, 1, n_rep, rows)
        I = PC.mis_closed_form(*abc.T); summarise(PC.mmi_lattice(I), I, "white_acf", n, 1, n_rep, rows)
    for name, coefs in AR.items():
        for tau in (1, 8):
            for n in (1000, 7680, 30000):
                rng = np.random.default_rng(ss.spawn(1)[0]); n_rep = 500; C = np.empty((n_rep, 4, 4))
                for r in range(n_rep):
                    xa = PC.sim_ar(coefs, n + 3 * tau, rng); xb = PC.sim_ar(coefs, n + 3 * tau, rng)
                    E = np.stack([xa[:n], xa[tau:n + tau], xb[2 * tau:n + 2 * tau], xb[3 * tau:n + 3 * tau]])
                    C[r] = np.cov(E)
                I = PC.gaussian_mis_from_cov(C); summarise(PC.mmi_lattice(I), I, f"indep_{name}", n, tau, n_rep, rows)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(PC.OUT, "floor_by_n.csv"), index=False)
    df[df.n_samples == 7680].to_csv(os.path.join(PC.OUT, "floor_summary_n7680.csv"), index=False)


if __name__ == "__main__":
    main()
