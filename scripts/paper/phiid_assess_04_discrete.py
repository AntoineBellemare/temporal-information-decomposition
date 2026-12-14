"""PhiID assessment, step 4: discrete estimator on noisy XOR and noisy COPY; comparison with the two-lag temporal PID.

Exact results: joint pmf of (x(t), x(t+tau), x(t+2tau), x(t+3tau)) from the stationary Markov chain of the process
(XOR: x[t] = x[t-1] XOR x[t-2] XOR Bernoulli(f); COPY: x[t] = x[t-1] XOR Bernoulli(f)), nine mutual informations, MMI lattice.
 f = 0.05 (flip probability 5 %), f = 0.025 (the v1 PhiID generator replaces 5 % of the samples by a fair coin = 2.5 % flips),
 f = 0 (noise-free XOR: period-3 orbit 1,1,0).
Simulations (phyid discrete route, private functions as in the user's scripts): N = 100,000, seeds 201-203; and the
v1 generator itself (scripts/phiid/toy_examples.py generate_xor_process, seed 42, N = 12,000 and 15,000).
Temporal PID read off the same pmf: sources (x(t), x(t+tau)) -> target x(t+2tau) is the pair of lags (tau, 2tau);
-> target x(t+3tau) is the pair (2tau, 3tau).
Outputs: results/paper_v2/phiid/discrete_exact.csv, discrete_simulated.csv
Units: bits (phyid's discrete path uses log2).
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phiid_assess_common as PC


def pid_from_mis(I):
    out = {}
    for name, (i_far, i_near, i_joint) in {"p12": (I["I_xta"], I["I_yta"], I["I_xyta"]), "p23": (I["I_xtb"], I["I_ytb"], I["I_xytb"])}.items():
        R = min(i_far, i_near)
        out.update({f"{name}_R": R, f"{name}_U_near": i_near - R, f"{name}_U_far": i_far - R, f"{name}_S": i_joint - max(i_far, i_near), f"{name}_total": i_joint})
    return out


def row_from_mis(label, tau, I, extra=None):
    at = {k: float(v) for k, v in PC.mmi_lattice(I).items()}; m = PC.metrics(at)
    row = dict(process=label, tau=tau); row.update(extra or {})
    row.update({k: float(I[k]) for k in PC.MI_KEYS}); row.update(at); row.update({k: float(v) for k, v in m.items()}); row.update(pid_from_mis(I))
    row["n_negative_atoms"] = int(sum(v < -1e-12 for v in at.values())); row["sum_abs_atoms_over_total"] = sum(abs(v) for v in at.values()) / I["I_xytab"] if I["I_xytab"] > 0 else np.nan
    return row


def v1_xor(n, noise_prob=0.05, seed=42):
    """Copy of scripts/phiid/toy_examples.py generate_xor_process (same random-number calls)."""
    np.random.seed(seed)
    x = np.zeros(n, dtype=int); x[0] = np.random.randint(0, 2); x[1] = np.random.randint(0, 2)
    for t in range(2, n):
        x[t] = np.random.randint(0, 2) if np.random.rand() < noise_prob else x[t - 1] ^ x[t - 2]
    return x.astype(float)


def main():
    rows = []
    for f in (0.05, 0.025):
        P, e = PC.xor_chain(f)
        for tau in range(1, 10):
            rows.append(row_from_mis(f"xor_flip_{f}", tau, PC.discrete_mis_from_pmf(PC.pmf4_from_hmm(P, e, tau))))
    orbit = np.array([1, 1, 0] * 40)
    for tau in range(1, 7):
        p = np.zeros((2, 2, 2, 2))
        for t in range(3):
            p[orbit[t], orbit[t + tau], orbit[t + 2 * tau], orbit[t + 3 * tau]] += 1 / 3
        rows.append(row_from_mis("xor_noise_free_period3", tau, PC.discrete_mis_from_pmf(p)))
    P, e = PC.copy_chain(0.05)
    for tau in (1, 2, 3, 5):
        rows.append(row_from_mis("copy_flip_0.05", tau, PC.discrete_mis_from_pmf(PC.pmf4_from_hmm(P, e, tau))))
    pd.DataFrame(rows).to_csv(os.path.join(PC.OUT, "discrete_exact.csv"), index=False)

    sim = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in (201, 202, 203):
            rng = np.random.default_rng(seed); n = 100_000
            fl = (rng.random(n) < 0.05).astype(int)
            x = np.zeros(n, int); x[:2] = rng.integers(0, 2, 2); c = np.zeros(n, int); c[0] = rng.integers(0, 2)
            for t in range(2, n):
                x[t] = x[t - 1] ^ x[t - 2] ^ fl[t]
            for t in range(1, n):
                c[t] = c[t - 1] ^ fl[t]
            for label, s in (("xor_flip_0.05", x), ("copy_flip_0.05", c)):
                for tau in (1, 3, 5):
                    at, I = PC.phyid_internal(s, tau, kind="discrete")
                    sim.append(dict(process=label, generator="own", tau=tau, n_samples=n, seed=seed, **at, total=I["I_xytab"]))
        for n in (12000, 15000):
            x = v1_xor(n)
            for tau in (1, 5):
                at, I = PC.phyid_internal(x, tau, kind="discrete")
                sim.append(dict(process="xor_v1_generator_5pct_replacement", generator="v1 generate_xor_process", tau=tau, n_samples=n, seed=42, **at, total=I["I_xytab"]))
        x = v1_xor(12000, noise_prob=0.0)
        for tau in (1, 5):
            at, I = PC.phyid_internal(x, tau, kind="discrete")
            sim.append(dict(process="xor_v1_generator_noise_free", generator="v1 generate_xor_process, noise_prob=0", tau=tau, n_samples=12000, seed=42, **at, total=I["I_xytab"]))
    pd.DataFrame(sim).to_csv(os.path.join(PC.OUT, "discrete_simulated.csv"), index=False)


if __name__ == "__main__":
    main()
