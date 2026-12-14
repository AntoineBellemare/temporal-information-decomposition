"""PhiID assessment, step 1: code audit. Numerical agreement of three routes to the single-tau Takens PhiID.

 (a) the user's route: private phyid functions on rows [x(t), x(t+tau), x(t+2tau), x(t+3tau)] (scripts/phiid/*.py)
 (b) the public API: phyid.calculate.calc_PhiID(x[:-tau], x[tau:], 2*tau)
 (c) closed form from the theoretical autocorrelation function (Toeplitz 4x4 covariance, own MMI lattice)
Processes: AR(1) phi=0.9, AR(2) oscillator (period 20 samples, pole modulus 0.95), Gaussian white noise.
One simulation of N = 400,000 samples per process (seeds 101, 102, 103), tau in {1, 2, 5, 10}.
Also: unit check, effect of mean-centring, discrete route (binary input), and whether redundancy='CCS' runs.
Outputs (results/paper_v2/phiid/): audit_route_agreement.csv, audit_route_atoms_long.csv, audit_misc_checks.csv
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phiid_assess_common as PC
import tpid

N = 400_000
TAUS = [1, 2, 5, 10]
PROC = {"ar1_0.9": ([0.9], 101), "ar2_osc": (list(tpid.theory.ar2_from_oscillation(20, 0.95)), 102), "white": ([], 103)}


def main():
    rows, long = [], []
    for name, (coefs, seed) in PROC.items():
        rng = np.random.default_rng(seed)
        x = PC.sim_ar(coefs, N, rng) if coefs else rng.standard_normal(N)
        rho = tpid.theory.ar_acf(coefs, 3 * max(TAUS)) if coefs else np.r_[1.0, np.zeros(3 * max(TAUS))]
        for tau in TAUS:
            ai, Ii = PC.phyid_internal(x, tau)                 # nats
            ap, Ip = PC.phyid_public(x, tau)                   # nats
            an, _ = PC.phyid_internal(x, tau, center=False)    # variant used in TII_eeg_sleep_compute.py (no centring)
            ao = PC.atoms_from_samples(x, tau)                 # bits, own lattice, sample covariance
            ac = PC.atoms_from_acf(rho[tau], rho[2 * tau], rho[3 * tau])   # bits, closed form
            ic = PC.mis_closed_form(rho[tau], rho[2 * tau], rho[3 * tau])
            tot_c = float(ic["I_xytab"]); tot_i = float(Ii["I_xytab"])
            rows.append(dict(process=name, tau=tau, n_samples=N, seed=seed,
                             max_abs_internal_minus_public_nats=max(abs(ai[k] - ap[k]) for k in PC.ATOMS),
                             max_abs_internal_minus_uncentred_nats=max(abs(ai[k] - an[k]) for k in PC.ATOMS),
                             max_abs_internal_over_ln2_minus_own_sample_bits=max(abs(ai[k] / PC.LN2 - float(ao[k])) for k in PC.ATOMS),
                             max_abs_internal_over_ln2_minus_closed_form_bits=max(abs(ai[k] / PC.LN2 - float(ac[k])) for k in PC.ATOMS),
                             tdmi_phyid_as_returned=tot_i, tdmi_closed_form_bits=tot_c, tdmi_closed_form_nats=tot_c * PC.LN2,
                             ratio_phyid_to_closed_form_bits=tot_i / tot_c if tot_c > 1e-9 else np.nan))
            for k in PC.ATOMS:
                long.append(dict(process=name, tau=tau, atom=k, phyid_internal_nats=ai[k], phyid_public_nats=ap[k],
                                 phyid_internal_bits=ai[k] / PC.LN2, closed_form_bits=float(ac[k]), n_samples=N, seed=seed))
    pd.DataFrame(rows).to_csv(os.path.join(PC.OUT, "audit_route_agreement.csv"), index=False)
    pd.DataFrame(long).to_csv(os.path.join(PC.OUT, "audit_route_atoms_long.csv"), index=False)

    misc = []
    # v1 report Fig. 4, AR(1) phi=0.9, tau=5 (printed 'bits'): rtr 0.02, rtx 0.04, ytr 0.04, ytx 0.10
    rho = tpid.theory.ar_acf([0.9], 15); ac = PC.atoms_from_acf(rho[5], rho[10], rho[15])
    for k, v1 in dict(rtr=0.02, rtx=0.04, ytr=0.04, ytx=0.10).items():
        misc.append(dict(check="v1_fig4_ar1_0.9_tau5", item=k, value_a=v1, label_a="v1 printed value (labelled bits)",
                         value_b=float(ac[k]) * PC.LN2, label_b="closed form in nats", value_c=float(ac[k]), label_c="closed form in bits"))
    # discrete route on binary input: internal vs public; and internal route on non-binary input
    rng = np.random.default_rng(104); n = 100_000
    xb = np.zeros(n, int); xb[:2] = rng.integers(0, 2, 2); fl = rng.random(n) < 0.05
    for t in range(2, n):
        xb[t] = (xb[t - 1] ^ xb[t - 2]) ^ int(fl[t])
    ai, _ = PC.phyid_internal(xb, 1, kind="discrete"); ap, _ = PC.phyid_public(xb, 1, kind="discrete")
    misc.append(dict(check="discrete_internal_vs_public_binary_input", item="max abs difference (bits), noisy XOR, N=100000, seed 104",
                     value_a=max(abs(ai[k] - ap[k]) for k in PC.ATOMS), label_a="bits"))
    try:
        PC.phyid_internal(rng.standard_normal(5000), 1, kind="discrete"); msg = "ran"
    except Exception as e:
        msg = f"raises {type(e).__name__}"
    misc.append(dict(check="discrete_internal_on_continuous_input", item=msg, label_a="internal route does not binarise; public route binarises at the mean"))
    # CCS: does it run, do the atoms sum to the total, do the reversal+swap pairs agree?
    x = PC.sim_ar([0.9], 100_000, np.random.default_rng(105))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tau in (1, 5):
            try:
                ac_, Ic_ = PC.phyid_internal(x, tau, redundancy="CCS")
                am_, _ = PC.phyid_internal(x, tau, redundancy="MMI")
                misc.append(dict(check=f"ccs_runs_ar1_0.9_tau{tau}", item="sum of 16 atoms minus TDMI (nats)",
                                 value_a=sum(ac_.values()) - Ic_["I_xytab"], label_a="nats",
                                 value_b=min(ac_.values()), label_b="most negative CCS atom (nats)",
                                 value_c=max(abs(ac_[k] - ac_[PC.REV_SWAP[k]]) for k in PC.ATOMS), label_c="max |atom - reversal+swap partner| (nats)"))
                for k in PC.ATOMS:
                    misc.append(dict(check=f"ccs_atoms_ar1_0.9_tau{tau}", item=k, value_a=ac_[k], label_a="CCS (nats)", value_b=am_[k], label_b="MMI (nats)"))
            except Exception as e:
                misc.append(dict(check=f"ccs_runs_ar1_0.9_tau{tau}", item=f"raises {type(e).__name__}: {e}"))
    pd.DataFrame(misc).to_csv(os.path.join(PC.OUT, "audit_misc_checks.csv"), index=False)


if __name__ == "__main__":
    main()
