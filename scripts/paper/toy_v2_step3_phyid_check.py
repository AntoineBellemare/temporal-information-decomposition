"""Toy v2, step 3 (check): reproduce the v1 PhiID sinusoid atoms with the phyid package bundled in the repository
(integrated-info-decomp/phyid, read-only import) and compare with the MMI lattice in toy_v2_common.phiid_mmi_atoms.
Output: results/paper_v2/toy/step3_phiid_phyid_check.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import tpid
sys.path.insert(0, os.path.join(C.REPO, "integrated-info-decomp"))
from phyid.calculate import (_get_entropy_four_vec, _get_coinfo_four_vec, _get_redundancy_four_vec,
                             _get_double_redundancy_four_vec, _get_atoms_four_vec)

if __name__ == "__main__":
    np.random.seed(42); n = 12000; t = np.arange(n)
    x = np.sin(2 * np.pi * t / 20) + 0.2 * np.random.randn(n)          # v1 generate_sine_wave, seed 42
    rows = []
    for tau in (5, 10):
        N = n - 3 * tau
        X = np.stack([x[i * tau: N + i * tau] for i in range(4)])
        X = (X - X.mean(1, keepdims=True)) / X.std(1, ddof=1, keepdims=True)
        h = _get_entropy_four_vec(X, kind="gaussian"); I = _get_coinfo_four_vec(h); Rr = _get_redundancy_four_vec("MMI", I)
        calc = {"h_res": h, "I_res": I, "R_res": Rr}; calc["rtr"] = _get_double_redundancy_four_vec("MMI", calc)
        at = {k: float(np.nanmean(v)) for k, v in _get_atoms_four_vec(calc).items()}
        rho = tpid.acf(x, 3 * tau); idx = np.arange(4) * tau
        mine = C.phiid_mmi_atoms(rho[np.abs(idx[:, None] - idx[None, :])])
        for k in ("rtr", "xtx", "yty", "rts", "xts", "str", "stx", "sts"):
            rows.append(dict(tau=tau, atom=k, phyid_value=at[k], own_lattice_nats=mine[k] * np.log(2), own_lattice_bits=mine[k], n_samples=n, seed=42))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(C.OUT, "step3_phiid_phyid_check.csv"), index=False)
    print(df.round(3).to_string())
