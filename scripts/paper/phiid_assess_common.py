"""Shared code for the assessment of single-signal 'temporal PhiID' (Takens embedding with one delay tau).

Embedding (variable order used everywhere):  0: Xp = x(t), 1: Yp = x(t+tau), 2: Xf = x(t+2 tau), 3: Yf = x(t+3 tau).
Under stationarity the 4x4 correlation matrix is Toeplitz with a = rho(tau), b = rho(2 tau), c = rho(3 tau).

Contents
  toeplitz, admissible            4x4 correlation matrix and its positive-definiteness test
  mis_closed_form                 the nine mutual informations (bits) as explicit functions of (a, b, c)
  gaussian_mis_from_cov           the same nine from any 4x4 covariance (log-determinants; no stationarity assumed)
  discrete_mis_from_pmf           the same nine from a joint pmf over (Xp, Yp, Xf, Yf)
  mmi_lattice                     16 PhiID atoms from nine mutual informations (MMI redundancy, MMI double redundancy),
                                  written as a double Moebius inversion, independent of phyid's linear solve
  metrics                         the 11 aggregate metrics of the v1 report (Section 2.3) and the standard groupings
  markov1_atoms                   closed-form atoms of a first-order Markov process
  tpid_three_pairs                two-lag temporal PID atoms (tpid package) at (tau,2tau), (2tau,3tau), (tau,3tau)
  phyid_internal, phyid_public    the user's private-function route and the public calc_PhiID route (phyid, read-only import)
All information values returned by functions of this module are in BITS unless the name says otherwise;
phyid's Gaussian path returns NATS (natural logarithm), its discrete path bits.
"""
import os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
PHYID_DIR = os.path.join(REPO, "integrated-info-decomp")
if PHYID_DIR not in sys.path:
    sys.path.insert(0, PHYID_DIR)
import tpid
OUT = os.path.join(REPO, "results", "paper_v2", "phiid")
FIG = os.path.join(OUT, "figures")
LN2 = np.log(2.0)

ATOMS = ["rtr", "rtx", "rty", "rts", "xtr", "xtx", "xty", "xts", "ytr", "ytx", "yty", "yts", "str", "stx", "sty", "sts"]
MI_KEYS = ["I_xta", "I_xtb", "I_yta", "I_ytb", "I_xyta", "I_xytb", "I_xtab", "I_ytab", "I_xytab"]
# time reversal combined with the X<->Y swap maps atom a->b onto swap(b)->swap(a)
_SW = {"r": "r", "x": "y", "y": "x", "s": "s"}
REV_SWAP = {k: _SW[k[2]] + "t" + _SW[k[0]] for k in ATOMS}
SWAP = {k: _SW[k[0]] + "t" + _SW[k[2]] for k in ATOMS}
ORBITS = sorted({tuple(sorted({k, REV_SWAP[k]})) for k in ATOMS})

METRICS = {
    "global_persistence": ["rtr"],
    "phase_persistence": ["xtx", "yty"],
    "integrated_persistence": ["sts"],
    "total_persistence": ["rtr", "xtx", "yty", "sts"],
    "structural_lability": [k for k in ATOMS if k[0] != k[2]],
    "phase_exchange": ["xty", "ytx"],
    "broadcast": ["xtr", "ytr", "str"],
    "fragmentation": ["rtx", "rty", "stx", "sty"],
    "integration_formation": ["rts", "xts", "yts"],
    "integration_deployment": ["str", "stx", "sty"],
}
METRIC_NAMES = list(METRICS) + ["net_integration_balance"]


def i_of_r(r):
    """Mutual information (bits) of a bivariate Gaussian with correlation r."""
    return -0.5 * np.log2(np.clip(1.0 - np.asarray(r, float) ** 2, 1e-300, 1.0))


def toeplitz(a, b, c):
    a, b, c = np.broadcast_arrays(*(np.asarray(v, float) for v in (a, b, c)))
    C = np.empty(a.shape + (4, 4))
    vals = [np.ones_like(a), a, b, c]
    for i in range(4):
        for j in range(4):
            C[..., i, j] = vals[abs(i - j)]
    return C


def det_toeplitz(a, b, c):
    """det of the 4x4 Toeplitz correlation matrix: product of the even and odd 2x2 blocks."""
    return ((1 + c) * (1 + a) - (a + b) ** 2) * ((1 - c) * (1 - a) - (a - b) ** 2)


def admissible(a, b, c, margin=0.0):
    """True where (a, b, c) gives a positive-definite Toeplitz matrix (every such triple extends to a valid ACF)."""
    return ((1 + c > margin) & (1 - c > margin) & ((1 + c) * (1 + a) - (a + b) ** 2 > margin)
            & ((1 - c) * (1 - a) - (a - b) ** 2 > margin) & (np.abs(a) < 1))


def mis_closed_form(a, b, c):
    """Nine mutual informations (bits) of the Gaussian Takens embedding as functions of a=rho(tau), b=rho(2tau), c=rho(3tau)."""
    a, b, c = (np.asarray(v, float) for v in (a, b, c))
    ia, ib, ic = i_of_r(a), i_of_r(b), i_of_r(c)
    lg = lambda v: -0.5 * np.log2(np.clip(v, 1e-300, None))
    r2_12 = (a ** 2 + b ** 2 - 2 * a * a * b) / (1 - a ** 2)        # sources at lags (tau, 2 tau) -> one sample
    r2_23 = (b ** 2 + c ** 2 - 2 * a * b * c) / (1 - a ** 2)        # sources at lags (2 tau, 3 tau) -> one sample
    t12, t23 = lg(1 - r2_12), lg(1 - r2_23)
    full = 0.5 * np.log2((1 - a ** 2) ** 2 / np.clip(det_toeplitz(a, b, c), 1e-300, None))
    return {"I_xta": ib, "I_xtb": ic, "I_yta": ia, "I_ytb": ib, "I_xyta": t12, "I_xytb": t23,
            "I_xtab": t23, "I_ytab": t12, "I_xytab": full}


_SETS = {"I_xta": ([0], [2]), "I_xtb": ([0], [3]), "I_yta": ([1], [2]), "I_ytb": ([1], [3]),
         "I_xyta": ([0, 1], [2]), "I_xytb": ([0, 1], [3]), "I_xtab": ([0], [2, 3]), "I_ytab": ([1], [2, 3]),
         "I_xytab": ([0, 1], [2, 3])}


def gaussian_mis_from_cov(C):
    """Nine mutual informations (bits) from 4x4 covariance matrices C (..., 4, 4); no stationarity assumed."""
    C = np.asarray(C, float)
    ld = lambda idx: np.linalg.slogdet(C[..., idx, :][..., :, idx])[1]
    return {k: 0.5 * (ld(A) + ld(B) - ld(A + B)) / LN2 for k, (A, B) in _SETS.items()}


def discrete_mis_from_pmf(p):
    """Nine mutual informations (bits) from a joint pmf array p[xp, yp, xf, yf]."""
    p = np.asarray(p, float); p = p / p.sum()
    def H(idx):
        drop = tuple(i for i in range(4) if i not in idx)
        q = p.sum(axis=drop).ravel(); q = q[q > 0]
        return -np.sum(q * np.log2(q))
    return {k: H(A) + H(B) - H(A + B) for k, (A, B) in _SETS.items()}


def mmi_lattice(I):
    """16 PhiID atoms from the nine mutual informations (dict of arrays), MMI redundancy and MMI double redundancy.

    M[a][b] is the 'cumulative' information for source antichain a and target antichain b
    (a, b in r, x, y, s where s denotes the joint pair); rows/columns r are minima. Atoms follow by Moebius
    inversion over the product of the two redundancy lattices: f(r)=F(r), f(x)=F(x)-F(r), f(y)=F(y)-F(r),
    f(s)=F(s)-F(x)-F(y)+F(r).
    """
    M = {"x": {"x": I["I_xta"], "y": I["I_xtb"], "s": I["I_xtab"]},
         "y": {"x": I["I_yta"], "y": I["I_ytb"], "s": I["I_ytab"]},
         "s": {"x": I["I_xyta"], "y": I["I_xytb"], "s": I["I_xytab"]}}
    for a in "xys":
        M[a]["r"] = np.minimum(M[a]["x"], M[a]["y"])
    M["r"] = {b: np.minimum(M["x"][b], M["y"][b]) for b in "xys"}
    M["r"]["r"] = np.minimum(np.minimum(I["I_xta"], I["I_xtb"]), np.minimum(I["I_yta"], I["I_ytb"]))
    inv = lambda F: {"r": F["r"], "x": F["x"] - F["r"], "y": F["y"] - F["r"], "s": F["s"] - F["x"] - F["y"] + F["r"]}
    rows = {a: inv(M[a]) for a in "rxys"}                      # inversion over the target lattice
    atoms = {}
    for b in "rxys":
        col = inv({a: rows[a][b] for a in "rxys"})             # inversion over the source lattice
        for a in "rxys":
            atoms[a + "t" + b] = col[a]
    return atoms


def atoms_from_acf(a, b, c):
    return mmi_lattice(mis_closed_form(a, b, c))


def metrics(atoms):
    m = {name: sum(atoms[k] for k in keys) for name, keys in METRICS.items()}
    m["net_integration_balance"] = m["integration_formation"] - m["integration_deployment"]
    return m


def markov1_atoms(i1, i2, i3):
    """Closed-form MMI PhiID atoms of a first-order Markov process; i_k = I(x(t); x(t + k tau)), i1 >= i2 >= i3."""
    z = np.zeros_like(np.asarray(i1, float))
    at = {k: z for k in ATOMS}
    at = dict(at, rtr=i3, rtx=i2 - i3, ytr=i2 - i3, ytx=i1 - 2 * i2 + i3)
    return at


def tpid_three_pairs(a, b, c):
    """Two-lag temporal PID atoms (bits) at lag pairs (tau, 2tau), (2tau, 3tau), (tau, 3tau) from the same three ACF values.
    tpid convention: source 1 = near lag; r12 = correlation between the two sources."""
    out = {}
    for name, (r1, r2, r12) in {"p12": (a, b, a), "p23": (b, c, a), "p13": (a, c, b)}.items():
        res = tpid.mmi_atoms(*tpid.gaussian_triplet_mi(r1, r2, r12))
        for k in ("R", "U1", "U2", "S", "total"):
            out[f"{name}_{k}"] = res[k]
    return out


def embed(x, tau):
    n = len(x) - 3 * tau
    return np.stack([x[i * tau: n + i * tau] for i in range(4)])


def phyid_internal(x, tau, kind="gaussian", redundancy="MMI", center=True):
    """The user's route (scripts/phiid/*.py): private phyid functions on the 4-row embedding. Returns the mean atoms
    exactly as phyid returns them (nats for kind='gaussian', bits for kind='discrete') and the mean nine MIs."""
    from phyid.calculate import (_get_entropy_four_vec, _get_coinfo_four_vec, _get_redundancy_four_vec,
                                 _get_double_redundancy_four_vec, _get_atoms_four_vec)
    X = embed(np.asarray(x, float), tau)
    if kind == "gaussian":
        sd = np.maximum(X.std(1, ddof=1, keepdims=True), 1e-10)
        X = (X - X.mean(1, keepdims=True)) / sd if center else X / sd
    h = _get_entropy_four_vec(X, kind=kind); I = _get_coinfo_four_vec(h); Rr = _get_redundancy_four_vec(redundancy, I)
    calc = {"h_res": h, "I_res": I, "R_res": Rr}; calc["rtr"] = _get_double_redundancy_four_vec(redundancy, calc)
    at = _get_atoms_four_vec(calc)
    return {k: float(np.mean(at[k])) for k in ATOMS}, {k: float(np.mean(v)) for k, v in I.items()}


def phyid_public(x, tau, kind="gaussian", redundancy="MMI"):
    """Public API route to the same embedding: calc_PhiID(src=x[:-tau], trg=x[tau:], tau=2*tau)."""
    from phyid.calculate import calc_PhiID
    x = np.asarray(x, float)
    at, calc = calc_PhiID(x[:-tau], x[tau:], 2 * tau, kind=kind, redundancy=redundancy)
    return {k: float(np.mean(at[k])) for k in ATOMS}, {k: float(np.mean(v)) for k, v in calc["I_res"].items()}


def atoms_from_samples(x, tau):
    """Own Gaussian estimate (bits) from the 4x4 sample covariance of the embedding (no Toeplitz constraint)."""
    return mmi_lattice(gaussian_mis_from_cov(np.cov(embed(np.asarray(x, float), tau))))


def sim_ar(coefs, n, rng, burn=2000):
    from scipy import signal as sps
    e = rng.standard_normal(n + burn)
    return sps.lfilter([1.0], np.r_[1.0, -np.asarray(coefs, float)], e)[burn:]


# ----------------------------------------------------------------------------- figure style (project colours)
COL = {"R": "#3B6FB6", "U": "#7A7A7A", "S": "#D1603D", "T": "#222222"}
STAGE_COL = {"Wake": "#E0A030", "N1": "#9CC3E6", "N2": "#5B8FC9", "N3": "#1F3A6E", "REM": "#8E4EA8"}
STAGES = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
STAGE_ORDER = ["Wake", "N1", "N2", "N3", "REM"]


# ----------------------------------------------------------------------------- reference processes (theoretical ACFs)
def process_acfs(max_lag):
    """Theoretical autocorrelation functions (lags 0..max_lag) of the standard Gaussian test processes."""
    th = tpid.theory
    k = np.arange(max_lag + 1)
    return {
        "ar1_0.5": th.ar_acf([0.5], max_lag), "ar1_0.9": th.ar_acf([0.9], max_lag), "ar1_0.99": th.ar_acf([0.99], max_lag, n_psi=200000),
        "ar2_osc": th.ar_acf(th.ar2_from_oscillation(20, 0.95), max_lag),          # period 20 samples, pole modulus 0.95
        "ar2_v1": th.ar_acf([0.5, 0.3], max_lag),                                  # v1 'AR2' toy
        "sine_T20": th.noisy_sine_acf(20, 0.2 ** 2, max_lag),                      # v1 noisy sine, noise SD 0.2
        "powerlaw": (1.0 + k / 2.0) ** -0.7,                                       # long-memory ACF (completely monotone, hence valid)
        "ar1_plus_osc": 0.5 * th.ar_acf([0.95], max_lag) + 0.5 * th.ar_acf(th.ar2_from_oscillation(12, 0.9), max_lag),
    }


# ----------------------------------------------------------------------------- exact discrete joint distributions
def pmf4_from_hmm(P, emit, tau=1):
    """Exact joint pmf of (y(t), y(t+tau), y(t+2tau), y(t+3tau)) for y = emit[state] of a stationary Markov chain with
    transition matrix P (rows sum to 1). emit: integer symbol per state. Returns array of shape (n_sym,)*4."""
    P = np.asarray(P, float); n = len(P)
    w, v = np.linalg.eig(P.T); pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi = pi / pi.sum()
    Pt = np.linalg.matrix_power(P, tau)
    J = pi[:, None, None, None] * Pt[:, :, None, None] * Pt[None, :, :, None] * Pt[None, None, :, :]
    ns = int(max(emit)) + 1; p = np.zeros((ns,) * 4)
    e = np.asarray(emit)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for l in range(n):
                    p[e[i], e[j], e[k], e[l]] += J[i, j, k, l]
    return p


def xor_chain(flip):
    """Second-order binary process x[t] = x[t-1] XOR x[t-2] XOR Bernoulli(flip) as a 4-state chain (state = (x[t-1], x[t])).
    Returns (P, emit) with emit = current symbol."""
    states = [(u, v) for u in (0, 1) for v in (0, 1)]
    P = np.zeros((4, 4))
    for i, (u, v) in enumerate(states):
        nxt = u ^ v
        P[i, states.index((v, nxt))] += 1 - flip
        P[i, states.index((v, 1 - nxt))] += flip
    return P, [v for (u, v) in states]


def copy_chain(flip):
    """x[t] = x[t-1] XOR Bernoulli(flip): binary symmetric first-order Markov chain."""
    return np.array([[1 - flip, flip], [flip, 1 - flip]]), [0, 1]
