"""Shared helpers for the toy-model track of the temporal-PID paper (v2).

Process generators, exact (analytic / numerically integrated) ground truths, and small utilities.
All information quantities are in bits; lags are in samples with l1 < l2 (source 1 = near lag).
New file for paper v2; does not modify the tpid package or any v1 file.
"""
import os, sys, itertools
import numpy as np
from scipy import integrate, stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import tpid  # noqa: E402

OUT = os.path.join(REPO, "results", "paper_v2", "toy")
os.makedirs(OUT, exist_ok=True)
LN2 = np.log(2.0)


def H2(p):
    """Binary entropy (bits)."""
    p = np.clip(np.asarray(p, float), 1e-300, 1 - 1e-16)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


# ----------------------------------------------------------------------------- generators
def gen_iid(n, rng):
    return rng.standard_normal(n)


def gen_copy(n, p, rng):
    """Binary symmetric Markov chain: x_t = x_{t-1} XOR Bernoulli(p)."""
    flips = (rng.random(n) < p).astype(np.int64)
    flips[0] = rng.integers(2)
    return np.cumsum(flips) % 2


def gen_xor(n, p, rng, burn=100):
    """Noisy XOR: x_t = x_{t-1} XOR x_{t-2} XOR Bernoulli(p)."""
    m = n + burn
    b = (rng.random(m) < p).astype(np.int64)
    x = np.empty(m, np.int64); x[0], x[1] = rng.integers(2, size=2)
    for t in range(2, m):
        x[t] = x[t - 1] ^ x[t - 2] ^ b[t]
    return x[burn:]


def hier_p1(past):
    """P(x_t = 1 | past) of the v1 hierarchical process; past = (x_{t-1}, ..., x_{t-6})."""
    return 0.6 * past[0] + 0.3 * (past[4] ^ past[5]) + 0.05


def gen_hier(n, rng, burn=200):
    """v1 hierarchical process: 60% copy of lag 1, 30% XOR of lags 5 and 6, 10% fair coin."""
    m = n + burn
    u = rng.random(m); c = rng.integers(2, size=m)
    x = np.empty(m, np.int64); x[:7] = rng.integers(2, size=7)
    for t in range(7, m):
        if u[t] < 0.6:
            x[t] = x[t - 1]
        elif u[t] < 0.9:
            x[t] = x[t - 5] ^ x[t - 6]
        else:
            x[t] = c[t]
    return x[burn:]


def gen_ar(coefs, n, rng):
    return tpid.ar_simulate(np.atleast_1d(coefs), 1.0, n, rng)


def gen_sine(n, period, noise_sd, rng, phase=0.0):
    """v1 noisy sinusoid: sin(2 pi t / period + phase) + N(0, noise_sd^2)."""
    t = np.arange(n)
    return np.sin(2 * np.pi * t / period + phase) + noise_sd * rng.standard_normal(n)


def gen_logistic(n, r, rng, burn=1000):
    x = np.empty(n + burn); x[0] = rng.uniform(0.1, 0.9)
    for t in range(1, n + burn):
        x[t] = r * x[t - 1] * (1 - x[t - 1])
    return x[burn:]


def gen_henon(n, rng, a=1.4, b=0.3, burn=1000):
    """x-coordinate of the Henon map: x_t = 1 - a x_{t-1}^2 + b x_{t-2}."""
    x = np.empty(n + burn); x[0], x[1] = rng.uniform(-0.1, 0.1, 2)
    for t in range(2, n + burn):
        x[t] = 1 - a * x[t - 1] ** 2 + b * x[t - 2]
    return x[burn:]


def gen_xgv(n, rng, a=0.5, b=2.0):
    """XOR-gated variance process (zero autocorrelation at every lag, synergy at lags (1,2)).

    x_t = g_t * eps_t, eps_t ~ N(0,1) i.i.d., g_t = a if sign(x_{t-1}) == sign(x_{t-2}) else b.
    The sign of x_t is the sign of eps_t (i.i.d., symmetric), so E[x_t x_{t-k}] = 0 for all k >= 1
    and x_t is independent of each single past value x_{t-1}, x_{t-2}; jointly they fix its variance.
    """
    e = rng.standard_normal(n + 2)
    s = e > 0
    g = np.where(s[1:-1] == s[:-2], a, b)        # g_t for t = 2..n+1
    return g * e[2:]


def powerlaw_psd(freqs, beta, f_knee):
    """One-sided PSD shape (f_knee^2 + f^2)^(-beta/2); freqs in cycles/sample."""
    return (f_knee ** 2 + np.asarray(freqs, float) ** 2) ** (-beta / 2.0)


def powerlaw_acf(beta, f_knee, max_lag, m=2 ** 18):
    """ACF (lags 0..max_lag) of the discrete-time Gaussian process with PSD `powerlaw_psd` sampled on an m-point grid."""
    f = np.fft.rfftfreq(m)
    S = powerlaw_psd(f, beta, f_knee); S[0] = 0.0
    ac = np.fft.irfft(S, n=m)[: max_lag + 1]
    return ac / ac[0]


def gen_powerlaw(n, beta, f_knee, rng, m=2 ** 18):
    """Exact Gaussian realisation (periodic with period m >= 4 n) with PSD `powerlaw_psd`; returns n samples, unit variance."""
    assert m >= 4 * n
    f = np.fft.rfftfreq(m)
    S = powerlaw_psd(f, beta, f_knee); S[0] = 0.0
    z = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * np.sqrt(S / 2.0)
    sd = np.sqrt(np.fft.irfft(S, n=m)[0] / m)             # theoretical SD of irfft(z)
    x = np.fft.irfft(z, n=m) / sd
    i0 = rng.integers(0, m - n)
    return x[i0:i0 + n]


# ----------------------------------------------------------------------------- exact discrete theory
def block_pmf(p1_fun, order, n_sym_total, tol=1e-15, max_iter=200000):
    """Stationary pmf over n_sym_total consecutive binary symbols of an order-`order` Markov chain.

    p1_fun(past) -> P(x_t = 1 | past) with past = (x_{t-1}, ..., x_{t-order}).
    Returns an array of shape (2,)*n_sym_total, axis 0 = oldest symbol, last axis = x_t.
    """
    table = np.empty(2 ** order)
    for code in range(2 ** order):                 # code bits: oldest is most significant, x_{t-1} least significant
        past = tuple((code >> k) & 1 for k in range(order))        # (x_{t-1}, x_{t-2}, ...)
        table[code] = p1_fun(past)

    def extend(p):
        q = np.empty(2 * len(p))
        p1 = table[np.arange(len(p)) & (2 ** order - 1)]
        q[0::2] = p * (1 - p1); q[1::2] = p * p1
        return q

    pi = np.full(2 ** order, 2.0 ** -order)
    for _ in range(max_iter):
        new = extend(pi).reshape(2, -1).sum(0)
        if np.max(np.abs(new - pi)) < tol:
            pi = new; break
        pi = new
    p = pi
    for _ in range(n_sym_total - order):
        p = extend(p)
    if n_sym_total < order:
        p = p.reshape((2,) * order).sum(tuple(range(order - n_sym_total))).ravel()
    return p.reshape((2,) * n_sym_total)


def ent(p):
    p = np.asarray(p, float).ravel(); p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def lag_marginal(pblock, lags):
    """pmf of (x_{t-lags[0]}, ..., x_{t-lags[-1]}, x_t) from a block pmf whose last axis is x_t (lags ascending)."""
    n = pblock.ndim
    keep = [n - 1 - l for l in lags] + [n - 1]
    drop = tuple(i for i in range(n) if i not in keep)
    q = pblock.sum(drop)                           # remaining axes in time order: far ... near, x_t
    k = len(lags)
    return np.transpose(q, list(range(k - 1, -1, -1)) + [k])     # axes: lag[0] (near), ..., lag[-1] (far), x_t


def triplet_info(p3):
    """Shannon quantities of p(s1, s2, y)."""
    hs1, hs2, hy = ent(p3.sum((1, 2))), ent(p3.sum((0, 2))), ent(p3.sum((0, 1)))
    hs1y, hs2y, hs12, h = ent(p3.sum(1)), ent(p3.sum(0)), ent(p3.sum(2)), ent(p3)
    i1, i2, i12 = hs1 + hy - hs1y, hs2 + hy - hs2y, hs12 + hy - h
    return dict(I1=i1, I2=i2, I12=i12, I_s1s2=hs1 + hs2 - hs12,
                cmi_y_s2_given_s1=i12 - i1, cmi_y_s1_given_s2=i12 - i2, coinfo=i1 + i2 - i12)


def imin_redundancy(p3):
    """Williams-Beer I_min redundancy of p(s1, s2, y)."""
    py = p3.sum((0, 1)); red = 0.0
    for y in range(p3.shape[2]):
        if py[y] <= 0:
            continue
        spec = []
        for ax in (1, 0):                          # marginalise the other source
            psy = p3.sum(ax)                       # p(s, y)
            ps = psy.sum(1)
            v = 0.0
            for s in range(psy.shape[0]):
                if psy[s, y] > 0:
                    v += (psy[s, y] / py[y]) * (np.log2(psy[s, y] / ps[s]) - np.log2(py[y]))
            spec.append(v)
        red += py[y] * min(spec)
    return red


def exact_discrete_atoms(pblock, l1, l2):
    """Exact MMI atoms (plus I_min redundancy and PID-free quantities) for one lag pair."""
    p3 = lag_marginal(pblock, (l1, l2))
    q = triplet_info(p3)
    out = {k: float(v) for k, v in tpid.mmi_atoms(q["I1"], q["I2"], q["I12"]).items()}
    out.update(cmi_far_given_near=q["cmi_y_s2_given_s1"], cmi_near_given_far=q["cmi_y_s1_given_s2"],
               I_sources=q["I_s1s2"], R_imin=imin_redundancy(p3))
    out["S_imin"] = out["total"] - q["I1"] - q["I2"] + out["R_imin"]
    out["U2_imin"] = q["I2"] - out["R_imin"]
    return out


def exact_discrete_multilag(pblock, lags):
    """Predictive information, TC, DTC and O-information of (x_t, x_{t-l} for l in lags), exact."""
    p = lag_marginal(pblock, tuple(lags)); n = p.ndim
    h = ent(p)
    h1 = [ent(p.sum(tuple(j for j in range(n) if j != i))) for i in range(n)]
    hm = [ent(p.sum(i)) for i in range(n)]         # entropy of all but variable i
    tc = sum(h1) - h
    dtc = sum(hm) - (n - 1) * h
    pred = h1[-1] + hm[-1] - h
    return dict(pred_info=pred, tc=tc, dtc=dtc, oinfo=tc - dtc, n_lags=len(lags))


def plugin_multilag(sym, lags, n_sym=2):
    """Plug-in version of `exact_discrete_multilag` from a symbol sequence."""
    sym = np.asarray(sym).astype(np.int64); L = max(lags); n = len(sym) - L
    cols = [sym[L - l: L - l + n] for l in lags] + [sym[L:]]
    code = np.zeros(n, np.int64)
    for c in cols:
        code = code * n_sym + c
    p = np.bincount(code, minlength=n_sym ** len(cols)).astype(float) / n
    return exact_discrete_multilag_from_joint(p.reshape((n_sym,) * len(cols)))


def exact_discrete_multilag_from_joint(p):
    n = p.ndim; h = ent(p)
    h1 = [ent(p.sum(tuple(j for j in range(n) if j != i))) for i in range(n)]
    hm = [ent(p.sum(i)) for i in range(n)]
    tc = sum(h1) - h; dtc = sum(hm) - (n - 1) * h
    return dict(pred_info=h1[-1] + hm[-1] - h, tc=tc, dtc=dtc, oinfo=tc - dtc, n_lags=n - 1)


# ----------------------------------------------------------------------------- Gaussian theory
def partial_corr(r_ty, r_tz, r_yz):
    """Partial correlation of T and Y given Z."""
    return (r_ty - r_tz * r_yz) / np.sqrt(np.clip((1 - r_tz ** 2) * (1 - r_yz ** 2), 1e-300, None))


def gaussian_atoms_from_acf(rho, lags):
    """DataFrame of closed-form Gaussian MMI atoms for all lag pairs, with partial correlations."""
    df = tpid.to_frame(tpid.tpid_from_acf(np.asarray(rho, float), lags))
    r1, r2, r12 = rho[df.l1.values], rho[df.l2.values], rho[df.l2.values - df.l1.values]
    df["r1"], df["r2"], df["r12"] = r1, r2, r12
    df["pc_far_given_near"] = partial_corr(r2, r1, r12)
    df["pc_near_given_far"] = partial_corr(r1, r2, r12)
    return df


# ----------------------------------------------------------------------------- noisy sinusoid: exact (mixture) truth
def sine_truth(period, noise_sd, l1, l2, n_mc=200000, seed=0):
    """True I1, I2, I12 (bits) for x_t = sin(2 pi t/period) + noise, time-averaged over the `period` phases.

    The time-average distribution of (x_{t-l1}, x_{t-l2}, x_t) is an equal-weight mixture over the
    `period` distinct phases (integer period). MI is the Monte-Carlo average of the exact log density ratio.
    Returns dict with estimates and their Monte-Carlo standard errors.
    """
    rng = np.random.default_rng(seed)
    th = 2 * np.pi * np.arange(int(period)) / period
    mu = np.stack([np.sin(th - 2 * np.pi * l1 / period), np.sin(th - 2 * np.pi * l2 / period), np.sin(th)], 1)  # (P,3)
    k = rng.integers(0, len(th), n_mc)
    z = mu[k] + noise_sd * rng.standard_normal((n_mc, 3))

    def logmix(cols):
        d = z[:, None, cols] - mu[None, :, cols]                       # (n, P, d)
        e = -0.5 * np.sum(d ** 2, -1) / noise_sd ** 2
        m = e.max(1, keepdims=True)
        return (m[:, 0] + np.log(np.mean(np.exp(e - m), 1))) - len(cols) * np.log(noise_sd * np.sqrt(2 * np.pi))

    out = {}
    chunks = np.array_split(np.arange(n_mc), max(1, n_mc // 20000))
    acc = {k_: [] for k_ in ("I1", "I2", "I12")}
    for idx in chunks:
        zz = z; z = zz[idx]
        l_y, l_s1, l_s2 = logmix([2]), logmix([0]), logmix([1])
        acc["I1"].append(logmix([0, 2]) - l_s1 - l_y)
        acc["I2"].append(logmix([1, 2]) - l_s2 - l_y)
        acc["I12"].append(logmix([0, 1, 2]) - logmix([0, 1]) - l_y)
        z = zz
    for k_, v in acc.items():
        v = np.concatenate(v) / LN2
        out[k_] = float(v.mean()); out[k_ + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    return out


# ----------------------------------------------------------------------------- XOR-gated variance process: exact truth
def _scale_mix_entropy(q, a, b, x):
    """Differential entropy (bits) of q N(0,a^2) + (1-q) N(0,b^2), q array, on grid x."""
    fa, fb = stats.norm.pdf(x, scale=a), stats.norm.pdf(x, scale=b)
    q = np.atleast_1d(q)[:, None]
    f = q * fa + (1 - q) * fb
    return -integrate.trapezoid(np.where(f > 0, f * np.log2(np.clip(f, 1e-300, None)), 0.0), x, axis=1)


def xgv_truth(a=0.5, b=2.0):
    """Exact atoms of the XOR-gated variance process. Returns dict: I12 at lags (1,2) and (1,3); all other MI are 0."""
    x = np.linspace(-12 * max(a, b), 12 * max(a, b), 200001)
    h_marg = _scale_mix_entropy(0.5, a, b, x)[0]
    h_cond = 0.5 * (_scale_mix_entropy(1.0, a, b, x)[0] + _scale_mix_entropy(0.0, a, b, x)[0])
    i12_12 = h_marg - h_cond
    # lags (1,3): |x_{t-1}| gives a posterior w(m) on g_{t-1}, hence on sign(x_{t-2}) given sign(x_{t-3})
    m = np.linspace(0, 12 * max(a, b), 20001)
    fa, fb = 2 * stats.norm.pdf(m, scale=a), 2 * stats.norm.pdf(m, scale=b)
    pm = 0.5 * fa + 0.5 * fb
    w = 0.5 * fa / pm
    xs = np.linspace(-12 * max(a, b), 12 * max(a, b), 4001)
    hq = 0.5 * (_scale_mix_entropy(w, a, b, xs) + _scale_mix_entropy(1 - w, a, b, xs))
    i12_13 = _scale_mix_entropy(0.5, a, b, xs)[0] - integrate.trapezoid(pm * hq, m)
    return {(1, 2): float(i12_12), (1, 3): float(i12_13)}


# ----------------------------------------------------------------------------- MMI PhiID (response-letter note only)
def gauss_mi_sets(C, A, B):
    A, B = list(A), list(B)
    ld = lambda idx: np.linalg.slogdet(C[np.ix_(idx, idx)])[1]
    return max(0.5 * (ld(A) + ld(B) - ld(A + B)) / LN2, 0.0)


def phiid_mmi_atoms(C):
    """16 PhiID atoms (MMI double redundancy) of a Gaussian with 4x4 covariance C, variable order
    (X_past, Y_past, X_fut, Y_fut). Returns dict keyed 'rtr', 'rtx', ..., 'sts'."""
    src = {"x": [0], "y": [1], "s": [0, 1]}; tgt = {"x": [2], "y": [3], "s": [2, 3]}
    I = {(a, b): gauss_mi_sets(C, src[a], tgt[b]) for a in "xys" for b in "xys"}
    M = {}
    for a in "xys":
        for b in "xys":
            M[(a, b)] = I[(a, b)]
        M[(a, "r")] = min(I[(a, "x")], I[(a, "y")])
    for b in "xys":
        M[("r", b)] = min(I[("x", b)], I[("y", b)])
    M[("r", "r")] = min(I[("x", "x")], I[("x", "y")], I[("y", "x")], I[("y", "y")])
    inv = lambda r, x, y, s: dict(r=r, x=x - r, y=y - r, s=s - x - y + r)
    rows = {a: inv(M[(a, "r")], M[(a, "x")], M[(a, "y")], M[(a, "s")]) for a in "rxys"}
    atoms = {}
    for b in "rxys":
        col = inv(rows["r"][b], rows["x"][b], rows["y"][b], rows["s"][b])
        for a in "rxys":
            atoms[f"{a}t{b}"] = col[a]
    atoms["tdmi"] = I[("s", "s")]
    return atoms


def seeds(n, base):
    return [np.random.default_rng(s) for s in np.random.SeedSequence(base).spawn(n)]


# ----------------------------------------------------------------------------- process registry (toy suite)
AR2_OSC = np.array([2 * 0.95 * np.cos(2 * np.pi / 20), -0.95 ** 2])      # AR(2) oscillator: period 20 samples, pole modulus 0.95
SINE_T, SINE_SD = 20, 0.2
OBS_NOISE = 0.05                                                           # observation-noise SD as a fraction of the signal SD


def _obs(x, rng):
    return x + OBS_NOISE * np.std(x) * rng.standard_normal(len(x))


PROCESSES = {
    # name: (kind, generator(n, rng), description)
    "iid":            ("continuous", lambda n, r: gen_iid(n, r), "i.i.d. Gaussian"),
    "copy":           ("binary", lambda n, r: gen_copy(n, 0.05, r), "noisy COPY, flip probability 0.05"),
    "xor":            ("binary", lambda n, r: gen_xor(n, 0.05, r), "noisy XOR of lags 1 and 2, flip probability 0.05"),
    "hier":           ("binary", lambda n, r: gen_hier(n, r), "hierarchical: 60% copy lag 1, 30% XOR lags 5,6, 10% coin"),
    "ar1_0.5":        ("continuous", lambda n, r: gen_ar([0.5], n, r), "AR(1) phi=0.5"),
    "ar1_0.9":        ("continuous", lambda n, r: gen_ar([0.9], n, r), "AR(1) phi=0.9"),
    "ar1_0.99":       ("continuous", lambda n, r: gen_ar([0.99], n, r), "AR(1) phi=0.99"),
    "ar2_osc":        ("continuous", lambda n, r: gen_ar(AR2_OSC, n, r), "AR(2) oscillator, period 20, pole modulus 0.95"),
    "sine":           ("continuous", lambda n, r: gen_sine(n, SINE_T, SINE_SD, r), "sin(2 pi t/20) + N(0, 0.2^2)"),
    "logistic":       ("continuous", lambda n, r: gen_logistic(n, 3.9, r), "logistic map r=3.9, noise-free"),
    "henon":          ("continuous", lambda n, r: gen_henon(n, r), "Henon map a=1.4, b=0.3 (x coordinate), noise-free"),
    "logistic_noise": ("continuous", lambda n, r: _obs(gen_logistic(n, 3.9, r), r), "logistic map r=3.9 + 5% observation noise"),
    "henon_noise":    ("continuous", lambda n, r: _obs(gen_henon(n, r), r), "Henon map + 5% observation noise"),
    "xgv":            ("continuous", lambda n, r: gen_xgv(n, r), "XOR-gated variance process (a=0.5, b=2)"),
    "ar2_cubed":      ("continuous", lambda n, r: gen_ar(AR2_OSC, n, r) ** 3, "AR(2) oscillator passed through x^3 (static monotone nonlinearity)"),
}


def gaussian_truth_acf(name, max_lag):
    """Theoretical ACF for the processes that are exactly Gaussian (None otherwise)."""
    from tpid import theory
    if name == "iid":
        r = np.zeros(max_lag + 1); r[0] = 1.0; return r
    if name.startswith("ar1_"):
        return float(name.split("_")[1]) ** np.arange(max_lag + 1.0)
    if name == "ar2_osc":
        return theory.ar_acf(AR2_OSC, max_lag)
    return None


# ----------------------------------------------------------------------------- process-level parallel map without pipes
def pmap(module_name, func_name, tasks, n_jobs=6, tag="job"):
    """Run getattr(module, func_name)(*task) for every task in `n_jobs` independent Python processes.

    joblib/multiprocessing cannot create named pipes in the sandbox used for this work, so tasks are
    sharded round-robin over plain subprocesses that exchange data through pickle files.
    """
    import pickle, subprocess, uuid
    tmp = os.path.join(OUT, "_tmp"); os.makedirs(tmp, exist_ok=True)
    uid = f"{tag}_{uuid.uuid4().hex[:8]}"
    tf = os.path.join(tmp, uid + "_tasks.pkl")
    with open(tf, "wb") as fh:
        pickle.dump(list(tasks), fh)
    k = max(1, min(n_jobs, len(tasks)))
    here = os.path.dirname(os.path.abspath(__file__))
    code = ("import sys, pickle, importlib; sys.path.insert(0, sys.argv[1]); m = importlib.import_module(sys.argv[2]); "
            "tasks = pickle.load(open(sys.argv[4], 'rb')); i, k = int(sys.argv[5]), int(sys.argv[6]); "
            "out = [getattr(m, sys.argv[3])(*t) for t in tasks[i::k]]; pickle.dump(out, open(sys.argv[7], 'wb'))")
    procs, outs, logs = [], [], []
    for i in range(k):
        of = os.path.join(tmp, f"{uid}_out{i}.pkl"); lf = open(os.path.join(tmp, f"{uid}_log{i}.txt"), "w")
        procs.append(subprocess.Popen([sys.executable, "-c", code, here, module_name, func_name, tf, str(i), str(k), of],
                                      stdout=lf, stderr=subprocess.STDOUT)); outs.append(of); logs.append(lf)
    rc = [p.wait() for p in procs]
    for lf in logs:
        lf.close()
    if any(rc):
        bad = rc.index(next(r for r in rc if r))
        raise RuntimeError(f"worker {bad} failed:\n" + open(os.path.join(tmp, f"{uid}_log{bad}.txt")).read()[-3000:])
    res = [None] * len(tasks)
    for i in range(k):
        with open(outs[i], "rb") as fh:
            res[i::k] = pickle.load(fh)
        os.remove(outs[i]); os.remove(os.path.join(tmp, f"{uid}_log{i}.txt"))
    os.remove(tf)
    return res
