"""tpid - temporal partial information decomposition of single time series."""
from .core import (copnorm, acf, lagged_triplet, lag_pairs, mi_from_r2, gaussian_triplet_mi, mmi_atoms,
                   tpid_from_acf, tpid_gaussian, to_frame, lag_corr_matrix, gaussian_tc_dtc_oinfo,
                   multilag_info, gaussian_mi_bias, effective_n)
from .estimators import ksg_mi, ksg_tpid, discretize, discrete_mi, discrete_tpid, binned_tpid, plugin_bias_iid
from .surrogates import (phase_randomize, iaaft, gaussianized_surrogate, fit_ar, select_ar_order, ar_simulate, ar_surrogate,
                         far_window_floor, surrogate_pvalue)
from .numit import GaussianNuMIT
from . import metrics, theory

__version__ = "0.1.0"
