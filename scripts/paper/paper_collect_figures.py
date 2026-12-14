"""Copy the figures of the toy and sleep tracks into paper/figures under the names used by paper/main.tex.

fig01_concept is written by fig01_concept.py and fig13 to fig15 by sleep_v2_17_refinement_figures.py directly into
paper/figures. Run this after the figure scripts of the two tracks (see docs/paper_v2/REPRODUCE.md).
Output folder: paper/figures, or the folder named by the environment variable TPID_FIG_OUT.
"""
import os, shutil

REPO = os.environ.get("TPID_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEST = os.environ.get("TPID_FIG_OUT") or os.path.join(REPO, "paper", "figures")
# paper figure name -> (source without extension, relative to the repository; script that writes the source)
FIGURES = {
    "fig02_acf_pacf_maps": ("results/paper_v2/toy/figures/fig_T4_acf_pacf_vs_tpid_v2", "toy_v2_figures_v2_axes.py"),
    "fig03_truth_vs_estimators": ("results/paper_v2/toy/figures/fig_suite_truth_vs_estimators", "toy_v2_step2_figures.py"),
    "fig04_oscillators": ("results/paper_v2/toy/figures/fig_T6_oscillator_lagpairs_v2", "toy_v2_figures_v2_axes.py"),
    "fig05_matched_sets": ("results/paper_v2/toy/figures/fig_step4_ar1_and_matched_sets", "toy_v2_step4_figures.py"),
    "fig06_matched_spectrum": ("results/paper_v2/toy/figures/fig_step4_matched_spectrum", "toy_v2_step4_figures.py"),
    "fig07_signal_to_floor": ("results/paper_v2/sleep/figures/sleep_fig02_signal_to_floor", "sleep_v2_10_figures.py"),
    "fig08_atoms_by_stage": ("results/paper_v2/sleep/figures/sleep_fig04_atoms_by_stage", "sleep_v2_10_figures.py"),
    "fig09_total_vs_lzc": ("results/paper_v2/sleep/figures/sleep_fig05_total_vs_lzc", "sleep_v2_10_figures.py"),
    "fig10_n3_vs_wake_normalised": ("results/paper_v2/sleep/figures/sleep_fig07_n3_vs_wake_normalised", "sleep_v2_10b_figures.py"),
    "fig11_ksg_excess": ("results/paper_v2/sleep/figures/sleep_fig09_ksg_excess", "sleep_v2_10b_figures.py"),
    "fig12_predictability": ("results/paper_v2/sleep/figures/sleep_fig12_predictability", "sleep_v2_10b_figures.py"),
    "figS01_ar1_scaling": ("results/paper_v2/toy/figures/fig_T5_ar1_scaling", "toy_v2_step3_figures.py"),
    "figS02_synergy_maps": ("results/paper_v2/toy/figures/fig_suite_synergy_maps_v2", "toy_v2_figures_v2_axes.py"),
    "figS03_sinusoid_estimators": ("results/paper_v2/toy/figures/fig_T6_supp_sinusoid_estimators", "toy_v2_step3_figures.py"),
    "figS04_estimator_benchmark": ("results/paper_v2/toy/figures/fig_T7_estimator_benchmark", "toy_v2_step2_figures.py"),
    "figS05_bias_mechanism": ("results/paper_v2/toy/figures/fig_v1_bias_mechanism", "toy_v2_step2_figures.py"),
    "figS06_spectral_families": ("results/paper_v2/toy/figures/fig_step4_spectral_families", "toy_v2_step4_figures.py"),
    "figS07_screening": ("results/paper_v2/sleep/figures/sleep_fig01_screening", "sleep_v2_10_figures.py"),
    "figS08_filter": ("results/paper_v2/sleep/figures/sleep_fig03_filter", "sleep_v2_10_figures.py"),
    "figS09_sfrac_maps": ("results/paper_v2/sleep/figures/sleep_fig06_sfrac_maps", "sleep_v2_10b_figures.py"),
    "figS10_topography": ("results/paper_v2/sleep/figures/sleep_fig08_topography", "sleep_v2_10b_figures.py"),
    "figS11_invariance": ("results/paper_v2/sleep/figures/sleep_fig10_invariance", "sleep_v2_10b_figures.py"),
    "figS12_delta_relation": ("results/paper_v2/sleep/figures/sleep_fig11_delta_dissociation", "sleep_v2_10b_figures.py"),
    "figS13_classification": ("results/paper_v2/sleep/figures/sleep_fig13_classification", "sleep_v2_10b_figures.py"),
}

if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    for name, (src, _) in FIGURES.items():
        for ext in (".pdf", ".png"):
            s = os.path.join(REPO, *src.split("/")) + ext
            if not os.path.exists(s):
                raise FileNotFoundError(s)
            shutil.copyfile(s, os.path.join(DEST, name + ext))
    print(len(FIGURES), "figures copied to", DEST)
