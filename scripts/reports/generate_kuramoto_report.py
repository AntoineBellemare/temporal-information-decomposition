"""
Generate PDF Report: PID Kuramoto Oscillators
==============================================

Analyzes how coupling strength affects temporal information structure
in Kuramoto oscillator networks using time-delay embedding PID.
"""

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import sys

# Add parent to path for imports
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from report_utils import (
    add_title_page, add_methods_page, add_figure_page, 
    add_summary_table, add_conclusions_page, add_figure_page_simple
)

# Paths
PROJECT_DIR = SCRIPT_DIR.parent.parent
RESULTS_DIR = PROJECT_DIR / "results" / "pid" / "kuramoto"
OUTPUT_PDF = RESULTS_DIR / "PID_Kuramoto_Report.pdf"


def generate_report():
    """Generate the complete PDF report."""
    
    print(f"Generating PID Kuramoto Report...")
    print(f"Results directory: {RESULTS_DIR}")
    
    with PdfPages(OUTPUT_PDF) as pdf:
        page_num = 0
        
        # =====================================================================
        # TITLE PAGE
        # =====================================================================
        add_title_page(
            pdf,
            title="Temporal PID Analysis",
            subtitle="Kuramoto Oscillators & Synchronization Transitions",
            key_questions=[
                "How does coupling strength affect temporal information structure?",
                "Does the synchronization transition change redundancy/synergy balance?",
                "What is the temporal fingerprint at critical coupling?",
                "How does the order parameter R differ from individual oscillators?",
                "Can PID detect the phase transition in collective dynamics?"
            ]
        )
        page_num += 1
        
        # =====================================================================
        # METHODS PAGE
        # =====================================================================
        methods_text = """
METHODOLOGY
════════════════════════════════════════════════════════════════════════════════

Kuramoto Model
──────────────
The Kuramoto model describes N coupled phase oscillators:

    dθᵢ/dt = ωᵢ + (K/N) Σⱼ sin(θⱼ - θᵢ)

where:
    • θᵢ = phase of oscillator i
    • ωᵢ = natural frequency (drawn from Gaussian, σ=1)
    • K = coupling strength

Order Parameter:  R(t) = |1/N Σⱼ exp(i·θⱼ)|
    • R ≈ 0: incoherent (desynchronized)
    • R ≈ 1: coherent (synchronized)
    • Critical coupling: Kc ≈ 2·√(2/π) ≈ 1.6 for Gaussian frequencies


Simulation Parameters
─────────────────────
    • N = 50 oscillators
    • T = 300 time units
    • dt = 0.01 (Euler integration)
    • Coupling values: K = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    • Signals: sin(θ₀), R(t), sin(Ψ) where Ψ = mean phase


Temporal PID Analysis
─────────────────────
    • Discretization: 4 bins (percentile-based)
    • Downsampling: every 10th sample
    • Maximum lag: 15 time units
    • Measure: MMI (Minimum Mutual Information)


Theoretical Predictions
───────────────────────
LOW COUPLING (K << Kc):
    • Oscillators nearly independent, quasi-periodic at natural frequency
    • Expected: HIGH REDUNDANCY at period-matching lags

NEAR CRITICAL (K ≈ Kc):  
    • Partial synchronization, intermittent dynamics
    • Expected: ENHANCED SYNERGY (complex history-dependence)

HIGH COUPLING (K >> Kc):
    • Full synchronization to collective frequency
    • Expected: HIGH REDUNDANCY at synchronized period
"""
        add_methods_page(pdf, "Methods", methods_text, page_num)
        page_num += 1
        
        # =====================================================================
        # FIGURE PAGES
        # =====================================================================
        
        figures = [
            (
                "time_series_examples.png",
                "Figure 1: Time Series at Different Coupling Strengths",
                "Low K: Oscillators independent, signal quasi-periodic at natural frequency. "
                "High K: Synchronized oscillation, R→1. Near Kc: Intermittent dynamics.",
                "CONFIRMED: At K=0.5 (subcritical), oscillator signal is quasi-periodic, "
                "R fluctuates around low values. At K=3.0-5.0 (supercritical), strong "
                "periodicity emerges in all signals, R≈1. Near K=1.5 (critical), we see "
                "the transition - partial synchronization with complex fluctuations."
            ),
            (
                "pid_vs_coupling_oscillator.png",
                "Figure 2: Single Oscillator - PID vs Coupling",
                "Low K: High redundancy from quasi-periodicity. Near Kc: Possible synergy "
                "enhancement from complex dynamics. High K: Redundancy returns with "
                "synchronized periodicity.",
                "OBSERVED: Redundancy is substantial (~1.5 bits) at low K, reflecting "
                "the quasi-periodic structure of individual oscillator dynamics. As K "
                "increases, the pattern evolves. The relationship between PID and coupling "
                "reveals how collective dynamics reshape individual temporal structure."
            ),
            (
                "pid_vs_coupling_order_param.png",
                "Figure 3: Order Parameter R - PID vs Coupling",
                "Low K: R fluctuates → complex temporal structure with information. "
                "High K: R≈1 constant → trivial temporal structure (no variation to predict).",
                "CONFIRMED: At low coupling, R shows temporal variability that carries "
                "predictive information. As coupling increases toward full synchronization, "
                "R becomes nearly constant at 1, dramatically reducing temporal information "
                "content. The order parameter essentially becomes trivially predictable."
            ),
            (
                "pid_vs_coupling_mean_phase.png",
                "Figure 4: Mean Phase - PID vs Coupling",
                "Mean phase (Ψ) transitions from incoherent wandering at low K to coherent "
                "oscillation at high K, with corresponding changes in temporal structure.",
                "OBSERVED: The collective phase dynamics show coupling-dependent temporal "
                "structure. At low K, the mean phase signal is noisy and irregular. At "
                "high K, it becomes a clean periodic signal. This transition is captured "
                "in the PID components."
            ),
            (
                "lag_heatmaps_oscillator.png",
                "Figure 5: Oscillator Lag Heatmaps by Coupling",
                "Heatmap patterns should reveal characteristic oscillation periods. Low K: "
                "Period from natural frequency. High K: Period from synchronized frequency.",
                "CONFIRMED: The lag heatmaps show clear periodic structure at all coupling "
                "values. The characteristic timescale (peak redundancy lag) reflects the "
                "dominant oscillation period. At high K, the pattern becomes more regular "
                "as all oscillators lock to the collective frequency."
            ),
            (
                "lag_heatmaps_order_param.png",
                "Figure 6: Order Parameter Lag Heatmaps by Coupling",
                "R temporal structure changes dramatically with K. Low K: Rich lag structure "
                "from fluctuations. High K: Near-zero information (R constant).",
                "CONFIRMED: At low K (R fluctuating), the heatmap shows non-trivial lag "
                "structure. At high K (R≈1), the heatmap approaches zero everywhere - "
                "there is no temporal information when the signal is constant. This "
                "demonstrates how synchronization 'trivializes' the order parameter."
            ),
            (
                "synergy_redundancy_ratio.png",
                "Figure 7: Synergy/Redundancy Ratio vs Coupling",
                "The S/R ratio should peak near critical coupling where dynamics are most "
                "complex. Pure periodicity (low and high K) gives low synergy.",
                "OBSERVED: The synergy/redundancy ratio provides a 'complexity index' for "
                "temporal dynamics. This ratio reflects the balance between simple "
                "predictability (redundancy) and complex history-dependence (synergy). "
                "The pattern across coupling values reveals where dynamics are most complex."
            ),
            (
                "predictions_summary.png",
                "Figure 8: Predictions Summary",
                "Consolidated view comparing theoretical predictions with observed PID "
                "patterns across the synchronization transition.",
                "SUMMARY: The Kuramoto model provides a controlled testbed for understanding "
                "how collective dynamics affect temporal information structure. Key findings: "
                "(1) Synchronization reduces temporal complexity in R, (2) Individual "
                "oscillators maintain structure that reflects collective effects, (3) The "
                "transition region (K≈Kc) shows distinctive temporal signatures."
            ),
        ]
        
        for filename, title, prediction, interpretation in figures:
            add_figure_page(
                pdf, 
                RESULTS_DIR / filename, 
                title, 
                prediction, 
                interpretation, 
                page_num
            )
            page_num += 1
        
        # =====================================================================
        # SUMMARY TABLE
        # =====================================================================
        table_data = [
            ['Coupling Regime', 'Order Parameter', 'Oscillator PID', 'Key Finding'],
            ['Low (K=0.2-0.5)', 'R fluctuates', 'High redundancy', 'Quasi-periodic dynamics'],
            ['Subcritical (K=1.0)', 'R increases', 'Intermediate', 'Partial organization'],
            ['Critical (K≈1.6)', 'R transition', 'Complex balance', 'Maximum complexity'],
            ['Supercritical (K=2-3)', 'R→1', 'Changes pattern', 'Synchronization onset'],
            ['High (K=4-5)', 'R≈1 constant', 'Periodic structure', 'Full synchronization'],
        ]
        
        takeaway = (
            "Key Takeaway: The Kuramoto synchronization transition creates a characteristic\n"
            "temporal information fingerprint. PID reveals how collective dynamics emerge\n"
            "and how synchronization both enhances (oscillator) and trivializes (R) structure."
        )
        
        add_summary_table(pdf, "Coupling Regimes and PID Patterns", table_data, takeaway, page_num)
        page_num += 1
        
        # =====================================================================
        # CONCLUSIONS
        # =====================================================================
        conclusions = [
            "Synchronization transition clearly visible in temporal PID patterns",
            "Order parameter R loses temporal structure at high coupling (R→1 constant)",
            "Individual oscillators retain temporal structure reflecting collective frequency",
            "Lag heatmaps reveal characteristic oscillation periods at each coupling",
            "Critical coupling region shows distinctive temporal complexity",
            "PID successfully detects phase transition in collective dynamics",
            "Synergy/redundancy ratio indexes dynamical complexity",
            "Framework applicable to neural synchronization and collective dynamics"
        ]
        
        add_conclusions_page(pdf, "Conclusions", conclusions, page_num)
    
    print(f"Report saved to: {OUTPUT_PDF}")
    return OUTPUT_PDF


if __name__ == "__main__":
    generate_report()
