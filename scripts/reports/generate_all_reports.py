"""
Generate All Reports
====================

Master script to generate all PDF reports for the temporal information
decomposition project.

Reports Generated:
1. PID Toy Examples - Validation with controlled processes
2. PID Kuramoto - Synchronization and coupling effects
3. PID EEG - Brain region temporal structure
4. PhiID Toy Examples - 16-atom validation
5. Temporal Integration Index - Multi-scale EEG analysis

Usage:
    python generate_all_reports.py
"""

import sys
from pathlib import Path
from datetime import datetime

# Add script directory to path
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))


def main():
    """Generate all reports."""
    
    print("="*70)
    print("GENERATING ALL PDF REPORTS")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    reports = [
        ("PID Toy Examples", "generate_pid_toy_report"),
        ("PID Kuramoto Oscillators", "generate_kuramoto_report"),
        ("PID EEG Analysis", "generate_eeg_pid_report"),
        ("PhiID Toy Examples", "generate_phiid_toy_report"),
        ("Temporal Integration Index - EEG", "generate_temporal_integration_report"),
    ]
    
    successful = []
    failed = []
    
    for report_name, module_name in reports:
        print(f"\n{'='*70}")
        print(f"Generating: {report_name}")
        print("="*70)
        
        try:
            # Dynamic import
            module = __import__(module_name)
            output_path = module.generate_report()
            successful.append((report_name, output_path))
            print(f"✓ SUCCESS: {output_path}")
        except Exception as e:
            failed.append((report_name, str(e)))
            print(f"✗ FAILED: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print(f"\n✓ Successfully generated: {len(successful)}/{len(reports)}")
    for name, path in successful:
        print(f"   • {name}")
        print(f"     → {path}")
    
    if failed:
        print(f"\n✗ Failed: {len(failed)}/{len(reports)}")
        for name, error in failed:
            print(f"   • {name}: {error}")
    
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    return len(failed) == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
