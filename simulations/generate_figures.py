#!/usr/bin/env python3
"""
Master figure generation script.

Runs all simulations and produces publication-quality figures for the paper.
Outputs to ../figures/
"""

import sys
import time
from pathlib import Path

# Ensure simulations package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    print("=" * 60)
    print("GENERATING ALL PAPER FIGURES")
    print("=" * 60)
    t0 = time.time()

    # ---------------------------------------------------------------
    # 1. D²NN single-layer simulations
    # ---------------------------------------------------------------
    print("\n\n" + "=" * 60)
    print("1/3  D²NN SINGLE-LAYER SIMULATIONS")
    print("=" * 60)
    from d2nn_single_layer import (run_single_layer_simulation,
                                    plot_results,
                                    run_wavelength_comparison)

    # Multi-wavelength comparison (16×16 for speed) — run first so 100GHz
    # gets overwritten by the higher-fidelity 32×32 primary result below
    run_wavelength_comparison(matrix_size=16, n_trials=10)

    # Primary result: 32×32 sub-block at 100 GHz (D²NN training demo)
    res = run_single_layer_simulation(matrix_size=32,
                                       config_key="100GHz",
                                       n_trials=20)
    plot_results(res)

    # ---------------------------------------------------------------
    # 2. Optoelectronic MVM / SwiGLU analysis
    # ---------------------------------------------------------------
    print("\n\n" + "=" * 60)
    print("2/3  OPTOELECTRONIC MVM & SwiGLU ANALYSIS")
    print("=" * 60)
    from optoelectronic_mvm import (analyze_swiglu_approximation,
                                     run_expert_simulation)

    analyze_swiglu_approximation()
    run_expert_simulation(d_model=256, d_expert=64, n_trials=50)

    # ---------------------------------------------------------------
    # 3. H100 comparison
    # ---------------------------------------------------------------
    print("\n\n" + "=" * 60)
    print("3/3  H100 COMPARISON & SYSTEM-LEVEL ANALYSIS")
    print("=" * 60)
    from h100_comparison import run_comparison

    run_comparison()

    # ---------------------------------------------------------------
    elapsed = time.time() - t0
    print("\n\n" + "=" * 60)
    print(f"ALL FIGURES GENERATED in {elapsed:.1f}s")
    print(f"Output directory: {Path(__file__).resolve().parent.parent / 'figures'}")
    print("=" * 60)

    # List generated files
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    if fig_dir.exists():
        for f in sorted(fig_dir.glob("*.png")):
            print(f"  {f.name}")


if __name__ == "__main__":
    main()
