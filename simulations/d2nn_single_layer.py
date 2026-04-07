#!/usr/bin/env python3
"""
D²NN Single-Layer Simulation — Scalar Rayleigh-Sommerfeld Diffraction

Trains a multi-layer D²NN (diffractive deep neural network) to implement
a target matrix-vector multiply (sub-block of a Kimi K2.5 expert).

Uses analytical gradient descent through the cascade of phase layers and
propagation matrices. Supports quantization-aware training (STE) for
7-bit GST phase-change pixels (128 levels, per [9]).

Key physics: plate spacing is scaled to maintain Fresnel number N_F ≈ 50
for the simulation grid, matching the near-field regime of the full
87×87 plate system.

Supports multiple wavelength regimes (10 GHz – 400 GHz).

Reference: Lin et al., Science 361, 1004–1008 (2018)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Phase quantization: 7-bit GST (128 levels), per reference [9]
PHASE_BITS = 7
PHASE_LEVELS = 2 ** PHASE_BITS


# ---------------------------------------------------------------------------
# Wavelength configurations
# ---------------------------------------------------------------------------

@dataclass
class WavelengthConfig:
    name: str
    freq_ghz: float
    wavelength_m: float
    pixel_pitch_m: float
    plate_spacing_m: float  # full-system spacing (87×87 plate)
    plate_side_m: float
    source_cost_usd: str
    detector_cost_usd: str

    def sim_spacing(self, N: int) -> float:
        """
        Plate spacing for an N-pixel simulation grid that preserves the
        Fresnel number of the full 87-pixel system.

        N_F = a² / (λ · z), where a = (N-1)·pitch/2.
        We match N_F to the full system's value, ensuring the simulation
        operates in the same diffraction regime.
        """
        a_full = (87 - 1) * self.pixel_pitch_m / 2
        NF_full = a_full**2 / (self.wavelength_m * self.plate_spacing_m)
        a_sim = (N - 1) * self.pixel_pitch_m / 2
        z_sim = a_sim**2 / (self.wavelength_m * NF_full)
        return z_sim


CONFIGS = {
    "10GHz": WavelengthConfig(
        "10 GHz (microwave)", 10, 0.030,
        pixel_pitch_m=0.016, plate_spacing_m=1.2, plate_side_m=1.36,
        source_cost_usd="~$200 (SDR + PA)",
        detector_cost_usd="~$500 (RTL-SDR array)",
    ),
    "24GHz": WavelengthConfig(
        "24 GHz (automotive radar)", 24, 0.0125,
        pixel_pitch_m=0.0066, plate_spacing_m=0.50, plate_side_m=0.56,
        source_cost_usd="~$100 (Infineon BGT24MTR12)",
        detector_cost_usd="~$100 (Infineon radar RX)",
    ),
    "100GHz": WavelengthConfig(
        "100 GHz (mm-wave)", 100, 0.003,
        pixel_pitch_m=0.0016, plate_spacing_m=0.12, plate_side_m=0.14,
        source_cost_usd="~$5,000 (TeraSense IMPATT)",
        detector_cost_usd="~$12,000 (TeraSense TERA-1024)",
    ),
    "300GHz": WavelengthConfig(
        "300 GHz (sub-THz)", 300, 0.001,
        pixel_pitch_m=0.00053, plate_spacing_m=0.040, plate_side_m=0.045,
        source_cost_usd="~$8,000 (TeraSense)",
        detector_cost_usd="~$25,000 (TeraSense TERA-4096)",
    ),
    "400GHz": WavelengthConfig(
        "400 GHz (THz / UCLA regime)", 400, 0.00075,
        pixel_pitch_m=0.00040, plate_spacing_m=0.030, plate_side_m=0.034,
        source_cost_usd="~$20,000 (VDI AMC chain)",
        detector_cost_usd="~$35,000 (INO MICROXCAM)",
    ),
}


# ---------------------------------------------------------------------------
# D²NN physics: 1D diffraction model
# ---------------------------------------------------------------------------

def build_propagation_matrix_1d(N: int, pitch: float,
                                 wavelength: float,
                                 distance: float) -> np.ndarray:
    """
    Build the N×N complex propagation matrix between two 1D planes.

    Element (m, n) = Rayleigh-Sommerfeld kernel from pixel n to pixel m:
      H_mn = (1/jλ) * (z/r²) * exp(j*2π*r/λ) * Δx

    where r = sqrt(z² + (x_m - x_n)²).
    """
    x = (np.arange(N) - N / 2) * pitch
    X_out, X_in = np.meshgrid(x, x, indexing="ij")
    r = np.sqrt(distance**2 + (X_out - X_in)**2)
    k = 2 * np.pi / wavelength

    H = (distance / (1j * wavelength * r)) * np.exp(1j * k * r) * pitch
    return H


# ---------------------------------------------------------------------------
# Forward and backward passes with gradient support
# ---------------------------------------------------------------------------

def forward_cascade(phases: list[np.ndarray],
                    H_prop: np.ndarray,
                    X: np.ndarray,
                    quantize: bool = False) -> tuple[np.ndarray, list]:
    """
    Forward pass through D²NN cascade.

    Parameters
    ----------
    phases : list of L arrays, each (N,) — phase values per layer
    H_prop : (N, N) propagation matrix
    X : (N, batch) input fields
    quantize : if True, apply 7-bit quantization (128 levels) with STE

    Returns
    -------
    Y_real : (N, batch) — real part of output (coherent detection)
    cache : intermediate values for backprop
    """
    cache = []
    field = X.copy().astype(complex)

    for phi in phases:
        if quantize:
            step = 2 * np.pi / PHASE_LEVELS
            phi_q = np.round(phi / step) * step
        else:
            phi_q = phi

        D = np.exp(1j * phi_q)
        field_after_phase = D[:, None] * field
        field_after_prop = H_prop @ field_after_phase

        cache.append((field, D, phi_q))
        field = field_after_prop

    return field.real, cache


def backward_cascade(dL_dY: np.ndarray,
                     phases: list[np.ndarray],
                     H_prop: np.ndarray,
                     cache: list) -> list[np.ndarray]:
    """
    Backward pass: compute dL/d(phi_l) for each layer via chain rule.
    """
    L = len(phases)
    grads = [None] * L
    d_field = dL_dY.astype(complex)

    for l in reversed(range(L)):
        field_in, D, phi_q = cache[l]

        d_field_after_phase = H_prop.conj().T @ d_field
        jD_field = 1j * D[:, None] * field_in
        grad_phi = np.sum(np.real(jD_field * np.conj(d_field_after_phase)), axis=1)
        grads[l] = grad_phi
        d_field = np.conj(D)[:, None] * d_field_after_phase

    return grads


# ---------------------------------------------------------------------------
# Training loop: analytical gradient descent with Adam optimizer
# ---------------------------------------------------------------------------

def train_d2nn(target_W: np.ndarray,
               config: WavelengthConfig,
               n_layers: int = None,
               n_epochs: int = 3000,
               batch_size: int = 128,
               lr: float = 0.05,
               qat_start_frac: float = 0.6,
               seed: int = 42,
               verbose: bool = True) -> dict:
    """
    Train D²NN phases so that the coherent output (real part of complex field)
    approximates the target MVM.

    Uses analytical gradients through the cascade with Adam optimizer.
    Quantization-aware training (STE, 7-bit) kicks in at qat_start_frac.
    Plate spacing is scaled to maintain the full system's Fresnel number.
    """
    rng = np.random.default_rng(seed)
    N = target_W.shape[0]
    if n_layers is None:
        n_layers = max(10, N)

    # Scale spacing to preserve Fresnel number for simulation size
    z_sim = config.sim_spacing(N)
    H_prop = build_propagation_matrix_1d(N, config.pixel_pitch_m,
                                          config.wavelength_m, z_sim)

    if verbose:
        a_sim = (N - 1) * config.pixel_pitch_m / 2
        NF = a_sim**2 / (config.wavelength_m * z_sim)
        s = np.linalg.svd(H_prop, compute_uv=False)
        print(f"  Plate spacing (sim): {z_sim*1e3:.1f}mm, N_F={NF:.1f}, "
              f"H cond={s[0]/s[-1]:.1f}")

    phases = [rng.uniform(0, 2 * np.pi, N) for _ in range(n_layers)]

    m_phases = [np.zeros(N) for _ in range(n_layers)]
    v_phases = [np.zeros(N) for _ in range(n_layers)]
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    qat_epoch = int(n_epochs * qat_start_frac)
    losses = []
    correlations = []
    best_corr = -1
    best_phases = None

    for epoch in range(n_epochs):
        quantize = epoch >= qat_epoch

        X = rng.standard_normal((N, batch_size))
        Y_target = target_W @ X

        Y_optical, cache = forward_cascade(phases, H_prop, X, quantize=quantize)

        yt = Y_target.ravel()
        yo = Y_optical.ravel()
        A_mat = np.column_stack([yo, np.ones_like(yo)])
        params, _, _, _ = np.linalg.lstsq(A_mat, yt, rcond=None)
        a_opt, b_opt = params

        yo_scaled = a_opt * yo + b_opt
        residual = yt - yo_scaled
        loss = np.mean(residual ** 2)

        corr = np.corrcoef(yt, yo)[0, 1]
        if np.isnan(corr):
            corr = 0.0

        losses.append(loss)
        correlations.append(corr)

        abs_corr = abs(corr)
        if abs_corr > best_corr:
            best_corr = abs_corr
            best_phases = [p.copy() for p in phases]

        if verbose and (epoch % 500 == 0 or epoch == n_epochs - 1):
            q_str = " [QAT]" if quantize else ""
            print(f"  Epoch {epoch:4d}: loss={loss:.4f}, corr={corr:.4f}{q_str}")

        dL_dY = (-2.0 * a_opt * residual.reshape(Y_optical.shape)) / residual.size
        grads = backward_cascade(dL_dY, phases, H_prop, cache)

        t = epoch + 1
        for l in range(n_layers):
            g = grads[l]
            m_phases[l] = beta1 * m_phases[l] + (1 - beta1) * g
            v_phases[l] = beta2 * v_phases[l] + (1 - beta2) * g**2
            m_hat = m_phases[l] / (1 - beta1**t)
            v_hat = v_phases[l] / (1 - beta2**t)
            phases[l] -= lr * m_hat / (np.sqrt(v_hat) + eps_adam)

    # Final 7-bit quantization on best phases
    final_phases = best_phases if best_phases is not None else phases
    step = 2 * np.pi / PHASE_LEVELS
    for i in range(n_layers):
        final_phases[i] = np.round(final_phases[i] / step) * step
        final_phases[i] = final_phases[i] % (2 * np.pi)

    return {
        "phases": final_phases,
        "losses": np.array(losses),
        "correlations": np.array(correlations),
        "H_prop": H_prop,
        "config": config,
        "target_W": target_W,
        "n_layers": n_layers,
    }


def evaluate_trained_d2nn(result: dict, n_test: int = 500,
                           seed: int = 99) -> dict:
    """Evaluate trained D²NN on fresh test data."""
    rng = np.random.default_rng(seed)
    W = result["target_W"]
    N = W.shape[0]

    X_test = rng.standard_normal((N, n_test))
    Y_target = W @ X_test

    Y_optical, _ = forward_cascade(result["phases"], result["H_prop"],
                                    X_test, quantize=True)

    yt = Y_target.ravel()
    yo = Y_optical.ravel()
    A_mat = np.column_stack([yo, np.ones_like(yo)])
    params, _, _, _ = np.linalg.lstsq(A_mat, yt, rcond=None)
    yo_scaled = params[0] * yo + params[1]

    corr = np.corrcoef(yt, yo_scaled)[0, 1]
    if np.isnan(corr):
        corr = 0.0
    rmse = np.sqrt(np.mean(((yt - yo_scaled) / (np.abs(yt).max() + 1e-12)) ** 2))

    return {
        "correlation": corr,
        "rmse": rmse,
        "Y_target": Y_target,
        "Y_optical_scaled": yo_scaled.reshape(Y_target.shape),
        "Y_optical_raw": Y_optical,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_training_and_eval(train_result: dict, eval_result: dict,
                            config_key: str):
    cfg = train_result["config"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    ax = axes[0, 0]
    ax.semilogy(train_result["losses"], color="steelblue", lw=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(f"D\u00b2NN Training \u2014 {cfg.name}")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(train_result["correlations"], color="coral", lw=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Correlation with Digital MVM")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    yt = eval_result["Y_target"].ravel()
    yo = eval_result["Y_optical_scaled"].ravel()
    n_pts = min(3000, len(yt))
    idx = np.random.choice(len(yt), n_pts, replace=False)
    ax.scatter(yt[idx], yo[idx], alpha=0.2, s=4, color="steelblue")
    lim = max(abs(yt).max(), abs(yo).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    ax.set_xlabel("Digital MVM Output")
    ax.set_ylabel("D\u00b2NN Optical Output (scaled)")
    ax.set_title(f"Test: r={eval_result['correlation']:.3f}")
    ax.set_aspect("equal")

    ax = axes[1, 1]
    errors = (yt[idx] - yo[idx]) / (np.abs(yt).max() + 1e-12)
    ax.hist(errors, bins=60, density=True, color="salmon",
            edgecolor="white", lw=0.3)
    ax.set_xlabel("Normalized Error")
    ax.set_ylabel("Density")
    ax.set_title(f"RMSE={eval_result['rmse']:.4f}")

    fig.suptitle(f"Trained D\u00b2NN for MVM \u2014 {cfg.name}\n"
                 f"{train_result['target_W'].shape[0]}\u00d7"
                 f"{train_result['target_W'].shape[0]}, "
                 f"{train_result['n_layers']} plates, "
                 f"{PHASE_BITS}-bit quantized phases ({PHASE_LEVELS} levels)",
                 fontsize=13)
    fig.tight_layout()
    path = FIGURES_DIR / f"d2nn_trained_{config_key}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_single_layer_simulation(matrix_size: int = 32,
                                 config_key: str = "100GHz",
                                 n_trials: int = 20,
                                 seed: int = 42):
    config = CONFIGS[config_key]
    rng = np.random.default_rng(seed)

    print(f"\n=== D\u00b2NN Training ===")
    print(f"Config: {config.name}, Matrix: {matrix_size}\u00d7{matrix_size}")

    W = (rng.integers(0, 16, (matrix_size, matrix_size)) - 8).astype(float)

    n_layers = max(10, matrix_size)

    train_res = train_d2nn(W, config, n_layers=n_layers, n_epochs=3000,
                            batch_size=128, lr=0.05,
                            qat_start_frac=0.6, seed=seed)
    eval_res = evaluate_trained_d2nn(train_res)

    print(f"Test correlation: {eval_res['correlation']:.4f}")
    print(f"Test RMSE: {eval_res['rmse']:.4f}")

    return {
        "config_key": config_key,
        "config": config,
        "matrix_size": matrix_size,
        "correlations": train_res["correlations"],
        "rmse_list": np.array([eval_res["rmse"]]),
        "all_digital": eval_res["Y_target"].ravel(),
        "all_optical": eval_res["Y_optical_scaled"].ravel(),
        "train_result": train_res,
        "eval_result": eval_res,
    }


def plot_results(results: dict, prefix: str = "d2nn"):
    if "train_result" in results and "eval_result" in results:
        plot_training_and_eval(results["train_result"],
                                results["eval_result"],
                                results["config_key"])


def run_wavelength_comparison(matrix_size: int = 16, n_trials: int = 10):
    print("\n" + "=" * 60)
    print("MULTI-WAVELENGTH D\u00b2NN COMPARISON")
    print("=" * 60)

    all_results = {}
    for key in CONFIGS:
        res = run_single_layer_simulation(matrix_size, key, n_trials)
        all_results[key] = res
        plot_results(res)

    # Summary figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names, corrs, rmses = [], [], []
    for key in CONFIGS:
        names.append(f"{CONFIGS[key].freq_ghz:.0f}\nGHz")
        corrs.append(all_results[key]["eval_result"]["correlation"])
        rmses.append(all_results[key]["eval_result"]["rmse"])

    x = np.arange(len(names))
    axes[0].bar(x, corrs, color="steelblue", edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Test Correlation")
    axes[0].set_title("Trained D\u00b2NN Accuracy by Wavelength")
    axes[0].set_ylim(0, 1.1)

    axes[1].bar(x, rmses, color="salmon", edgecolor="white")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("RMSE (normalized)")
    axes[1].set_title("Error by Wavelength")

    fig.suptitle(f"Trained D\u00b2NN: {matrix_size}\u00d7{matrix_size} MVM "
                 f"across wavelengths\n{PHASE_BITS}-bit GST phases "
                 f"({PHASE_LEVELS} levels)",
                 fontsize=13, y=1.04)
    fig.tight_layout()
    path = FIGURES_DIR / "d2nn_wavelength_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {path}")
    plt.close(fig)

    # Design space table
    print("\n" + "=" * 80)
    print("DESIGN SPACE SUMMARY")
    print("=" * 80)
    lam_hdr = "\u03bb (mm)"
    print(f"{'Freq':>8} {lam_hdr:>8} {'Pitch':>10} {'Plate':>10} "
          f"{'Spacing':>10} {'Source $':>20} {'Detect $':>20}")
    print("-" * 80)
    for key, cfg in CONFIGS.items():
        print(f"{cfg.freq_ghz:>6.0f}GHz {cfg.wavelength_m*1e3:>8.2f} "
              f"{cfg.pixel_pitch_m*1e3:>8.2f}mm "
              f"{cfg.plate_side_m*1e2:>8.1f}cm "
              f"{cfg.plate_spacing_m*1e2:>8.1f}cm "
              f"{cfg.source_cost_usd:>20} {cfg.detector_cost_usd:>20}")

    return all_results


if __name__ == "__main__":
    res = run_single_layer_simulation(matrix_size=32, config_key="100GHz")
    plot_results(res)
    run_wavelength_comparison(matrix_size=16)
