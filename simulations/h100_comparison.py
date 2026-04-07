#!/usr/bin/env python3
"""
H100 Cluster vs Optoelectronic System — Throughput, Energy, Cost Comparison

Models end-to-end inference latency for Kimi K2.5 (1T MoE, 384 experts,
9 active/token, 60 MoE layers) decomposed into:
  - Optical MoE expert computation (plate propagation + detection)
  - Electronic MLA attention (KV cache in HBM)
  - O/E/O conversion overhead
  - Router computation

Compares against NVIDIA H100 SXM clusters (1–128 GPUs).

Supports multiple wavelength design points.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Kimi K2.5 model parameters
# ---------------------------------------------------------------------------

@dataclass
class KimiK25:
    """Kimi K2.5 architecture constants."""
    d_model: int = 7168
    d_expert: int = 2048
    n_experts: int = 384
    n_active_experts: int = 9      # 8 routed + 1 shared
    n_layers: int = 61             # 1 dense + 60 MoE
    n_moe_layers: int = 60
    n_attention_heads: int = 64
    d_head: int = 128              # MLA compressed dimension
    kv_cache_bytes_per_token: int = 512  # compressed MLA
    max_context: int = 131072      # 128K
    total_params_B: float = 1000   # 1T
    active_params_B: float = 32

MODEL = KimiK25()


# ---------------------------------------------------------------------------
# H100 performance model
# ---------------------------------------------------------------------------

@dataclass
class H100Config:
    """NVIDIA H100 SXM performance characteristics.

    Based on published benchmarks (vLLM, SGLang) for MoE models:
    - DeepSeek-V3 (671B MoE, 37B active): ~30-50 tok/s single-user on 8×H100
    - Batch=256: ~4,000-6,000 tok/s on 8×H100 (FP8)
    - Real inference power: 400-550W per GPU (not TDP)
    """
    name: str = "H100 SXM"
    flops_bf16: float = 989e12     # 989 TFLOPS BF16 tensor core
    flops_int8: float = 1979e12    # ~2 PFLOPS INT8
    hbm_capacity_gb: float = 80
    hbm_bandwidth_gbs: float = 3350  # 3.35 TB/s
    nvlink_bandwidth_gbs: float = 900  # per GPU, bidirectional
    inference_power_w: float = 500     # real inference load, not TDP
    cost_usd: float = 30000        # street price 2025
    pue: float = 1.2               # power usage effectiveness


def h100_inference_latency_us(n_gpus: int, batch_size: int = 1,
                               avg_context: int = 4096) -> dict:
    """
    Estimate per-token DECODE latency for Kimi K2.5 on H100 cluster.

    Model anchored to real benchmarks:
    - DeepSeek-V3 on 8×H100 (FP8/INT4): ~30-50 tok/s (batch=1)
    - ~4,000-6,000 tok/s (batch=256)

    Three bottlenecks:
    1. MoE weight loading (memory-bound, amortized by batch)
    2. Attention KV cache reads (memory-bound, per-token, per-user)
    3. Compute (becomes relevant at large batch)
    """
    h = H100Config()

    # --- MoE expert weight loading ---
    # Active: 9 experts × (3 matrices each) × d_model × d_expert × 0.5 bytes (INT4)
    # = 9 × 3 × 7168 × 2048 × 0.5 = ~198 MB per layer
    # × 60 MoE layers = 11.9 GB total active weights
    active_weight_bytes = (MODEL.n_active_experts * 3 *
                            MODEL.d_model * MODEL.d_expert * 0.5 *
                            MODEL.n_moe_layers)
    # Router + attention projection weights: ~2 GB (small relative to MoE)
    attn_weight_bytes = (MODEL.n_layers *
                          (4 * MODEL.d_model * MODEL.d_head *
                           MODEL.n_attention_heads * 0.5))
    total_weight_bytes = active_weight_bytes + attn_weight_bytes

    total_hbm_bw = h.hbm_bandwidth_gbs * 1e9 * n_gpus
    # Expert parallelism overhead: not all experts co-located, need all-to-all
    expert_comm_overhead = 1.3 if n_gpus > 1 else 1.0
    weight_load_s = total_weight_bytes * expert_comm_overhead / total_hbm_bw

    # --- Attention: KV cache memory-bound ---
    # MLA compressed KV: 512 bytes/token/layer
    # Each token must read the full KV cache of its context
    kv_bytes_per_token = (MODEL.kv_cache_bytes_per_token *
                           avg_context * MODEL.n_layers)
    # KV reads are per-user (each user has own context), but GPU processes
    # batch sequentially through memory. Total KV read = batch × per-token.
    # Amortization: KV reads can overlap with compute via pipelining.
    kv_read_s = kv_bytes_per_token / total_hbm_bw  # per token

    # Attention compute: Q@K^T + attn@V, per head per layer
    # = 4 × n_heads × d_head × context × n_layers
    attn_flops = (4 * MODEL.n_attention_heads * MODEL.d_head *
                   avg_context * MODEL.n_layers)
    total_flops = h.flops_int8 * n_gpus
    attn_compute_s = attn_flops / total_flops

    # Attention is max(memory, compute) per token
    attn_latency_s = max(kv_read_s, attn_compute_s)

    # --- MoE compute ---
    # Per token: 2 × active_params FLOPs
    moe_flops = 2 * MODEL.n_active_experts * 3 * MODEL.d_model * MODEL.d_expert
    moe_compute_s = (moe_flops * MODEL.n_moe_layers) / total_flops

    # --- Communication (tensor parallelism) ---
    comm_latency_s = 0
    if n_gpus > 1:
        # 2 all-reduces per layer: each 2 × d_model × 2 bytes
        # Plus expert all-to-all for MoE routing
        per_layer_comm = 2 * 2 * MODEL.d_model * 2  # TP all-reduce
        expert_a2a = MODEL.n_active_experts * MODEL.d_expert * 2  # expert dispatch
        total_comm = MODEL.n_layers * (per_layer_comm + expert_a2a)
        comm_latency_s = total_comm / (h.nvlink_bandwidth_gbs * 1e9)

    # --- System overhead ---
    # Real MoE inference (vLLM/SGLang on DeepSeek-V3) shows ~20× gap vs
    # naive roofline. The dominant overhead is per-layer sequential execution:
    #
    # Per layer: norm → attn_proj → attention → attn_out → norm → router
    #            → all-to-all → expert_compute → all-to-all → residual
    #
    # Each step involves CUDA kernel launch (~5µs), synchronization,
    # memory management, and framework dispatch.

    # Per-layer fixed overhead (per batch, doesn't scale with tokens):
    # Kernel launches, all-to-all dispatch, TP all-reduce, framework dispatch
    per_layer_fixed_us = 200  # µs — calibrated to match DeepSeek-V3 benchmarks
    if n_gpus > 1:
        per_layer_fixed_us += 80  # expert all-to-all + TP all-reduce latency
    fixed_overhead_s = per_layer_fixed_us * 1e-6 * MODEL.n_layers

    # Per-layer per-token overhead (scales with batch):
    # Attention compute scheduling, memory access patterns
    per_layer_per_token_us = 2  # µs per token per layer
    per_token_overhead_s = per_layer_per_token_us * 1e-6 * MODEL.n_layers

    # HBM utilization: real workloads achieve ~70% of peak bandwidth
    hbm_efficiency = 0.70

    # Apply HBM efficiency to all memory-bound terms
    weight_load_s = weight_load_s / hbm_efficiency
    kv_read_s = kv_read_s / hbm_efficiency

    # --- Total per-token latency ---
    # Weight loading amortized across batch
    weight_per_token_s = weight_load_s / batch_size
    # MoE: max(weight_load/batch, compute)
    moe_latency_s = max(weight_per_token_s, moe_compute_s)
    # Attention per token (memory-bound: KV cache read)
    attn_total_s = max(kv_read_s, attn_compute_s) + per_token_overhead_s

    # Total per-token: MoE + attention + fixed_overhead/batch + communication
    total_s = (moe_latency_s + attn_total_s +
               (fixed_overhead_s + comm_latency_s) / batch_size)

    # --- Throughput ---
    # Batch time = weight_load + (attention+per_token_overhead)×batch + fixed_overhead
    batch_time_s = (weight_load_s +
                     attn_total_s * batch_size +
                     fixed_overhead_s + comm_latency_s)
    tokens_per_sec = batch_size / batch_time_s

    # --- Power ---
    total_power = h.inference_power_w * n_gpus * h.pue

    return {
        "total_us": total_s * 1e6,
        "moe_us": moe_latency_s * 1e6,
        "attn_us": attn_total_s * 1e6,
        "comm_us": (fixed_overhead_s / batch_size) * 1e6,
        "tokens_per_sec": tokens_per_sec,
        "power_w": total_power,
        "cost_usd": h.cost_usd * n_gpus,
    }


# ---------------------------------------------------------------------------
# Optoelectronic system performance model
# ---------------------------------------------------------------------------

@dataclass
class OptoelectronicConfig:
    """Optoelectronic inference system parameters.

    Tiled architecture: each matrix is decomposed into 32×32 sub-blocks.
    D²NN cascade depth is limited to ~32 layers due to diffractive signal
    scattering (field norm decays exponentially through cascade; at N=64,
    gradients reach ~1e-13 and M_eff is effectively rank-1).

    Per-tile timing: plate_transit + detector_readout + accumulate.
    Matrix MVM is sequential over input blocks, parallel over output tiles.
    """
    name: str = "Optoelectronic (100 GHz)"
    freq_ghz: float = 100
    tile_size: int = 32              # D²NN sub-block size
    n_wdm_channels: int = 8         # WDM input parallelism
    pipelined: bool = True           # overlap plate/detect/accum

    # Per-tile timing (ns)
    plate_transit_ns: float = 1.0    # speed-of-light through 32-layer D²NN
    detector_readout_ns: float = 5.0 # coherent detector response
    accumulate_ns: float = 2.0       # electronic partial-sum accumulation
    gilbert_cell_ns: float = 2.0     # analog multiply (SwiGLU)
    modulator_ns: float = 5.0        # re-modulation between stages
    router_ns: float = 50.0          # electronic expert routing

    # Electronic attention (FPGA/ASIC with compressed MLA KV cache)
    attention_time_us: float = 61.0

    # Power
    source_power_w: float = 0.5
    detector_power_w: float = 2.0
    electronics_power_w: float = 15.0
    attention_power_w: float = 30.0

    # Cost
    total_hardware_usd: float = 100_000

    @property
    def tile_time_ns(self) -> float:
        """Time for one tile pass. Pipelined: max(plate, detect, accum)."""
        if self.pipelined:
            return max(self.plate_transit_ns, self.detector_readout_ns,
                       self.accumulate_ns)
        return self.plate_transit_ns + self.detector_readout_ns + self.accumulate_ns

    def tiled_mvm_time_ns(self, M: int, N: int) -> float:
        """
        Time for tiled MVM: y = W @ x, W is (M × N).

        Architecture: broadcast each input block x_j to all M/t output tiles
        in parallel. Sequential over N/t input blocks, with W WDM channels
        processing multiple input blocks simultaneously.

        Time = ceil(N / (tile × WDM)) × tile_time_ns
        """
        n_input_blocks = int(np.ceil(N / self.tile_size))
        n_passes = int(np.ceil(n_input_blocks / self.n_wdm_channels))
        return n_passes * self.tile_time_ns

    def expert_time_ns(self) -> float:
        """
        Time for one MoE expert forward pass (tiled).

        W_gate (d_model × d_expert) + W_up (same) → run in parallel (same input)
        SwiGLU nonlinearity
        W_down (d_expert × d_model)
        """
        # Gate and Up share input x, tiles run in parallel
        gate_up_ns = self.tiled_mvm_time_ns(MODEL.d_expert, MODEL.d_model)
        # SwiGLU: detector nonlinearity + Gilbert cell
        swiglu_ns = self.detector_readout_ns + self.gilbert_cell_ns
        # Down: different input (intermediate), different tiles
        down_ns = self.tiled_mvm_time_ns(MODEL.d_model, MODEL.d_expert)
        # Re-modulation between stages
        return gate_up_ns + swiglu_ns + self.modulator_ns + down_ns


OPTO_CONFIGS = {
    "10GHz": OptoelectronicConfig(
        name="Opto 10GHz (8-WDM)", freq_ghz=10,
        plate_transit_ns=4.0, detector_readout_ns=10.0,
        accumulate_ns=3.0, modulator_ns=10.0,
        n_wdm_channels=8, pipelined=True,
        total_hardware_usd=5_000,
        electronics_power_w=5.0, attention_power_w=20.0,
    ),
    "24GHz": OptoelectronicConfig(
        name="Opto 24GHz (8-WDM)", freq_ghz=24,
        plate_transit_ns=2.0, detector_readout_ns=8.0,
        accumulate_ns=2.0, modulator_ns=8.0,
        n_wdm_channels=8, pipelined=True,
        total_hardware_usd=15_000,
        electronics_power_w=8.0, attention_power_w=25.0,
    ),
    "100GHz": OptoelectronicConfig(
        name="Opto 100GHz (8-WDM)", freq_ghz=100,
        n_wdm_channels=8, pipelined=True,
        total_hardware_usd=25_000,
    ),
    "400GHz": OptoelectronicConfig(
        name="Opto 400GHz (8-WDM)", freq_ghz=400,
        plate_transit_ns=0.5, detector_readout_ns=3.0,
        accumulate_ns=1.0, modulator_ns=3.0,
        n_wdm_channels=8, pipelined=True,
        total_hardware_usd=75_000,
        electronics_power_w=20.0,
    ),
}


def opto_inference_latency_us(config: OptoelectronicConfig,
                                batch_size: int = 1) -> dict:
    """
    Per-token latency for optoelectronic system with tiled D²NN architecture.

    Each expert MVM is decomposed into 32×32 tiles. Sequential over input
    blocks, parallel over output tiles. Attention remains electronic.
    """
    # MoE: 9 active experts per layer, 8 parallel via WDM
    experts_parallel = min(8, MODEL.n_active_experts)
    expert_passes = int(np.ceil(MODEL.n_active_experts / experts_parallel))
    expert_ns = config.expert_time_ns()
    moe_per_layer_ns = expert_passes * expert_ns
    total_moe_ns = MODEL.n_moe_layers * moe_per_layer_ns
    total_moe_us = total_moe_ns / 1000

    # Router
    router_us = MODEL.n_moe_layers * config.router_ns / 1000

    # Attention (electronic)
    attention_us = config.attention_time_us

    # Total per token
    total_us = total_moe_us + router_us + attention_us

    # Power
    optical_power = config.source_power_w + config.detector_power_w
    total_power = (optical_power + config.electronics_power_w +
                   config.attention_power_w)

    # Batch scaling: optical MoE is shared (passive plates);
    # attention is per-user, pipelined across attention units
    if batch_size > 1:
        throughput = batch_size / (total_us * 1e-6)
        n_attn_units = min(batch_size, 64)
        total_power = (optical_power + config.electronics_power_w +
                       config.attention_power_w * n_attn_units)
    else:
        throughput = 1.0 / (total_us * 1e-6)

    return {
        "total_us": total_us,
        "moe_us": total_moe_us,
        "router_us": router_us,
        "attention_us": attention_us,
        "moe_fraction": total_moe_us / total_us,
        "attn_fraction": attention_us / total_us,
        "tokens_per_sec": throughput,
        "power_w": total_power,
        "cost_usd": config.total_hardware_usd,
    }


# ---------------------------------------------------------------------------
# Comparison and plotting
# ---------------------------------------------------------------------------

def run_comparison():
    """Full comparison: H100 clusters vs optoelectronic at multiple scales."""
    print("=" * 70)
    print("H100 CLUSTER vs OPTOELECTRONIC SYSTEM COMPARISON")
    print("=" * 70)

    # --- Single-user comparison ---
    print("\n--- Single-User Latency Breakdown ---\n")

    gpu_configs = [1, 2, 4, 8]
    opto_key = "100GHz"
    opto_cfg = OPTO_CONFIGS[opto_key]

    print(f"{'System':>30} {'Total(µs)':>10} {'MoE(µs)':>10} "
          f"{'Attn(µs)':>10} {'tok/s':>10} {'Power(W)':>10} {'Cost($)':>10}")
    print("-" * 100)

    h100_results = []
    for ng in gpu_configs:
        r = h100_inference_latency_us(ng)
        h100_results.append(r)
        print(f"{'H100 ×' + str(ng):>30} {r['total_us']:>10.1f} "
              f"{r['moe_us']:>10.1f} {r['attn_us']:>10.1f} "
              f"{r['tokens_per_sec']:>10.0f} {r['power_w']:>10.0f} "
              f"{r['cost_usd']:>10,.0f}")

    opto_r = opto_inference_latency_us(opto_cfg)
    print(f"{opto_cfg.name:>30} {opto_r['total_us']:>10.1f} "
          f"{opto_r['moe_us']:>10.1f} {opto_r['attention_us']:>10.1f} "
          f"{opto_r['tokens_per_sec']:>10.0f} {opto_r['power_w']:>10.0f} "
          f"{opto_r['cost_usd']:>10,.0f}")

    # --- Figure 1: Latency breakdown ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: latency stacked bar
    ax = axes[0]
    systems = [f"H100×{n}" for n in gpu_configs] + [f"Opto\n{opto_cfg.freq_ghz:.0f}GHz"]
    moe_times = [r["moe_us"] for r in h100_results] + [opto_r["moe_us"]]
    attn_times = [r["attn_us"] for r in h100_results] + [opto_r["attention_us"]]
    other_times = [r["comm_us"] for r in h100_results] + [opto_r["router_us"]]

    x = np.arange(len(systems))
    w = 0.6
    ax.bar(x, moe_times, w, label="MoE / Weight Loading", color="steelblue")
    ax.bar(x, attn_times, w, bottom=moe_times, label="Attention", color="coral")
    ax.bar(x, other_times, w,
           bottom=np.array(moe_times) + np.array(attn_times),
           label="Communication / Router", color="lightgreen")
    ax.set_xticks(x)
    ax.set_xticklabels(systems)
    ax.set_ylabel("Latency per Token (µs)")
    ax.set_title("Latency Breakdown")
    ax.legend()
    ax.set_yscale("log")

    # Right: latency pie for optoelectronic
    ax = axes[1]
    labels = [f"Optical MoE\n{opto_r['moe_fraction']*100:.1f}%",
              f"Attention\n{opto_r['attn_fraction']*100:.1f}%",
              f"Router\n{opto_r['router_us']/opto_r['total_us']*100:.1f}%"]
    sizes = [opto_r["moe_us"], opto_r["attention_us"], opto_r["router_us"]]
    colors = ["steelblue", "coral", "lightgreen"]
    ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%",
           startangle=90, textprops={"fontsize": 10})
    ax.set_title(f"Optoelectronic Latency Breakdown\n"
                 f"(Total: {opto_r['total_us']:.1f} µs)")

    fig.suptitle("Kimi K2.5 Inference: H100 vs Optoelectronic", fontsize=14)
    fig.tight_layout()
    path = FIGURES_DIR / "latency_breakdown.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {path}")
    plt.close(fig)

    # --- Figure 2: Batch scaling ---
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Throughput
    ax = axes[0]
    for ng in [1, 4, 8]:
        tps = [h100_inference_latency_us(ng, b)["tokens_per_sec"]
               for b in batch_sizes]
        ax.plot(batch_sizes, tps, "o-", label=f"H100×{ng}", markersize=4)

    opto_tps = [opto_inference_latency_us(opto_cfg, b)["tokens_per_sec"]
                for b in batch_sizes]
    ax.plot(batch_sizes, opto_tps, "s-", color="red", lw=2,
            label=f"Opto {opto_cfg.freq_ghz:.0f}GHz", markersize=5)
    ax.set_xlabel("Batch Size (concurrent users)")
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_title("Throughput Scaling")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Tokens/s per Watt
    ax = axes[1]
    for ng in [1, 4, 8]:
        tps_w = []
        for b in batch_sizes:
            r = h100_inference_latency_us(ng, b)
            tps_w.append(r["tokens_per_sec"] / r["power_w"])
        ax.plot(batch_sizes, tps_w, "o-", label=f"H100×{ng}", markersize=4)

    opto_tps_w = []
    for b in batch_sizes:
        r = opto_inference_latency_us(opto_cfg, b)
        opto_tps_w.append(r["tokens_per_sec"] / r["power_w"])
    ax.plot(batch_sizes, opto_tps_w, "s-", color="red", lw=2,
            label=f"Opto {opto_cfg.freq_ghz:.0f}GHz", markersize=5)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Tokens/s/W")
    ax.set_title("Energy Efficiency")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Tokens/s per $
    ax = axes[2]
    for ng in [1, 4, 8]:
        tps_d = []
        for b in batch_sizes:
            r = h100_inference_latency_us(ng, b)
            tps_d.append(r["tokens_per_sec"] / r["cost_usd"])
        ax.plot(batch_sizes, tps_d, "o-", label=f"H100×{ng}", markersize=4)

    opto_tps_d = []
    for b in batch_sizes:
        r = opto_inference_latency_us(opto_cfg, b)
        opto_tps_d.append(r["tokens_per_sec"] / r["cost_usd"])
    ax.plot(batch_sizes, opto_tps_d, "s-", color="red", lw=2,
            label=f"Opto {opto_cfg.freq_ghz:.0f}GHz", markersize=5)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Tokens/s/$")
    ax.set_title("Cost Efficiency")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle("Scaling: H100 Cluster vs Optoelectronic System", fontsize=14)
    fig.tight_layout()
    path = FIGURES_DIR / "batch_scaling.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)

    # --- Figure 3: Multi-wavelength comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    opto_names = []
    opto_throughputs = []
    opto_powers = []
    opto_costs = []
    opto_efficiencies = []

    for key in sorted(OPTO_CONFIGS.keys(),
                      key=lambda k: OPTO_CONFIGS[k].freq_ghz):
        cfg = OPTO_CONFIGS[key]
        r = opto_inference_latency_us(cfg, batch_size=100)
        opto_names.append(f"{cfg.freq_ghz:.0f}\nGHz")
        opto_throughputs.append(r["tokens_per_sec"])
        opto_powers.append(r["power_w"])
        opto_costs.append(r["cost_usd"])
        opto_efficiencies.append(r["tokens_per_sec"] / r["power_w"])

    # Add H100×8 reference
    h_ref = h100_inference_latency_us(8, batch_size=100)

    x = np.arange(len(opto_names))

    ax = axes[0]
    ax.bar(x, opto_throughputs, color="steelblue", edgecolor="white")
    ax.axhline(h_ref["tokens_per_sec"], color="red", ls="--", lw=1.5,
               label=f"H100×8 ({h_ref['tokens_per_sec']:.0f} tok/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(opto_names)
    ax.set_ylabel("Throughput (tok/s) @ batch=100")
    ax.set_title("Throughput by Wavelength")
    ax.legend()

    ax = axes[1]
    ax.bar(x, opto_efficiencies, color="coral", edgecolor="white")
    ax.axhline(h_ref["tokens_per_sec"] / h_ref["power_w"],
               color="red", ls="--", lw=1.5, label="H100×8")
    ax.set_xticks(x)
    ax.set_xticklabels(opto_names)
    ax.set_ylabel("Tokens/s/W @ batch=100")
    ax.set_title("Energy Efficiency by Wavelength")
    ax.legend()

    ax = axes[2]
    ax.bar(x, [c / 1000 for c in opto_costs], color="lightgreen",
           edgecolor="white")
    ax.axhline(h_ref["cost_usd"] / 1000, color="red", ls="--", lw=1.5,
               label=f"H100×8 (${h_ref['cost_usd']/1000:.0f}k)")
    ax.set_xticks(x)
    ax.set_xticklabels(opto_names)
    ax.set_ylabel("Hardware Cost ($k)")
    ax.set_title("Cost by Wavelength Regime")
    ax.legend()

    fig.suptitle("Optoelectronic Design Space: Wavelength Comparison "
                 "(batch=100)", fontsize=13)
    fig.tight_layout()
    path = FIGURES_DIR / "wavelength_tradeoffs.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)

    # --- Summary table ---
    print("\n" + "=" * 90)
    print("SUMMARY TABLE — Batch Size = 1000 concurrent users")
    print("=" * 90)
    print(f"{'System':>25} {'tok/s':>12} {'Power(W)':>10} {'tok/s/W':>12} "
          f"{'Cost($)':>12} {'tok/s/$':>10}")
    print("-" * 90)

    for ng in [1, 4, 8]:
        r = h100_inference_latency_us(ng, batch_size=1000)
        print(f"{'H100 ×' + str(ng):>25} {r['tokens_per_sec']:>12,.0f} "
              f"{r['power_w']:>10,.0f} "
              f"{r['tokens_per_sec']/r['power_w']:>12,.1f} "
              f"{r['cost_usd']:>12,.0f} "
              f"{r['tokens_per_sec']/r['cost_usd']:>10,.2f}")

    for key in sorted(OPTO_CONFIGS.keys(),
                      key=lambda k: OPTO_CONFIGS[k].freq_ghz):
        cfg = OPTO_CONFIGS[key]
        r = opto_inference_latency_us(cfg, batch_size=1000)
        print(f"{cfg.name:>25} {r['tokens_per_sec']:>12,.0f} "
              f"{r['power_w']:>10,.0f} "
              f"{r['tokens_per_sec']/r['power_w']:>12,.1f} "
              f"{r['cost_usd']:>12,.0f} "
              f"{r['tokens_per_sec']/r['cost_usd']:>10,.2f}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_comparison()
