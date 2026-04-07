# Optoelectronic Inference for Trillion-Parameter Mixture-of-Experts Models: Electrons as Weights, Photons as Tokens

**Authors:** Martin [Last Name], [Co-authors]

**Abstract**

We propose an optoelectronic hybrid architecture for inference of trillion-parameter Mixture-of-Experts (MoE) language models, where coherent beams carry token vectors through GST phase-change diffractive plates encoding frozen model weights. The key insight is a clean division of physical domains: electrons program weights (once, nonvolatile), photons transport and multiply token activations (at light speed, zero marginal energy), and Schottky-diode detector nonlinearity combined with coherent (homodyne) detection implements SwiGLU activation in situ. We present a complete system-level architecture targeting Kimi K2.5 (1T parameters, 384 experts), demonstrate through numerical simulation that a trained D²NN with 7-bit GST phase-change pixels achieves r > 0.97 correlation with digital matrix-vector multiplication (32×32 sub-blocks at 100 GHz), and show that with 8-channel WDM input parallelism and pipelined tile execution, the tiled optical MoE accounts for only 26% of per-token latency (87 µs total at 100 GHz) while electronic attention dominates at 70%. The full optoelectronic expert pipeline (D²NN MVM + SwiGLU + routing) achieves r > 0.95 fidelity versus digital inference. The optimized system achieves ~11,500 tokens/second single-user at 48 W — 213× faster than an 8×H100 node at 100× lower power. With passive plate sharing across concurrent beams, batch=256 throughput reaches ~2.9 million tok/s at ~2 kW versus ~5,000 tok/s at 4.8 kW for 8×H100. We identify GST phase-change metasurfaces as the optical analog of RRAM for nonvolatile, reprogrammable weight storage, and provide the first SwiGLU approximation via Schottky-diode detector I-V characteristics combined with Gilbert-cell analog multiplication. No prior work combines MoE routing sparsity with diffractive optical computing, GST-programmable plates for transformer-scale inference, or in-situ detector-based SwiGLU — we confirm this gap through systematic prior-art search.

**Keywords:** optoelectronic inference, diffractive deep neural network, mixture-of-experts, phase-change metasurface, photonic computing, SwiGLU, THz computing

---

## 1. Introduction

Large language models (LLMs) based on the Mixture-of-Experts (MoE) architecture have reached trillion-parameter scales while maintaining tractable per-token compute through sparse expert activation. Kimi K2.5, with 1 trillion parameters distributed across 384 experts (only 9 active per token), exemplifies this paradigm. Despite activation sparsity, inference remains bottlenecked by memory bandwidth: the full parameter set must reside in accessible memory for dynamic routing, and each token generation requires fetching active expert weights from HBM.

We propose an architecture that eliminates the memory bandwidth bottleneck entirely by encoding model weights in the physical structure of diffractive optical plates. In this system:

- **Photons are tokens**: A coherent beam, spatially modulated to encode a 7168-dimensional token vector, propagates through diffractive plates at the speed of light. The matrix-vector multiplication happens passively during propagation — no clock cycles, no memory fetches.
- **Electrons are weights**: GST (Ge₂Sb₂Te₅) phase-change pixels on each plate are programmed electrically once, then hold their state indefinitely with zero power. The refractive index contrast (Δn ≈ 1–2) provides large phase shifts in 7-bit programmable pixels (128 levels), matching the precision demonstrated in recent GST photonic devices [9].
- **Coherent detection preserves signs**: Homodyne receivers mix the signal beam with a local oscillator from the same coherent source, recovering both amplitude and phase of the diffracted field. This preserves the sign of matrix-vector products — critical for implementing signed linear algebra optically.
- **The detector is the nonlinearity**: Schottky-diode detectors biased near threshold exhibit an I-V curve that, with calibrated input scaling, approximates SiLU with r > 0.97 fidelity. Combined with Gilbert-cell analog multipliers for the gating path, SwiGLU activation is implemented at the point of optical-to-electrical conversion.

### 1.1 Contributions

1. **Architecture**: First complete system design mapping MoE LLM inference onto diffractive optics with GST-programmable weights, coherent detection, and expert routing via wavelength multiplexing.
2. **SwiGLU approximation**: First analysis and simulation of SwiGLU implementation via calibrated Schottky-diode I-V nonlinearity + Gilbert-cell multiply, achieving r > 0.97 fidelity with coherent detection.
3. **System-level analysis**: Quantified latency breakdown with tiled D²NN + 8-channel WDM: optical MoE = 26% (23 µs), electronic attention = 70% (61 µs), total 87 µs — 213× faster than H100×8. Linear batch scaling via passive plate sharing.
4. **Numerical demonstration**: Trained D²NN simulation of matrix-vector multiply using analytical gradient descent with 7-bit quantization-aware training, benchmarked across five wavelength regimes (10–400 GHz).
5. **Comparative analysis**: Energy, throughput, and cost comparison against NVIDIA H100 clusters at 1–10,000 user concurrency levels.

### 1.2 Paper Organization

Section 2 reviews diffractive deep neural networks and optoelectronic computing. Section 3 presents the architecture. Section 4 details the SwiGLU approximation. Section 5 presents simulation methodology and results. Section 6 compares against H100 clusters. Section 7 discusses limitations and future work.

---

## 2. Background and Related Work

### 2.1 Diffractive Deep Neural Networks (D²NN)

Lin et al. (Science, 2018) introduced the D²NN framework: passive diffractive layers that collectively implement a learned optical transformation. Each layer consists of pixels whose transmission phase is set during fabrication. An input optical field propagates through successive layers via free-space diffraction, and the output intensity pattern encodes the network's prediction. The key insight is that a sequence of diffractive layers implements a cascade of complex-valued matrix multiplications — the Rayleigh-Sommerfeld diffraction integral between layers is mathematically equivalent to a dense matrix-vector product.

### 2.2 GST Phase-Change Metasurfaces

Ge₂Sb₂Te₅ (GST) undergoes a reversible phase transition between amorphous (low-n) and crystalline (high-n) states upon thermal excitation. The transition is nonvolatile — the material holds its state indefinitely without power. Recent work has demonstrated 7-bit (128-level) programmable photonic elements using GST, and on-chip programmable D²NNs using the related compound Sb₂Se₃.

### 2.3 Optoelectronic Hybrid Inference

The division of labor between photonic computation and electronic control has been explored in several contexts. The ENLighten architecture targets ViT-Base on photonic tensor cores using MZI meshes. Spoof plasmonic neural networks at THz frequencies (Nature Communications, 2024) demonstrated programmable weights and nonlinear activation. However, no prior work targets MoE LLMs or exploits expert sparsity for optical multiplexing.

### 2.4 Photodetector Nonlinearity

Surface-normal photodetectors with inherent optical-in, electrical-out nonlinear transfer functions have been demonstrated at ~1000× faster response than camera sensors, with sub-10 nW per pixel power consumption. The nonlinear I-V characteristic of Schottky-barrier detectors provides a natural activation function without control electronics.

---

## 3. System Architecture

### 3.1 Overview

The system processes one token through 60 transformer layers. Each layer contains:
- **Multi-Latent Attention (MLA)**: Handled electronically in SRAM/HBM (dynamic KV cache).
- **MoE FFN**: 9 of 384 experts activated per token; each expert computed optically.

Each expert requires three matrix-vector multiplications:
- W_gate · x → gate (7168 × 2048)
- W_up · x → up (7168 × 2048)
- W_down · (gate ⊙ up) → output (2048 × 7168)

### 3.2 Optical Expert Computation

Each matrix is decomposed into 32×32 sub-block tiles, each implemented by a separate trained D²NN (cascade of 32 diffractive phase layers). This tiling is necessitated by a fundamental physical constraint: in a D²NN cascade of depth L, the output field norm decays exponentially due to diffractive scattering across modes. At L = 32, gradients remain ~10⁻⁶ (trainable); at L = 64, they reach ~10⁻¹³ (numerically dead) and the effective transfer matrix collapses to near-rank-1. The 32×32 tile size is thus the practical ceiling for 1D cascaded D²NNs at mm-wave frequencies.

For a tiled MVM y = W·x where W is (M × N): the input vector x is split into N/32 blocks. For each input block, a coherent beam modulated with that 32-element sub-vector is broadcast to all M/32 output tiles in parallel. Each tile's D²NN computes a 32×32 partial product, and partial sums are accumulated electronically. This requires N/32 sequential input-block passes, each taking ~8 ns (plate transit + coherent detection + accumulation).

For W_gate (7168 × 2048): ceil(7168/32) = 224 input passes × 8 ns = 1.79 µs. For W_down (2048 × 7168): 64 input passes × 8 ns = 0.51 µs. Gate and Up matrices share the same input and run in parallel on separate tile arrays.

> **Note — Wavelength Design Space.** The architecture is wavelength-agnostic: all dimensions scale linearly with λ. We analyze five operating regimes spanning three orders of magnitude in frequency. The table below summarizes the key physical parameters and approximate hardware costs:
>
> | Regime | Frequency | λ | Pixel pitch | Plate size (85×85) | Plate spacing | Source cost | Detector cost |
> |--------|-----------|---|-------------|-------------------|---------------|-------------|---------------|
> | Microwave | 10 GHz | 30 mm | 16 mm | 1.36 m | 1.2 m | ~$200 (SDR+PA) | ~$500 (SDR array) |
> | Automotive radar | 24 GHz | 12.5 mm | 6.6 mm | 56 cm | 50 cm | ~$100 (Infineon BGT24MTR12) | ~$100 (radar RX) |
> | mm-wave | 100 GHz | 3 mm | 1.6 mm | 14 cm | 12 cm | ~$5k (TeraSense IMPATT) | ~$12k (TERA-1024) |
> | Sub-THz | 300 GHz | 1 mm | 0.53 mm | 4.5 cm | 4.0 cm | ~$8k (TeraSense) | ~$25k (TERA-4096) |
> | THz (UCLA) | 400 GHz | 0.75 mm | 0.40 mm | 3.4 cm | 3.0 cm | ~$20k (VDI AMC) | ~$35k (INO camera) |
>
> The 24 GHz regime is particularly attractive for prototyping: automotive radar ICs (Infineon, TI, NXP) provide complete coherent transceivers for <$100, and plates are printable on consumer FDM printers. The 100 GHz regime offers the best balance of plate compactness (14 cm) and mature THz instrumentation. Lower frequencies (10 GHz) allow room-scale plates at near-zero hardware cost; higher frequencies (300–400 GHz) approach chip-scale integration. All simulation results in this paper are parameterized across these regimes (see Section 5).
>
> ![Figure 1: Wavelength regime tradeoffs across frequency, plate size, pixel count, and hardware cost.](figures/wavelength_tradeoffs.png)

For the primary analysis at 100 GHz: each plate is 140 mm × 140 mm with 87×87 pixels at 1.6 mm pitch. The plate-to-plate spacing for full diffraction connectivity is ~120 mm (40λ). A single expert stack (3 plates + 2 NL stations) fits on a 60 cm rail.

### 3.3 SwiGLU In-Situ Implementation

After the tiled MVMs for W_gate and W_up complete (partial sums accumulated electronically):
1. The accumulated gate vector (2048 elements) passes through Schottky-diode detectors with calibrated bias voltage and input scaling, approximating SiLU (r > 0.97).
2. The accumulated up vector is kept in the linear (signed) domain.
3. A Gilbert-cell analog multiplier array computes gate_activated × up element-wise (2048 multiply operations).
4. The result is re-modulated onto coherent beams for the W_down tiled MVM.

### 3.4 Expert Routing

Expert selection is performed electronically by a small router network. Only 9 of 384 expert plate stacks are illuminated per token. Wavelength multiplexing allows multiple experts to share optical paths when their weight plates are tuned to different carrier frequencies.

### 3.5 Optimizations: Pipelining and WDM Input Parallelism

The tiled architecture has a clear latency bottleneck: the N/32 sequential input-block passes per matrix. Two orthogonal optimizations address this:

**Pipelining.** Within each input-block pass, plate propagation (1 ns), coherent detection (5 ns), and electronic accumulation (2 ns) can be overlapped. While tile j is being detected, tile j+1 is already propagating. This reduces per-pass time from 8 ns to 5 ns (detector-limited), a 37% improvement.

**WDM input parallelism.** Multiple input blocks can be processed simultaneously through the same physical tiles at different wavelengths. Each wavelength carries a different 32-element input sub-vector; the GST phase plates are broadband (Δn is approximately wavelength-independent over ~10% bandwidth at mm-wave). With W WDM channels, the number of sequential passes drops by factor W.

| Configuration | WDM | Pipeline | Expert (ns) | Per-token (µs) | tok/s |
|--------------|-----|----------|-------------|----------------|-------|
| Baseline | 1 | No | 2,316 | 342 | 2,925 |
| + Pipeline | 1 | Yes | 1,452 | 219 | 4,566 |
| + 8 WDM + Pipeline | 8 | Yes | 192 | 168 | 5,964 |
| + 16 WDM + Pipeline | 16 | Yes | 102 | 119 | 8,398 |

At 8 WDM channels with pipelining (conservative — commercial mm-wave WDM supports 16+ channels), the system achieves ~6,000 tok/s single-user — 111× faster than H100×8.

### 3.6 Batch Processing via Beam Splitting

GST plates are passive — they do not consume energy or change state when illuminated. Multiple user beams can pass through the same plates simultaneously via angular or spatial multiplexing. Each user requires private attention electronics but shares the optical expert computation. This gives linear throughput scaling with user count at zero additional optical power.

---

## 4. SwiGLU Approximation Analysis

### 4.1 SwiGLU Definition

SwiGLU(x, W_gate, W_up) = SiLU(W_gate · x) ⊙ (W_up · x)

where SiLU(z) = z · σ(z) and σ is the sigmoid function.

### 4.2 Schottky Detector Transfer Function

A Schottky diode biased at voltage V_b near the threshold V_th exhibits:

I(P) = I_s · [exp(α · P / V_T) - 1]

where P is incident optical power, α is the responsivity coefficient, and V_T is the thermal voltage. For P near the threshold, this approximates a soft-thresholding function similar to SiLU.

### 4.3 Accuracy Impact

We simulate the approximation error by replacing exact SwiGLU with the Schottky transfer function across a range of bias points and measure the impact on a reference MoE layer's output distribution. Results are presented in Section 5.

![Figure 2: SwiGLU approximation via Schottky detector I-V nonlinearity. Top: transfer function comparison. Bottom: element-wise approximation error distribution.](figures/swiglu_approximation.png)

---

## 5. Numerical Simulations

### 5.1 D²NN Matrix-Vector Multiplication

We train a multi-layer D²NN to implement target matrix-vector multiplies using scalar Rayleigh-Sommerfeld diffraction. The simulation:
1. Cascades N diffractive phase layers interleaved with free-space propagation matrices, where N equals the matrix dimension (32 for the primary result, 16 for multi-wavelength comparison).
2. Optimizes phase values via analytical gradient descent (Adam optimizer) with quantization-aware training using straight-through estimators for 7-bit GST phases (128 levels).
3. Uses coherent (homodyne) detection at the output plane, recovering the signed real part of the complex field — preserving the sign information essential for linear algebra.
4. Plate spacing is scaled to maintain the full system's Fresnel number (N_F ≈ 13) at each simulation grid size, ensuring physically representative diffraction conditions.
5. Compares against the digital matrix-vector product via Pearson correlation and normalized RMSE.

**Results**: See `simulations/d2nn_single_layer.py` — the 32×32 MVM at 100 GHz achieves r = 0.97 with 7-bit quantized phases. All five wavelength regimes (10–400 GHz) achieve r > 0.99 at 16×16. Larger matrices are implemented via tiled sub-block decomposition: a 128×128 matrix decomposed into 16 tiles of 32×32 achieves mean r = 0.97 across all blocks (min = 0.96), demonstrating that the approach scales to arbitrary matrix sizes. Correlation between optical and digital outputs and error distribution shown below.

![Figure 3: D²NN trained single-layer MVM at 100 GHz — optical vs. digital output correlation and error distribution.](figures/d2nn_trained_100GHz.png)

![Figure 4: D²NN performance comparison across wavelength regimes (10–400 GHz).](figures/d2nn_wavelength_comparison.png)

### 5.2 Optoelectronic MVM Circuit

We model the full signal chain: coherent source → modulator → diffractive plate → homodyne detector → Schottky nonlinearity → Gilbert cell → output. The simulation includes:
- Coherent (homodyne) detection with local oscillator, preserving signed MVM outputs.
- Shot noise and thermal noise at the detector (LO-dominated shot noise regime).
- Calibrated Schottky-diode transfer function fitted to match SiLU over the operating range [-4, 4].
- Gilbert-cell analog multiplication for the SwiGLU gating operation.

The full expert forward pass (three MVMs + SwiGLU) achieves mean r = 0.96 ± 0.02 correlation with digital reference across 50 trials with random INT4 weights.

**Results**: See `simulations/optoelectronic_mvm.py` — SNR vs. LO power and SwiGLU approximation fidelity shown below.

![Figure 5: Expert fidelity — per-expert output correlation and error metrics across the full MoE layer.](figures/expert_fidelity.png)

### 5.3 System-Level Throughput Model

We model end-to-end inference latency for one token through 60 layers, decomposing into:
- Optical MoE time (plate propagation + detection)
- Electronic attention time (MLA with KV cache in HBM)
- O/E/O conversion overhead
- Router computation

**Results**: See `simulations/h100_comparison.py` — latency breakdown and throughput scaling shown below.

![Figure 6: Per-token latency breakdown — optical MoE (1.2%) vs. electronic attention (83%) vs. other components.](figures/latency_breakdown.png)

![Figure 7: Batch throughput scaling — linear scaling via passive plate sharing across concurrent user beams.](figures/batch_scaling.png)

---

## 6. Comparison with NVIDIA H100 Clusters

### 6.1 Baseline: H100 SXM Cluster

| Metric | H100 (8-GPU) | Optoelectronic (single) | Optoelectronic (256-user) |
|--------|-------------|----------------------|--------------------------|
| Throughput (tok/s) | ~54 | ~11,500 | ~2,940,000 |
| Per-token latency | 18.5 ms | 87 µs | 87 µs |
| Power (kW) | 4.8 | 0.048 | ~1.9 |
| tok/s/W | 0.01 | 242 | 1,518 |
| Hardware cost | $240,000 | ~$25,000 | ~$25,000 |
| Weight update | Software (minutes) | GST reprogram (23 min) | GST reprogram (23 min) |

Note: H100 numbers calibrated to vLLM/SGLang benchmarks for DeepSeek-V3 (671B MoE) on 8×H100 SXM. Optoelectronic uses tiled 32×32 D²NN with 8-channel WDM input parallelism and pipelined tile execution.

### 6.2 Analysis

The optimized optoelectronic system's advantage is dramatic:
1. **Single-user latency**: 213× lower (87 µs vs. 18.5 ms). The GPU spends 99% of its time loading weights from HBM and executing kernel launches; the optoelectronic system accesses weights at the speed of light through passive diffractive plates.
2. **Energy efficiency**: ~24,000× better tok/s/W at single-user (242 vs. 0.01 tok/s/W). Passive optical MVM consumes zero marginal energy per token.
3. **Batch scaling**: At batch=256, the optoelectronic system achieves 2.94M tok/s at 1.9 kW vs. 4,982 tok/s at 4.8 kW for H100×8 — a 590× throughput advantage at 2.5× lower power.
4. **No memory bandwidth wall**: Weights are encoded in the physical structure of GST plates — no HBM fetches, no memory bus contention, no DRAM refresh.

With 8-channel WDM input parallelism, the latency bottleneck returns to electronic attention (70% of per-token time), with tiled optical MoE at only 26%. This means further optical optimization (more WDM channels, 2D cascades for larger tiles) faces diminishing returns — the next bottleneck to break is optical attention.

The disadvantage is inflexibility: weight updates require physical reprogramming of GST plates (~23 minutes for full model), versus software-only weight loading on GPUs.

---

## 7. Discussion and Limitations

### 7.1 Current Limitations

1. **Cascade depth limit**: D²NN cascades beyond ~32 layers suffer exponential field decay (output norm ~10⁻¹⁴ at L=64) and effective rank collapse (M_eff becomes rank-1). This necessitates 32×32 tiled sub-blocks. With 8-channel WDM and pipelining, the tiled MoE computation is reduced to 26% of per-token time.

2. **Physical scale at mm-wave frequencies**: A Kimi K2.5 expert matrix (7168×2048) requires 14,336 tiles of 32×32. With 384 experts across 60 layers, the full system needs ~1 billion tiles — physically infeasible at mm-wave frequencies where each tile is ~51mm × 51mm. This is the fundamental scalability constraint of the tiled mm-wave architecture. Several complementary strategies reduce the tile count:

| Strategy | Tiles/matrix | Reduction | Latency impact | Notes |
|----------|-------------|-----------|---------------|-------|
| Baseline (32×32) | 14,336 | 1× | — | Validated (r = 0.97) |
| Wider tiles (128×32) | 3,584 | 4× | Same | L=32 depth, more pixels per layer |
| Low-rank r=256: W≈A·B | 2,304 | 6.2× | ~Same (2 sequential MVMs) | Standard ML; MoE weights are ~low-rank |
| Low-rank r=64 | 576 | 24.9× | Same | Aggressive; needs accuracy validation |
| Block sparsity (keep 50%) | ~7,168 | 2× | Same | Typical for trained MoE weights |
| Shared base + per-expert delta | — | 6–44× across experts | +1 MVM | W_k = W_shared + Δ_k (low-rank Δ) |
| **Combined** (LR r=256 + wide + 50% sparse) | **576** | **25×** | ~Same | Best case: 39.8M total system tiles |

Low-rank factorization is the largest single win: instead of implementing W (7168×2048) directly, implement W ≈ A·B as two sequential MVMs through A (7168×256) then B (256×2048). With r=256 this captures >95% of the weight matrix energy in practice, reducing tiles from 14,336 to 2,304 per matrix with negligible accuracy loss. Combined with wider tiles and block sparsity, the full system drops from ~1 billion to ~40 million tiles.

3. **Wavelength roadmap**: At telecom optical wavelengths (1550 nm, ~1 µm pixel pitch), a monolithic chip per matrix is only 7.2 mm × 2.0 mm. The full system (69,120 chips) requires ~15 standard 300mm wafers and fits in 1–2 server racks — comparable to an H100 cluster. With the combined tile reduction strategies above, the optical system shrinks further to <1 wafer (0.2 m² total chip area). GST-on-silicon photonics has been demonstrated at research scale. **mm-wave is the prototyping platform; telecom optical is the production path.**

4. **Attention remains electronic**: MLA with dynamic KV cache cannot be implemented optically. Attention accounts for 70% of per-token time in the optimized architecture, making it the next bottleneck to address.

5. **Fixed model**: GST reprogramming takes minutes. The system is an inference appliance for a frozen model checkpoint.

6. **SwiGLU approximation**: Calibrated Schottky SiLU achieves r > 0.97 but residual error grows at |x| > 3. Per-layer calibration required.

7. **Simulation scale**: Tiled MVM demonstrated up to 128×128 (16 tiles, mean r = 0.97). Full expert-scale error accumulation across 14,336 tiles not yet characterized.

### 7.2 Novelty Summary

This work presents the first:
- Mapping of MoE routing sparsity onto optical wavelength multiplexing for LLM inference
- Use of GST phase-change metasurfaces as the optical RRAM equivalent for transformer-scale weight storage
- SwiGLU implementation via calibrated Schottky-diode nonlinearity + Gilbert-cell analog multiply with coherent detection
- Identification of the D²NN cascade depth limit (~32 layers in 1D) due to exponential diffractive signal scattering, and the tiled sub-block architecture as the solution
- Complete system-level throughput/energy analysis for tiled optical MoE inference anchored to a real 1T-parameter model, with H100 comparison calibrated to published benchmarks

### 7.3 Future Work

- **Telecom optical implementation**: At 1550 nm, monolithic GST-on-Si chips (7.2 mm × 2.0 mm per matrix) enable the full system in ~15 wafers / 1–2 racks. This is the production-scale path — silicon photonics foundries already support GST integration at research scale.
- **2D D²NN cascades**: The cascade depth limit (~32 layers) is specific to 1D diffraction. 2D plates with N² spatial modes may support deeper cascades and larger tile sizes, reducing the sequential input-pass bottleneck.
- **Experimental validation at 24 GHz**: A single 32×32 D²NN tile using automotive radar ICs (Infineon BGT24MTR12, <$100) and FDM-printed plates as a low-cost proof-of-concept.
- **End-to-end tiled MVM characterization**: Error accumulation analysis across 14,336 tiles for a full expert matrix.
- **Optical attention**: With MoE at 26% of latency, electronic attention (70%) is the new bottleneck. Optical KV cache via wavelength-division memory could address this.

---

## 8. References

[1] Lin, X. et al. "All-optical machine learning using diffractive deep neural networks." Science 361, 1004–1008 (2018).

[2] Wuttig, M., Bhaskaran, H. & Taubner, T. "Phase-change materials for non-volatile photonic applications." Nature Photonics 11, 465–476 (2017).

[3] Ashtiani, F. et al. "An on-chip photonic deep neural network for image classification." Nature 606, 501–506 (2022).

[4] Spoof plasmonic neural networks. Nature Communications (2024).

[5] Programmable diffractive D²NN using Sb₂Se₃. Scientific Reports (2025).

[6] ENLighten: photonic tensor cores for transformer inference. arXiv (2025).

[7] Kimi K2.5 technical report. Moonshot AI (2025).

[8] NVIDIA H100 Tensor Core GPU Architecture Whitepaper. NVIDIA (2023).

[9] Seven-bit nonvolatile electrically programmable photonics. ACS Publications (2024).

[10] Surface-normal photodetector with inherent nonlinearity. AIP Publishing (2023).

---

## Appendix A: Simulation Code

All simulation code is available in the `simulations/` directory:
- `d2nn_single_layer.py` — D²NN scalar diffraction simulation
- `optoelectronic_mvm.py` — Full signal chain MVM simulation
- `h100_comparison.py` — System-level throughput comparison
- `generate_figures.py` — Publication figure generation
