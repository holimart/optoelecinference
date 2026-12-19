# Cheaper prediction engines for Qwen3.8-Flash-Next (Strata-style CPU+accelerator split)

Notes compiled 2026-11-17. Prices are rough (Nov 2026 DRAM/NAND shortage). Not part of paper.md.

## Model facts (from HF safetensors headers)

- Qwen3.8-Flash-Next: 180B total, 48 layers (36 Gated-DeltaNet linear attn + 12 full attn), hidden 2560,
  512 experts x 10 active, expert 640 wide, sparse-attention indexer (top-2048 tokens), MTP head.
- Params: routed experts 120.8B | per-layer ngram embed 51.2B (lookup only, SSD) | MTP 2.6B |
  linear attn 2.09B | embed+head 1.27B | hyperconn 0.64B | full attn 0.60B | vision 0.45B | shared+router 0.30B.
- Attention total 2.7B (~9.5 Gbit at Q3). Dense per-token path ~4.3B (~1.9 GB at IQ3_S).
- Expert = ~2.1 MB at IQ3_S; per token 480 expert evals = ~1 GB.
- DeltaNet state 28.3M values (57 MB bf16 / 113 MB fp32). KV ~12 KB/token at 8-bit (1.6 GB @128k).

## How Strata splits work

- GPU: attention, DeltaNet, routers, shared experts, hyperconn, head, MTP, KV, + expert cache (fills VRAM).
- CPU+RAM: all experts pinned; CPU computes cache misses (AVX-512/AVX2).
- SSD: 28.8 GB ngram table.
- Local clone: /tmp/strata_probe (docs/HOW_IT_WORKS.md, DETAILS.md, OLDER_GPUS.md, MODELS.md).

## Option ladder (cost per card / NRE)

| Option | Per unit | NRE | Speed vs 3090 | Notes |
|---|---|---|---|---|
| A: ROM ASIC dense path, N6 | ~$300 BOM | $25-50M pro | ~1x | 15 Gbit mask ROM, ~20-25B T |
| A @ 28nm DIY | ~$450-500 BOM | ~$1.5-3.5M + team | ~1x | 3 dies, via-programmed ROM variants, FPGA bridge for PCIe/DRAM |
| B: A + hot-expert ROM | ~$1,500 BOM | $40-75M | ~2-3x | ~200 Gbit, needs N6; 4 expert dies |
| C: programmable NPU + 64GB LPDDR5X | ~$950-1,450 | $50-150M | <=1x | killed by DRAM price |
| FPGA (U55C used) | $3-3.75k | 8-17 months work | ~0.5x BW | prototype only |
| Used RTX 3090 + 64GB DDR5 | ~$2,600-3,100 | 0 | 1x | baseline |

## Cheap used-card engines (best current value)

| Card | Mem | BW | Used price | Strata |
|---|---|---|---|---|
| Tesla P100 | 16 GB HBM2 | ~730 GB/s | ~$80-130 | supported, 30.5 tok/s alone |
| Instinct MI50 | 32 GB HBM2 | ~1 TB/s | ~$120-500 | gfx906 source build; 2x MI50 45-50 tok/s (Coder IQ1_M) |
| Tesla P40 | 24 GB | ~350 GB/s | low | 2x P40 35 tok/s |
| Tesla M40 / M6000 | 24 GB | ~290-320 GB/s | ~$190-230 | Maxwell source build, ~22 tok/s (2x M6000, IQ1); worse value than P100 |
| MI25 | 16 GB HBM2 | ~484 GB/s | ? | not supported, port from gfx906 |
| K80 | 2x12 GB | 2x240 GB/s | $30-75 | CUDA 12 dropped Kepler - no |

- Floor = 2016 HBM2 cards. Older: worse $/GB/s, worse W/GB/s, dead toolchains.
- ~250 W each: ~EUR 220/yr per card at 8h/day, 0.30 EUR/kWh.

## Memory / storage findings

- DRAM ~$12-20/GB (LPDDR5X contract), 64 GB DDR5 retail ~$600-1,100. NAND ~$0.15/GB.
- NAND streaming useless for dense path (1.9 GB fits cheap DRAM), good for experts
  (2.1 MB blocks, rare reads). 70% cache hit -> ~9 GB/s at 30 tok/s = 1 Gen5 SSD.
- Custom raw NAND + own controller: saves ~$20-40/drive, costs months (LDPC, bad blocks, NDA). Use M.2 + Linux p2pdma.
- FPGA on-chip memory (~0.35-0.4 Gbit) can't hardcode weights; only ASIC ROM can.

## $0 tests to run first

0a dense vs expert time split | 0b static hot set hit rate (STRATA_PIN_BY_NEED) |
0c low-RAM + SSD streaming tok/s | 0d bit-flip tolerance (ROM errors) | 0e next-layer expert prediction accuracy.

## Programmable new hardware cheaper than FPGA (see follow-up)

| Device | Mem | BW | Price | Programmability | Strata |
|---|---|---|---|---|---|
| Intel Arc B580 | 12 GB | ~456 GB/s | ~$250-300 | SYCL/oneAPI kernels | Arc supported (Linux) |
| Intel Arc Pro B60 | 24 GB | ~456 GB/s | ~$600 US / ~EUR 715 | SYCL/oneAPI | Arc supported (Linux) |
| Tenstorrent p100a | 28 GB GDDR6 | 448 GB/s | $999 | fully open RISC-V + Tensix, TT-Metalium | no - port needed |
| Tenstorrent p150a | 32 GB GDDR6 | 512 GB/s | $1,399 | same | no |
| Strix Halo mini PC 128GB | 128 GB LPDDR5X | ~256 GB/s | $2,000-3,800 | whole PC | supported |

## Strata on Intel Arc (measured, from /tmp/strata_probe/docs/INTEL_ARC.md)

Official platform since 0.1.40.2 (SYCL port, PR #423, Linux only; MTP not built in package).

| Setup | Model | Decode | Prompt |
|---|---|---|---|
| Arc B580 12 GB, WSL2 | IQ2_XS | ~21 tok/s (device loss seen) | - |
| Arc Pro B50 16 GB | IQ2_XS | ~25-27 | - |
| 1x Arc Pro B60 24 GB, experts partly in RAM | Coder IQ1_M | 11.9 (25.1 with spin-wait tweak) | - |
| 2x Arc Pro B60, all experts in VRAM, 8K ctx | IQ2_XS | 58.6-61.3 | ~436 |
| Arc Pro B70 32 GB, 11.5k/24.6k experts | IQ3_S | 30-41 | 980-1,000 (4K) |
| 2x Arc Pro B65 32 GB, all experts in VRAM | IQ3_S | 71-83 | 1,261-1,628 |
| Arc A750 8 GB | IQ3_XXS | 10-19 | - |

## TCO: purchase + power, 24/7 serving (EUR 0.25/kWh, C16 = single x 4.1 machx multiplier)

| Build | Buy | Load W | Power/yr | 1y | 2y | 3y | Single tok/s | C16 agg | EUR/Mtok 3y |
|---|---|---|---|---|---|---|---|---|---|
| 2x V100 SXM2 32GB+adapters | 1,410 | 460 | 1,007 | 2,417 | 3,425 | 4,432 | 93 (meas.) | ~380 | 0.12 |
| 2x Arc Pro B60 (IQ2_XS) | 1,830 | 400 | 876 | 2,706 | 3,582 | 4,458 | 60 (meas.) | ~245 | 0.19 |
| 2x MI50 32GB | 950 | 460 | 1,007 | 1,957 | 2,965 | 3,972 | ~50 | ~205 | 0.20 |
| 4x V100 SXM2 16GB+adapters | 1,250 | 820 | 1,796 | 3,046 | 4,842 | 6,637 | ~93 | ~380 | 0.18 |
| 4x P100 | 870 | 700 | 1,533 | 2,403 | 3,936 | 5,469 | ~45 | ~185 | 0.31 |
| 7x P102-100 (IQ2_XS) | 655 | 990 | 2,168 | 2,823 | 4,991 | 7,159 | ~45 | ~185 | 0.41 |
| RTX 3090 + 64GB DDR5 | 2,900 | 450 | 986 | 3,886 | 4,871 | 5,856 | ~80 | ~330 | 0.19 |

Caveat: Strata measured C4 multiplier only ~1.0-1.2x (batch_scaling.csv); 4.1x needs a batching engine (machx observed) or own kernels.

## Arc prices scraped 2026-11-17 (EUR; opportunityscan/scrapes/arc-2026-11-17/)

| Model | Used n / median | New in-stock median | DE ref 3-mo median / 12-mo low |
|---|---|---|---|
| Arc Pro B70 32GB | 1* / 1,663 | 2,161 | 1,581 / 1,063 |
| Arc Pro B65 32GB | 0 | 1,862 | 1,401 / 970 |
| Arc Pro B60 24GB | 2 / 800 | 999 | 893 / 683 |
| Arc Pro B50 16GB | 0 | 787 | 539 / 405 |
| Arc B580 12GB | 20 / 364 | 729 (inflated 3rd-party) | 317 / 250 |
| Arc B570 10GB | 2 / 210 | 389 | 283 / 199 |
| Arc A770 16GB | 8 / 347 | 805 | 300 / 280 |
| Arc A750 8GB | 6 / 200 | 601 | 217 / 183 |

CZ market nearly empty (3 bazos.cz cards). Used mostly kleinanzeigen + eBay DE. heureka/alza/czc/geizhals blocked.
TCO update 2x B60: used EUR 800 -> buy 2,000, 3y 4,628, EUR 0.20/Mtok; new ref 893 -> buy 2,186, 3y 4,814, EUR 0.21/Mtok.

## Other cheap programmable arrays (assessed 2026-11-17)

Rule: workload is DRAM-bandwidth bound -> an array is only useful if attached to fast memory.

| Array | Memory / BW | Price | Programming | Verdict |
|---|---|---|---|---|
| AMD XDNA2 NPU (Ryzen AI / Strix Halo) | shares host LPDDR5X (~120-256 GB/s) | in the APU | IRON / MLIR-AIE (open) | watch: computes experts in shared RAM w/o PCIe; decode driver-locked in one report |
| Tenstorrent Tensix (p100a) | 28 GB GDDR6 448 GB/s | $999 | TT-Metalium (open) | ok, port needed |
| Versal AIE (VCK5000 used) | 16 GB DDR4 102 GB/s | ~$3.8-4k | Vitis AIE | no, BW/$ bad |
| Cheap FPGAs (Kria KV260, Gowin, Efinix, Lattice) | DDR4/LPDDR4 <30 GB/s | $50-300 | Verilog | no |
| Edge NPUs (Hailo-10H 8 GB LPDDR4, Axelera, Kinara) | small LPDDR4 | ~$100-250 | closed compilers | no (8B @ ~11 tok/s) |
| Xeon Phi KNL 7210 | 16 GB MCDRAM ~400 GB/s | CPU ~$20-150, rare board | x86 AVX-512F | curiosity; 16 GB, no AVX-512BW |
| UPMEM PIM DIMMs | in-DIMM DPUs | not public | C SDK | ideal for MoE GEMV in theory; availability unclear |
| Samsung LPDDR5X-PIM / SK hynix AiM | 614 GB/s PIM (Samsung) | not purchasable | - | future |
| Intel Gaudi 2 (datacenter dump) | 96 GB HBM2e ~2.45 TB/s | no used price; cloud $1.16/h | SynapseAI | watch for dumps; needs OAM baseboard |

## Stacked cheap FPGAs vs used phone cluster (estimates, EUR 0.25/kWh 24/7)

Model sizing: IQ2_XS ~40 GB, IQ3_S ~55 GB. single = 0.3*node_BW/active_GB; C16 agg = 0.3*sum_BW/batched_GB_per_token (0.75 IQ2_XS, 1.0 IQ3_S). Phones derated 0.7 for thermals.

| Build | Buy | W | 1y | 2y | 3y | Agg BW | Single | C16 agg | EUR/Mtok 3y |
|---|---|---|---|---|---|---|---|---|---|
| 13x Kria KV260 (4 GB DDR4, 19.2 GB/s each) | 3,050 | 91 | 3,249 | 3,449 | 3,648 | 250 | ~3 | ~100 | 0.39 |
| 5x RedMagic 9 Pro 16GB (fan, bypass charging) | 1,540 | 40 | 1,628 | 1,715 | 1,803 | 340 | ~6 | ~95 | 0.20 |
| 3x OnePlus 12 24GB | 1,225 | 24 | 1,278 | 1,330 | 1,383 | 204 | ~6 | ~57 | 0.26 |
| 5x Galaxy S21 Ultra 16GB (price est.) | 865 | 35 | 942 | 1,018 | 1,095 | 255 | ~5 | ~71 | 0.16 |
| ref: 2x V100 32GB | 1,410 | 460 | 2,417 | 3,425 | 4,432 | 1,800 | 93 | ~380 | 0.12 |

FPGA: stacking scales cost linearly; ~EUR 12 per GB/s vs V100 ~EUR 0.8 per GB/s. Phones: cheap LPDDR5X source, ~10x less power; risks = battery 24/7, throttling, Android memory limits, Strata has no Android port.

## Simulating the phone cluster + programming over USB

- Android Emulator = functional only (no Adreno, no LPDDR5X timing, no thermals). Good for: packaging, memory limits, multi-node protocol.
- Prototype path: llama.cpp RPC backend (GGML_RPC, rpc-server per node, `--rpc a:port,b:port` splits layers) -> cluster without own code.
- Levels: (1) N rpc-server processes on PC; (2) 2-3 x86_64 AVDs via adb forward; (3) remote real devices (Samsung Remote Test Lab, AWS Device Farm, Firebase Test Lab); (4) one real phone over USB.
- USB: adb (push/shell/forward/reverse); USB tethering (RNDIS/NCM) gives IP link per phone through a USB hub; NDK cross-compile arm64-v8a, OpenCL (Adreno) or Vulkan.
- Local box: 8 cores, 60 GB RAM, GTX 1080 Ti, /dev/kvm ok, adb installed, no Android SDK yet.

## Compute inside memory sticks (PIM / near-memory), 2026-11-17

- Only buyable real PIM: UPMEM. Server = 20 PIM DIMMs, 2,560 DPUs x 64 MB = 160 GB; MRAM->DPU ~0.8 GB/s per DPU,
  2 TB/s peak, 1.6 TB/s measured aggregate. DPU ~45-48 MOPS (weak, compute-bound). Price not public.
  Paper (arXiv 2510.15927): optimized GEMV INT8 3x, INT4 10x vs dual-socket CPU, matrix preloaded.
- Qwen3.8 experts on UPMEM: 24,576 experts x 2.1 MB = 50 GB (IQ3_S) -> ~10 experts/DPU, fits.
  Per-DIMM internal ~100 GB/s vs 25.6 GB/s DDR4 channel = ~4x. But compute: 2,560 x 48 MOPS = ~123 GOPS
  vs ~10 GOP/token experts naive -> ~12 tok/s aggregate unless int4/int8 tricks; batching does not help when compute-bound.
- Samsung AXDIMM / CXL-PNM / HBM-PIM, SK hynix AiM/AiMX: prototypes, not buyable. SK hynix CXL Hybrid Memory (XCENA MX1)
  mass production end 2026, revenue 2027 -> watch.
- MoNDE (DAC'24): hot experts on GPU, cold experts computed in CXL near-data memory = same split as Strata (GPU + CPU RAM).

## NPUs (2026-11-17)

- NPU shares SoC LPDDR -> adds NO memory bandwidth; batch-1 decode stays bandwidth-bound.
- Wins: prefill (compute-bound) and batched multi-session decode (higher arithmetic intensity), perf/W.
- Data: Snapdragon X Elite Hexagon via llama.cpp (secondary source): Llama 3.1 8B decode ~24 NPU vs ~9 CPU tok/s,
  prefill ~720 vs ~85. arXiv 2410.03613: NPU prefill ~50x CPU/GPU, decode gain small.
  Intel Core Ultra S3 (vendor): NPU 1.3x prefill, 1.2x decode, 2.8x perf/W vs iGPU. Community: Intel NPU often slower than CPU.
  Apple ANE: not used by llama.cpp/MLX (GPU/Metal).
- llama.cpp has GGML_HEXAGON backend (docs/backend/snapdragon). TO VERIFY: supported quant types (IQ2_XS likely not),
  per-session memory limits on HTP.
- For phone cluster: plan = GPU or CPU for decode weights, NPU for prefill + batched sessions; test as Build E.

## Off-the-shelf chips/modules to put on a board (2026-11-17)

Bare phone SoCs (Qualcomm/MediaTek) not sold in small qty; LPDDR5X board layout hard -> use modules or recycled boards.

| Option | Mem | BW | Price | $/GB/s | Notes |
|---|---|---|---|---|---|
| Recycled phone mainboards (S21/S22/S22 Ultra) | 8-12 GB LPDDR5 | ~51 GB/s | $18-52 each (MOQ 20, Alibaba) | ~0.7 | + phone-farm chassis $510-2,519 (20-60 slots: power+USB). Lock status, sourcing (stolen?), USB-C on sub-board |
| CIX P1 board (Radxa Orion O6 / Orange Pi 6 Plus) 64GB | 64 GB | ~100 GB/s (claimed) | $449 launch (2025) | ~4.5 | whole IQ2_XS model on ONE board; Mali G720 (Vulkan), 30-45 TOPS NPU |
| Jetson AGX Orin 64GB | 64 GB LPDDR5 256-bit | 204.8 | ~$2,000 (unconfirmed) | ~10 | CUDA, one module holds model |
| Jetson Orin NX 16GB | 16 GB | 102.4 | $600 launch, $820-1,280 now | 6-12 | |
| RK3588 32GB SBC | 32 GB LPDDR4x | ~30 (my est.) | $212-352 | 7-12 | weak |
| ref: V100 SXM2 32GB + adapter | 32 GB HBM2 | 900 | ~$550 | ~0.6 | 250 W |

## Scraped board prices 2026-11-17 (EUR; opportunityscan/scrapes/boards-2026-11-17/)

Mainboards single-unit used median: S21 80, S21 Ultra 118, S22 109, S22+ 115, S22 Ultra 220, S23 127, S23 Ultra 195;
for-parts ~45-134; "working+unlocked" S21 Ultra 111, S22 117, S22 Ultra 182. Mostly eBay US (Snapdragon, locked bootloader,
carrier/IMEI issues common). Alibaba $18-52 (MOQ 20) not verifiable (robots-blocked).
-> single boards cost ~ as much as whole used phones; whole phones include USB, battery, cooling, screen for setup.
CIX P1: Radxa Orion O6 64GB 433 (out of stock), O6N 32GB 589, Minisforum MS-R1 64GB 610-694 (OOS), Orange Pi 6 Plus 32GB ~763 median (AliExpress).
Jetson AGX Orin 64GB: used median 2,542, new 2,973-4,127. Farm chassis (empty) median 363.

## Alibaba bulk bare boards (web search, 2026-11-17)

- Shenzhen Sgn Technology: "Original Unlocked Motherboard Samsung S21 G991B / S22 Plus / S21 Ultra G998B", $21.99-76.53, MOQ 20 (range across models). B-suffix = EU Exynos (Mali GPU, Vulkan; bootloader unlockable).
- MOQ-1 listings: S21 Ultra $65-213 / $78-173; S22 Ultra/S22+ $85.85-215.85.
- AliExpress S21 Ultra boards $86-243.
- Alibaba guide pages: Samsung boards "$25-110 mostly used/pulled", "$20-260 S8..S23 Ultra" (SEO, unreliable).
- Snapdragon 8 Gen 1 "farm motherboard boxes" ~$1,059-1,099 each (MOQ 1).
- Bulk scenario: 20 boards x ~$50 = ~$1,000 (~EUR 910) + chassis ~EUR 363 -> ~1 TB/s aggregate, 160-240 GB RAM, ~120 W.

## Phone-cluster inference from mobillms lab results (2026-11-17)
Source: ../mobillms/results/SESSION_HANDOFF.md, level3.csv, GGUF headers (ISTA-DASLab IQ2_XS, rev ed59f92).
- Target IQ2_XS = 68.0 GB, but 28.8 GB is `per_layer_token_embd` (160 x 320M lookup table, = Strata's SSD n-gram table) -> mmap from UFS, not RAM.
- RAM-resident: dense 3.07 GB (4.31B params, ~5.7 bpw) + experts 35.45 GB (120.8B, 2.35 bpw) + output/embd 0.7 GB = ~39.2 GB.
- Active per token 6.67B params (~13.3 GFLOP). Bytes per decode step: B=1 3.76 GB, B=4 1.44/token, B=8 1.03/token, B=16 0.79/token. Dense = 82% of B=1 traffic.
- S25 Ultra (8 Elite) calibration: CPU membw triad t4 47 GB/s; OLMoE Q4_K_M t4 decode 49.75 tok/s x 0.656 GB/token = 32.6 GB/s effective (69% of membw, 38% of 85 GB/s nominal). Prefill 58.7 tok/s -> ~150 GFLOP/s effective CPU.
- Threads: t1 13.9, t2 15.9, t4 49.8 tok/s; t8 collapses (S24 12.7+/-10.7). S24 thermal t4 62->49 tok/s in 7.7 min (factor ~0.79).
- Usable RAM ~ RAM - 5 GB (S25U 12GB: 11.4 total, ~7 available).
- Prediction (CPU-only): single stream ~8.7 tok/s raw, ~6.5 sustained; aggregate compute-bound ~11 tok/s/phone raw, ~9 sustained.
- Prediction (GPU dense + CPU experts): ~25-32 tok/s/phone, bandwidth-bound at B=8. UNMEASURED.
- Phones needed: 24GB x3, 16GB x4-5, 12GB x7.
- Blocker: llama.cpp multi-RPC output diverges at >=2 endpoints, so no valid cluster number yet.

## Measured: old Snapdragon 835 phone as a cluster node (2026-11-19)
Device: Sony Xperia XZ Premium, 4 GB RAM, no dotprod. Full data: `mobillms/results/LOCAL_XPERIA_SD835.md`.
- Real IQ3_S Qwen3.8-Flash-Next slices: ≈0.115 s per layer per token at batch 32, ≈0.25 s at batch 1 (2 threads; more threads reboot the phone because of its worn battery).
- One phone ≈0.18 tok/s of full-model throughput at best. 100 phones (30k CZK) ≈8–18 tok/s aggregate, with ≈12 s/token single-stream latency.
- USB RPC hop: negligible overhead. No GPU path (Vulkan 1.2 and OpenCL 3.0 missing).
- UFS 2.1 random read: 0.3–0.77 GB/s. A slice that exceeds RAM drops 4–5×.
- Conclusion: the "1 tok/s per 300 CZK phone" premise fails by 5–10× for this model. A cheap-phone cluster only works with a newer SoC (dotprod/i8mm, ≥8 GB RAM) or with smaller models.
- **Correction (2026-11-19):** the numbers above were little-core runs; the Sony perf HAL parks the big cores while the screen is off.
  - Big cores, 2 threads: 0.146 s per layer per token at B=1, 0.087 s at B=32.
  - IQ3_S is kernel-compute-bound on phone CPUs, ≈0.55× Q4_K per FLOP, using <10 % of memory bandwidth.
  - Scaled to newer chips via matched anchor models (8 Gen 3 / 8 Elite ≈5.5× the SD835): IQ3_S CPU ≈0.8 tok/s single-stream, ≈1.3 tok/s aggregate per flagship phone.
  - Upper bracket ≈4 tok/s if large-matrix efficiency holds. The S4 slice on an S24/S25 decides it.
  - Per-SoC table: `mobillms/PLAN_B_IQ3S_LOCAL_AND_RTL.md` §12.2.
  - Main levers: Q4_0 (1.6–2.2× per FLOP, i8mm repack on 8 Gen 1+), Adreno OpenCL for Q4_0, all big cores pinned.
- **2026-11-19 (b):**
  - The published "IQ3_S" file is a per-tensor mix. Decode compute is dominated by dense BF16 (29 % of per-token bytes) and Q6_K, not by IQ3_S experts (2.7 %).
  - ggml has no ARM BF16 kernel. Converting BF16→F16 in place (lossless in range) gave **1.9× batched, +10–25 % single-stream** on the SD835 slices.
  - The published Q2_0 variant (37.6 GB, −4 task points) gives +20–30 %.
  - All our Android builds (incl. the S24/S25 runs) were armv8.0 baseline. A runtime-dispatch build now exists.
  - Paths and RTL device classes: `mobillms/PLAN_B_IQ3S_LOCAL_AND_RTL.md` §16–§20.

## Foresight: PC CPU + Strata-style phone expert farm (2026-11-19, planning estimates)
- Split: the PC holds and computes dense + attention + head (IQ3_S: 3.64 + 0.52 GB, ≈80 % of per-token compute). Phones hold only the routed experts (IQ3_S ≈50.3 GB, Q2_0 ≈34 GB) and compute the 10 active experts per layer (≈20 MB per layer per token).
- The phones are mainly a cheap RAM pool. Expert compute per token is small. The USB RPC hop measured ≈0 overhead on the SD835, and the s4-e2-exp split passes with KLD 0.
- Usable RAM: Android ≈ total − 4.5 GB. A mainline-Linux/postmarketOS-style node (only CPU+RAM+USB needed) could approach total − 1.5 GB. Phone mainline support for 8 Gen 2/3 is immature, though the SoC kernels boot. Physical RAM upgrades (LPDDR reball) exist as one-off mods and are impractical.
- Phones for experts (IQ3_S / Q2_0):

  | RAM | Android | Linux |
  |---|---|---|
  | 12 GB | 7 / 5 | 5 / 4 |
  | 16 GB | 5 / 4 | 4 / 3 |
  | 24 GB | 3 / 2 | 3 / 2 |

- Rough used prices, mostly US eBay/Back Market asking prices, Nov 2026:
  - OnePlus 10 Pro 12 GB $220–300;
  - S23 Ultra 12 GB $400–470 refurbished;
  - OnePlus 12 16/24 GB $360–510;
  - ROG Phone 8 Pro 24 GB $680–820.
- One lane (single stream) estimate ≈1.5–2.5 tok/s, if PC dense ≈0.15–0.3 s/token and 48 × (hop + ≈5–10 ms expert compute).
  Many lanes are bounded by PC dense compute (estimate ≈10–30 tok/s). To be measured: PC dense-only time per token (host, skeleton, experts on loopback RPC) and per-layer phone expert time.
- **Correction to the farm foresight (2026-11-19):** host full-target kernel table (i7-6700K, loaded 12–26): decode estimate ≈2.6 s/token, of which dense ≈1.9 s. The single largest cost is BF16 hc matmuls (≈28 % of the estimate, ≈1.3–2 GB/s); then Q6_K dense, then IQ4_NL down experts.
  A measured skeleton decode gives ≈1 s/token (page-fault-bound).
  So PC dense is **≈1–2 s/token on this CPU, not 0.15–0.3 s**. The PC is the single-lane bottleneck unless BF16→F16 (F16C) and a faster/unloaded CPU fix it.
  Measured USB Strata round trip on the SD835 = +34 ms per layer (≈30 ms of it is phone expert compute).
  Revised single lane with this PC: ≈0.3–0.5 tok/s, pending an X0-F skeleton measured on an idle host.
- **Second correction (2026-11-19 evening):** host i7-6700K S4 slice, paired, 3 rounds: BF16 tg16 15.4–18.1, F16 13.6–18.1 tok/s (pp32 77–107 both).
  - **No F16 gain on x86** (the AVX2 BF16 path is fine). The BF16 penalty is ARM-only (ggml has no ARM BF16 kernels).
  - Resident host decode ≈60 ms per 4-layer slice token → full model ≈0.4–0.6 s/token if resident. The skeleton ≈1 s/token number was page-fault bound; the slower CPU estimates came from the generic-kernel table, measured on a loaded host.
  - Revised PC + SD835-farm single lane: 48 × 34 ms (phone experts) + ≈0.3–0.5 s PC dense ≈ 2 s/token ≈ 0.5 tok/s.
  - With phones ≈5× faster per expert layer: 48 × ≈7 ms + 0.3–0.5 s ≈ 0.65–0.85 s → **≈1.2–1.5 tok/s per lane** (estimate).

## Live Samsung RTL results (2026-11-19) — summary in `mobillms/results/RTL_SUMMARY_20261119.md`
- S24 Ultra (8 Gen 3), IQ3_S 2-layer slice, CPU: BF16→F16 dense gives **+50–61 % single-stream (44.8 tok/s at t6) and 2.24× batched (171.5 tok/s pp32)**. BF16 kernels are 8–11 GFLOPS even on flagships.
- The runtime-dispatch build is +22–47 % vs the armv8.0 build.
- The **Hexagon NPU runs on retail Samsung** (v75 / v79): Q2_0 391 / 730 GFLOPS, Q4_K up to 920, IQ4_NL ≈1000. **No IQ2/IQ3 support.**
- Adreno 830 supports all dense types (IQ3_S n=8 585 GFLOPS); expert MUL_MAT_ID only F16/Q8_0 confirmed.
- UFS 4.0 reads 4.2–4.3 GB/s (O_DIRECT, 2 MiB, 4 threads).
- RTL upload 5.6–7.8 MB/s (Warsaw), 1.6 MB/s (Moscow).
- Implication: the Q2_0 file + F16 dense is the accelerator-friendly path. Per-phone throughput estimates in PLAN_B §12/§21 should be revised upward once the S2/S4 slope with NPU is measured.

## Consolidated architectures (2026-11-19): `mobillms/results/CONSOLIDATED_ARCHITECTURES_20261119.md`
- **Phone pipeline (S24-class CPU, Q2_0 + F16):** ≈6–7 tok/s single lane, ≈10 tok/s per phone batched. N = 6–8 (12 GB) / 4 (16 GB) / 3 (24 GB).
- **Strata PC+phones:** limited by PC dense (i7-6700K ≈0.5 s/token) → 1.5–2 tok/s; 3–5 with a modern desktop. Wins on RAM cost.
- **Single flagship + UFS 4.0 streaming:** ≈3–4 tok/s (estimate).
- **NPU:** ×3–10 kernels, but a real-model offload crash is open. If solved, ≈30–50 tok/s per flagship batched (estimate).

## 2026-11-20 night measurements: Qwen3.8-Flash-Next (IQ3_S primary, Q2_0 variant) on used phones (details: mobillms `results/NIGHT_SUMMARY_20261120.md`)
- Hexagon NPU full offload works once the 28.8 GB n-gram table (`per_layer_token_embd`) is shrunk (that table crashed every offload before). Batched decode gain from per-layer slopes on an S25 Ultra: IQ3_S ×2.3, Q2_0 ×1.9 vs best CPU; none at batch 1. IQ3_S experts fall back to the CPU (types unsupported on HTP).
- Per-phone full-model-equivalent decode at 64 parallel requests (S25U): IQ3_S CPU 5–7 tok/s, NPU 10–12; mid-range Galaxy A55 CPU ≈0.43× S25U; Infinix T606 ≈0.06×.
- Strata over USB (PC GPU dense, phone experts): ×6 per phone (IQ3_S), ×3.7 (Q2_0) vs the phone alone, but one 2016 GPU caps the system at ≈26–35 tok/s aggregate.
- MoE routing is skewed (top 64/512 experts per layer = 57 % of lookups), single-request expert-cache hit ≈70 % at 6 GB, 85 % at 13 GB; at batch 32 ≈157 of 512 experts are touched per step, so batched aggregate streaming is compute-bound, not flash-bound.
- Cost (CZK per aggregate tok/s, IQ3_S): 24 GB 8 Elite + NPU ≈840; mid-range 8 GB CPU ≈1,330 (price [E]); CPU-only flagships 1,900–3,000. The first cost model overstated batched CPU speed ×3 (pp-derived timings): corrected from measured S2→S4 slice slopes.
- Quality caveat (A5): BF16→F16 dense conversion of the full IQ3_S model: KLD 0.025–0.028 vs the BF16-as-published reference (4 chunks, 92.7 % same top-1, PPL ratio 1.01 ± 0.014), but the *same F16 weights* run on GPU vs CPU differ by KLD 0.032: the conversion is inside the ≈0.03 noise floor between backends (MoE routing flips). Gate phone-backend quality against that floor.
