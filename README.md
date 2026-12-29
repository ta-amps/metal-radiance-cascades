# metal-radiance-cascades

Self-contained Apple Metal GPU compute implementation and quantitative benchmark of **2D Radiance Cascades Global Illumination** (Alexander Sannikov) comparing **Standard Bilinear Merge** vs. **Bilinear-Fix Ray-Endpoint Merge** against an exact **brute-force stratified Monte Carlo GPU reference** (`1,024` and `4,096 SPP`).

Built as the lighting companion to [`ta-amps/fjord-metal`](https://github.com/ta-amps/fjord-metal) (which illustrated GI with 4 analytical point-light falloff terms) and [`ta-amps/metal-cbt-agx`](https://github.com/ta-amps/metal-cbt-agx), this repository implements real multi-cascade probe raymarching, top-down interval merging, and white-furnace energy conservation verification.

All measurements below were recorded live on **2026-12-29** (`2026-12-29T18:00:55Z`) on an **Intel(R) Iris(TM) Graphics 6000** (`has_unified_memory: true`, `is_low_power: true`, `max_threads_per_threadgroup: 1024`) and emitted directly into [`benchmarks.json`](benchmarks.json).

---

## Build, Run & Verify

Requires macOS with a Metal GPU, Swift (`swiftc`), and Python 3 (standard library only). Run from the repository root:

```sh
swiftc -O src/main.swift -o metal-radiance-cascades
./metal-radiance-cascades --benchmark --out benchmarks.json
python3 test_suite.py
```

`test_suite.py` exports all 5 raw GPU `float32` radiance fields (`256 × 256 × RGBA32F` each) to a temporary file and independently verifies in pure Python:
- **White-furnace energy conservation:** mean radiance `1.000000`, max deviation `0.000000`, `0` NaN/Inf across all 5 cascade merges for both Standard RC and Bilinear-Fix RC.
- **Zero numerical defects:** `0` NaN/Inf and `0` negative channel values across all `65,536` pixels.
- **Occluder shadow attenuation:** shadow luma immediately behind the `4.4 px` thin vertical baffle drops to `3.46%` (`0.0346`) of unoccluded lit luma under Bilinear-Fix RC.
- **Bilinear-fix accuracy proof:** independently recomputes full-scene PSNR/RMSE and thin-wall umbra RMSE against the `4,096 SPP` Monte Carlo GPU ground truth and verifies Bilinear-Fix RC outperforms Standard RC.

---

## Cascade Architecture (Constant `8.0 MB` Ping-Pong VRAM)

Every cascade $c \in \{0, 1, 2, 3, 4\}$ packs into the exact same **`512 × 512` `RGBA32F` atlas** (`4.0 MB` each × 2 ping-pong textures = **`8.0 MB` VRAM** total), upholding the Penumbral Hypothesis ($\Delta_{\text{spatial}} \cdot \Delta_{\text{angular}} = \text{const}$) with branching factor `4` and contiguous geometric intervals (`baseInterval = 1.5 px`, top cascade extended to `384.0 px` to cover the full `362.04 px` diagonal of the `256 × 256` scene):

| Cascade $c$ | Probe Grid | Probe Spacing | Rays / Probe | Ray Interval (px) | Atlas Resolution |
| :-: | :---: | ---: | ---: | :---: | :---: |
| **0** | `256 × 256` | `1 px` | `4` (`2×2`) | `[0.0, 1.5]` | `512 × 512` |
| **1** | `128 × 128` | `2 px` | `16` (`4×4`) | `[1.5, 6.0]` | `512 × 512` |
| **2** | `64 × 64` | `4 px` | `64` (`8×8`) | `[6.0, 24.0]` | `512 × 512` |
| **3** | `32 × 32` | `8 px` | `256` (`16×16`) | `[24.0, 96.0]` | `512 × 512` |
| **4** | `16 × 16` | `16 px` | `1,024` (`32×32`) | `[96.0, 384.0]` | `512 × 512` |

- **Standard RC (`useBilinearFix = 0`):** Marches 1 near ray per cascade texel along the coarse bin direction, then composes pre-multiplied visibility `L_near + T_near * L_far` using bilinearly weighted averages of 4 parent probes × 4 angular sub-rays.
- **Bilinear-Fix RC (`useBilinearFix = 1`):** For each of the 4 bilinear parent probes and 4 angular sub-rays, marches the near segment directly from the child probe's interval start to that specific parent probe's interval start. Any thin occluder separating a child probe from a parent probe across a wall sets `T_near = 0` on that pair, blocking cross-wall light leaks.

---

## Verified GPU Benchmarks (2026-12-29 · `Intel(R) Iris(TM) Graphics 6000`)

Deterministic `256 × 256` HDR 2D scene with 3 colored emitters (amber bar, cyan disc, magenta accent) and 4 opaque occluders including a `4.4 px` vertical baffle wall (`x = 86 ± 2.2`) and `4.0 px` diagonal slit blocker. Median of `20` timed steady-state GPU runs after `3` warmup runs:

| Method | Median GPU Time | Speedup vs `4,096 SPP` MC | Speedup vs `1,024 SPP` MC | Full-Scene PSNR vs `4,096 SPP` | Full-Scene RMSE / MAE | Thin-Wall Umbra RMSE | Shadow Attenuation Ratio | White-Furnace Mean / Max Dev |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Standard RC (5 cascades)** | **4.939 ms** (`5.830 ms` wall) | **172.99×** | **42.05×** | **44.22 dB** | **0.023386** / **0.010053** | **0.005497** | **0.0360** (`3.60%`) | **1.000000** / **0.000000** |
| **Bilinear-Fix RC (5 cascades)** | **27.534 ms** (`28.388 ms` wall) | **31.03×** | **7.54×** | **48.17 dB** | **0.014834** / **0.005098** | **0.003437** | **0.0346** (`3.46%`) | **1.000000** / **0.000000** |
| **Monte Carlo `1,024 SPP`** | **207.706 ms** (`209.494 ms` wall) | 4.11× | 1.00× | 68.87 dB | 0.001369 / — | — | — | — |
| **Monte Carlo `4,096 SPP` (Ref)** | **854.442 ms** (`859.867 ms` wall) | 1.00× | — | Ref | Ref | Ref (`0.025185` mean luma) | — | — |

### Key Findings & Decision Thresholds
1. **Huge deterministic speedup with zero temporal lag:** Standard 5-cascade Radiance Cascades solves the entire `256 × 256` GI field in **`4.939 ms` GPU** (`172.99×` faster than `4,096 SPP` MC at `854.442 ms`, `42.05×` faster than `1,024 SPP` MC at `207.706 ms`) at **`44.22 dB`** PSNR inside a fixed **`8.0 MB`** VRAM footprint.
2. **Quantified Bilinear-Fix accuracy vs. cost tradeoff:** Enabling the bilinear ray-endpoint fix raises full-scene PSNR by **`+3.95 dB`** (`44.22 dB → 48.17 dB`), cuts full-scene RMSE by **`36.57%`** (`0.023386 → 0.014834`), halves full-scene MAE by **`49.29%`** (`0.010053 → 0.005098`), and cuts thin-wall umbra light-leak RMSE behind the `4.4 px` baffle by **`37.47%`** (`0.005497 → 0.003437`, converging umbra mean luma from `0.026504` to `0.025301` vs. `0.025185` MC ground truth) — at a **`5.57×`** GPU cost (`27.534 ms` vs `4.939 ms`, still **`31.03×`** faster than `4,096 SPP` MC).
3. **Practical engineering rule:** On integrated Metal GPUs with `< 8 ms` interactive frame budgets, default to **Standard RC (`4.939 ms`)** and keep occluder thickness `>= 8 px` (twice cascade-1 spacing); when thin walls (`<= 5 px`) or crisp penumbra accuracy (`> 48 dB` PSNR) matter and `~28 ms` or discrete-GPU budgets are available, enable **Bilinear-Fix RC (`27.534 ms`)**.
4. **Exact energy conservation:** Both Standard RC and Bilinear-Fix RC achieve **`1.000000`** mean radiance and **`0.000000`** max deviation on the white-furnace test with **`0`** NaN/Inf and **`0`** negative channel values.

---

## Repository Contents

- [`shaders/radiance_cascades.metal`](shaders/radiance_cascades.metal) — Shared 2D analytic SDF scene (3 HDR emitters + 4 occluders + white-furnace mode), 5-cascade Standard & Bilinear-Fix merge kernels, Cascade-0 resolver, and batched stratified Monte Carlo GPU reference.
- [`src/main.swift`](src/main.swift) — Swift + Metal benchmark & verification CLI.
- [`test_suite.py`](test_suite.py) — Independent Python verifier checking raw GPU float32 buffers for energy conservation, zero NaN/Inf, shadow attenuation, and bilinear-fix RMSE/PSNR gains.
- [`benchmarks.json`](benchmarks.json) — Machine-readable 2026-12-29 benchmark report emitted directly by `./metal-radiance-cascades`.
- [`LICENSE`](LICENSE) — MIT License.
