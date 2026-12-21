# NInfer · NemoChonk-3090

**High-throughput, lossless-quality inference for `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B-Preview`) tuned for any single 24 GB RTX 3090 (`sm_86`) with a 32 GB system RAM target.**

Forked from [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all). Our focus is pushing real interactive and long-context (`256K`) decode speeds as high as possible on consumer 24 GB / 32 GB hardware **without sacrificing intelligence** (no dropping active experts, full reasoning preserved, strict perplexity gate `<= 5.015`).

> **Target hardware:** Any NVIDIA RTX 3090 (`24 GB` VRAM, Ampere `sm_86`) · `32 GB` system RAM target (`~30.7 GiB` usable on Linux; scales up cleanly to `64 GB+` hosts) · NVMe SSD  
> **Target model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`MXFP4`, `95.2B` total / ~`7B` active, `28` routed MoE layers × `512` experts, top-10, `262,144` max context)

---

## Why 3090 + 32 GB RAM needs its own path

Running a 95B MXFP4 MoE model (`~58 GiB` v4 artifact on disk, `~45 GiB` of routed experts alone) on **24 GB VRAM + 32 GB RAM** hits a double memory squeeze that doesn't show up on 48 GB cards or 64–128 GB hosts:

1. **Both VRAM and RAM overflow:** `24 GB` VRAM holds ~`39–40%` of routed experts, and `~30.7 GiB` usable RAM cannot hold the entire ~`45 GiB` expert table alongside OS buffers and runtime state.
2. **Naive pinning duplicates hot experts and thrashes NVMe:** Without disjoint VRAM/RAM placement and hot-slot locking, VRAM evictions spill back to disk (`157–208 GiB` of NVMe reads in a short 10-prompt bench).
3. **Dense weights + static 256K KV + prefill buffers starve the expert cache:** 12-bit/BF16 dense projections, a ~`1.2 GiB` output head, oversized prompt-span buffers, and statically backed `1,366 MiB` 256K KV allocations steal gigabytes that should hold routed experts on GPU.
4. **Decode kernel & CPU/GPU sync ceilings:** Register-spilled 6-bit unpacks, low-occupancy sparse down-projections (`latent=768`), sequential router barriers, and futex sleeps in file-read/CPU pools limit both zero-miss compute speed and hybrid CPU+PCIe miss handling.

---

## What we're doing & how it works

Clean topic commits stacked on `iamwavecut/ninfer-all` `2026-12-18.8` (`b037463c9`):

1. **Disjoint 32 GB RAM pinning + VRAM hot-expert lock (`--expert-lock`, `f19a485ec`, aligned in `b2632a8de` + `0c731e004`)**
   - `order_pinned_experts` pins host experts in routing-profile order matching `ExpertDelivery::prime`'s exact tie-breaks, skipping experts expected in VRAM so the `32 GB` host tier holds the *next* hottest tier instead of duplicating VRAM slots (`4,259` of `4,678` persistent profile experts locked in VRAM, zero stranded hot experts).
   - `--expert-lock` pins profile-hot VRAM experts that have no host RAM copy (`Pending`, never victimized), cutting short-bench NVMe reads from `157–208 GiB` down to `8.4–10.6 GiB` with zero arithmetic change.
2. **Load-time 6/8-bit dense, Q6 output head & MXFP8 support (`--dense-bits mixed --lm-head-q6`, `3b5e0162b` + `b2632a8de` + `#975` `a8ff15448`)**
   - Re-quantizes non-expert matrices directly from the v4 artifact at load into compact 32-weight block row layouts (including WaveCut's `Form::Mxfp8` Preview artifact via a 256-entry E4M3 LUT) and immediately drops source host memory (zero host overcommit).
   - `mixed` keeps GDN mixers, DSA indexers, and MTP linear at 8-bit while packing dense, shared MLP, latent, and attention projections (plus `output/weight` with `--lm-head-q6`, shrinking head storage to `624 MiB` and freeing `576 MiB`) at 6-bit.
   - Switching to WaveCut's Preview MXFP8 artifact dropped `ppl_big.txt` below `5.000` (**`4.998530` wide / `4.998757` narrow**) at the same VRAM footprint and `~939 MB` smaller on disk.
3. **Ampere `sm_86` decode & prefill kernels (`7dec020b0`, `0c731e004`, `a8ff15448`, `opt/prefill-mtp-3090` `bc4029daa`)**
   - Rewrote 6-bit `Columns<3>` loads (`projection.cu`) to use aligned 32-bit loads + `__funnelshift_r`, added lossless BF16 `4×1` `project_1_fast_kernel<false/true>` (`__ldcs`, `uint4` Q8, contiguous Q6 `eval16`, MXFP8 `Columns<4>`), a 16-lane half-warp `project_1_q6_768_kernel` (`cols==768`), vectorized mixed row decode + shape-staged narrow verification (`781f8dd94`), and fused residual write+read (`#1013`, `0bc920043`).
   - Added a `Tile=16` (`64`-thread) sparse-stage narrow kernel (`experts.cu`, `n=1`) with `__ldcs` streaming loads (`32.08 → 20.71 µs`), and shrank grouped MXFP4 prefill tiles (`64×128 → 64×64`, `112 → 80` regs, `2 → 3` resident blocks/SM on `sm_86`, `c8efeffe7`).
   - Replaced `route_kernel`'s multi-pass loop (`kernels.cu`) with a 1-barrier bit-exact warp-local top-10 + warp-0 merge.
4. **Low-latency CPU experts, batched I/O & tighter host RAM (`7dec020b0` + `0c731e004` + `#978` `05ee9c392` / `31b93b318`)**
   - Eliminated `mutex_`/`notify_all()` on the spinning `CpuSpinPool` fast path, added waiter-tracked `_mm_pause()` spinning (`kSpinLimit = 250000`) ahead of futex sleeps in `file_read_pool.cpp`, batched DMA + unpinned CPU reads into one `FileReadPool::read()` with streaming DMA H2D (`expert_delivery.cu`), and switched `cpu_rows_avx2.cpp` to `vpshufb` signed-int LUT + deferred block scale + `_mm_prefetch` matching GPU's 4-accumulator reduction bit-identically (with `#978` BF16 `expert_relu2()` rounding).
   - Cut `staging_bytes` (`128 → 32 MiB`) and added `::malloc_trim(0)` after `load()`, allowing `--expert-host-mib 26500` alongside `--host-cache-mib 512`.
5. **Fine-grained `2 MiB` KV-to-expert lending & 5-chunk prefill spans (`--expert-cache-adaptive`, `2c90f3bed`, `0c731e004`, `#977` `9dd1cf3c7`, `bc4029daa`)**
   - Full upstream PR `#977` `2 MiB`-paged growing KV beside elastic experts with `kKvHeadroom = 0` (`5,695` slots before `#998` rewind state), reclaiming `424 MiB` permanently (`index_rows` `264 → 128 MiB`, `streams` `576 → 288 MiB`).
   - `opt/prefill-mtp-3090` (`bc4029daa`) spans **5 offloaded prompt chunks (`10,240` tokens)** instead of 4 (`8,192`), avoiding a 3rd expert-bank pass past `16K` at a cost of only `22` slots (`5,686 → 5,664`).
6. **Correctness & agent-friendly prefix retention (`#998`, `#1007`, `#1015–#1017`, `--host-cache-mib 512`)**
   - Banned-word `rewind()` (`#998`, `27 MiB` / `-9` slots), media-part cache boundary fix (`#1007`), and opt-in MTP/lookup upgrades (`#995`, `#1015`, `#1016` lone-gate renewal, `#1017` SMEM projection staging for `n=2..4`).
   - Keeps a `512 MiB` pinned host checkpoint store alongside `26,500 MiB` of pinned host experts (saturates around `~96K–100K` tokens; `10,052` tokens restored in `cache2.py`).

---

## Verified benchmarks & quality gates (`a8ff15448` vs `bc4029daa`)

Measured at **256K (`262,144`) context** on RTX 3090 (`366 W`) + Ryzen 5 5500 (`2133 MT/s` DDR4) + 32 GB RAM (`5,946`-token `ppl_big.txt` gate `<= 5.015`):

| Build / Config | Artifact | Context | Main bench | Held-out | `16K` / `32K` TTFT | Slots | `ppl_big.txt` (Wide / Narrow) | Status |
|---|---|---|---|---|---|---|---|---|
| Stock `ninfer-all` `2026-12-17.4` | v4 | 64K / 500K | `20.36` / `15.18` | — | — (`9m00s` @64K) | 3,860 / 2,354 | `5.0030` | Superseded |
| Stock `ninfer-all` `2026-12-18.8` (`b037463c9`) | v4b | 64K | `36.5` | `33.0` | — (`35 s` @64K) | 4,722 | `5.01516` | Baseline (`157 GiB` disk) |
| PR 1 + PR 2 (`3b5e0162b`, `--dense-bits mixed`) | v4b | 256K | `52.47` | `52.27` | — | 4,982 | `5.011980` | Fallback |
| `opt/crank-3090` (`2c90f3bed`) | v4b | 256K | `69.70` | `66.03` | — | 5,518 | `5.011191` / `5.011284` | Fallback |
| `opt/crank-3090-p2` (`0c731e004`) | v4b | 256K | `72.99 / 73.56` | `75.94` | — | 5,700 | `5.011191` / `5.004707` | Fallback |
| **`sync/upstream-2026-12-18-p2` (`a8ff15448`)** | **MXFP8** | **256K** | **`77.22`** *(3-run avg)* | **`70.94`** *(3-run avg)* | `7.31 s` / `14.58 s` | **5,686** | **`4.998530` / `4.998757`** | **Validated (fallback)** |
| **`opt/prefill-mtp-3090` (`bc4029daa`)** | **MXFP8** | **256K** | `76.87` *(med `77.30`)* | `72.83` *(med `73.65`)* | `6.32 s` / `12.83 s` | `5,664` | `4.998530` / `4.998757` | Fallback |
| `sync/upstream-2026-12-19-p3` (`393711c1b`) | MXFP8 | 256K | `76.95` *(clean rerun)* | `73.78` *(clean rerun)* | `6.13 s` / `12.31 s` | `5,664` | `4.998530` / `4.998757` | Fallback |
| `opt/1033-prefill-counters` (`b68f55006`) | MXFP8 | 256K | `77.22 tok/s` | `72.09 tok/s` | `5.81 s` / `11.52 s` | `5,665` | `4.992014` / `4.998757` | Fallback |
| `opt/fill-ahead-spans` (`34f5fc3bd`) | MXFP8 | 256K | `79.35 tok/s` | `73.50 tok/s` | `5.55 s` *(warm)* / `11.49 s` | `5,665` | `4.992014` / `4.998757` | Fallback |
| `sync/upstream-2026-12-19-p4` (`cd8e77eba` + `ff52ce9bc`) | MXFP8 | 256K | — | — | `20.88 s` `@64K` / `70.14 s` `@215K` | `5,665` | `4.992014` / `4.998757` | Fallback (`#1035`, `#1040`, `#1055`) |
| `opt/flashbang-ports-3090` (`df65dd66d`) | MXFP8 | 256K | `76.45 tok/s` | `72.65 tok/s` | `5.80 s` / `11.71 s` | `5,713` (`4,307` locked) | `4.996087` / `4.998757` | Fallback |
| `opt/basalt-lossless-3090` (`e6faef2de`) | MXFP8 | 256K | *(not swept)* | *(not swept)* | *(not swept)* | `5,835` (`4,430` locked) | `4.996087` / `4.998757` | Fallback |
| `opt/lossless-wave1-3090` (`51c92c2c4`) | MXFP8 | 256K | `72.85 tok/s` | `76.14 tok/s` | `6.25 s` / `22.40 s`† | `5,835` (`4,429` locked) | `4.996087` / `4.998757` | Fallback |
| `opt/lossless-wave2-3090` (`8b0974e16`) | MXFP8 | 256K | *(rans off)* | *(rans off)* | `165.1 s` `@215K`† | `5,765` | `4.996087` / `4.998757` | Fallback |
| `sync/upstream-2026-12-20-p5` (`9b63f9126`) | MXFP8 | 256K | `82.42 tok/s` | `80.04 tok/s` | `5.94 s` / `27.47 s`† | `5,765` | `4.996087` / `4.998757` | Fallback |
| **`fix/prefill-2x-read` (`88dbb98c6`)** | **MXFP8** | **256K** | **`82.45 tok/s`** | **`77.42 tok/s`** | **`6.49 s` / `12.70 s`** *(215K: `83.02 s`)* | **`5,765` (`4,369` locked)** | **`4.996087` / `4.998757`** | **Live & validated** |

*(†`71648837c`'s `borrow_span()` double-charged already-shrunk `kv_backed` + fixed state against `cache_bytes`, collapsing `10,240`-token spans to `2,048`-token chunks on `32K+` prompts (`172.8 GiB` / `160.4 s` at `~215K`). **`88dbb98c6`** fixes the borrow gate and allows streams-tail-only borrows — cutting `~215K` `160.4 → 83.0 s` (`172.8 → 73.2 GiB` disk, `miss_read_bytes` `140.0 → 16.2 GiB`, `bank_wait` `85.8 → 6.6 s`), `32K`-on-`64K` `27.5 → 12.7 s` (`29.5 → 11.7 GiB`), and `64K` `28.4 → 23.5 s` (`32.3 → 20.6 GiB`). Wave 1 adds BF16 embedding rANS (`1,536 → 1,021 MiB`, `514 MiB` reclaimed), Landlord/GDSF cost-aware `ExpertTier`, idle lock swapping (`64` swaps), `--route-trace`, and the `NMR1` census (`28,672/28,672` `memcmp == 0`, `R = 0.910849`). Wave 2 adds opt-in `NMR1` codec/GPU decoder (`38–44 GB/s` wide, kept **off** pending high-segment `NMR2` due to `~1.7 ms` narrow latency) + lookup-only `lookup_gate.h`. Sync 5 ports 16 lossless PRs (`#1057`, `#1058` DMA-FQ huge pages `22 GB AnonHugePages`, `#1061`, `#1088` `4 MiB` round cap, `#1090`, `#1092`, `#1095`, `#1103`, `#1105`, `#1120`, `#1122` Hermes prior-turn reasoning strip, `#1130`, `#1135` F16C AVX2, `#1137`, `#1138`, `#1146`) plus `8e79b7cfd` (`512 MiB` headroom on both paths + parallel embedding gather).)*

### Additional `bc4029daa` metrics (3-run medians / averages vs `a8ff15448`)
- **Prefill / TTFT:** `16K` cold **`6.318 s`** vs `7.312 s` (**`-13.6%`**, `2,616` vs `2,260 tok/s`); `2,366`-token delta **`2.074 s`** vs `2.091 s` (transfer-bound floor: `22.62` vs `22.69 GiB` H2D); `32K`-on-`64K` **`12.829 s`** vs `14.577 s` (**`-12.0%`**, `2,517` vs `2,216 tok/s`); `64K` cold `23.455 s` vs `23.256 s`; `~215K` single-run probe `80.165 s` (`73.3 tok/s` decode) vs `83.362 s` (`70.5 tok/s`).
- **Nsight delta (`a8ff15448 → bc4029daa`, `16K` cold cumulative ms):** grouped experts `2,127 → 2,004`, dense row decode **`58.8 → 24.1` (`-59%`)**, wait phase `96.4 → 77.5`, H2D volume **`69.24 → 54.64 GiB` (`-21%`)**, file reads `21,950 → 18,767`.
- **Cache, I/O & footprint (3-run avg):** `5,664` slots (`4,259` locked), `85.52%` hit rate (`85.64%` on `a8ff15448`), `9.69 GiB` disk read (`9.62`), `28.09 GiB` RSS / `575 MiB` swap.
- **Verification suite:** `eval_quality.py` `9/9`, `[TOOL_CALLS]` + JSON-Schema `3/3`, `64K` & `~215K` recall PASS, `cache2.py` PASS (`10,052` tokens reused), `bad_words` rewind PASS (8 rewinds), `ctest` `8/8`, `compute-sanitizer synccheck` `0` errors *(disclosure: `racecheck` hit the 45 s bound — inconclusive)*.

> **Rejected on 3090 + 32 GB (tested & discarded):**  
> - **MTP / `--adaptive-mtp` / context lookup (`#980`, `#995`, `#1015`, `#1016`, `#1017` — fair same-build `bc4029daa` test, `18/18` requests drafted):** Plain **`75.75 / 71.04`** (`9.99 GiB` disk) vs Adaptive **`62.70 / 65.62`** (`31.29 GiB`), Fixed **`62.65 / 62.29`** (`30.18 GiB`), MTP+lookup **`60.51 / 64.88`** (`31.54 GiB`). Instrumented adaptive run requested `54.78 GiB` of file-backed experts (`40.49 GiB` from target verification alone, `6.02 GiB` MTP layer, `8.27 GiB` other target work) vs `21.36 GiB` plain, losing `278` locked experts (`4,259 → 3,981`). Keep opt-in for `64 GB+` RAM hosts.  
> - **`io_uring` buffered (`63.03 / 64.78`) & `O_DIRECT` (`66.95 / 62.98`, `34.07 GiB` disk):** Both trailed `FileReadPool`'s spin-polled `pread` path (`70.84 / 69.72`).  
> - **`__dp4a` projections (`71.04 / 70.85`), `__dp4a` narrow experts (`72.05 / 70.33`), AVX2 INT8 `maddubs` (`72.39 / 72.42`):** All trailed lossless `4×1` BF16 + `vpshufb` (`73.65 / 72.90`).  
> - **`--kv-dtype rk4v4`:** PPL rose to `5.023517` (`> 5.015` gate). **`sk4v4` (`#1003`) & `--expert-route-bias` (`#983`):** Skipped (recall flip / lossy).  
> - **`--lm-head-q8` (`66.38 / 66.12` screen):** Slower and higher wide PPL (`5.014366`) than `--lm-head-q6` (`5.011191`).  
> - **Blended custom routing profile (`69.42` main / `66.75` held-out):** Helped code but hurt thinking vs WaveCut's embedded profile.  
> - **`SPAN_CHUNKS=2` + `SCORE_MIB=64`:** Collapsed 64K prefill `2.76k → 1.92k tok/s`. **`16,384 / 4,096` chunk:** `20.54 s` `64K` TTFT, but cost `168` slots (`5,518`).

---

## RTX 3090 Portability & 32 GB Target Design

This repository is **portable across any RTX 3090 (`sm_86`) Linux/Windows build and any x86-64 CPU**:

- **Zero machine-specific paths or CPU hardcodes:** No local model paths, hostnames, SM-count constants, or CPU-brand compiler flags (`-mtune` is not used). `CpuExperts` auto-detects AVX2/AVX-512 and dynamically balances CPU vs PCIe misses by measured speed; GPU memory/cache layout is sized via `cudaMemGetInfo()` at startup. Also compatible with newer Ampere/Ada/Blackwell GPUs (`-DCMAKE_CUDA_ARCHITECTURES=...`).
- **Tuned for a 32 GB system RAM ceiling (`~30.7 GiB` usable):**
  - `--expert-host-mib 26500 --host-cache-mib 512` fits alongside the `1.5 GiB` mapped token embedding, `32 MiB` staging, and OS pages (`~29.4 GiB` RSS).
  - **Pinning auto-estimate (`src/models/mistral5/model.cpp`):** Estimates non-expert device allocations (`kFixed = 4808 MiB` + `5248 B/token`, sharing chunk-aware prompt-span borrowing metadata with `executor.cpp`) assuming `--kv-dtype fp8` and `--max-concurrency 1` so host RAM pinning avoids duplicating VRAM slots. If you change `--kv-dtype` (e.g. `bf16`) or concurrency, pass `--expert-cache-mib` explicitly so host pinning assumes the real cache size.
  - **`--expert-cache-adaptive` scope:** Currently requires `--max-concurrency 1` without `--spec mtp` or `--tensor-parallel`.
- **If you have `64 GB+` system RAM:** You can pin the entire ~`45 GiB` expert table (`--expert-host-mib 48000`) and raise `--host-cache-mib` (`4096–8192`) to eliminate all NVMe expert misses while keeping every `sm_86` kernel, Q6/mixed weight, and KV-lending speedup.

---

## Building for RTX 3090 (`sm_86`) on Linux

Follow [`docs/build-linux.md`](docs/build-linux.md) with `-DCMAKE_CUDA_ARCHITECTURES=86`:

```bash
cmake -S . -B build-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_BUILD_APPS=ON
cmake --build build-sm86 --parallel
```

> [!IMPORTANT]
> **Ubuntu CUDA 12/13 ABI trap:** If `/usr/lib/x86_64-linux-gnu/` still holds CUDA 12.x host libraries (`libcudart.so.12`, `libcublas.so.12`) alongside CUDA 13.3 headers, CMake may link `libcudart.so.12`. Because CUDA 13 changed `cudaDeviceProp`, the mixed linkage shifts struct fields (`multiProcessorCount` reads `1` SM instead of `82`, `sharedMemPerBlockOptin` reads `4 GiB`) and breaks route profiles and shared memory allocation. Pass explicit overrides pointing at `/usr/local/cuda-13.3/lib64/` (`CUDA_cudart_LIBRARY`, `CUDA_cudart_static_LIBRARY`, `CUDA_cublas_LIBRARY`, `CUDA_cublas_static_LIBRARY`, `CUDA_cublasLt_LIBRARY`, `CUDA_cublasLt_static_LIBRARY`, `CUDA_culibos_LIBRARY`) and verify with `ldd build-sm86/apps/ninfer-serve | grep cudart`.

---

## Recommended 3090 + 32 GB launch config

Make sure `LimitMEMLOCK=infinity` (`ulimit -l unlimited`) is set so pinned host allocations succeed. Recommended OS settings for hybrid CPU+GPU execution: `performance` CPU governor and `sudo nvidia-smi -pm 1`.

```bash
./build-sm86/apps/ninfer-serve \
  /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --model-id NemoChonk-Nano-95B-A7B \
  --max-concurrency 1 \
  --host 0.0.0.0 --port 8080 \
  --expert-residency host \
  --expert-host-mib 26500 \
  --host-cache-mib 512 \
  --expert-lock \
  --dense-bits mixed \
  --lm-head-q6 \
  --expert-cache-adaptive \
  --structured-output \
  --max-context 262144
```

*(Using `--host-cache-mib 0` with `--expert-host-mib 27000` squeezes ~500 MiB more experts into RAM for single-stream benchmarks, at the cost of evicting your prompt prefix cache whenever another request hits `:8080`.)*

---

## Repository branches

- `nemochonk-3090` — default landing branch (latest merged NemoChonk-3090 tree + this README)
- `fix/prefill-2x-read` — live `borrow_span()` double-charge fix + streams-tail-only borrow (`88dbb98c6`)
- `sync/upstream-2026-12-20-p5` — upstream sync pass 5 (`9b63f9126`: 16 lossless PRs `#1057–#1146`, parallel embed gather + `512 MiB` headroom on both paths)
- `opt/lossless-wave2-3090` — opt-in `NMR1` codec/GPU decoder (`off`), `lookup_gate.h`, idle-swap `origin` fix (`8b0974e16`)
- `opt/lossless-wave1-3090` — BF16 embedding rANS (`+514 MiB`), cost-aware `ExpertTier`, `--route-trace`, `NMR1` census (`51c92c2c4`)
- `opt/basalt-lossless-3090` — lossless Basalt `sm_86` ports (`e6faef2de`: 3-pass radix `select`, main-stream `route()`/doorbell, `cudaMemcpyBatchAsync`, fixed-VA prompt-span borrowing)
- `opt/flashbang-ports-3090` — Flashbang `sm_86` ports (`df65dd66d`: `workspace_arena` aliasing, FP8 SMEM compaction, fused GDP conv, `TC-WY` GDP, 3-deep `26 MiB` ahead ring, fused `advance_draft`)
- `sync/upstream-2026-12-19-p4` — upstream sync pass 4 (`cd8e77eba` + `ff52ce9bc`: `#1035`, opt-in `#1040` `--fast-prefill`, `#1055` RTX 3090 profiles)
- `opt/fill-ahead-spans` — narrow same-layer tail prefetch fix (`34f5fc3bd`)
- `opt/1033-prefill-counters` — `#1033` FP32-exact staged scan + `/stats` `fill_ahead()` / respell counters (`b68f55006`)
- `sync/upstream-2026-12-19-p3` — upstream sync pass 3 (`393711c1b`: `#1018–#1021`, `#1023–#1026`, `#1030`)
- `opt/prefill-mtp-3090` — prefill/TTFT + `#1013`/`#1015`/`#1016`/`#1017` stack (`bc4029daa`: vectorized row decode, `64×64` MXFP4 tiles, 5-chunk `10,240` span)
- `sync/upstream-2026-12-18-p2` — upstream sync pass 2 (`a8ff15448`: `#975` MXFP8 + E4M3 LUT, `#977` `2 MiB` paged KV `kKvHeadroom=0`, `#978` BF16 `expert_relu2` + bit-exact AVX2, `#995`, `#998` rewind, `#1007`)
- `opt/crank-3090-p2` — pass-2 optimization stack (`0c731e004`: `4×1` BF16 / `768`-col Q6, 1-barrier `route_kernel`, `vpshufb` AVX2, `FileReadPool` spin, `2 MiB` KV steps, `8192` span, `32 MiB` staging)
- `opt/crank-3090` — pass-1 optimization stack (`2c90f3bed`: `pr1` + `pr2` + Q6 head + `32K` KV loan)
- `pr1-expert-lock-pinning` — standalone upstream PR candidate (`f19a485ec`)
- `pr2-dense-bits` — stacked upstream PR candidate (`3b5e0162b`)
- `master` — untouched mirror of upstream `iamwavecut/ninfer-all`

## Upstream & License

All core engine architecture, prefill spans, MXFP4/GDN/DSA kernels, and upstream docs (`docs/`) come from [**iamwavecut/ninfer-all**](https://github.com/iamwavecut/ninfer-all), continuing [NInfer](https://github.com/Neroued/ninfer) through the `NInfer-3090` line.

Licensed under **Apache-2.0**, matching upstream.
