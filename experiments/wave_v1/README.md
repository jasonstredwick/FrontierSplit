# `wave_v1` Design Notes & Trade-Off Log

Working engineering notes and analytical trade-offs recorded while designing `wave_v1`.

## 1. Scaffolding Plan (`PyTorch` First, Custom Pipelined Kernels Before `v1` Completion)

- **Phase 1 (Current Scaffolding — Portable `PyTorch` Tensor Ops):**
  - Implement the paged KV pool, Online Softmax `(A_p, m_p, l_p)` reduction, explicit intra-stage sharding, and `L_stage`-layer `Mistral` / `Mixtral` stage modules in pure `PyTorch` first.
  - Enables local CPU numerical parity verification against `baseline/` prior to GCP `TPU` / `GPU` access.
  - Because standard `PyTorch` / `XLA` indexing over scattered page addresses (`kv_pool[page_ids]`) does not automatically double-buffer random `HBM` page jumps in on-chip scratchpad (`VMEM` / `SRAM`) and can materialize intermediate gathered buffers in `HBM`, Phase 1 starts with a coarser **`4,096`-token (`4K`) default page size** (configurable at construction).
- **Phase 2 (Before Calling `wave_v1` Complete — Double-Buffered Software Kernels):**
  - While `XLA` automatically double-buffers dense matrix multiplies (`nn.Linear`), scattered page lookups require an explicit software kernel (**Pallas** on `TPU`, **Triton** on `GPU`) to split on-chip scratchpad into ping-pong buffers (`Buffer A` / `Buffer B`), overlap `DMA` page fetches with math execution, eliminate temporary `HBM` gather copies (`1×` `HBM` KV read instead of `2–3×`), and pay `HBM` cold start only once on the first page.
  - Keep `head_dim = 128` innermost and `page_size` a multiple of `128` in Phase 1 so `TPU` Pallas `(8, 128)` tile alignment drops into the same KV pool layout without restructuring stage modules.

---

## 2. KV Page Sizing, Ragged-Edge Cost, & Per-Page Cold-Start Analysis

### 2.1 `8`-Core Page-Parallel Wall-Clock Model (`32K` Single Cache, `TPU v4-8`)

Assumptions for isolating page-granularity and ragged-edge behavior across `8` independent cores:
- `1` `TPU v4-8` host = `8` TensorCores at `0.60 MB/µs` peak `HBM` per core (`4.8 MB/µs` aggregate when all `8` cores run concurrently).
- `1` token of `Mistral` / `Mixtral` `BF16` KV cache per layer = `2 × 8 × 128 × 2 B = 4 KiB` (`4,096 B`), so `32K` (`32,768` tokens) = `128 MiB` (`134.2 MB`) per layer.
- `1` core processes `1` whole page (`N = 32,768 / page_size`), measuring **wall-clock completion time across all `8` cores** (`ceil(num_pages / 8) × single_core_page_time`) at `0 µs` cold start:

| Page Size | `1`-Core Time per Page | `N` Full Pages (`32,768` tok) across `8` Cores | `(N - 1)` Full + `1` Page w/ `1` Token across `8` Cores |
| :---: | :---: | :--- | :--- |
| **`32K`** | **`224 µs`** | `1` page (`1` core) → **`224 µs`** | *(no ragged edge at `32K` cap)* |
| **`16K`** | **`112 µs`** | `2` pages (`2` cores) → **`112 µs`** | `1` full + `1` w/ `1` tok (`16,385` tok, `2` cores) → **`112 µs`** |
| **`8K`** | **`56 µs`** | `4` pages (`4` cores) → **`56 µs`** | `3` full + `1` w/ `1` tok (`24,577` tok, `4` cores) → **`56 µs`** |
| **`4K`** | **`28 µs`** | `8` pages (`1` wave of `8`) → **`28 µs`** | `7` full + `1` w/ `1` tok (`28,673` tok, `1` wave of `8`) → **`28 µs`** |
| **`2K`** | **`14 µs`** | `16` pages (`2` waves of `8`) → **`28 µs`** | `15` full + `1` w/ `1` tok (`30,721` tok, `2` waves of `8`) → **`28 µs`** |
| **`1K`** | **`7 µs`** | `32` pages (`4` waves of `8`) → **`28 µs`** | `31` full + `1` w/ `1` tok (`31,745` tok, `4` waves of `8`) → **`28 µs`** |
| **`512`** | **`3.5 µs`** | `64` pages (`8` waves of `8`) → **`28 µs`** | `63` full + `1` w/ `1` tok (`32,257` tok, `8` waves of `8`) → **`28 µs`** |

Key takeaways:
1. **`max_output_tokens` folds directly into page count:** Input and output tokens draw from the same page pool; at most `1` page per active sequence is ever partially filled (ragged).
2. **`8`-core ROI knee (`total_tokens / 8`):** For a `32K` cache, `4K` (`8` pages) is the coarsest page size that utilizes all `8` cores simultaneously (`28 µs`). Shorter single caches hit full `8`-core concurrency at `total_tokens / 8` (e.g., `1K` pages for an `8K` cache = `7 µs` across `8` cores vs. `2 × 4K` = `28 µs` on `2` cores).
3. **Physical meaning of ragged-edge inefficiency:** A partially populated tail page (down to `1` valid token) ties up **`1` core slot for the full `1`-core page time** (`28 µs` at `4K`, `14 µs` at `2K`, `7 µs` at `1K`, `3.5 µs` at `512`), preventing another full page from using that core slot during that wave.

### 2.2 Adding Unhidden Per-Page Cold-Start / Step Overhead (`U`-Curve Below `4K`)

Without custom scratchpad double-buffering across scattered pages, each sequential wave on a core pays an unhidden per-page setup/step overhead (`waves_per_core × (stream_time + t_cold)`):

| Page Size | Waves per Core (for `32K`) | Pure Stream (`0 µs` cold) | With **`+0.5 µs` / page** | With **`+2.0 µs` / page** |
| :---: | :---: | :---: | :---: | :---: |
| **`32K`** | `1` *(1 core)* | `224.0 µs` | **`224.5 µs`** | **`226.0 µs`** |
| **`16K`** | `1` *(2 cores)* | `112.0 µs` | **`112.5 µs`** | **`114.0 µs`** |
| **`8K`** | `1` *(4 cores)* | `56.0 µs` | **`56.5 µs`** | **`58.0 µs`** |
| **`4K`** | `1` *(8 cores)* | `28.0 µs` | **`28.5 µs`** *(min)* | **`30.0 µs`** *(min)* |
| **`2K`** | `2` *(8 cores)* | `28.0 µs` | **`29.0 µs`** | **`32.0 µs`** |
| **`1K`** | `4` *(8 cores)* | `28.0 µs` | **`30.0 µs`** | **`36.0 µs`** |
| **`512`** | `8` *(8 cores)* | `28.0 µs` | **`32.0 µs`** | **`44.0 µs`** |
| **`128`** | `32` *(8 cores)* | `28.0 µs` | **`44.0 µs`** | **`92.0 µs`** |

- In Phase 1 (`PyTorch` ops without custom double-buffered page prefetching), **`4K` (`4,096` tokens)** sits at the minimum of the `32K` curve (`1` wave per core = `1` cold start).
- Once Pallas (`TPU`) / Triton (`GPU`) double-buffered kernels hide `HBM` jump latency on waves `2..k`, `1K`–`2K` pages become cheap to sweep empirically on target hardware to reduce ragged core-slot waste and speed up shorter (`< 32K`) requests.

---

## 3. Core-Level `GQA` Math & `1`-Core vs. `8`-Core Pure-Streaming Comparison (`0 µs` Cold Start)

### 3.1 `Mistral` / `Mixtral` Attention Shapes at the Core Level
- `Q`: `[1, 32, 128]` → reshaped to **`[8, 4, 128]`** (`8` KV head groups × `4` Q heads per group × `128` head dim).
- `K`: `[N, 8, 128]` → viewed by head as **`[8, N, 128]`** (`8` independent `[N, 128]` arrays).
- `V`: `[N, 8, 128]` → viewed by head as **`[8, N, 128]`** (`8` independent `[N, 128]` arrays).
- Heads `0..7` pair **1-to-1** (`Q[h]` multiplies only `K[h]` and `V[h]`). Running `V[h]` immediately after `K[h]` on the same core keeps `[4, N]` Softmax weights in on-chip registers/scratchpad (`0` `HBM` round-trip) and prefetches `V[h]` while `K[h]` computes—acting as **`1` continuous `2 × N` pass per KV head** (`8` merged `K+V` streams total per request).
- **TPU Core Architecture:** Both `v4-8` / `v5p-8` (`4` dual-core MegaCore chips sharing `HBM` in pairs, with independent per-core `DMA` + `VMEM` + `MXU` pathways) and `v5e-8` / `v6e-8` (`8` single-core chips with private `HBM`) expose **`8` independent execution + `DMA` pathways** (`0.60 MB/µs` per core on `v4-8`).

### 3.2 Pure-Streaming Time (`0 µs` Cold Start): `1` Core (`all 8` heads) vs. All `8` Cores (`1` head/core)

| KV Cache Size | `1` Core (`all 8` heads) | All `8` Cores (`1` head/core) | Added KV Time (`1` Core vs. `8` Cores) | Full **Mistral** Layer (`+91.0 µs` weights) | Full **Mixtral** Layer (`+587.0 µs` weights) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`512`** | `3.50 µs` | **`0.44 µs`** | **`+3.06 µs`** (`+0.10 ms` / 32L) | `91.4 → 94.5 µs` (**`+3.3%`**) | `587.4 → 590.5 µs` (**`+0.5%`**) |
| **`1K`** | `7.00 µs` | **`0.88 µs`** | **`+6.13 µs`** (`+0.20 ms` / 32L) | `91.9 → 98.0 µs` (**`+6.7%`**) | `587.9 → 594.0 µs` (**`+1.0%`**) |
| **`2K`** | `14.00 µs` | **`1.75 µs`** | **`+12.25 µs`** (`+0.39 ms` / 32L) | `92.8 → 105.0 µs` (**`+13.2%`**) | `588.8 → 601.0 µs` (**`+2.1%`**) |
| **`4K`** | `28.00 µs` | **`3.50 µs`** | **`+24.50 µs`** (`+0.78 ms` / 32L) | `94.5 → 119.0 µs` (**`+25.9%`**) | `590.5 → 615.0 µs` (**`+4.1%`**) |
| **`8K`** | `56.00 µs` | **`7.00 µs`** | **`+49.00 µs`** (`+1.57 ms` / 32L) | `98.0 → 147.0 µs` (**`+50.0%`**) | `594.0 → 643.0 µs` (**`+8.2%`**) |
| **`16K`** | `112.00 µs` | **`14.00 µs`** | **`+98.00 µs`** (`+3.14 ms` / 32L) | `105.0 → 203.0 µs` (**`+93.3%`**) | `601.0 → 699.0 µs` (**`+16.3%`**) |
| **`32K`** | `224.00 µs` | **`28.00 µs`** | **`+196.00 µs`** (`+6.27 ms` / 32L) | `119.0 → 315.0 µs` (**`+164.7%`**) | `615.0 → 811.0 µs` (**`+31.9%`**) |

- At `8` concurrent requests (`64` head streams total = `8` streams per core), **Parallel** (`1` req/core) and **Series** (`1` head/core × `8` reqs) tie identically on pure streaming (and on unpipelined stream count), while **Series (`1` head/core across all `8` cores)** is up to **`8×` faster** whenever `< 8` requests are active and requires zero cross-chip `Q`/`O` shuffling.
- Because `8` cores finish layer weights in `91 µs` (`Mistral`), large KV caches (`8K–32K+`) want to run **solo (`B = 1`) across all `8` cores** for maximum request speed, whereas small KV caches (`≤ 512–2K`) add minimal step time when several ready requests share `1` `FFN` pass.

---

## 4. Published Real-World Production KV / Token Length Distributions

Reference production datasets showing that real-world traffic clusters into two distinct regimes (**short interactive chat/API** vs. **long-context coding/RAG/agents**):

| Production Trace / Study | Workload Type | Prompt / Context `p50` | Prompt / Context `p90` | Prompt / Context `p99` | Typical Output Length |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`BurstGPT`** *(Azure OpenAI API)* | Commercial chat & API | `~50 – 150` tok | `~500 – 800` tok | `~2K – 4K+` tok | Short interactive |
| **`WildChat`** *(In-the-wild ChatGPT)* | Multi-turn consumer chat | `~300 – 600` tok | `~1.5K – 2.5K` tok | `~5K – 8K+` tok | Multi-turn dialogue |
| **`Splitwise`** *(Microsoft Azure 2024)* | Production Chat / Coding | `1,020` (chat) / `1,500` (code) | Multi-`K` | Long tail | `p50 = 129` (chat) / `13` (code) |
| **`OpenRouter 2025`** *(100T+ tokens)* | Mixed API, RAG, & reasoning | Avg grew `~1.5K → 6K+` | Heavy RAG/agent tail | `32K – 128K+` | Avg `~400+` (long reasoning tail) |
| **`Mooncake`** *(Kimi / Moonshot AI)* | Long-doc Q&A & coding agents | **`~64K` tok** | **`~101K` tok** | **`~121K+` tok** | Multi-hundred / agentic |
