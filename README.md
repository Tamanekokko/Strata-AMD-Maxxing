# Strata AMD Maxxing

> Experimental AMD RDNA4 (`gfx1200`) **1-GPU & 2-GPU** Wave32 kernel + P2P Tensor Parallelism optimization fork based on [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.19` / engine `0.1.65` + selective upstream cherry-picks through `v0.2.24`, MIT License).

This repository focuses on squeezing maximum decode and prefill throughput out of **AMD RDNA4 (`gfx1200`, verified on 1x and 2x Radeon RX 9060 XT 16GB)** on Linux with **ROCm 10.1.0**, targeting **Qwen3.8-Flash-Next (IQ3_S + MTP `--spec 4`)**.

- **Single-GPU users**: works out of the box without `--peer-device`. All 2-GPU P2P paths are automatically bypassed, while every single-GPU RDNA4 kernel optimization (`rdna_r2` 2-row/warp Wave32 MMVQ, `gr_up_q8_rdna4_kernel`, `v_perm_b32` LUT16, IQ2_S staged LUT, `native_mmvq` unaligned `load_int_b2` + `Q6KTraits`, `EXPDEC`, `MEGAKERNEL`, `--mtp-q4 all`) remains active.
- **Dual-GPU users**: pass `--peer-device 1` to automatically enable full HIP Graph-captured 2-GPU P2P Tensor Parallelism on top of the single-GPU optimizations.

## What's Inside

1. **RDNA4 Dual-GPU P2P Tensor Parallelism (`engine/src/core/tp2_p2p.cu`)** — HIP Graph-captured lock-free P2P execution across GPU0 and GPU1:
   - **Output Head TP=2**: 50/50 split (`124,160 + 124,160` rows) across both GPUs.
   - **GDN 36-Layer Whole-Layer TP=2 (Zero-Copy on GPU0 + Wave32 Kernels)**: splits `HK=8+8`, `HV=24+24`, and GDN state (`56.1 MiB/GPU`). GPU0 reads directly from the native weight pointers (`11.3 MiB` vs `742.7 MiB` full copy) using dedicated RDNA4 Wave32 `rdna_q6k_gdn_shard0_r2_kernel` / `rdna_kq_gdn_shard0_r2_kernel` (`engine/src/kernels/cuda/rdna_mmvq.cu`), recovering `+289` GPU0 expert cache slots.
   - **Shared Expert 48-Layer Async Overlap**: mirrors `139.0 MiB` to GPU1 (`0 MiB` on GPU0) and overlaps Shared Expert compute on GPU1 with MoE experts on GPU0.
   - **QSA 12-Layer `attn_q` (25/75 Asymmetric Overlap) + `attn_o` (50/50 TP=2)**: mirrors `259.1 MiB` (`o: 71.9 MiB`) to GPU1 (`0 MiB` on GPU0).
2. **RDNA4 Wave32 2-Row/Warp MMVQ (`rdna_r2`, `engine/src/kernels/cuda/rdna_mmvq.cu`)**:
   - `rdna_q6k_r2_kernel`, `rdna_kq_r2_kernel` (`Q4_K`, `Q5_K`, `IQ4_XS`), and matching GDN shard0 `_r2` kernels process 2 output rows per Wave32 using 64-bit weight loads (`ld64u`), `int2` activation loads shared across both rows, and shared `s2` dot products on `Q4_K`/`Q5_K`.
   - **0 MiB extra VRAM**, bit-exact, default ON (`STRATA_RDNA_R2=0` disables). Reaches **302.9 GB/s** on the 124K-row `Q6_K` output head (94.7% of RX 9060 XT's 320 GB/s peak).
3. **RDNA4 `v_dot4_i32_iu8` (`sudot4`) + `tsum` Hyper-Connection `hc_up` Kernel (`engine/src/kernels/cuda/fused_gr.cu`)**:
   - `gr_up_q8_rdna4_kernel<T, 2>` quantizes `lo` on the fly in LDS, halves weight VGPRs, and replaces FP32 dequant + per-token `warp_sum` with `sudot4` + single transposed butterfly (`tsum`).
   - **0 MiB extra VRAM**, `-5.5..-8.0 us/read` (`-1..-2 ms/window`), default ON on `gfx12` (`STRATA_HC_Q8_RDNA4=0` disables).
4. **RDNA4 `v_perm_b32` LUT16, IQ2_S Staged LUT & `dev_hits` (`iq_kernels.cu`, `native_mmvq.cu`, `generate.cpp`)**:
   - Unlocks `v_perm_b32` 16-entry LUT lookups for all HIP targets (previously `gfx906`-only) for `IQ4_NL` / `IQ4_XS`.
   - Compresses `IQ2_S` sign-mask LUT in LDS (`19.7 KB → 13.5 KB`), raising occupancy to 2 blocks/CU.
   - Enables on-device hit planning (`STRATA_VERIFY_DEVICE_HITS=1`) with `--peer-device` when `--pcie-frac 0`.
5. **gfx1200 Decode/Prefill Tuning + Selective Upstream Cherry-Picks (`v0.2.20..v0.2.23+`)**:
   - RDNA4 unaligned 32-bit `load_int_b2`, `Q6KTraits` register scales, dual-WMMA peer prefill (`STRATA_PF_PEER_FUSED=1`), and `STRATA_EXPDEC_DOWN/D20/MINBLK=256`.
   - Cherry-picked CPU AVX-512/AVX2 quant kernels + `dot_x4` (`nt >= 2` auto-ON for multi-token cold experts), `gr_write_norm_rs` prefill parity, `STRATA_GR_FUSED` graph capture fix, and HIP 30s verify timeout.
6. **Opt-in Experimental Switches** (measured and kept OFF by default):
   - `STRATA_TP2_MTP=1`: 50/50 TP=2 for the Q4_0 MTP draft head.
   - `STRATA_TP2_HC=1`: 50/50 TP=2 for Hyper-Connection `hc_up` (`159.4 MiB` on GPU1).
   - `STRATA_TP2_CACHE_RX=1`: fused GPU1 wait + uncached→cached RX buffer copy.
   - `STRATA_HIP_DYNAMIC_QUEUES=0`: sets `DEBUG_HIP_DYNAMIC_QUEUES=0` before HIP init (kept opt-in because forcing `=0` deadlocks ROCm 10.1.0 + 2-GPU P2P HIP Graph capture).
7. **Opt-in `--loop-adapter` Recurrent Core Support (`engine/src/kernels/cuda/loop_adapter.cu`)**:
   - Ported from [alesha-pro/Strata](https://github.com/alesha-pro/Strata) (`feat/looped-qwen4exp`, MIT License) to run the [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) recurrent core adapter (`--loop-adapter ckpt_final.safetensors --loop-passes 2`, 64 effective layers on `T=2`).
   - Combines the recurrent core adapter with all RDNA4 Wave32 kernel optimizations (`rdna_r2` MMVQ, `gr_up_q8_rdna4_kernel`, `v_perm_b32`, `IQ2_S` staged LUT, `dev_hits`, `--mtp-q4 all`) and `--peer-device 1` P2P TP=2 (Output Head + non-LoRA Shared Expert/QSA stay active; 36-layer GDN TP=2 is automatically bypassed while `--loop-adapter` is loaded because recurrent passes expand GDN state slots from 36 to `36 + 12*(T-1)`, i.e. 48 at `T=2`).
   - Completely opt-in: omitting `--loop-adapter` leaves standard 1-GPU and 2-GPU P2P TP=2 paths unchanged. See [docs/LOOPED_ADAPTER.md](docs/LOOPED_ADAPTER.md).

## Measured Results (2x RX 9060 XT 16GB, ROCm 10.1.0, Qwen3.8-Flash-Next IQ3_S)

### Latest Update (v0.2.24 Cherry-Pick + Fused `plan+bell` / `router` + `IQ4_XS` EXPDEC, Bit-Exact A/B)

On top of `rdna_r2`, with 0 MiB extra VRAM and 5/5 SHA-256 bit-exact outputs (`temperature=0`):
- **Fused `resident_hits_plan` + `doorbell_publish_res` (`STRATA_FUSE_PLAN_BELL=1`)**: `float4` PCIe writes + direct `seq_val` store (no PCIe RMW) + early CPU wake cuts `plan+bell` by **49–57%** (`1.36–1.45 ms → 0.62–0.69 ms/window`).
- **Fused `native_router_top10_multi` + `native_route_resident` (`STRATA_FUSE_ROUTE_RES=1`)**: 1 block/token (32 threads) eliminates 48 kernel launches/window (`router + plan+bell` combined: `2.39–2.49 ms → 1.98–2.01 ms/window`, **-17 to -19%**).
- **`IQ4_XS` (type 23) `expdec_gu_kernel` coverage**: removes the last default-kernel fallback on `IQ3_S` packs.
- **Upstream `v0.2.24` cherry-pick**: opt-in `--deterministic` / `STRATA_DETERMINISTIC=1` (`afb43ae35`).
- **Measured gain vs prior `rdna_r2` build**:
  - Window latency: `26.67 → 26.31 ms/win` / `28.83 → 28.41 ms/win` (**-0.36 to -0.42 ms/win**)
  - Short prompt decode (`220–240 tok`): `73.4 → 74.4 tok/s`, `75.6 → 76.7 tok/s`, `94.6 → 96.0 tok/s` (**+1.3 to +1.5%**)
  - Post-7.7K prefill decode: `109.5` → **`111.0–111.1 tok/s`** (**+1.4%**)

### Previous Update (`rdna_r2` MMVQ + Upstream AVX-512 Quant Cherry-Picks, 4-Leg Interleaved A/B)

Compared against the prior `Strata-AMD-Maxxing` build (with `v_perm_b32` + `IQ2_S` staged LUT + `dev_hits`, `--peer-device 1 --peer-reserve-mib 512 --pcie-frac 0 --spec 4 --mtp-q4 all --kv int8`, `temperature=0`, 0 MiB extra VRAM):

- **Window latency**: `28.16 → 27.17 ms/win` (**-3.5%**) / `29.76 → 28.96 ms/win` (**-2.7%**)
- **Decode throughput**:
  - Short prompt (`220 tok`): `70.7` → **`71.8–73.3 tok/s`** (**+1.6 to +3.7%**)
  - Post-7.7K prefill decode: `102.3` → **`109.2–109.4 tok/s`** (**+6.8%**)
  - 7.7K prefill: `1827.3–1828.0` → **`1827.3–1829.6 tok/s`** (parity)
- **Per-stage GPU breakdown (ms/window)**:
  - GDN 36-layer GEMV: `5.23–5.34 ms` → **`4.87–4.97 ms`** (**-6.9 to -7.6%**)
  - Output Head (`248K` Q6_K, TP=2): `1.12–1.21 ms` → **`1.05–1.07 ms`** (**-4.5 to -13.2%**)
  - QSA `out-proj` (12-layer Q4_K): `0.69–0.71 ms` → **`0.60–0.61 ms`** (**-11.6 to -14.1%**)
  - CPU cold experts (Ryzen 5 7600 AVX-512): `5.26 / 5.79 ms` → **`4.98 / 5.70 ms`**

### Baseline Comparison vs Upstream `v0.2.19` gfx1200-opt

Compared against the previous `v0.2.19` gfx1200-optimized baseline on the same machine (`--peer-device 1 --peer-reserve-mib 512 --spec 4 --kv int8 --kv-resident 131072 --pcie-frac 0.25`):

- **Fixed-width `window warm-up` (ms, lower is better)**:
  - `v0.2.19` gfx1200-opt baseline: `T=2: 39 | T=3: 31 | T=4: 33 | T=5: 39 | T=6: 39`
  - **Strata AMD Maxxing (`--mtp-q4 all`, `STRATA_PEER_HOT=0.45`, `STRATA_PEER_HOT_AT=4154`)**:
    - **`T=2: 34 | T=3: 28 | T=4: 31 | T=5: 34 | T=6: 36`** (**-3 to -5 ms** across all widths; `T=2..6: 33 / 27 / 30 / 34 / 35` without vision)
- **Decode throughput & window latency**:
  - Short prompt (`256 tok`): `63.8 tok/s` (`33.14 ms/win`) → **`74.7–86.8 tok/s`** (`26.77–27.73 ms/win`)
  - Medium prompt (`~2.5K–4.3K prompt, 256 tok`): `70.5 tok/s` (`35.58 ms/win`) → **`85.3–87.4 tok/s`** (`29.24–30.30 ms/win`)
- **GPU0 Expert Cache**: `3,194` slots (with `--vision`; `3,266` without), maintaining **+76 slots** over the `3,118`-slot baseline.

### Single-GPU Verification (1x RX 9060 XT 16GB, `HIP_VISIBLE_DEVICES=0`, ROCm 10.1.0)

Verified end-to-end with `--peer-device` omitted (`--spec 4 --mtp-q4 all --kv int8 --kv-resident 131072 --pcie-frac 0.25`):
- **Decode (`short_256`, 256 tok)**: **`57.3 tok/s`** (`37.55 ms/win`, 137/219 drafts accepted)
- **Fixed-width `window warm-up` (ms)**: `1:33 | 2:41 | 3:42 | 4:46 | 5:52 | 6:57`
- **GPU0 Expert Cache**: `3,174` slots (`802 MiB` VRAM free)

### Opt-in Looped Adapter (`--loop-adapter`, `T=2`, 64 Effective Layers, 2x RX 9060 XT 16GB)

Compared on the same machine (`temperature=0`, identical prompts and greedy outputs, shared `--spec 4 --mtp-q4 all --kv int8 --kv-resident 131072 --loop-adapter ckpt_final.safetensors --loop-passes 2`): upstream `alesha-pro/Strata` (`feat/looped-qwen4exp`) cyclic `--layer-split auto` vs `Strata-AMD-Maxxing` (`--peer-device 1 --peer-reserve-mib 512 --pcie-frac 0`):
- **Short prompt (`65 → 235 tok`)**: decode `41.3 tok/s` (`5.69 s`) → **`59.3 tok/s`** (`3.97 s`, **+43.6%**)
- **36K long prompt (`36,158 → 118 tok`, `--prefill 4096` on cyclic split vs `--prefill 16384` on `--peer-device 1`)**:
  - Prefill: `951.1 tok/s` (`38.0 s`) → **`1019.2 tok/s`** (`35.5 s`, **+7.2%**)
  - Decode: `38.2 tok/s` → **`46.6 tok/s`** (**+22.0%**)
  - Available host RAM headroom (64 GB RAM host): `~2.6 GiB` → **`~4.5 GiB`** (single-stage `--peer-device 1` avoids cyclic split's pinned inter-stage hand-off buffers).
- **Non-looped regression check** (same binary without `--loop-adapter`): full 2-GPU P2P TP=2 (Head + GDN 36L + Shared Expert 48L + QSA 12L) stays active (`730 MiB` free VRAM, `window warm-up: 2:34 3:28 4:30 5:36 6:37 ms`).

## Recommended Flags & Environment

### Single-GPU (1x RX 9060 XT 16GB / RDNA4)

```bash
# Key engine flags (omit --peer-device)
--pcie-frac 0.25 --spec 4 --mtp-q4 all --kv int8

# Key environment variables
export STRATA_RDNA_Q6K=1
export STRATA_RDNA_KQ_ALL=1
export STRATA_VERIFY_DEVICE_HITS=1
export STRATA_MEGAKERNEL=1
export STRATA_EXPDEC_DOWN=1
export STRATA_EXPDEC_D20=1
export STRATA_EXPDEC_MINBLK=256
export STRATA_ROUTE_RESIDENT=1
export STRATA_ROUTE_RESIDENT_MTP=1
export STRATA_HIP_WMMA=1
export STRATA_HC_UPMIX=1
```

### Dual-GPU (2x RX 9060 XT 16GB)

```bash
# Key engine flags (--pcie-frac 0 enables on-device hit planning with --peer-device)
--peer-device 1 --peer-reserve-mib 512 --pcie-frac 0 --spec 4 --mtp-q4 all --kv int8

# Key environment variables
# Note: match STRATA_PEER_HOT_AT to GPU0 primary expert slot count (~4154 on 16GB RX 9060 XT;
# upstream default 8700 targets 32GB cards and misplaces hot experts on 16GB cards).
export STRATA_PEER_HOT=0.45
export STRATA_PEER_HOT_AT=4154
export STRATA_RDNA_Q6K=1
export STRATA_RDNA_KQ_ALL=1
export STRATA_VERIFY_DEVICE_HITS=1
export STRATA_MEGAKERNEL=1
export STRATA_PF_PEER_FUSED=1
export STRATA_EXPDEC_DOWN=1
export STRATA_EXPDEC_D20=1
export STRATA_EXPDEC_MINBLK=256
export STRATA_ROUTE_RESIDENT=1
export STRATA_ROUTE_RESIDENT_MTP=1
export STRATA_HIP_WMMA=1
export STRATA_HC_UPMIX=1
```

### Opt-in Looped Adapter (`--loop-adapter`)

Download `ckpt_final.safetensors` and `ckpt_final.json` from [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), then append to the Single-GPU or Dual-GPU flags above:

```bash
--loop-adapter /path/to/ckpt_final.safetensors --loop-passes 2
```

### Runtime Toggle Knobs
- `STRATA_FUSE_PLAN_BELL=0`: disable fused `resident_hits_plan` + `doorbell_publish_res`.
- `STRATA_FUSE_ROUTE_RES=0`: disable fused `native_router_top10_multi` + `native_route_resident`.
- `--deterministic` / `STRATA_DETERMINISTIC=1`: opt-in deterministic mode (upstream `v0.2.24`).
- `STRATA_RDNA_R2=0`: disable 2-row/warp Wave32 MMVQ (`rdna_r2`) and revert to 1-row/warp kernels.
- `STRATA_TP2_P2P=0`: disable all 2-GPU P2P TP=2 paths.
- `STRATA_TP2_GDN=0` / `STRATA_TP2_SHARED=0` / `STRATA_TP2_QSA=0` / `STRATA_TP2_QSA_O=0`: disable individual TP=2 components.
- `STRATA_HC_Q8_RDNA4=0`: revert `hc_up` to `gr_up_q8_q32_kernel`.
- `STRATA_TP2_HC=1` / `STRATA_TP2_MTP=1` / `STRATA_TP2_CACHE_RX=1`: opt-in experimental TP=2 paths.
- **Known incompatible flags on ROCm 10.1.0 + 2-GPU P2P**: `STRATA_HIP_DYNAMIC_QUEUES=0` / `DEBUG_HIP_DYNAMIC_QUEUES=0` (deadlocks HIP Graph capture), `STRATA_GR_RDNA=1` (MTP prefill memory fault), `STRATA_GDN_SPLIT=1` (corrupts TP=2 GDN output).

---

<!-- Upstream Strata README below -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.19-windows-x64-setup.exe` · `Strata-0.2.19-linux-x86_64.AppImage` · `Strata-0.2.19-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

