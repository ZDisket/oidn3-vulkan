<h1 align="center">Open Image Denoise 3 on Vulkan</h1>

<p align="center">
  Temporal denoising, 1×–3× upscaling and single-frame denoising for ray-traced images.
</p>

<p align="center">
  <a href="#oidn3-full-vs-oidn3-pruned">Showcase</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#temporal-models">Models</a> ·
  <a href="doc/vulkan.md">Renderer integration</a> ·
  <a href="doc/api.md">API reference</a>
</p>

This unofficial Vulkan port of [Intel Open Image Denoise 3 alpha](https://github.com/RenderKit/oidn/tree/oidn3)
can run inside your renderer's command buffer. The temporal filter uses motion vectors, camera jitter and
previous frames to denoise and upscale in one network pass. The spatial filter needs only the current frame.

![Classroom with a noisy one-sample render on the left and OIDN3 Pruned on the right](doc/showcase/classroom-split.png)

**Left** · One sample per pixel at 960×540, enlarged 2×.
**Right** · OIDN3 Pruned at 1920×1080.
The noisy half is a separate render with the same settings.

## OIDN3 Full vs. OIDN3 Pruned

**OIDN3 Pruned reduces convolution MACs by about 70%** while keeping the same output resolution.
It uses 35,297.5 multiply-accumulate operations per output pixel compared with 118,829.5 for Full.

Both clips show the same crop on each side, with **OIDN3 Full** on the left and **OIDN3 Pruned** on the right.
Watch the map as the camera pans across the classroom, then the glassware against the dark kitchen shelves.
OIDN3 Pruned softens some of the fine lines and reflections.

| Classroom | Italian Flat |
|:--:|:--:|
| [![Classroom pan](doc/showcase/classroom.webp)][classroom] | [![Kitchen walkthrough](doc/showcase/flat.webp)][flat] |
| [▶ 1080p MP4 · 11 s · 8.6 MB][classroom] | [▶ 1080p MP4 · 14.5 s · 7.8 MB][flat] |

[classroom]: doc/showcase/classroom.mp4?raw=true
[flat]: doc/showcase/flat.mp4?raw=true

The previews loop for four seconds. Open either MP4 for the full sequence at 30 fps.
Tambora rendered both models with one sample per pixel at 960×540, 2× upscaling, FP16 inputs
and fast arithmetic **off**. Only the weights changed.

<details>
<summary><strong>Inspect the wall map and kitchen shelves against a 256-sample reference</strong></summary>

From left to right, each strip shows the noisy render, ReBLUR + FSR 3.1, Full, OIDN3 Pruned and the reference.
ReBLUR received two samples per pixel in this setup. Full and OIDN3 Pruned each received one.
The reference was rendered at 1920×1080 with 256 samples per pixel. The other panels come from
compressed video. Open a strip at full size to inspect the details.

**Classroom · Frame 230**

![Wall map lettering and borders across all five views](doc/showcase/classroom-map.png)

**Italian Flat · Frame 608**

![Glass rims and reflections across all five views](doc/showcase/kitchen-shelves.png)

</details>

[Scene credits](NOTICE.md#showcase-scenes) · Classroom by Christophe Seux and Italian Flat by
Flavio Della Tommasa. Rendered in Blender with Tambora.

## Performance

At **4K output with 2× upscaling**, OIDN3 Pruned took **2.296 ms** per frame on an RTX 5090, down from
4.341 ms for Full. That saves **47% of denoiser GPU time** with the same output and history resolution.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/benchmarks/resolution-dark.png">
  <img src="doc/benchmarks/resolution-light.png" width="100%"
       alt="OIDN3 Pruned at 2×. Estimated RTX 3060 times are 3.69 ms at 1080p and 14.69 ms at 4K.">
</picture>

On the **RTX 3060**, OIDN3 Pruned is estimated to take **3.69 ms at 1080p** and **14.69 ms at 4K**
with 2× upscaling. Both estimates assume a 15% speedup from compact tiles.

At **1080p output on the RTX 5090**, changing the model had a larger effect than rendering fewer input pixels.
Switching from Full to OIDN3 Pruned at 2× saved 0.451 ms. Going from 2× to 3× with the same model saved another
0.008 ms in the denoiser. Rendering fewer rays can save additional time elsewhere in the frame.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/benchmarks/upscale-dark.png">
  <img src="doc/benchmarks/upscale-light.png" width="100%"
       alt="1080p OIDN3 Pruned at 2×. RTX 5090 measured 0.661 ms and RTX 3060 estimated 3.69 ms.">
</picture>

Each GPU has its own time axis. The [RTX 5090 measurements](doc/benchmarks/rtx-5090.csv) use fast arithmetic,
full-resolution inference and automatic exposure on Linux. The [RTX 3060 estimates](doc/benchmarks/rtx-3060.csv)
cover OIDN3 Pruned at 2× only. See the [methodology](doc/vulkan-performance.md#full-resolution-temporal-models).

**Image quality.** OIDN3 Pruned exceeded at least one of two 8% limits on 14 of 244 frames across seven
Tambora sequences. The limits measure RGB difference from Full and the increase in tone-mapped RMSE
against a clean target.
[Review the results](doc/vulkan-performance.md#image-quality) before choosing a model for your game.

## Quick start

Use a Vulkan 1.2 device with a compute queue and `bufferDeviceAddress`. The build below needs CMake,
Ninja, a C++17 compiler, Python 3 and the Vulkan loader development package. Vulkan headers, shaders
and model weights are included.

```sh
git clone https://github.com/ZDisket/oidn3-vulkan.git
cd oidn3-vulkan
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/oidnTest --device vulkan
```

Benchmark the default Full model at 1920×1080 output with 2× upscaling.

```sh
./build/oidnBenchmark -d vulkan -r '^RTViewportTemporalDenoiseUpscale[.]1920x1080[.]2x$' -n 100
```

See the [build guide](doc/compilation.md) for other platforms and dependencies.

## Temporal models

| Model | When to use it | How to select it |
|:--|:--|:--|
| **Full** | Original quality and reference comparisons | Default build |
| **OIDN3 Pruned** | Fastest model, pending visual review | Load the game weights or set `-DOIDN_FILTER_RT_GAME=ON` |

Try OIDN3 Pruned in the default build on Linux with the fast arithmetic used in the charts.

```sh
OIDN_VULKAN_FAST_MODE=1 OIDN_VULKAN_FLOAT16_INPUT=1 \
  ./build/oidnBenchmark -d vulkan -r '^RTViewportTemporalDenoiseUpscale[.]1920x1080[.]2x$' \
  --weights weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_game_i8.tza -n 100
```

For a matching Full run, omit `--weights` and its filename. Fast arithmetic is optional and can change
the output. Leave `vulkanTemporalScale` at its default of 100 to keep inference and history at the
requested output resolution.

The game build embeds OIDN3 Pruned for all temporal filters. Spatial weights stay unchanged.
To switch back, load Full explicitly or use the default build. Start a fresh history when changing models.
See [weights and checksums](weights/README.md) and [per-filter selection](doc/vulkan.md#full-resolution-game-models).

## Renderer integration

| API | Purpose |
|:--|:--|
| `RTViewportTemporalDenoiseUpscale` | Denoise and upscale with motion vectors, jitter and frame history |
| `RTViewportSpatialDenoise` | Denoise a single frame |
| `oidnExecuteVulkanFilterAsync` | Record the filter into an application-owned Vulkan command buffer |

Both filters support buffers and textures, float and half images, and automatic exposure.
Read the [input conventions](doc/vulkan.md#conventions-which-are-easy-to-get-wrong) and
[command recording guide](doc/vulkan.md#recording) before integrating. The upstream alpha omits
the OIDN 2 filters `RT` and `RTLightmap`.

## Hardware and testing

| Platform | Coverage |
|:--|:--|
| RTX 5090 · Linux | Vulkan test suite, temporal replays, PyTorch comparisons and benchmarks |
| RTX 3060 | Compact tile tuning for OIDN3 Pruned |
| RTX 3080 Ti · Windows 10 | Earlier backend smoke test |
| MinGW under Wine | Earlier partial test suite |
| AMD, Intel and macOS | Hardware validation pending |

The backend selects cooperative matrices, integer dot products or portable arithmetic based on
device capabilities. Direct matrix access requires a verified NVIDIA layout. Leave `OIDN_VULKAN_COMPACT`
unset for automatic tile selection. For performance reports, include the GPU, driver, model, output size
and a profile captured with `OIDN_VULKAN_PROFILE=1`.

## License and credits

[Apache License 2.0](LICENSE.txt) · [Code and weight origins](NOTICE.md)

This project is independent of Intel. Much of the Vulkan backend was written with Claude Code.
