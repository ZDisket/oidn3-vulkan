# Open Image Denoise 3 on Vulkan

An unofficial Vulkan port of [Intel Open Image Denoise 3 alpha](https://github.com/RenderKit/oidn/tree/oidn3)
for ray-traced images. The temporal filter denoises and upscales by 1× to 3× in one pass through the network.
The spatial filter works on a single frame. This project is independent of Intel.

## Build and test

The library uses CMake, a C++17 compiler and Python 3. The source includes Vulkan headers and generated
shaders. For the sample applications and tests, install the Vulkan loader development package as well.
Use a Vulkan 1.2 device with a compute queue and `bufferDeviceAddress`.

```sh
git clone https://github.com/ZDisket/oidn3-vulkan.git
cd oidn3-vulkan
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/oidnTest --device vulkan
./build/oidnBenchmark -d vulkan -r '^RTViewportTemporalDenoiseUpscale.1920x1080.2x$' -n 100
```

See [compilation](doc/compilation.md) for platforms and dependencies.

## Choose a temporal model

| Model | How to use it | Intended use |
|---|---|---|
| Full | Default build | Original temporal weights and reference for comparisons |
| Y05 | Load the Y05 file on a filter | Smaller model with less deviation from Full than C5d on the tested clips |
| C5d | Load the game file or set `-DOIDN_FILTER_RT_GAME=ON` | Fastest tested model, pending visual review |

All three keep the full output and history grids at the default `vulkanTemporalScale=100`.
The game build embeds C5d for every temporal filter. The spatial filter keeps its original weights.
To try C5d in the default build on Linux, run

```sh
OIDN_VULKAN_FAST_MODE=1 OIDN_VULKAN_FLOAT16_INPUT=1 \
  ./build/oidnBenchmark -d vulkan -r '^RTViewportTemporalDenoiseUpscale.1920x1080.2x$' \
  --weights weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_game_i8.tza -n 100
```

Fast arithmetic is optional and can change the output. See [weight files](weights/README.md) and
[per-filter selection](doc/vulkan.md#full-resolution-game-models). To revert an embedded game build,
use the Full library or bind Full weights explicitly and start a fresh history.

## Performance and quality

Median denoiser GPU time in milliseconds on an RTX 5090 running Linux, with 2× upscaling,
fast arithmetic and full-resolution inference. These measurements exclude renderer work and presentation.

| Output | Full | Y05 | C5d |
|---|---:|---:|---:|
| 1920×1080 | 1.112 | 0.905 | 0.661 |
| 2560×1440 | 1.901 | 1.499 | 1.082 |
| 3840×2160 | 4.341 | 3.376 | 2.296 |

C5d exceeded at least one of two 8% per-frame quality limits on 14 of 244 frames, particularly
after a history reset. Y05 passed both limits on this set. Review moving scenes before shipping.
See [measurements and limitations](doc/vulkan-performance.md#full-resolution-temporal-models).

## Integration

- `RTViewportTemporalDenoiseUpscale` uses motion, jitter and previous frames.
- `RTViewportSpatialDenoise` processes individual images.
- Both support buffers and textures, float and half images, and automatic exposure.
- `oidnExecuteVulkanFilterAsync` records work in an application-owned command buffer.

The [Vulkan guide](doc/vulkan.md) covers device features, image conventions, hardware depth, history
resets and profiling. The [API reference](doc/api.md) lists parameters and environment overrides.
The OIDN 2 filters `RT` and `RTLightmap` are absent from the upstream alpha.

## What is tested

| Hardware | Coverage |
|---|---|
| RTX 5090, Linux | Vulkan tests, temporal captures, PyTorch comparisons and performance measurements |
| RTX 3060 | Compact tile tuning for C5d |
| RTX 3080 Ti, Windows 10 | Earlier Vulkan backend smoke test |
| MinGW under Wine | Earlier partial test suite |
| AMD, Intel, macOS | No hardware validation here |

The Vulkan backend selects cooperative matrices, integer dot products or portable arithmetic based
on device capabilities. Direct access to matrix elements is specific to a probed NVIDIA layout.
Leave `OIDN_VULKAN_COMPACT` unset for automatic tile selection. For a performance report, include the
GPU, driver, model, output size and a run with `OIDN_VULKAN_PROFILE=1`.

## License

[Apache License 2.0](LICENSE.txt). [NOTICE.md](NOTICE.md) lists the origins of the code and weights.

Much of the Vulkan backend was written with Claude Code.
