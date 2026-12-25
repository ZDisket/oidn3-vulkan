# Open Image Denoise 3 on Vulkan

A Vulkan backend for the alpha of [Intel Open Image Denoise 3](https://github.com/RenderKit/oidn/tree/oidn3), whose released
code runs only on Intel GPUs. It denoises ray traced images in real time, and can upscale them 1x to 3x.

**This is an unofficial port. It is not affiliated with or endorsed by Intel.** It was tested on two NVIDIA GPUs, an
RTX 5090 on Linux and an RTX 3080 Ti on Windows 10. Only the first was measured. See [what is tested](#what-is-tested).

## Speed

GPU time per image on an RTX 5090 with cooperative matrices, for the temporal filter with 2x upscaling:

| Output | Default | With 16-bit input |
|---|---|---|
| 1280x720 | 0.72 ms | 0.65 ms |
| 1920x1080 | 1.37 ms | 1.25 ms |
| 2560x1440 | 2.28 ms | 2.07 ms |
| 3840x2160 | 4.95 ms | 4.51 ms |

The 16-bit input (`vulkanFloat16Input`) is optional. It is as close to Intel's reference model as the default, but not
bit-identical to it.

GPUs without fast cooperative matrices use slower kernels with the same output. On the same RTX 5090 these take about 5.2 ms at
1080p with integer dot products, and 10 ms with FP32 only. Expect them to take longer on slower GPUs.

## Features

- `RTViewportTemporalDenoiseUpscale`: uses previous frames, and upscales 1x to 3x
- `RTViewportSpatialDenoise`: single images
- buffers and textures, float and half, automatic exposure, hardware depth
- recording into command buffers of the application (`oidnExecuteVulkanFilterAsync`)
- needs Vulkan 1.2 with `bufferDeviceAddress`; everything else is optional
- building needs neither the Vulkan SDK nor a shader compiler

The `RT` and `RTLightmap` filters of OIDN 2 do not exist in Intel's alpha, so they are missing here too.

## Build

Needs CMake, a C++ compiler and Python 3:

```
git clone https://github.com/ZDisket/oidn3-vulkan.git
cmake -S oidn3-vulkan -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/oidnTest --device vulkan
./build/oidnBenchmark -d vulkan -r ".*1920x1080.*" -n 100
```

[doc/compilation.md](doc/compilation.md) has the details.

## Use

The API is that of Open Image Denoise 3. [doc/vulkan.md](doc/vulkan.md) explains how to use it from a Vulkan renderer, which
device features make it fast, and the conventions of the inputs which are easy to get wrong. The full reference is
[doc/api.md](doc/api.md).

## What is tested

| | |
|---|---|
| NVIDIA RTX 5090, Linux | test suite, validation layers, and comparison with Intel's PyTorch model |
| NVIDIA RTX 3080 Ti, Windows 10 | works; no timings yet |
| Windows build (MinGW) under Wine | a part of the test suite |
| Other NVIDIA GPUs, AMD, Intel | **not tested** |
| macOS (MoltenVK) | **never built** |

Reports from other GPUs are welcome. The output of `oidnBenchmark` with the environment variable `OIDN_VULKAN_PROFILE=1` helps most.

[doc/vulkan-performance.md](doc/vulkan-performance.md) describes what made the kernels fast, what did not, and what limits them now.

## License

[Apache License 2.0](LICENSE.txt), like Intel Open Image Denoise, which is most of this repository and from which parts of the
backend derive. [NOTICE.md](NOTICE.md) lists the origin of the code and the changes to Intel's files.

Much of the Vulkan backend was written with Claude Code.
