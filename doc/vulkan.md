# The Vulkan device

How to use the Vulkan backend from a renderer, and what to know about it. The API itself is described in [api.md](api.md).

## Devices of the application

`oidnNewVulkanDevice` takes the `VkDevice` of the application and a queue for internal operations. The library cannot see which
features are enabled on that device, so it uses the optional ones only if it is told to. The header `oidn_vulkan.h` finds out what
is supported, enables it at `vkCreateDevice` and sets the parameters; it contains an example.

| Feature | Device parameter | Effect |
|---|---|---|
| `bufferDeviceAddress` | | required |
| `VK_KHR_cooperative_matrix` with what it needs | `vulkanCooperativeMatrix` | about 4 times faster on NVIDIA |
| `shaderIntegerDotProduct` | `vulkanIntegerDotProduct` | about 2 times faster without cooperative matrices |
| `shaderFloat16` | `vulkanShaderFloat16`, and `vulkanFloat16Input` | about 9 % faster, output not bit-identical |
| `shaderStorageImageWriteWithoutFormat` | `vulkanStorageImageWriteWithoutFormat` | textures in formats such as BGRA |

With `vulkanMemoryModel` enabled, `vulkanMemoryModelDeviceScope` must be enabled too.

## Recording

- `oidnExecuteVulkanFilterAsync(filter, commandBuffer)` records into a command buffer of the application, which must insert the
  barriers before and after it, and bind its own pipeline and descriptor sets again afterwards.
- Submit such a command buffer once, in the order of recording. It must have finished before the OIDN objects are released or the
  filter is committed with another size.
- Textures are read in `SHADER_READ_ONLY_OPTIMAL` and written in `GENERAL`.
- `oidnNewSharedBufferFromVulkan` imports buffers. Half-float images in buffers are accessed in words of 4 bytes, so round the
  size of the buffer up to 4 bytes.

## Conventions which are easy to get wrong

| Input of the temporal filter | Convention |
|---|---|
| `jitterOffset` | the offset of the pixel centers from the samples, i.e. usually the negated jitter of the camera. A wrong sign costs about 5 dB |
| `motion.xy` | from the current to the previous position, in pixels of the input after multiplying by `motionScale` |
| `motion.z` | previous minus current linear depth. `motionScale` has no z |
| `depth` | linear and positive, infinity for the sky; or hardware depth with `hwDepth` |
| `resetHistory` | true for the first frame and after cuts |

What matters for the picture:

- The noise must be independent from pixel to pixel. Checkerboard patterns, or rays traced for every other pixel, leave sparkles
  and worm-shaped specks.
- Smooth mirrors need the motion, albedo and normal of what is mirrored.
- Depth of field belongs after the filter.

`RTViewportSpatialDenoise` requires color, albedo and normal; `cleanAux` is not supported.

## How the convolutions are computed

There are three implementations with identical output. The fastest one that is known to be fast on the GPU is selected:

1. Cooperative matrices. These are used only on GPUs which have the hardware for them: NVIDIA; AMD since RDNA3; Intel since Xe2 with
   Mesa. Only NVIDIA was measured, the rest of the rule comes from the source code of drivers and of llama.cpp.
2. Integer dot products.
3. FP32 arithmetic on integers, which works on any device with Vulkan 1.2 and `bufferDeviceAddress`.

**Direct access to the matrices.** On NVIDIA, faster kernels access the elements of the cooperative matrices directly.
Vulkan does not define which elements an invocation has, so the first commit of a filter runs a small kernel
(`coopmat_probe.comp`) which checks it. If the driver has another layout, the generic kernels are used. The results are
bit-identical. They need no other extension or feature. Direct access has been exercised on the RTX 5090 and RTX 3060.

**Compact tiles.** The direct path selects four-row tiles on small NVIDIA Ampere devices.
The heuristic checks the NVIDIA device ID range 0x2200–0x25ff and uses
`VK_NV_shader_sm_builtins` to identify devices with 1–32 SMs. Other devices keep the
existing tile selection. This choice is independent of the weights and fast arithmetic.
For an A/B test, set `OIDN_VULKAN_COMPACT=1` or `0` before device creation.
Leave it unset for normal operation. With `OIDN_VULKAN_PROFILE=1`, look for
`H4P2Compact` or `H4P2Pyr` in the kernel names to confirm the selected path.

**FP16 input (optional).** With the device parameter `vulkanFloat16Input`, the first two layers use FP16 matrices, as
Intel's own backend does, which saves another 0.13 ms at 1080p and 0.45 ms at 4K (spatial 0.08 and 0.24). It is off by
default because the output is not bit-identical to that of the other paths. The PSNR between them is 64 to 67 dB for the
temporal filter and 53 to 62 dB for the spatial one. This is about the same as adding the FP32 numbers in the reverse
order (65 to 67 and 53 to 62 dB), because the network amplifies each different rounding. The difference to the
reference is the same as with FP32 within 0.3 dB in all 9 cases. On a device of the application, enable `shaderFloat16`
and also set `vulkanShaderFloat16`; otherwise the parameter has no effect.

**Fast mode (optional).** Set `vulkanFastMode` on the Vulkan device before committing it.
The default is off. Fast mode permits FP16 input and approximate arithmetic. If the application
creates the Vulkan device, enable the same features as for direct cooperative matrices with FP16 input.
The library checks both matrix layouts on the device. Generic cooperative matrices, dot products
and integer kernels retain their usual arithmetic. The parameter reports permission to use fast
mode, just as `vulkanFloat16Input` does for FP16 input.

```cpp
oidnSetDeviceBool(device, "vulkanFastMode", true);
oidnCommitDevice(device);
```

The direct kernels requantize with fused multiply-add and normalized byte packing. The second
input convolution uses the rounded FP16 activations without their low parts. The temporal filter
stores four hidden channels in four bytes per pixel. It warps the previous color and hidden state
with 12 Catmull-Rom taps. It estimates each corner from the two adjacent edge samples and
the nearest inner sample. It keeps color history in FP16 and computes exposure from the full
image. The network weights stay unchanged.

These choices change the output. On the RTX 5090, agreement with the PyTorch reference was
64.2 to 67.2 dB for the six temporal cases and 57.2 to 59.4 dB for the three spatial cases.
Against the clean images, scores were within 0.03 dB of the reference in those tests.
On a separate moving HDR sequence, the mean absolute error in linear RGB at 2x rose
from 0.00287 with exact FP16 input to 0.00299 with fast mode. See
[vulkan-performance.md](vulkan-performance.md) for timings and the sequence comparison.

### Full-resolution game models

For `RTViewportTemporalDenoiseUpscale`, OIDN3 Pruned and Y05 reduce channel counts and spatial taps.
Full is the default. See [model files and provenance](../weights/README.md) for alternatives.
The input, output and history images keep their original resolution. Each network level also keeps its
original spatial grid. The model runs on every frame with the same jitter, motion, exposure and reset
conventions as the full model. It trades some accuracy for speed.

To select OIDN3 Pruned for one filter, read `weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_game_i8.tza` into
memory. Set the weights before committing the filter and keep the memory alive until releasing it.
Enable fast mode on the device for the timings in [vulkan-performance.md](vulkan-performance.md).

```cpp
oidnSetDeviceBool(device, "vulkanFastMode", true);
oidnCommitDevice(device);
OIDNFilter filter = oidnNewFilter(device, "RTViewportTemporalDenoiseUpscale");
oidnSetSharedFilterData(filter, "weights", ptr, byteSize);
// Bind images, commit the filter and check the device error before the first execution.
```

For an application with a fixed model, configure a separate build with `-DOIDN_FILTER_RT_GAME=ON`.
This embeds OIDN3 Pruned for **all** temporal viewport filters, including those with fast mode off.
The option defaults to OFF. Both builds use the original spatial weights. Start a new history when
changing models. Leave `vulkanTemporalScale` at 100 and clear any environment overrides.

To test the game weights with a default build, save one NPZ file per frame in each sequence directory.
Supply the noisy images, guides, jitter, output size, history resets and a clean reference at output size.
See [validate_game.py](../devices/vulkan/tests/validate_game.py) for the input convention.

```sh
python devices/vulkan/tests/validate_game.py --lib-dir build --aligned-half \
  --weights weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_game_i8.tza --frames sequence1 sequence2 --csv replay.csv
```

By default the validator compares the game weights with fast arithmetic to the original weights with
standard arithmetic. Select `--reference-half` or `--reference-fast` to change the original model's
arithmetic. Select `--candidate-mode half` or `--candidate-mode standard` to change the candidate's
arithmetic independently. For a game build use `--reference-weights` with the original
`rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza` in place of `--weights` and the game file.
The validator checks two per-frame limits of 8% for relative RGB difference and the increase
in tone-mapped RMSE against a clean reference. OIDN3 Pruned exceeded a limit on 14 of 244 test frames.
See the [measured differences](vulkan-performance.md#full-resolution-temporal-models).

The offline converter reproduces **Y05** only. It needs `game-moments.npz`
from the model validation bundle. The converter checks both inputs and the result by SHA-256. The
tested Linux environment used Python 3.12.13, NumPy 2.4.6, PyTorch 2.11.0+cu128 and zstandard 0.26.0.
The converter runs on the CPU. Different math libraries can round differently.

```sh
OPENBLAS_NUM_THREADS=1 python devices/vulkan/tests/make_game_weights.py \
  --moments game-moments.npz --output y05.tza
```

### Optional temporal scaling

This is a separate setting that reduces the network resolution. Set `vulkanTemporalScale` to an integer percentage
from 50 through 100 before device commit. The default of 100 keeps the full network resolution.
The scale works independently of fast arithmetic. To enable both on a device with the features above, use

```cpp
oidnSetDeviceBool(device, "vulkanFastMode", true);
oidnSetDeviceInt(device, "vulkanTemporalScale", 60);
oidnCommitDevice(device);
```

For each axis the network runs at `max(input, ceil(output * percent / 100))`. For example, 960×540 to
1920×1080 at 60 runs the network at 1152×648. The temporal filter keeps both history tensors at
the internal resolution. A final sharpened cubic interpolation reads the current color history and
limits each channel to the range of the four central samples. It writes the requested output
without feeding sharpened values into the next frame. There is no extra output-sized allocation.

The input images, depth, motion, jitter and exposure conventions stay the same. At 1× the network
already runs at the input size and the extra pass is skipped. Spatial filters ignore this setting.
Keep the scale fixed for the device lifetime. A device change requires new filters and fresh history.

Start with 75 to preserve more detail or 60 to prioritize frame time. At 50 and 2× the network
denoises at the input size and all enlargement is spatial. Inspect fine patterns, thin geometry,
highlights and disocclusions in motion. Scaling can soften details and sharpening can amplify noise.
Use 100 for comparisons with the original model. The environment variable
`OIDN_VULKAN_TEMPORAL_SCALE` overrides the device setting at commit.

### Legacy Lite weights

`weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_lite_i8.tza` makes the temporal filter 3 to 4 % faster
with cooperative matrices and about 10 % with dot products, and works on all devices. It is
used only if the application loads the file and passes it before committing the filter:

```
oidnSetSharedFilterData(filter, "weights", ptr, byteSize); // the memory must stay valid while the filter uses it
```

It has half of the expansion channels in enc0, enc1 and dec1, and three quarters in dec0; the next layers were refitted by
least squares, without training. On generated scenes it was not fitted to, the quality against the clean image is 0.1 to
0.3 dB lower, and the output differs from that of the full weights by 47 to 49 dB PSNR, mostly at the edges of shadows.
**It was not tested with images of a real renderer.** `devices/vulkan/tests/make_lite_weights.py` made it, and can fit
it to frames of the application (`--frames`).

## Start

`oidnCommitFilter` compiles all kernels in parallel and waits for them: 0.8 s without a driver cache (1.4 s with
the generic kernels), 0.05 s with one. The first image then takes no longer than 6 ms, unless images change between buffers and textures after the commit.
Creating the device takes another 0.3 s, and submits nothing. `oidnCommitFilter` submits its uploads and the
probe to the internal queue. So a commit in the background needs a queue which the application does not use meanwhile.
`OIDN_VULKAN_PROFILE=1` prints the GPU time of each kernel. See [vulkan-performance.md](vulkan-performance.md) for what
made the kernels fast, and what did not.

## Development

| Path | Content |
|---|---|
| `devices/vulkan/` | the backend; `shaders/` has the GLSL sources |
| `devices/vulkan/vulkan_shaders.cpp` | generated by `compile_shaders.py`; **run it after every change of a shader** |
| `devices/vulkan/tests/compare_reference.py` | comparison with Intel's PyTorch model |
| `devices/vulkan/tests/external_test.cpp` | import of memory and timeline semaphores by fd |

```
./oidnTest --device vulkan
python devices/vulkan/tests/compare_reference.py --lib-dir <build>    # in the source folder; torch, numpy, zstandard
```

Always run the comparison with the reference too: it found two bugs which `oidnTest` does not detect.

`OIDN_VULKAN_CONV=coopmat|coopmat-generic|dot|int` selects the implementation of the convolutions; `coopmat-generic` skips the
kernels with direct access. `OIDN_VULKAN_FLOAT16_INPUT=0|1` overrides `vulkanFloat16Input`.
`OIDN_VULKAN_FAST_MODE=0|1` overrides `vulkanFastMode`. Fast mode itself permits FP16 input, so
set both options to zero to test the default arithmetic. All of these configurations must pass.

`compile_shaders.py` decorates all float arithmetic with `NoContraction`, as otherwise the driver fuses multiplications and
additions differently in the variants of a shader, and buffers and textures give different output.

GPU-assisted validation: turn off `gpuav_shared_memory_data_race`. With it, the FP16 input gave wrong and changing output on SDK
1.4.370, without a message. All its other checks passed with unchanged output. The kernel has no race that we could find, so the
instrumentation of the layer is the likely cause, but this is not proven.

## Known limits

- Not tested on AMD, Intel or macOS, nor the import of Win32 handles. See the [README](../README.md#what-is-tested).
- Some texture formats need `shaderStorageImageExtendedFormats`.
- No progress monitor; only device storage; textures cannot be imported from an fd, only from a Win32 handle.
- Do not build SYCL and Vulkan texture support together.
